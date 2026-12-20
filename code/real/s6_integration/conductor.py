"""Conductor: runs one pick from start to end on the G1 (init -> plan -> exec), holds the task and box tables, and
serves the JSON API (see TASK_API.md). The page (page.py) and the 3D view (scene3d.py) only read its state.

Data (attempts/, frames/, plan_out/, task.json, boxes.json, logs) is written to logs/g1replay (DATA). The planner is
s3a_grasp_graspgenx, the mover s5_place, the init path s0b_teleop/poses.
"""
import argparse
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.request
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

TEAM = Path.home() / "humanoid-hack-tokyo-3-sorting"
DATA = TEAM / "logs/g1replay"   # attempts/, frames/, plan_out/, task.json, boxes.json, logs
sys.path.insert(0, str(Path(__file__).resolve().parent))      # render_attempt.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real.attempt_log import load  # noqa: E402,F401
import render_attempt as RA  # noqa: E402

ROOT = DATA / "attempts"
URDF = RA.URDF
FILES = ("meta.json", "obs.npz", "masks.npz", "scene.npz", "grasps.npz", "ik.npz", "plan.npz", "live.json")
STAGES = [("camera", "Camera", ("camera", "observe")), ("sam3", "SAM3", ("sam3",)),
          ("graspgenx", "GraspGenX", ("graspgenx", "graspgenx_load")), ("ik", "IK", ("ik",)),
          ("plan", "Plan", ("plan", "curobo", "curobo_load", "curobo_plan")),
          ("exec", "Execute", ("executing", "init path", "plan start", "open", "approach", "reach")),
          ("grip", "Grasp", ("close",)), ("lift", "Lift", ("lift", "lift (rest)")),
          ("check", "Check", ("checking grasp", "grasp check")), ("walk", "Walk", ("walk", "carried", "carry empty", "walk refused")),
          ("hold", "Hold", ("holding",)),
          ("place", "Place", ("turning waist", "waist turn skipped", "opening", "turning back")),
          ("back", "Return", ("returning to init", "returning the same way"))]
SEL = {"name": None}  # None = follow the newest
INIT_POSE = TEAM / "code/real/s0b_teleop/poses/saved/init.json"
POSES = TEAM / "code/real/s0b_teleop/poses"       # make_path.py, goto_pose.py
PLANNER = TEAM / "code/real/s3a_grasp_graspgenx"   # grab.py, ik_pick.py, core/
MOVER = TEAM / "code/real/s5_place"                 # exec_pick.py; its grasp check is s4_check/hand_check.py
CARRY_WALK_CFG = TEAM / "code/real/config/carry_walk.yaml"   # carry: step back and turn the whole robot, then hold (no place)
PY = TEAM / ".venv/bin/python"
PY_TELEOP = TEAM / ".conda-teleop/bin/python"     # make_path needs casadi + pinocchio
SENDERS = "web_teleop.py|teleop_hand_and_arm|hand.py|goto_pose.py|exec_pick.py|approach_basket.py"
ITEMS = ["ポテトチップス", "プリングルズ", "ミルクキャラメル"]   # ik_pick's item names; chips first
ITEM_EN = {"プリングルズ": "Pringles", "ポテトチップス": "Potato chips", "ミルクキャラメル": "Milk caramel"}
BOX_DEFAULT = "0.43,0.03,0.24,0.28,0.0,-0.12"   # run_real4.sh
LOW = {"q": None, "t": 0.0, "n": 0, "hand": None, "t_hand": 0.0}


def start_lowstate(iface):
    """Read-only DDS subscribers: rt/lowstate (29 motor q) and rt/dex1/left/state."""
    try:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
        ChannelFactoryInitialize(0, iface)

        def on_low(m):
            LOW["n"] += 1
            if LOW["n"] % 20 == 0:  # 1 kHz in, 50 Hz kept
                LOW["q"] = np.array([m.motor_state[i].q for i in range(29)])
                LOW["t"] = time.time()

        def on_hand(m):
            LOW["hand"], LOW["t_hand"] = float(m.states[0].q), time.time()
        a = ChannelSubscriber("rt/lowstate", LowState_)
        a.Init(on_low, 10)
        b = ChannelSubscriber("rt/dex1/left/state", MotorStates_)
        b.Init(on_hand, 10)
        LOW["subs"] = (a, b)
        print("lowstate subscriber on", iface, flush=True)
    except Exception as e:
        print("no lowstate:", e, flush=True)


class InitFlow:
    """The go-to-init button: make_path.py init (its default path from the live arm) -> preview -> confirm ->
    goto_pose.py path_init (speed from the path json, held) -> release."""
    CHAIN = ["Path", "Confirm", "Moving", "Holding", "Release"]
    IDX = {"making": 0, "confirm": 1, "moving": 2, "holding": 3, "releasing": 4, "returning": 4, "released": 5}

    def __init__(self):
        self.state, self.p, self.log, self.info = "idle", None, [], {}
        self.path = None  # [N, 29]
        self.legs, self.t_eng, self.t_state, self.fail_at, self.reason = [], None, time.time(), None, ""
        self.sim, self.stop_sim, self.path_file = False, False, None   # Sim: make_path --from-pose the sim arm, played into the sim state (no robot)

    def _set(self, st, reason=""):
        self.state, self.t_state = st, time.time()
        if reason:
            self.reason = reason

    def start(self):
        if self.state in ("making", "moving", "holding", "releasing"):
            return "already running: " + self.state
        if EXEC.active():
            return "Refused: Execute is running"
        self.sim = MODE["sim"]
        if not self.sim:
            b = busy_others(self)
            if b:
                return "Refused: another sender is running: " + b[0][:80]
            if LOW["q"] is None or time.time() - LOW["t"] > 2:
                return "Refused: no rt/lowstate"
        self.path, self.info, self.fail_at, self.reason, self.log = None, {}, None, "", []
        self._set("making")
        threading.Thread(target=self._make, daemon=True).start()
        return "Making the path"

    def _make(self):
        if self.sim:
            try:
                self.path, self.path_file, self.info = sim_make_path(sim_q_now(), "sim_path_initpose")
                return self._set("confirm")
            except Exception as e:
                self.fail_at = 0
                return self._set("failed", str(e)[:200])
        try:
            r = subprocess.run([str(PY_TELEOP), "-u", "make_path.py", "init"],  # make_path's default path (side swing)
                               cwd=str(POSES), capture_output=True, text=True, timeout=120)
            self.log = (r.stdout + r.stderr).strip().splitlines()[-6:]
            m = re.search(r"(\d+) points; worst IK position error ([\d.]+) mm.*largest joint step between points ([\d.]+) rad", r.stdout)
            if r.returncode or not m:
                self.fail_at = 0
                return self._set("failed", "make_path.py failed: " + (self.log[-1] if self.log else "?"))
            path = np.array(json.loads((POSES / "saved" / "path_init.json").read_text())["path"])
            self.info = {"points": int(m.group(1)), "ik_err_mm": float(m.group(2)), "max_step_rad": float(m.group(3)),
                         "q_at_make": LOW["q"][15:29].tolist()}
            self.path = path
            self._set("confirm")
        except Exception as e:
            self.fail_at = 0
            self._set("failed", f"make_path.py: {e!r}")

    def confirm(self):
        if self.state != "confirm" or self.path is None:
            return "Nothing to confirm"
        if EXEC.active():
            return "Refused: Execute is running"
        if time.time() - self.t_state > 120:
            self._set("idle")
            return "Path is older than 2 min. Press Init pose again"
        if self.sim:
            self.stop_sim = False
            self._set("moving")
            threading.Thread(target=self._play_sim, daemon=True).start()
            return "Sim: moving to init (nothing sent to the robot)"
        b = busy_others(self)
        if b:
            return "Refused: another sender is running: " + b[0][:80]
        if LOW["q"] is None or time.time() - LOW["t"] > 2:
            return "Refused: no rt/lowstate"
        if np.abs(LOW["q"][15:29] - np.array(self.info["q_at_make"])).max() > 0.05:
            self._set("idle")
            return "The arm moved after the path was made. Press Init pose again"
        self.legs, self.t_eng = [], None
        self.p = subprocess.Popen([str(PY_TELEOP), "-u", "goto_pose.py", "path_init"], cwd=str(POSES),  # speed from the path json (make_path default 0.47 rad/s, ~10 s)
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._set("moving")
        threading.Thread(target=self._read, daemon=True).start()
        return "Moving"

    def _read(self):
        for line in self.p.stdout:
            line = line.rstrip()
            self.log = (self.log + [line])[-12:]
            m = re.search(r"\[(\d+)/(\d+)\]\s+largest move [\d.]+ rad, ([\d.]+) s", line)
            if m:
                self.legs.append(float(m.group(3)))
            if line.startswith("engaged"):
                self.t_eng = time.time()
            if "holding" in line and self.state == "moving":
                self._set("holding")
            if line.startswith("returning"):     # goto_pose: Enter -> plays the legs back to where the arm started (~12 s)
                self._set("returning")
            if line.startswith("released"):
                self._set("released")
        code = self.p.wait()
        if self.state not in ("released",):
            if self.state in ("releasing", "returning"):
                self._set("released")
            else:
                self.fail_at = self.IDX.get(self.state, 2)
                self._set("failed", f"goto_pose.py stopped (exit {code}): " + (self.log[-1] if self.log else ""))

    def _play_sim(self):
        ok = sim_play(self.path, self.info["speed"], lambda: self.stop_sim, self.info.get("hand"))
        if ok:
            self._set("holding")
        elif self.state == "releasing":   # Stop while moving: stays where it is
            self._set("released")

    def _back_sim(self):   # Release while holding: back along the same path, as goto_pose does
        self._set("returning")
        sim_play(self.path[::-1], self.info["speed"], lambda: self.stop_sim, self.info.get("hand"))
        self._set("released")

    def end_sim_hold(self):
        """A Sim task starts from here: the Sim Init pose hold ends where it is (no return)."""
        if self.sim and self.state in ("confirm", "holding"):
            self._set("released")

    def release(self):
        if self.sim and self.state in ("moving", "holding", "returning", "releasing"):
            if self.state == "holding":
                self.stop_sim = False
                threading.Thread(target=self._back_sim, daemon=True).start()
                return "Sim: returning the same way"
            self.stop_sim = True
            self._set("releasing")
            return "Sim: stopped here"
        if self.p is None or self.p.poll() is not None:
            if self.state == "confirm":
                self._set("idle")
                return "Cancelled"
            return "Not moving"
        if self.state == "holding":   # goto_pose returns along the same path, then weight -> 0
            self.p.stdin.write("\n")
            self.p.stdin.flush()
            self._set("releasing")
            return "Returning the same way, then weight -> 0"
        # moving, or Stop pressed while returning: Ctrl-C -> goto_pose ramps the weight to 0 where the arm is
        self.p.send_signal(signal.SIGINT)
        self._set("releasing")
        return "Stopped (weight -> 0 here)"

    def progress(self):
        if self.state != "moving" or not self.t_eng or not self.legs:
            return ""
        el, acc = time.time() - self.t_eng, 0.0
        for k, d in enumerate(self.legs):
            acc += d
            if el < acc:
                return f"{k + 1}/{len(self.legs)}"
        return f"{len(self.legs)}/{len(self.legs)}"

    def chain(self):
        st = self.state
        if st == "released" and time.time() - self.t_state > 30:
            self._set("idle")
            st = "idle"
        out = []
        for i, name in enumerate(self.CHAIN):
            if st == "idle":
                s = "todo"
            elif st == "failed":
                s = "done" if i < (self.fail_at or 0) else "fail" if i == self.fail_at else "todo"
            else:
                k = self.IDX[st]
                s = "done" if i < k else "now" if i == k else "todo"
            note = ""
            if i == 1 and self.info and st in ("confirm", "moving", "holding", "releasing", "released"):
                note = f"{self.info['points']} pts, max step {self.info['max_step_rad']} rad"
            if i == 2 and st == "moving":
                note = "leg " + self.progress()
            out.append({"name": name, "state": s, "note": note, "reason": self.reason if s == "fail" else ""})
        return out

    def active(self):
        return self.state in ("making", "confirm", "moving", "holding", "releasing", "returning")


class PlanJob:
    """The plan button: a fresh head frame (grab.py) -> ik_pick.py --record. Sends nothing to the robot."""
    def __init__(self):
        self.state, self.t0, self.t_state, self.item, self.reason, self.frame, self.log = "idle", 0, 0, None, "", None, []
        self.p = None
        self.box, self.out, self.attempt_dir, self.t_done, self.basket_none = None, None, None, 0, False
        self.extra, self.tcp, self.at_init = [], None, False

    def start(self, item, box, at_init=False, frame=None, pre=False):
        """at_init: exec_pick --wait-plan holds the arm at init and waits for this plan (the frame is taken there).
        pre: a task's first plan, before the arm moves (the frame is taken where the arm is now; the plan starts at
        INIT_POSE as always); the conductor then moves to init and sends it (Conductor.preplan_done / _failed)."""
        if self.state in ("frame", "loading", "planning"):
            return "Already planning"
        if (EXEC.active() and not (at_init and EXEC.state == "waiting")) or INIT.state in ("moving", "releasing", "returning"):
            return "Refused: the robot is moving"
        b = busy_others(INIT) + [l for l in pgrep("ik_pick.py|pick_target.py|check_grasp.py") if "pgrep" not in l and "python" in (l.split(" ", 2) + [""])[1]]  # planning sends nothing: the page's own held init is fine
        if b:
            return "Refused: another job is running: " + b[0][:80]
        if item not in ITEMS:
            return "Unknown item"
        if box:
            try:
                v = [float(x) for x in box.split(",")]
                assert len(v) == 6
            except Exception:
                return "Basket needs 6 numbers: cx,cy,lx,ly,rim,floor"
        self.item, self.box, self.reason, self.log = item, box, "", []
        self.out, self.attempt_dir, self.t_done, self.basket_none = None, None, 0, False
        self.at_init, self.tcp, self.pre = at_init, None, pre
        self.saved = None
        if frame:   # plan from a recorded frame (no robot needed): plan only, or the Sim run; never the Real run
            if at_init and not EXEC.sim:
                return "Refused: a recorded frame is for Sim or for planning only"
            f = DATA / "frames" / (Path(frame).name + ("" if frame.endswith(".npz") else ".npz"))
            if not f.exists():
                return "Unknown frame"
            self.saved = f
        self.extra = EXEC.plan_args(avoid=at_init) + CONDUCT.place_args(item)   # --waist-deg (reach yaws) always, as the cycle plans; --avoid only in the cycle
        self.place_xyz = CONDUCT.box_xyz() if "--place" in self.extra else None   # the box point this plan places at (place check)
        # Keep the owner even if a Stop or a new order arrives before the planner returns.
        self.record_task = CONDUCT.task if (at_init or pre) and CONDUCT.task and CONDUCT.task['state'] in ('running', 'waiting') else None
        self.t0 = time.time()
        self._set("frame")
        threading.Thread(target=self._run, daemon=True).start()
        return "Planning (nothing is sent to the robot)"

    def _set(self, st, reason=""):
        self.state, self.t_state = st, time.time()
        if reason:
            self.reason = reason

        if st in ("done", "failed"):
            self._record_plan(st, reason)

    def _record_plan(self, state, reason=""):
        if self.record_task is None:
            return
        try:
            REC.event("plan", {"started": self.t0, "state": state, "reason": reason,
                              "attempt": Path(self.attempt_dir).name if self.attempt_dir else None,
                              "place_xyz": self.place_xyz}, owner=self.record_task)
        except (OSError, TypeError, ValueError) as exc:
            print("Could not record plan:", exc, flush=True)

    def _run(self):
        ts = time.strftime("%Y%m%d-%H%M%S")
        (DATA / "frames").mkdir(exist_ok=True)
        f = DATA / "frames" / f"web_{ts}"
        try:
            if self.saved is not None:
                self.frame = self.saved
            else:
                r = subprocess.run([str(PY), "-u", str(PLANNER / "grab.py"), str(f)], cwd=str(PLANNER), capture_output=True, text=True, timeout=40)
                if r.returncode or not Path(str(f) + ".npz").exists():
                    return self._set("failed", "Camera: " + ((r.stdout + r.stderr).strip().splitlines() or ["?"])[-1][:120])
                self.frame = Path(str(f) + ".npz")
            self._set("loading")
            self.out = DATA / "plan_out" / ts
            cmd = [str(PY), "-u", "ik_pick.py", "--item", self.item, "--frame", str(self.frame), "--start-pose", str(INIT_POSE),
                   "--record", str(ROOT), "--out", str(DATA / "plan_out" / ts)]
            if self.box:
                cmd += ["--box", self.box]
            cmd += ["--soft"]  # drops only the other chips bags from the collision points (harmless for every item)
            cmd += ["--grasps", "shape"]   # every item without GraspGenX (core/shape_grasp.py)
            cmd += self.extra
            (DATA / "plan_out").mkdir(exist_ok=True)
            logf = open(DATA / "plan_out" / f"{ts}.log", "w")
            resident = planner_ready()
            if not resident and planner_up():   # the planner is busy with another plan -> wait for it, do not fail / spawn
                self.reason = "planner busy: waiting"
                t0 = time.time()
                while not planner_ready() and planner_up() and time.time() - t0 < 120:
                    time.sleep(0.5)
                resident = planner_ready()
                self.reason = ""
            self.via = "resident" if resident else "spawn"
            if resident:   # plan_server.py: models already loaded (fallback: spawn ik_pick.py, which loads them, ~28 s)
                import urllib.request
                import urllib.error
                req = urllib.request.Request("http://127.0.0.1:8075/plan", method="POST", headers={"Content-Type": "application/json"},
                                             data=json.dumps({"argv": cmd[3:]}).encode())
                for _ in range(240):   # someone else took the server between health and POST: wait
                    try:
                        resp = urllib.request.urlopen(req, timeout=600)
                        break
                    except urllib.error.HTTPError as e:
                        if e.code != 409:
                            raise
                        time.sleep(0.5)
                else:
                    raise RuntimeError("planner busy for 2 min")
                lines = (b.decode("utf-8", "replace") for b in resp)
                self.p = None
            else:
                self.p = subprocess.Popen(cmd, cwd=str(PLANNER), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                lines = self.p.stdout
            code = 0
            for line in lines:
                logf.write(line)
                if line.startswith('{"plan_server"'):
                    code = json.loads(line)["plan_server"]["exit"]
                if line.startswith('{"start_q"'):
                    self._set("planning")
                if line.startswith("{") and "tcp_xyz" in line:   # the result line: plan.tcp_xyz (for --avoid after an empty grasp)
                    try:
                        pl = json.loads(line).get("plan") or {}
                        self.tcp = pl.get("tcp_xyz") or self.tcp
                        if pl.get("reach_yaw_deg") is not None:
                            EXEC.last_yaw = float(pl["reach_yaw_deg"])   # next plan tries this waist yaw first
                    except ValueError:
                        pass
                if line.startswith("{") and "attempt_dir" in line:
                    self.log.append(line.strip()[:300])
                    try:
                        j = json.loads(line)
                        if j.get("attempt_dir") and j["attempt_dir"] != self.attempt_dir:
                            self.attempt_dir = j["attempt_dir"]
                            self._record_plan("planning")
                        self.tcp = (j.get("plan") or {}).get("tcp_xyz") or self.tcp
                        if "basket" in j and j["basket"] is None and not self.box:
                            self.basket_none = True   # auto basket search found nothing: planned without walls
                    except ValueError:
                        pass
            if self.p is not None:
                code = self.p.wait()
            logf.close()
            if code:
                self._set("failed", f"ik_pick.py exit {code} (plan_out/{ts}.log)")
                if self.pre:
                    return CONDUCT.preplan_failed(self.reason)
                return EXEC.plan_failed() if self.at_init else None
            SEL["name"] = None
            self.t_done = time.time()
            self._set("done")
            if EXEC.plan_file() is None:   # exit 0 but no ikplan_*.npz: the plan failed (ik_pick's meta.json status)
                why = "no plan"
                try:
                    m = json.loads((Path(self.attempt_dir) / "meta.json").read_text()) if self.attempt_dir else {}
                    why = f"no plan ({m.get('status')}: {m.get('reason') or m.get('result') or '?'})"[:160]
                except (OSError, ValueError):
                    pass
                self._set("failed", why)
                if self.pre:   # the arm has not moved: plan again from where it is
                    return CONDUCT.preplan_failed(why)
                if self.at_init:
                    return EXEC.plan_failed()
                return None
            if self.pre:   # planned before moving: now to init, then this plan
                return CONDUCT.preplan_done()
            if EXEC.state == "waiting":   # exec_pick holds at init and waits: hand it this plan
                EXEC.send_plan()
        except Exception as e:
            self._set("failed", repr(e)[:160])
            if self.pre:
                CONDUCT.preplan_failed(self.reason)
            elif self.at_init:
                EXEC.plan_failed()

    def active(self):
        return self.state in ("frame", "loading", "planning")


MODE = {"sim": True}   # the page's Sim | Real switch. Sim: a task runs exec_pick --sim on a recorded frame; Real: the robot
SIM_STATE = DATA / "sim_state.json"   # exec_pick --sim writes the simulated joints here; the 3D view draws them
SIM = {"q": None, "hand": None, "t": 0.0, "item": None}   # item: {pos, quat [w,x,y,z], size, held} (pelvis frame) or None


def read_sim_state():
    """The simulated robot for the 3D view (SIM["q"]: 29 joints, lowstate order), while a Sim run is up."""
    try:
        d = json.loads(SIM_STATE.read_text())
        SIM.update(q=np.asarray(d["q"], float), hand=d.get("hand"), t=float(d["t"]), item=d.get("item"))
    except Exception:
        pass
    return SIM


ARMS_DOWN_PATH = DATA / "s0b/code/real/s0b_teleop/poses/saved/path_init.json"   # a path measured on the G1: its first point is the arms down


def sim_q_now():
    """Where the simulated robot is: the last sim state, else the arms down (measured on the G1), else init.json."""
    if SIM["q"] is not None:
        return np.asarray(SIM["q"], float)
    try:
        return np.asarray(json.loads(ARMS_DOWN_PATH.read_text())["path"][0], float)
    except Exception:
        return np.asarray(json.loads(INIT_POSE.read_text())["q"], float)


def carry_walk():
    """config/carry_walk.yaml, read at each run: None when off, else exec_pick's --carry-walk arguments."""
    try:
        import yaml
        c = yaml.safe_load(CARRY_WALK_CFG.read_text()) or {}
    except FileNotFoundError:
        return None
    if not c.get("enabled"):
        return None
    return ["--carry-walk", f"{float(c['back_m']):g},{float(c['turn_deg']):g}",
            "--walk-speed", f"{float(c.get('walk_speed', 0.20)):g}", "--turn-speed", f"{float(c.get('turn_speed', 0.40)):g}"]


def sim_make_path(q_from, name="sim_path_init"):
    """make_path.py init --from-pose (no robot): the same path the G1 would take from q_from. -> (path [N, 29], path json, info)"""
    src = DATA / "sim_from.json"
    src.write_text(json.dumps({"name": "sim_from", "q": [float(x) for x in q_from]}))
    r = subprocess.run([str(PY_TELEOP), "-u", "make_path.py", "init", "--from-pose", str(src), "--out", "sim_path_init"],
                       cwd=str(POSES), capture_output=True, text=True, timeout=120)
    made, out = POSES / "saved" / "sim_path_init.json", DATA / f"{name}.json"
    m = re.search(r"(\d+) points; worst IK position error ([\d.]+) mm.*largest joint step between points ([\d.]+) rad", r.stdout)
    if r.returncode or not m or not made.exists():
        made.unlink(missing_ok=True)
        tail = (r.stdout + r.stderr).strip().splitlines()
        raise RuntimeError("make_path.py failed: " + (tail[-1] if tail else "?"))
    d = json.loads(made.read_text())
    made.unlink()   # keep the team repo's saved/ as it was
    d["path"] = [[float(x) for x in q_from]] + d["path"]   # make_path re-solves its first point by IK: start from the sim arm itself (as exec_path)
    out.write_text(json.dumps(d))
    return np.array(d["path"], float), out, {"points": int(m.group(1)), "ik_err_mm": float(m.group(2)), "max_step_rad": float(m.group(3)),
                                             "q_at_make": [float(x) for x in q_from[15:29]], "speed": float(d.get("speed") or 0.47),
                                             "hand": d.get("dex1_left_q")}


def sim_write(q, hand=None, item=None):
    """Write the sim state (the format exec_pick --sim writes) so the 3D view follows. Nothing goes to the robot."""
    t = time.time()
    tmp = SIM_STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"t": t, "q": [float(x) for x in q], "hand_left": hand, "hand": hand, "item": item}))
    tmp.replace(SIM_STATE)
    SIM.update(q=np.asarray(q, float), hand=hand, t=t, item=item)


def sim_play(path, speed, stop, hand=None, hz=20.0):
    """Play a joint path into the sim state at `speed` rad/s (the largest joint), as goto_pose would. stop(): True ends early."""
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.abs(b - a).max() / speed * hz)))
        for k in range(1, n + 1):
            if stop():
                return False
            sim_write(a + (b - a) * k / n, hand)
            time.sleep(1.0 / hz)
    return True


def sim_active():
    """A Sim run is up (exec_pick --sim, or Init pose in Sim): the 3D view follows the sim state."""
    return (EXEC.sim and EXEC.active()) or (INIT.sim and INIT.state in ("moving", "holding", "releasing", "returning"))


class ExecJob:
    """Robot moves ON + Plan: make_path init, then ONE sender (exec_pick.py --wait-plan): it goes to init and
    holds; when it says "waiting for plan" this page waits for the arm to be still, takes the head frame there, plans
    (--start-pose init) and writes "plan <npz> <attempt>" to its stdin. Then plan start -> open -> approach -> reach -> close
    -> lift -> hold. The frame is taken at init because moving the arm shifts the feet. Enter = release, SIGINT = stop."""
    def __init__(self):
        self.state, self.p, self.reason, self.log, self.t_state, self.cancel = "idle", None, "", [], 0, False
        self.item, self.box, self.sent = None, None, None
        self.avoid, self.sent_tcp, self.placed, self.empty, self.verdict = [], None, 0, 0, ""
        self.sent_attempt, self.last_yaw, self.t_task, self.sent_place = None, None, 0.0, None
        self.sim, self.sim_frame, self.video = False, None, None   # Sim run: exec_pick --sim, plans from sim_frame
        self.by = None   # "release" / "stop": the page button that ended or stopped the run (for a readable task error)

    def _follow_task(self):
        """While the conductor runs a task, the cycle plans that task's item."""
        if CONDUCT.controls() and CONDUCT.task["item"] != self.item:
            self.item, self.avoid = CONDUCT.task["item"], []

    def plan_args(self, avoid=True):
        a = ["--waist-deg", "-45"]   # non-zero: the plan may turn the waist (reach yaws)
        if self.last_yaw is not None:   # ik_pick remembers it too, but not across a reload of ik_pick.py / the server
            a += ["--yaw-first", f"{self.last_yaw:g}"]
        if avoid and self.avoid:   # grasps that came up empty since the last success
            a += ["--avoid", ";".join(",".join(f"{v:.3f}" for v in x) for x in self.avoid[-10:])]
        return a

    def plan_failed(self):
        """Cycle loop: a failed plan at init is retried from a new frame after a few seconds, until Release."""
        if not CONDUCT.plan_fail(self.reason):   # the conductor's task gave up: keep holding at init, no more plans
            return

        def later():
            time.sleep(3)
            if self.state == "waiting" and not JOB.active() and self.p is not None and self.p.poll() is None:
                self._follow_task()
                r = JOB.start(self.item, self.box, at_init=True, frame=self.frame_arg())
                print(time.strftime("%H:%M:%S"), "plan again ->", r, flush=True)
        if self.state == "waiting":
            threading.Thread(target=later, daemon=True).start()

    def verdict_override(self, v):
        if self.state != "checking" or self.p is None or self.p.poll() is not None:
            return "Not checking the grasp now"
        self.p.stdin.write(v + "\n")
        self.p.stdin.flush()
        return "Grasp check: " + v

    def plan_file(self):
        if JOB.state != "done" or JOB.out is None:
            return None
        f = sorted(JOB.out.glob("ikplan_*.npz"))
        return f[0] if f else None

    def frame_arg(self):
        return self.sim_frame if self.sim else None

    def ready(self):
        """None if Start may start the robot flow (Real), else why not (shown on the page)."""
        if self.state == "waiting":
            return None
        if self.active():
            return "already moving"
        if MODE["sim"]:
            return None
        if LOW["q"] is None or time.time() - LOW["t"] > 2:
            return "no rt/lowstate"
        if LOW.get("t_hand") is None or time.time() - LOW["t_hand"] > 2:   # seen once: the arm ran with no Dex1 service
            return "no Dex1 gripper state (rt/dex1/left/state): is the hand service running?"
        if INIT.state in ("making", "moving", "releasing", "returning"):   # a held init (or a preview) is handed over in _run()
            return "the Init pose button is moving the arm"
        b = busy_others(INIT, fresh=False)   # display only; start() checks again fresh
        if b:
            return "another sender is running: " + b[0][:80]
        return None

    def plan(self, item, box, sim_frame=None):
        """A task starting (and, in Real, the Test section's Plan with the live camera). sim_frame: a Sim run on that frame."""
        if self.state == "waiting":   # already at init: plan again from a new frame
            if self.p is None or self.p.poll() is not None:
                return "Refused: exec_pick is not running"
            self.item, self.box = item, box
            if self.sim:
                self.sim_frame = sim_frame or self.sim_frame
            return JOB.start(item, box, at_init=True, frame=self.frame_arg())
        if item not in ITEMS:
            return "Unknown item"
        sim = MODE["sim"]
        if sim:
            f = DATA / "frames" / (Path(sim_frame or "").name.removesuffix(".npz") + ".npz")
            if not sim_frame or not f.exists():
                return "Refused: Sim needs a recorded frame (Image)"
        why = self.ready()
        if not why and not sim:
            b = busy_others(INIT)   # the page's own init hold is released in _run()
            why = ("another sender is running: " + b[0][:80]) if b else None
        if why:
            return "Refused: " + why
        self.sim, self.sim_frame, self.video = sim, (f.stem if sim else None), None
        self.item, self.box, self.sent = item, box, None
        self.log, self.reason, self.cancel, self.by = [], "", False, None
        self.avoid, self.sent_tcp, self.placed, self.empty, self.verdict = [], None, 0, 0, ""
        self._set("path")
        threading.Thread(target=self._run, daemon=True).start()
        return "Sim: starting at init, then planning there" if sim else "Moving to init, then planning there"

    def _still(self, tol=0.003, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            q0 = LOW["q"][15:29].copy()
            time.sleep(0.5)
            if np.abs(LOW["q"][15:29] - q0).max() < tol:
                return True
        return False

    def _run_sim(self):
        """exec_pick --sim: the same stdin / stdout as the robot run, nothing sent to the robot."""
        try:
            at_init = INIT.sim and INIT.state == "holding"   # after Init pose in Sim: start at init, Release retraces the Init pose path
            if at_init:
                pre = INIT.path_file
                INIT.end_sim_hold()
            else:
                self.reason = "Sim: making the init path from the sim arm"
                _, pre, _ = sim_make_path(sim_q_now())   # the path the G1 would take from where the sim arm is (Release retraces it)
                self.reason = ""
            if self.cancel:
                return self._set("failed", "cancelled by Release before anything started")
            cmd = [str(PY), "-u", "exec_pick.py", "--sim"] + (["--sim-at-init"] if at_init else []) + [
                "--pre-path", str(pre), "--hold-pose", str(INIT_POSE), "--wait-plan", "--cycle", "--sim-state", str(SIM_STATE)] + (carry_walk() or [])
            print(time.strftime("%H:%M:%S"), "exec:", " ".join(cmd), flush=True)
            self.p = subprocess.Popen(cmd, cwd=str(MOVER), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            self._set("moving")
            self._read()
        except Exception as e:
            self._set("failed", repr(e)[:160])

    def _run(self):
        if self.sim:
            return self._run_sim()
        try:
            if INIT.state == "confirm":   # a path preview waiting for Move: drop it
                INIT.release()
            if INIT.state == "holding":   # hand over the init hold instead of refusing
                self.reason = "releasing the init hold first"
                INIT.release()            # returns the same way, then weight -> 0
                t0 = time.time()
                while INIT.p is not None and INIT.p.poll() is None and time.time() - t0 < 60:
                    time.sleep(0.2)
                if INIT.p is not None and INIT.p.poll() is None:
                    return self._set("failed", "init hold did not release within 60 s")
                if not self._still():     # seen once: a path made while the arm still settled was 0.35 rad off
                    return self._set("failed", "the arm did not settle within 10 s after the init release")
                self.reason = ""
            if self.cancel:
                return self._set("failed", "cancelled by Release before anything was sent")
            r = subprocess.run([str(PY_TELEOP), "-u", "make_path.py", "init"], cwd=str(POSES), capture_output=True, text=True, timeout=120)
            self.log = (r.stdout + r.stderr).strip().splitlines()[-4:]
            if r.returncode or not re.search(r"\d+ points; worst IK", r.stdout):
                return self._set("failed", "make_path.py failed: " + (self.log[-1] if self.log else "?"))
            pre = exec_path()
            cmd = [str(PY), "-u", "exec_pick.py", "--pre-path", str(pre), "--hold-pose", str(INIT_POSE), "--wait-plan", "--cycle", "--go"] + (carry_walk() or [])
            if self.cancel:
                return self._set("failed", "cancelled by Release before anything was sent")
            b = busy_others(None)
            if b:
                return self._set("failed", "another sender is running: " + b[0][:80])
            print(time.strftime("%H:%M:%S"), "exec:", " ".join(cmd), flush=True)
            self.p = subprocess.Popen(cmd, cwd=str(MOVER), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            self._set("moving")
            self._read()
        except Exception as e:
            self._set("failed", repr(e)[:160])

    def _plan_when_still(self):
        """At init: wait until arms and waist move < 0.003 rad over 0.5 s (10 s at most), then frame + plan."""
        t0 = time.time()
        while not self.sim and time.time() - t0 < 10 and self.state == "waiting":
            q0 = LOW["q"][12:29].copy()
            time.sleep(0.5)
            if np.abs(LOW["q"][12:29] - q0).max() < 0.003:
                break
        if self.state != "waiting":
            return
        self._follow_task()
        r = JOB.start(self.item, self.box, at_init=True, frame=self.frame_arg())
        print(time.strftime("%H:%M:%S"), "plan at init ->", r, flush=True)
        if not r.startswith("Planning"):
            self.reason = r

    def send_plan(self):
        f = self.plan_file()
        if self.state != "waiting" or self.p is None or self.p.poll() is not None:
            return
        if CONDUCT.owns and not CONDUCT.controls():   # the task was stopped while planning: hold at init, send nothing
            print(time.strftime("%H:%M:%S"), "plan not sent: the task has ended", flush=True)
            return
        if f is None:
            self.reason = "no plan: trying again"
            return self.plan_failed()
        if JOB.basket_none:
            self.reason = "no basket found: the plan has no walls (not sent); trying again"
            return self.plan_failed()
        self.sent_tcp, self.sent_attempt, self.sent_place = JOB.tcp, JOB.attempt_dir, getattr(JOB, "place_xyz", None)
        line = "plan " + shlex.quote(str(f)) + ((" " + shlex.quote(str(JOB.attempt_dir))) if JOB.attempt_dir else "")
        print(time.strftime("%H:%M:%S"), "exec <-", line, flush=True)
        self.sent = str(f)
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _set(self, st, reason=""):
        self.state, self.t_state = st, time.time()
        if reason:
            self.reason = reason
        if st == "failed" and (self.p is None or self.p.poll() is not None):   # failed before / without exec_pick
            CONDUCT.on_exec_end(st, self.reason)

    def _read(self):
        first = True
        proc = self.p
        for line in proc.stdout:
            line = line.rstrip()
            REC.observe_drop(proc, line)
            self.log = (self.log + [line])[-15:]
            print("exec:", line, flush=True)
            CONDUCT.on_exec(line)
            if line.startswith("at init; waiting for plan"):
                self._set("waiting")
                # first arrival / after a cycle: plan from a new frame; after a refused plan: try again. A conductor task
                # does one pick: after it, the arm stays held at init until the next task.
                act = CONDUCT.at_init(first) if CONDUCT.owns else ("plan" if first else "retry")
                first = False
                if act == "send":   # the task planned before moving: this plan goes now, no new frame
                    self.send_plan()
                elif act == "plan":
                    threading.Thread(target=self._plan_when_still, daemon=True).start()
                elif act == "retry":
                    self.plan_failed()
            elif line.startswith("plan refused"):
                self.reason = line
            elif line.startswith("checking grasp"):
                self._set("checking")
            elif line.startswith("grasp check"):   # "grasp check <lift|carry|place>: held|empty|unknown[ (kept)] (...)"
                where, _, v = line[len("grasp check"):].partition(":")
                head = v.split("(")[0]
                self.verdict = (where.strip() + ": " if where.strip() else "") + v.strip()[:60]
                if "empty" in head and self.sent_tcp:
                    self.avoid.append(self.sent_tcp)
                elif "held" in head:
                    self.avoid = []
                self._set("moving")
            elif line.startswith("turning waist") or line.startswith("turning back") or line.startswith("waist turn skipped"):
                self._set("turning")
            elif line.startswith("cycle done"):
                m = re.search(r"placed (\d+), empty (\d+)", line)
                if m:
                    self.placed, self.empty = int(m.group(1)), int(m.group(2))
                first = True   # the next "waiting for plan" starts the next grasp
            elif line.startswith("plan accepted"):
                self.reason = ""
                CONDUCT.plan_ok()
                self._set("moving")
            elif line.startswith("holding"):
                self._set("holding")
            elif line.startswith("opening") or line.startswith("release: opened"):   # Release / Stop: open over the basket; placing: open over the box
                self._set("opening")
            elif line.startswith("returning to init"):        # Release while holding: retreat over the basket, gripper closed
                self._set("ret_init")
            elif line.startswith("returning the same way"):   # then --pre-path backwards to where the arms started
                self._set("ret_path")
            elif line.startswith("released"):
                self._set("released")
            elif line.startswith("place check:"):   # exec_pick's decision: "place check: box seen dx dy -> ok|shift|retry", "... not seen -> as planned"
                PLACE.last = dict(PLACE.last, exec=line[len("place check:"):].strip())
            elif line.startswith("place check frame:"):   # above the box: is the box where the plan places? (PLACE answers on stdin)
                threading.Thread(target=PLACE.check, args=(line.split(":", 1)[1].strip(),), daemon=True).start()
            elif line.startswith("scan:"):   # the box scan's waist turn (SCAN): "scan: at <deg> (still)", "scan: back", "scan: refused ..."
                SCAN.on_line(line)
            elif line.startswith("sim video:"):
                self.video = line.split(":", 1)[1].strip()
        code = proc.wait()
        REC.observe_drop(proc, f"executor exit {code}")
        if self.sim and code == 0:   # the Sim run ends without a weight-0 step
            self._set("released")
        if self.state != "released":
            self._set("failed", f"exec_pick.py exit {code}: " + (self.log[-1] if self.log else ""))
        CONDUCT.on_exec_end(self.state, self.reason or (self.log[-1] if self.log else ""))

    def release(self):
        if self.state == "path":   # before exec_pick starts: cancel, nothing has been sent by exec
            self.cancel = True
            return "Cancelled (nothing sent)"
        if self.p is None or self.p.poll() is not None:
            return "Not moving"
        self.by = "release"
        if self.state in ("waiting", "holding"):   # Enter: (holding: over the basket,) back the same way, then weight -> 0
            self.p.stdin.write("\n")
            self.p.stdin.flush()
            self._set("releasing")
            return "Sim: ending the run" if self.sim else "Returning, then weight -> 0"
        self.p.send_signal(signal.SIGINT)   # Stop at any other stage (returns included): weight -> 0 where the arm is
        self._set("releasing")
        return "Sim: stopped" if self.sim else "Stopped (weight -> 0 here)"

    def stop(self):
        """Stop (the page's red button, POST /stop): exec_pick opens the gripper if closed (over the basket), goes back to
        init and keeps holding there; it prints "task: failed stopped (Stop)". No resume."""
        if self.p is None or self.p.poll() is not None:
            return False
        self.by = "stop"
        self.p.stdin.write("stop\n")
        self.p.stdin.flush()
        return True

    def active(self):
        return self.state == "path" or (self.p is not None and self.p.poll() is None)


_PG = {}


def exec_path():
    """make_path's first point is an IK re-solve of the current wrist pose, not the measured joints: the left arm can sit on
    another elbow branch (0.35 rad apart at 20:23). goto_pose simply moves there as its first leg; exec_pick instead
    requires the arm within 0.1 rad of the path's first point. So prepend the measured arms: exec_pick's first leg is then
    the same move the Init pose button makes. The Init pose button's file is not changed."""
    if LOW["q"] is None or time.time() - LOW["t"] > 1:
        raise RuntimeError("no fresh rt/lowstate for the path start")
    src = POSES / "saved" / "path_init.json"
    j = json.loads(src.read_text())
    first = np.array(j["path"][0], float)
    now = first.copy()
    now[15:29] = LOW["q"][15:29]
    j["path"] = [now.tolist()] + list(j["path"])
    j["note"] = (j.get("note", "") + f" | g1replay: first point = measured arms ({np.abs(first[15:29] - now[15:29]).max():.3f} rad from make_path's first)").strip(" |")
    dst = POSES / "saved" / "path_init_exec.json"
    dst.write_text(json.dumps(j))
    return dst


def planner_up():
    import urllib.request
    try:
        with urllib.request.urlopen("http://127.0.0.1:8075/health", timeout=1) as r:
            return bool(json.loads(r.read()).get("loaded_at"))
    except Exception:
        return False


def planner_ready():
    import urllib.request
    try:
        with urllib.request.urlopen("http://127.0.0.1:8075/health", timeout=1) as r:
            return bool(json.loads(r.read()).get("ready"))
    except Exception:
        return False


def pgrep(pat, max_age=1.0):
    """pgrep -af, cached for a second (the page polls twice a second)."""
    t, out = _PG.get(pat, (0, None))
    if out is None or time.time() - t > max_age:
        out = subprocess.run(["pgrep", "-af", pat], capture_output=True, text=True).stdout.strip().splitlines()
        _PG[pat] = (time.time(), out)
    return out


def busy_others(flow, fresh=True):
    """Other processes sending on rt/arm_sdk or the hand (not the goto_pose this page started)."""
    mine = [x.p.pid for x in (flow, globals().get("EXEC")) if x is not None and x.p is not None and x.p.poll() is None]
    out = []
    for l in pgrep(SENDERS, 0.0 if fresh else 1.0):   # fresh before anything that may move the robot
        if "pgrep" in l or any(l.startswith(f"{m} ") for m in mine):
            continue
        exe = (l.split(" ", 2) + [""])[1]
        if "python" not in exe and not re.search(SENDERS, exe):   # seen once: an ssh "bash -c ps … | grep -E '…goto_pose…'" counted as a sender
            continue
        if ("exec_pick.py" in l or "approach_basket.py" in l) and "--go" not in l:
            continue  # exec_pick / approach_basket without --go is a dry run
        out.append(l)
    return out


LIVECAM = {"jpg": None, "t": 0, "asked": 0}
LIVE_MARKERS = {"t": 0.0, "boxes": {}, "ids": [], "markers": []}   # the live camera's markers (~2 Hz): box -> pelvis xyz of its opening


def live_marker(p, Tc):
    """One live MarkerPose for the page's table: camera and pelvis positions, box opening, trust.
    Not trusted: IPPE ambiguity above 0.6 (tilt may be flipped). A failed depth check is only reported: the held
    item in front of a marker gives a nearer depth."""
    m = {"id": p.id, "box": p.box, "kind": getattr(p, "kind", "box"), "cam": [round(float(v), 3) for v in p.t], "err": round(float(p.reproj_err), 2),
         "ambiguity": round(float(p.ambiguity), 2), "depth_ratio": None if p.depth_ratio is None else round(float(p.depth_ratio), 2),
         "trusted": bool(p.ambiguity <= 0.6), "depth_ok": p.depth_ok, "marker": None, "opening": None}
    if Tc is not None:
        m["marker"] = [round(float(v), 3) for v in (Tc @ p.T)[:3, 3]]
        if p.box is not None:
            m["opening"] = box_opening(p, Tc)
    return m


def start_livecam(host="192.168.123.164"):
    """Read the head camera directly (real.camera.Camera, teleimager on PC2), ~5 Hz. Read-only."""
    def run():
        sys.path.insert(0, str(TEAM / "code"))
        from real.camera import Camera
        cam, poser, t_det, last = None, None, 0.0, []
        while True:
            try:
                if cam is None:
                    cam = Camera(host)
                if time.time() - LIVECAM["asked"] > 3:   # no page is showing the live image
                    time.sleep(0.3)
                    continue
                rgb, depth, K, _ = cam.read()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                try:   # box markers, ~2 Hz (30 ms a frame on Thor); drawn on every frame until the next detection
                    if time.time() - t_det > 0.5:
                        t_det = time.time()
                        from real.s2b_find_boxes.marker_pose import MarkerPoser
                        poser = poser or MarkerPoser()
                        last = poser.detect(rgb, K, depth)
                        q = LOW["q"] if LOW["q"] is not None and time.time() - LOW["t"] < 0.5 else None
                        Tc = None if q is None else cam_pose(q)
                        LIVE_MARKERS.update(t=time.time(), ids=[p.id for p in last], markers=[live_marker(p, Tc) for p in last],
                                            boxes={} if Tc is None else {str(p.box): box_opening(p, Tc) for p in last if p.box is not None})
                    if last:
                        from real.s2b_find_boxes.marker_pose import draw
                        draw(bgr, last, np.asarray(K, np.float64))
                except Exception as e:
                    print("livecam markers:", repr(e)[:160], flush=True)
                LIVECAM.update(jpg=cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), t=time.time())
                time.sleep(0.33)
            except Exception as e:
                print("livecam:", repr(e)[:160], flush=True)
                # ZMQ subscribers reconnect automatically. Replacing Camera leaves its receiver threads subscribed.
                time.sleep(2)
    threading.Thread(target=run, daemon=True).start()


TASK_FILE = DATA / "task.json"   # the current task, as GET /task returns it (for whoever wants a file)
ITEM_ALIAS = {"pringles": "プリングルズ", "chips": "ポテトチップス", "potato chips": "ポテトチップス", "caramel": "ミルクキャラメル",
              "milk caramel": "ミルクキャラメル"}
BOX_IDS = [str(i) for i in range(1, 7)]
REACH_BOX = ((-0.1, 0.9), (-0.8, 0.8), (-0.6, 0.9))   # pelvis frame x, y, z (m): anything outside is a mistake
R_LINK_OPT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # D435 color optical in d435_link (as check_grasp.py)
_CAM = {}
BOXES_FILE = DATA / "boxes.json"   # kept over a restart of the page
BOXES = {}   # "3" -> {"xyz": [x, y, z] pelvis (centre of the opening, rim height), "t", "source", "given": {frame, xyz}}
LAST_FRAME = {"name": None}   # the Image chosen on the page (Sim)


def newest_frame():
    f = sorted((DATA / "frames").glob("*.npz"), key=lambda f: f.stat().st_mtime)
    return f[-1].stem if f else None
MAX_EMPTY, MAX_PLAN_FAIL = 3, 5


def cam_to_pelvis(xyz):
    """Head D435 color optical frame (z forward, x right, y down) -> pelvis, with the waist as it is now (rt/lowstate)."""
    import yourdfpy
    if LOW["q"] is None or time.time() - LOW["t"] > 2:
        raise ValueError("frame camera needs rt/lowstate (waist angles) and there is none")
    with _CAM.setdefault("lock", threading.Lock()):
        if "u" not in _CAM:
            _CAM["u"] = yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=False)
        u = _CAM["u"]
        qw = LOW["q"][12:15]
        u.update_cfg({"waist_yaw_joint": float(qw[0]), "waist_roll_joint": float(qw[1]), "waist_pitch_joint": float(qw[2])})
        T = u.get_transform("d435_link", "pelvis") @ R_LINK_OPT
    return (T @ np.r_[np.asarray(xyz, float), 1.0])[:3]


def save_json(f, obj):
    try:
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
        tmp.replace(f)
    except Exception as e:
        print("save", f.name, repr(e), flush=True)


def load_state():
    """After a restart: the box table, and the last task. A running or waiting one comes back as failed "server restarted":
    nothing starts by itself. The mode is not kept: the page always starts in Sim."""
    try:
        BOXES.update(json.loads(BOXES_FILE.read_text()))
    except Exception:
        pass
    try:
        v = json.loads(TASK_FILE.read_text())
        if v.get("id"):
            CONDUCT.next_id = int(v["id"]) + 1
            CONDUCT.task = {"id": v["id"], "item": v["item"], "item_en": v.get("item_en", v["item"]), "box": v.get("box"),
                            "place_given": v.get("box_xyz") if v.get("box") is None else None, "source": v.get("source", ""),
                            "state": "failed" if v.get("state") in ("running", "waiting") else v.get("state", "failed"), "stage": v.get("stage"),
                            "error": "server restarted" if v.get("state") in ("running", "waiting") else v.get("error"),
                            "t": time.time() - float(v.get("age") or 0), "t_start": None, "t_end": None, "empties": 0, "plan_fails": 0,
                            "note": v.get("note", "")}
    except Exception:
        pass


def to_pelvis(frame, xyz):
    """-> (pelvis xyz list, None) or (None, error)."""
    try:
        v = np.array([float(x) for x in xyz], float)
        assert v.shape == (3,) and np.all(np.isfinite(v))
    except Exception:
        return None, "xyz must be 3 finite numbers (m)"
    if frame == "camera":
        try:
            v = cam_to_pelvis(v)
        except Exception as e:
            return None, f"camera -> pelvis failed: {e}"
    elif frame != "pelvis":
        return None, "frame must be 'pelvis' or 'camera'"
    for k, (lo, hi), x in zip("xyz", REACH_BOX, v):
        if not lo <= x <= hi:
            return None, f"{k} = {x:.3f} m (pelvis) is outside {lo}..{hi}: wrong units or frame?"
    return [round(float(x), 4) for x in v], None


def parse_item(it):
    it = str(it or "").strip()
    return it if it in ITEMS else ITEM_ALIAS.get(it.lower())


def read_json(body):
    try:
        j = json.loads(body or b"{}")
        assert isinstance(j, dict)
        return j, None
    except Exception:
        return None, "body must be a JSON object"


def post_boxes(body):
    """POST /boxes {frame, boxes: {"3": [x, y, z]}, source?}: merged per box, each with its own time."""
    j, err = read_json(body)
    if err:
        return 400, {"error": err}
    frame, bx = str(j.get("frame", "pelvis")), j.get("boxes")
    if not isinstance(bx, dict) or not bx:
        return 400, {"error": "boxes must be an object like {\"3\": [x, y, z]}"}
    out = {}
    for k, xyz in bx.items():
        k = str(k).strip()
        if k not in BOX_IDS:
            return 400, {"error": f"box {k!r}: boxes are 1..6"}
        v, err = to_pelvis(frame, xyz if isinstance(xyz, (list, tuple)) else [])
        if err:
            return 400, {"error": f"box {k}: {err}"}
        out[k] = {"xyz": v, "t": time.time(), "source": str(j.get("source", ""))[:60], "given": {"frame": frame, "xyz": list(xyz)}}
    BOXES.update(out)   # all or nothing: a bad box rejects the whole request
    save_json(BOXES_FILE, BOXES)
    print(time.strftime("%H:%M:%S"), "boxes", {k: v["xyz"] for k, v in out.items()}, "from", j.get("source"), flush=True)
    return 200, boxes_view()


def boxes_view():
    now = time.time()
    return {"boxes": {k: dict(v, age=round(now - v["t"], 1)) for k, v in sorted(BOXES.items())}}


# ---------------------------------------------------------------- box scan (markers on the boxes)
SCAN_CFG = TEAM / "code/real/config/box_scan.yaml"   # scan yaws and per-box offsets from the marker (markers.yaml: the markers)
SCANS = DATA / "scans"                               # one folder per scan: the head frames and the drawn marker pictures


def cam_pose(q):
    """Head camera optical frame -> pelvis (waist at 0) at the joints q (29, rt/lowstate order), as the planner does."""
    from real.g1_head import joint_T, R_LINK_OPT
    qw = np.asarray(q, float)[12:15]
    return (joint_T("waist_yaw_joint", qw[0]) @ joint_T("waist_roll_joint", qw[1]) @ joint_T("waist_pitch_joint", qw[2])
            @ joint_T("d435_joint") @ R_LINK_OPT)


def side_step_decide(boxes, target):
    """boxes_in_view.decide on the boxes read. When the target is predicted within reach but its marker is not read
    (the held item hides it), "none" instead of "look": the boxes read place it."""
    from real.s2b_find_boxes import boxes_in_view as BV
    step = BV.decide(boxes, target)
    if step["action"] == "look" and step.get("predicted") is not None:
        step = dict(step, action="none", reason=step["reason"].replace("should be in view: look again", "hidden, placed from the boxes read"))
    return step


DROP_INTO_BOX = os.environ.get("HHT_DROP_BOX", "1") != "0"   # Real carried hold: exec_pick walks to the task's box and drops
SIDE_LOOK_SETTLE, SIDE_LOOK_FOR, SIDE_LOOK_FRAMES = 1.5, 5.0, 3   # carried hold: wait, then up to this long for this many detections [s]
MAX_BOX_MOVES = 2   # "task: retry box moved" this many times in one task, then failed
SIM_BOX = {"shift": [0.0, 0.0], "base": {}}   # Sim test: the boxes have moved by shift (m) from where they were when it was set


def set_sim_shift(dx, dy):
    SIM_BOX.update(shift=[float(dx), float(dy)], base={k: list(v["xyz"]) for k, v in BOXES.items()})
    return f"Sim: the boxes are now {100 * float(dx):g}, {100 * float(dy):g} cm from where the table had them"


class PlaceCheck:
    """exec_pick holds above the box and prints "place check frame: <npz>" ("sim" in Sim). The task's box marker is
    posed on that frame (joints at capture) and its opening compared with the plan's place point; the answer goes back
    on stdin: "place ok", "place offset <dx> <dy>" (pelvis, m) or "place unknown" (exec_pick waits 3 s, then places as
    planned; it decides: |d| <= 3 cm as planned, <= 8 cm the place moves with the box, more: "task: retry box moved"). The boxes table gets the measured
    point (source "place check"). Sim: the measured point is where SIM_BOX's shift puts the box."""
    def __init__(self):
        self.last = {}

    def check(self, src):
        t0 = time.time()
        reply, info, meas = "place unknown", "", None
        try:
            t = CONDUCT.task
            box = None if t is None or t.get("box") is None else str(t["box"])
            planned = EXEC.sent_place
            if box is None or planned is None:
                info = "no box point in the plan"
            elif src == "sim":
                base = SIM_BOX["base"].get(box, planned)
                meas = [base[0] + SIM_BOX["shift"][0], base[1] + SIM_BOX["shift"][1], planned[2]]
                info = "Sim shift " + ", ".join(f"{100 * v:g}" for v in SIM_BOX["shift"]) + " cm"
            elif src == "none" or not Path(src).exists():
                info = "no place check frame"
            else:
                from real.s2b_find_boxes.marker_pose import MarkerPoser, draw
                SCAN.poser = SCAN.poser or MarkerPoser()
                o = np.load(src)
                if o["rgb"].size == 0:
                    raise RuntimeError("the place check frame has no rgb")
                poses = SCAN.poser.detect(o["rgb"], o["K"], o["depth"] if "depth" in o.files else None)
                mine = sorted([p for p in poses if str(p.box) == box], key=lambda p: p.reproj_err)
                img = draw(cv2.cvtColor(o["rgb"], cv2.COLOR_RGB2BGR), poses, np.asarray(o["K"], np.float64))
                cv2.imwrite(str(Path(src).with_name("place_markers.jpg")), img)
                if mine:
                    meas = box_opening(mine[0], cam_pose(o["q"]))
                else:
                    info = f"box {box} marker not seen (markers {[p.id for p in poses]})"
            if meas is not None:
                d = [meas[0] - planned[0], meas[1] - planned[1]]
                reply = "place ok" if np.hypot(*d) < 0.005 else f"place offset {d[0]:.4f} {d[1]:.4f}"
                info = (info + "; " if info else "") + f"box {box} measured {np.round(meas, 3).tolist()}, plan {np.round(planned, 3).tolist()}, d {100 * d[0]:.1f}, {100 * d[1]:.1f} cm"
        except Exception as e:
            info = "place check: " + repr(e)[:150]
        if EXEC.p is not None and EXEC.p.poll() is None:
            EXEC.p.stdin.write(reply + "\n")
            EXEC.p.stdin.flush()
        if meas is not None:
            post_boxes(json.dumps({"frame": "pelvis", "boxes": {box: meas}, "source": "place check"}).encode())
        self.last = {"t": time.time(), "reply": reply, "info": info, "ms": round(1000 * (time.time() - t0))}
        print(time.strftime("%H:%M:%S"), "place check ->", reply, "|", info, flush=True)


PLACE = PlaceCheck()


def box_offsets():
    import yaml
    return {str(k): v for k, v in ((yaml.safe_load(SCAN_CFG.read_text()) or {}).get("boxes") or {}).items()}


def box_opening(p, Tc, offs=None):
    """A MarkerPose (camera frame) -> its box's opening centre at rim height, pelvis frame [x, y, z] (box_scan.yaml)."""
    o = (offs if offs is not None else box_offsets()).get(str(p.box), {})
    T = Tc @ p.T
    xyz = T[:3, 3] + T[:3, :3] @ np.asarray(o.get("offset", [0, 0, 0]), float)
    xyz[2] += float(o.get("rim_dz", 0.0))
    return [round(float(v), 4) for v in xyz]


class BoxScan:
    """Scan boxes (page button, POST /api/scan_boxes): with the arm held at init and no task, exec_pick turns the waist
    to each scan yaw ("scan <deg>"; it holds still and says "scan: at <deg> (still)"), a head frame and the joints are taken,
    "scan back" turns it back to the start ("scan: back"),
    MarkerPoser (s2b_find_boxes) poses the markers, each goes to the pelvis frame and to its box's opening
    (box_scan.yaml), and the boxes table gets them with source "scan".
    Sim: the waist turn plays in the sim state; the markers come from the chosen Image if it has any."""
    def __init__(self):
        self.state, self.msg, self.t, self.dir, self.images, self.found = "idle", "", 0.0, None, [], {}
        self.lines, self.poser = __import__("queue").Queue(), None

    def view(self):
        last = sorted(d for d in SCANS.iterdir() if d.is_dir()) if SCANS.exists() else []
        return {"state": self.state, "msg": self.msg, "age": round(time.time() - self.t, 1) if self.t else None,
                "dir": self.dir.name if self.dir else None, "images": self.images, "found": self.found,
                "history": [{"name": d.name, "images": [f.name for f in sorted(d.glob("scan_*.jpg"))]} for d in last[-5:][::-1]]}

    def start(self):
        if self.state == "running":
            return "Already scanning"
        t = CONDUCT.task
        if t and t["state"] in ("running", "waiting"):
            return "Refused: a task is running (scan when it has ended)"
        if JOB.active():
            return "Refused: planning"
        if INIT.state not in ("idle", "released", "failed", "done"):
            return "Refused: the Init pose button holds the arm (Release it first; the scan holds at init itself)"
        if EXEC.active() and EXEC.sim != MODE["sim"]:
            return "Refused: a " + ("Sim" if EXEC.sim else "Real") + " run is up: Release it first"
        if EXEC.active() and EXEC.state != "waiting":
            return "Refused: the arm is moving"
        started = ""
        if not EXEC.active():   # bring the arm to init and hold there (the same start as a task's, without planning)
            CONDUCT.owns = True
            r = EXEC.plan(ITEMS[0], None, sim_frame=LAST_FRAME["name"] or newest_frame())
            if not (r.startswith("Moving") or r.startswith("Sim:")):
                CONDUCT.owns = False
                return r
            started = " (first to init)"
        self.state, self.msg, self.t, self.images, self.found = "running", "starting", time.time(), [], {}
        self.dir = SCANS / time.strftime("%Y%m%d-%H%M%S")
        threading.Thread(target=self._run, daemon=True).start()
        return "Scanning the boxes" + started

    def rescan_then_plan(self):
        """task: retry box moved: the arm is back at init inside the task; scan the boxes there, then plan again
        (the plan takes the box point from the table, which the scan and the place check have just updated)."""
        self.state, self.msg, self.t, self.images, self.found = "running", "starting (box moved)", time.time(), [], {}
        self.dir = SCANS / time.strftime("%Y%m%d-%H%M%S")
        self._run()
        if CONDUCT.controls() and EXEC.state == "waiting":
            EXEC._plan_when_still()

    def on_line(self, line):
        self.lines.put(line)

    def _say(self, cmd, want, timeout=40):
        """Send cmd to exec_pick and wait for a line starting with one of want; "scan: refused" or a turn back fails."""
        if EXEC.p is None or EXEC.p.poll() is not None:
            raise RuntimeError("exec_pick is not running")
        while not self.lines.empty():
            self.lines.get_nowait()
        EXEC.p.stdin.write(cmd + "\n")
        EXEC.p.stdin.flush()
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                ln = self.lines.get(timeout=0.5)
            except Exception:
                if EXEC.p.poll() is not None:
                    raise RuntimeError("exec_pick ended")
                continue
            if ln.startswith(want):
                return ln
            if ln.startswith("scan: refused") or ": turning back" in ln:
                raise RuntimeError(ln)
        raise RuntimeError(f"no answer to {cmd!r} in {timeout} s")

    def _turn(self, deg):   # exec_pick turns the waist and holds still; it turns back by itself after its --scan-timeout (10 s)
        self._say(f"scan {deg:g}", "scan: at")

    def _back(self):
        self._say("scan back", "scan: back")

    def _frame(self, deg):
        """-> (rgb, depth, K, q). Real: a fresh head frame and the joints (grab.py). Sim: the chosen Image, if it has markers."""
        if EXEC.sim:
            name = LAST_FRAME["name"] or EXEC.sim_frame or newest_frame()   # the Image chosen on the page
            o = np.load(DATA / "frames" / (str(name).removesuffix(".npz") + ".npz"))
            return o["rgb"], o["depth"], o["K"], o["q"], name
        f = self.dir / f"yaw_{deg:+g}"
        r = subprocess.run([str(PY), "-u", str(PLANNER / "grab.py"), str(f)], cwd=str(PLANNER), capture_output=True, text=True, timeout=40)
        if r.returncode or not Path(str(f) + ".npz").exists():
            raise RuntimeError("Camera: " + ((r.stdout + r.stderr).strip().splitlines() or ["?"])[-1][:120])
        o = np.load(str(f) + ".npz")
        return o["rgb"], o["depth"], o["K"], o["q"], f.name

    def _run(self):
        import yaml
        from real.s2b_find_boxes.marker_pose import MarkerPoser, draw
        turned = False
        try:
            t0 = time.time()
            while EXEC.state != "waiting":   # first to init, when the scan started the run
                if not EXEC.active() or time.time() - t0 > 120:
                    raise RuntimeError("the arm did not reach init: " + (EXEC.reason or EXEC.state))
                self.msg = "going to init"
                time.sleep(0.3)
            cfg = yaml.safe_load(SCAN_CFG.read_text())
            offs = {str(k): v for k, v in (cfg.get("boxes") or {}).items()}
            self.poser = self.poser or MarkerPoser()
            self.dir.mkdir(parents=True, exist_ok=True)
            best, notes, sim_done = {}, [], False
            for deg in cfg["scan_yaws_deg"]:
                self.msg = f"turning the waist to {deg:g}°"
                turned = True
                self._turn(deg)
                if EXEC.sim and sim_done:
                    self.msg = "turning back"
                    self._back()
                    turned = False
                    continue
                self.msg = f"looking at {deg:g}°"
                rgb, depth, K, q, src = self._frame(deg)
                poses = self.poser.detect(rgb, K, depth)
                img = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), poses, np.asarray(K, np.float64))
                cv2.putText(img, f"scan {deg:+g} deg  {src}  markers {[p.id for p in poses]}", (8, 22), 0, 0.6, (0, 0, 0), 4)
                cv2.putText(img, f"scan {deg:+g} deg  {src}  markers {[p.id for p in poses]}", (8, 22), 0, 0.6, (255, 255, 255), 1)
                self.msg = "turning back"
                self._back()   # the frame is taken: back to the start before the next angle
                turned = False
                fn = f"scan_{deg:+g}.jpg"
                cv2.imwrite(str(self.dir / fn), img)
                self.images.append(fn)
                if EXEC.sim:   # one saved frame: detect once; the turns are only played
                    sim_done = True
                    if not poses:
                        notes.append(f"Sim: Image {src} has no markers (no saved frame has any yet): detection skipped")
                Tc = cam_pose(q)
                for p in poses:
                    if p.box is None:
                        continue
                    k = str(p.box)
                    if k not in best or p.reproj_err < best[k]["err"]:   # seen twice: the sharper one
                        best[k] = {"xyz": box_opening(p, Tc, offs), "err": round(float(p.reproj_err), 2), "deg": deg, "id": p.id}
            self.found = best
            if best:
                code, out = post_boxes(json.dumps({"frame": "pelvis", "boxes": {k: v["xyz"] for k, v in best.items()}, "source": "scan"}).encode())
                if code != 200:
                    notes.append("boxes table refused: " + str(out.get("error")))
            json.dump({"found": best, "notes": notes, "yaws": cfg["scan_yaws_deg"], "sim": EXEC.sim}, open(self.dir / "scan.json", "w"), indent=1)
            self.state, self.t = "done", time.time()
            self.msg = (("boxes " + " · ".join(sorted(best)) + " found") if best else "no box marker found") + ("; " + "; ".join(notes) if notes else "")
        except Exception as e:
            self.state, self.t, self.msg = "failed", time.time(), repr(e)[:200]
            if turned:
                try:
                    self._back()
                except Exception:
                    pass
        print(time.strftime("%H:%M:%S"), "scan", self.state, self.msg, flush=True)


SCAN = BoxScan()


TASKS_DIR = DATA / "tasks"   # one folder per task: rec.jsonl (joints, gripper, lines), head/ (jpg, deleted after the render)


class TaskRecorder:
    """Every task, Real or Sim, from start to done/failed: ~5 Hz the head camera (the livecam jpg as it is; Sim: none, the
    render uses the plan's head picture), the joints and the gripper (rt/lowstate + Dex1; Sim: the sim state), and the
    stage / grasp check / place check / task lines. After the task, render_task.py (a separate, nice'd process) makes
    task_<id>.mp4 in the task's last attempt folder: head camera | 3D of the measured robot | status."""
    HZ = 5.0

    def __init__(self):
        self.dir, self.f, self.stop_ev, self.lock = None, None, threading.Event(), threading.Lock()
        self.owner = self.drop = self.drop_stage = None

    def start(self, t):
        self.stop(render=True)   # a task that never said done/failed: close and render it too
        self.dir = TASKS_DIR / f"{t['id']:04d}_{time.strftime('%Y%m%d-%H%M%S')}"
        (self.dir / "head").mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "rec.jsonl", "a")
        self.owner = t
        sim = MODE["sim"]  # EXEC.sim can still describe the previous task during approach and preplanning.
        self.event("task", {"id": t["id"], "item": t["item"], "item_en": t.get("item_en"), "box": t["box"], "sim": sim,
                            "source": t.get("source"), "display": AUTO.order if t.get("source") == "auto" else None,
                            "boxes": {k: v["xyz"] for k, v in BOXES.items()}, "schema": 3})
        self.stop_ev = threading.Event()
        threading.Thread(target=self._run, args=(self.stop_ev, self.f, self.dir, sim, t), daemon=True).start()

    def event(self, kind, val, owner=None, at=None):
        with self.lock:
            if owner is not None and self.owner is not owner:
                return
            if self.f is not None and not self.f.closed:
                self.f.write(json.dumps({"t": round(time.time() if at is None else at, 3), kind: val}, default=float) + "\n")
                self.f.flush()

    def observe_drop(self, proc, line):
        """The executor reader never waits for the recorder or writes images."""
        drop = self.drop
        if drop and drop[0] is proc and line.startswith(("drop", "stage:", "release:", "task:", "back:",
                                                         "stop:", "holding;", "executor exit")):
            try:
                drop[1].put_nowait((time.time(), line[:400]))
            except queue.Full:
                pass

    def finish(self, task, state, error, follow_drop):
        # The page is done at carry. Keep observing this executor without extending task ownership.
        drop = (EXEC.p, queue.Queue(maxsize=128)) if follow_drop else None
        self.drop = drop
        try:
            self.event("end", {"state": state, "error": error, "follow_drop": follow_drop}, owner=task)
        except OSError as exc:
            print("Could not record task end:", exc, flush=True)
        threading.Thread(target=self._finish, args=(self.dir, task, drop), daemon=True).start()

    def _finish(self, directory, task, drop):
        try:
            if drop:
                deadline = time.monotonic() + 180
                reason = "drop recording timed out"
                refused = False
                while self.owner is task and time.monotonic() < deadline:
                    try:
                        at, line = drop[1].get(timeout=1)
                    except queue.Empty:
                        continue
                    if self.owner is not task:
                        return
                    if line.startswith("stage: "):
                        self.drop_stage = line[7:]
                    refused |= line.startswith("drop:") and "still holding" in line
                    if line.startswith(("task: done", "task: failed", "executor exit")) or (refused and line.startswith("holding;")):
                        reason = "holding after refusal" if line.startswith("holding;") else line
                        break
                    if not line.startswith("holding;"):
                        self.event("drop", line, owner=task, at=at)
                self.event("drop_end", reason, owner=task)
        finally:
            time.sleep(2.0)
            self.stop(render=True, only=directory)

    def _run(self, ev, f, d, sim, task):
        n, last_jpg = 0, None
        while not ev.wait(1.0 / self.HZ):
            rec = {"t": round(time.time(), 3)}
            if sim:
                S = read_sim_state()
                if S.get("q") is not None:
                    rec.update(q=np.round(S["q"], 4).tolist(), hand=S.get("hand"), item=S.get("item"))
            else:
                if LOW["q"] is not None and time.time() - LOW["t"] < 1:
                    rec["q"] = np.round(LOW["q"], 4).tolist()
                if LOW.get("hand") is not None and time.time() - LOW["t_hand"] < 1:
                    rec["hand"] = round(float(LOW["hand"]), 3)
                LIVECAM["asked"] = time.time()   # keep the head camera read while a task runs, page open or not
                if LIVECAM["jpg"] is not None and time.time() - LIVECAM["t"] < 1 and LIVECAM["jpg"] is not last_jpg:
                    last_jpg = LIVECAM["jpg"]
                    name = f"{n:05d}.jpg"
                    (d / "head" / name).write_bytes(last_jpg)
                    rec["img"] = name
                    n += 1
            rec.update(stage=self.drop_stage or task["stage"])
            with self.lock:
                if not f.closed:
                    f.write(json.dumps(rec) + "\n")

    def stop(self, render=False, only=None):
        with self.lock:
            if self.dir is None or (only is not None and self.dir != only):
                return
            # Detach the old file before another task can take ownership. Never close the successor's file.
            self.owner = self.drop = self.drop_stage = None
            self.stop_ev.set()
            d, f = self.dir, self.f
            self.dir = self.f = None
            if f is not None:
                f.close()
        if render:   # after the task, in the background, low priority: never blocks the next task
            att = EXEC.sent_attempt or getattr(JOB, "attempt_dir", None)
            cmd = ["nice", "-n", "15", str(PY), "-u", str(Path(__file__).resolve().parent / "render_task.py"), str(d)] + (["--attempt", str(att)] if att else [])
            log = open(d / "render.log", "w")
            subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                             env=dict(os.environ, MUJOCO_GL="egl"))
            print(time.strftime("%H:%M:%S"), "task video: rendering", d.name, "->", att, flush=True)


REC = TaskRecorder()


TASK_STAGES = ("approach", "plan", "init", "pick", "check", "carry", "place", "return")   # exec_pick prints "stage: <name>" (all but plan)


class Conductor:
    """One task = init -> plan (--place box point) -> pick -> check -> carry -> place -> return; then done, the arm held at
    init until the next task (exec_pick --wait-plan --cycle stays up). An empty grasp re-plans the same task (up to
    MAX_EMPTY); MAX_PLAN_FAIL failed or refused plans in a row fail it. Every accepted task starts at once, in the page's mode
    (Sim: exec_pick --sim on the chosen Image; Real: the G1 moves)."""
    def __init__(self):
        self.task, self.next_id, self.lock = None, 1, threading.Lock()
        self.result = None   # "retry" after exec_pick's "task: retry" (empty grasp)
        self.owns = False    # the running exec_pick was started (or taken over) by a task: its "at init" goes through at_init
        self.preplanned = False   # the task's first plan is made (before moving): sent at the first "at init"
        self.pre_frame = None

    # ---- API
    def post_task(self, body, place=None):
        """POST /task (body: JSON bytes); from the page's Send and /api/task, body is a dict and place a point or False.
        An accepted task starts at once; 409 while one runs. If it cannot start, it is failed with the reason."""
        j, err = read_json(body) if place is None else (body, None)
        if err:
            return 400, {"error": err}
        item = parse_item(j.get("item"))
        if item is None:
            return 400, {"error": f"item must be one of {ITEMS} or {sorted(ITEM_ALIAS)}; got {j.get('item')!r}"}
        box = j.get("box")
        box = None if box is None else str(box).strip()
        if box is not None and box not in BOX_IDS:
            return 400, {"error": f"box must be 1..6; got {j.get('box')!r}"}
        with self.lock:
            if self.task and self.task["state"] == "running":
                return 409, {"error": "busy", "task": self.view()}
            if SCAN.state == "running":   # the waist is turning to look at the boxes: send again when it is done
                return 409, {"error": "busy: scanning the boxes", "task": self.view()}
            self.task = {"id": self.next_id, "item": item, "item_en": ITEM_EN.get(item, item), "box": None if box is None else int(box),
                         "place_given": place, "source": str(j.get("source", ""))[:60], "state": "waiting", "stage": None,
                         "error": None, "t": time.time(), "t_start": None, "t_end": None, "empties": 0, "plan_fails": 0, "note": ""}
            self.next_id += 1
            self._save()
            print(time.strftime("%H:%M:%S"), "task", self.task["id"], item, "-> box", box, "from", self.task["source"],
                  "(Sim)" if MODE["sim"] else "(Real)", flush=True)
            r = self.start()   # inside the lock: a second POST sees "running" and gets 409
            print(time.strftime("%H:%M:%S"), "start ->", r, flush=True)
            if self.task["state"] != "running":
                self._set("failed", error=r)
        return 200, self.view()

    def box_xyz(self):
        t = self.task
        if t is None:
            return None
        if t.get("place_given"):
            return t["place_given"]
        b = BOXES.get(str(t["box"])) if t["box"] is not None else None
        return b["xyz"] if b else None

    def view(self):
        t = self.task
        if t is None:
            return {"id": None, "item": None, "box": None, "box_xyz": None, "state": "none", "stage": None, "error": None}
        now = time.time()
        return {"id": t["id"], "item": t["item"], "item_en": t["item_en"], "box": t["box"], "box_xyz": self.box_xyz(),
                "state": t["state"], "stage": t["stage"], "error": t["error"], "source": t["source"], "note": t["note"],
                "age": round(now - t["t"], 1), "elapsed": round((t["t_end"] or now) - t["t_start"], 1) if t["t_start"] else None,
                "empties": t["empties"], "plan_fails": t["plan_fails"], "max_empty": MAX_EMPTY,
                "check": t.get("check"), "retrying": t.get("retrying", False), "side_step": t.get("side_step"),
                "approach": t.get("approach"), "approach_warn": t.get("approach_warn")}

    def _side_step_look(self, task, attempt):
        """At the carried hold: the box markers in live head frames taken after the walk settled, and the side step
        to the task's box (boxes_in_view.decide). Decided and logged only: nothing is walked."""
        t0 = time.time()
        t_from = t0 + SIDE_LOOK_SETTLE
        best, n, jpg = {}, 0, None
        while time.time() - t0 < SIDE_LOOK_SETTLE + SIDE_LOOK_FOR and (n < SIDE_LOOK_FRAMES or not best):
            LIVECAM["asked"] = time.time()   # keep the live camera read and detected while the page shows the plan
            t_det = LIVE_MARKERS["t"]
            if t_det > t_from:
                t_from, n = t_det, n + 1
                jpg = LIVECAM["jpg"]
                for m in LIVE_MARKERS.get("markers", []):
                    if m.get("box") is None or m.get("opening") is None:
                        continue
                    b = {"xyz": m["opening"], "marker": m["marker"], "ok": m["trusted"], "err": m["err"], "id": m["id"]}
                    old = best.get(m["box"])
                    if old is None or (b["ok"], -b["err"]) > (old["ok"], -old["err"]):   # trusted first, then sharper
                        best[m["box"]] = b
            time.sleep(0.1)
        if n == 0:
            step = {"action": "look", "dy": 0.0, "predicted": None, "reason": "no live head frame after the walk (camera stalled?)"}
        elif task.get("box") is None:
            step = {"action": "look", "dy": 0.0, "predicted": None, "reason": "the task has no box"}
        else:
            step = side_step_decide(best, int(task["box"]))
        step = dict(step, target=task.get("box"), seen=sorted(best), frames=n, t=round(time.time(), 2),
                    boxes={str(k): v for k, v in sorted(best.items())})
        if attempt and jpg is not None:
            try:
                (Path(attempt) / "carried_markers.jpg").write_bytes(jpg)
                step["image"] = str(Path(attempt) / "carried_markers.jpg")
            except OSError as e:
                print("carried markers jpg:", repr(e)[:120], flush=True)
        text = f"side step: {step['action']} {step['dy']:+.2f} m ({step['reason']})"
        print(time.strftime("%H:%M:%S"), f"carried: markers {sorted(best)} in {n} frames ->", text, flush=True)
        with self.lock:
            task["side_step"] = step
            if self.task is task:
                self._save()
        REC.event("side_step", step, owner=task)

    def _save(self):
        save_json(TASK_FILE, self.view())

    def _set(self, state=None, stage=None, error=None, note=None, follow_drop=False):
        t = self.task
        if t is None:
            return
        if state:
            if state == "running" and t["state"] != "running":
                REC.start(t)
            t["state"] = state
            if state in ("done", "failed"):
                t["t_end"] = time.time()
                if REC.dir is not None:
                    REC.finish(t, state, error, follow_drop)
                if (t.get("note") or "").startswith(("Stop:", "retry ", "box moved")):
                    t["note"] = ""
                print(time.strftime("%H:%M:%S"), "task", t["id"], state, error or "", flush=True)
        if stage:
            t["stage"] = stage
        if note:
            REC.event("note", note)
        if error is not None:
            t["error"] = error
        if note is not None:
            t["note"] = note
        self._save()

    # ---- start
    def start(self, frame=None):
        t = self.task
        if t is None:
            return "Refused: no task"
        if t["state"] == "running":
            return "Refused: the task is running"
        if t["state"] in ("done", "failed"):
            return "Refused: the task has ended (send a new one)"
        sim = MODE["sim"]
        if sim and not frame:
            frame = LAST_FRAME["name"] or newest_frame()   # the Image last chosen on the page
            if not frame:
                return "Refused: Sim needs a recorded frame (Image)"
        if not sim:
            frame = None   # Real: always the live head camera
        if EXEC.active() and EXEC.sim != sim:
            return "Refused: a " + ("Sim" if EXEC.sim else "Real") + " run is up: Release it first"
        self.result = None
        t.update({"empties": 0, "plan_fails": 0, "error": None, "t_end": None, "note": ""})
        if EXEC.state == "waiting" and EXEC.p is not None and EXEC.p.poll() is None:   # held at init from the last task
            EXEC.item, EXEC.avoid = t["item"], []
            if sim:
                EXEC.sim_frame, EXEC.video = Path(frame).name.removesuffix(".npz"), None
            r = JOB.start(t["item"], None, at_init=True, frame=EXEC.frame_arg())
            if not r.startswith("Planning"):
                return r
            self.owns = True
            t["t_start"] = time.time()
            self._set("running", "plan")
            return "Task started: planning at init"
        if EXEC.active():
            return "Refused: the robot is moving"
        # plan first, from a frame taken where the arm is now (the plan starts at INIT_POSE, as at init); the arm moves to
        # init only once a plan is made (preplan_done), and a task whose plans all fail never moves
        why = EXEC.ready()   # the robot checks (lowstate, Dex1, other senders) before planning, not after a minute of it
        if why:
            self._set("waiting", error="Refused: " + why)
            return "Refused: " + why
        if JOB.active() or APPROACH.active():
            return "Refused: a plan or an approach is running"
        self.preplanned, self.pre_frame = False, frame
        EXEC.item, EXEC.avoid = t["item"], []
        t["t_start"], t["approach"], t["approach_warn"] = time.time(), None, None
        self.owns = True
        self._set("running", "approach", note="approach: looking at the basket marker")
        threading.Thread(target=self._approach_then_plan, args=(t, frame, sim), daemon=True).start()
        return "Task started: approach the basket, then plan (the arm stays down), then init"

    def _approach_then_plan(self, t, frame, sim):
        """Approach (approach_basket.py; Sim: its dry run only), then the first plan from where the arm is."""
        try:
            ok, why = APPROACH.run(t, sim)
        except Exception as e:
            ok, why = False, repr(e)[:160]
        if self.task is not t or not self.controls():   # stopped meanwhile (Stop: the task has failed)
            return
        t["approach_warn"] = None if ok else why
        if not ok:   # the robot stands where approach_basket left it (the child has exited, StopMove sent): plan from here;
            # the plan decides whether the hand reaches, and a failed plan leaves the arm where it is
            print(time.strftime("%H:%M:%S"), "approach failed, continuing to plan:", why, flush=True)
        self._set(stage="plan", note="approach: " + why + ("; continuing to plan" if not ok else "")
                  + "; planning first: the arm moves to init once the plan is made")
        r = JOB.start(t["item"], None, at_init=False, frame=frame, pre=True)
        if not r.startswith("Planning"):
            self._set("failed", error="could not plan: " + r)

    def preplan_done(self):
        """The task's first plan is made: move to init (exec_pick --wait-plan); at_init sends this plan there."""
        t = self.task
        if not self.controls():   # stopped while planning: the arm never moved
            print(time.strftime("%H:%M:%S"), "plan not used: the task has ended (the arm did not move)", flush=True)
            return
        self.preplanned = True
        self._set(stage="init", note="")
        r = EXEC.plan(t["item"], None, sim_frame=self.pre_frame)
        print(time.strftime("%H:%M:%S"), "planned first -> init:", r, flush=True)
        if not (r.startswith("Moving") or r.startswith("Sim:")):
            self.preplanned = False
            self._set("failed", error="planned, but could not move to init: " + r)

    def preplan_failed(self, why=""):
        """The first plan (before moving) failed: plan again from a new frame, the arm still where it was; after
        MAX_PLAN_FAIL the task fails without having moved."""
        t = self.task
        if not self.controls():
            return
        t["plan_fails"] += 1
        if t["plan_fails"] >= MAX_PLAN_FAIL:
            return self._set("failed", error=f"{t['plan_fails']} plans failed in a row, the arm did not move ({why or JOB.reason})"[:200])
        self._set(note=f"plan {t['plan_fails']} failed: planning again (the arm has not moved)")

        def later():
            time.sleep(3)
            if self.controls() and not JOB.active() and not EXEC.active():
                r = JOB.start(t["item"], None, at_init=False, frame=self.pre_frame, pre=True)
                print(time.strftime("%H:%M:%S"), "plan again (before moving) ->", r, flush=True)
                if not r.startswith("Planning"):
                    self._set("failed", error="could not plan again: " + r)
        threading.Thread(target=later, daemon=True).start()

    # ---- hooks from ExecJob / PlanJob
    def controls(self):
        return self.task is not None and self.task["state"] == "running"

    def place_args(self, item):
        if self.task is None or self.task["state"] not in ("running", "waiting") or self.task["item"] != item:
            return []
        if carry_walk() is not None:   # the carry walk ends the task holding the item: the place is not planned here
            return []
        xyz = self.box_xyz()
        return ["--place", ",".join(f"{v:.4f}" for v in xyz)] if xyz else []

    def on_exec(self, line):
        """exec_pick's own task lines: "stage: <name>", "task: done <item>", "task: failed <why>", "task: retry ..."."""
        if not self.controls():
            return
        if line.startswith(("stage:", "grasp check", "place check", "task:", "checking grasp", "grip:", "stop:", "scan:")):
            REC.event("line", line[:200])
        if line.startswith("stage: "):
            st = line[7:].strip()
            if st in TASK_STAGES and not self.task.get("retrying"):   # a retry shows Init until it plans again (at_init)
                self._set(stage=st)
        elif line.startswith("task: done"):
            self._set("done", "return")
        elif line.startswith("task: failed plan refused"):   # sim only: the conductor retries refused plans (5 in a row fail), as in Real
            pass
        elif line.startswith("task: failed"):
            why = line[12:].strip() or "failed"
            if why.startswith("stopped (Stop)"):
                why = "stopped: Stop pressed"
            elif why.startswith("stopped (Release)"):
                why = "stopped: Release pressed"
            self._set("failed", error=why)
        elif line.startswith("grasp check"):   # "grasp check <lift|carry|place>: held|empty|unknown[ (kept)] (...)": shown on the card
            where, _, v = line[len("grasp check"):].partition(":")
            v = v.strip()
            verdict = "unknown (kept)" if v.startswith("unknown (kept)") else (v.split() or ["?"])[0]
            self.task["check"] = {"where": where.strip(), "verdict": verdict, "line": line[:200], "t": time.time()}
            self._save()
        elif line.startswith("task: carried"):   # --carry-walk: stepped back and turned, holding the item for the place
            box = self.task.get("box")
            drop = DROP_INTO_BOX and not MODE["sim"] and box is not None and EXEC.p is not None and EXEC.p.poll() is None
            self._set("done", "carry", follow_drop=drop, note=f"carried: walking to box {box} to drop it" if drop else
                      "carried: holding the item after the walk (Release walks back and lets go over the basket)")
            if drop:   # exec_pick looks at the markers and walks itself (s5_place/drop_box.py)
                print(time.strftime("%H:%M:%S"), f"carried: -> drop {box}", flush=True)
                EXEC.p.stdin.write(f"drop {int(box)}\n")
                EXEC.p.stdin.flush()
            else:
                threading.Thread(target=self._side_step_look, args=(self.task, EXEC.sent_attempt), daemon=True).start()
        elif line.startswith("task: retry box moved"):   # the place check found the box elsewhere: scan, then plan again
            self.result = "retry_box"
        elif line.startswith("task: retry"):   # empty (or unknown at lift) grasp: back to init, then plan again (MAX_EMPTY)
            self.result = "retry"
            self.task["retrying"] = True
            self._set(stage="init", note=f"retry {self.task['empties'] + 1}/{MAX_EMPTY}: going back to init, then planning again")

    def at_init(self, first):
        """exec_pick says "at init; waiting for plan". -> "plan" (plan now), "retry" (after 3 s), "idle" (hold, no plan)."""
        t = self.task
        if not self.controls():   # done / failed: the arm stays held at init until the next task
            return "idle"
        if first and self.preplanned:   # planned before the arm moved: send that plan now
            self.preplanned = False
            self._set(stage="plan")
            return "send"
        if self.result == "retry_box":
            self.result = None
            t["box_moves"] = t.get("box_moves", 0) + 1
            if t["box_moves"] > MAX_BOX_MOVES:
                self._set("failed", error=f"the box moved {t['box_moves']} times")
                return "idle"
            self._set(stage="plan", note="box moved: scanning the boxes, then planning again")
            threading.Thread(target=SCAN.rescan_then_plan, daemon=True).start()
            return "idle"
        if self.result == "retry":
            self.result = None
            t["empties"] += 1
            if t["empties"] >= MAX_EMPTY:
                c = t.get("check") or {}
                self._set("failed", error=f"{t['empties']} grasps not held in a row" + (f" (last check: {c.get('where')} {c.get('verdict')})" if c else ""))
                return "idle"
            t["retrying"] = False
            self._set(stage="plan", note=f"retry {t['empties']}/{MAX_EMPTY}: planning again")
            return "plan"
        self._set(stage="plan")
        return "plan" if first else "retry"

    def plan_fail(self, why=""):
        """A plan at init failed or was refused. -> True to try again."""
        if not self.controls():
            return not self.owns   # a task that ended holds at init: no more plans; the manual cycle: try again
        t = self.task
        t["plan_fails"] += 1
        if t["plan_fails"] >= MAX_PLAN_FAIL:
            self._set("failed", error=f"{t['plan_fails']} plans failed in a row ({why or JOB.reason})"[:200])
            return False
        return True

    def plan_ok(self):
        if self.controls():
            self.task["plan_fails"] = 0

    def on_exec_end(self, state, reason):
        self.owns = False
        if self.controls():
            self._set("failed", error="stopped: Release pressed" if EXEC.by == "release" else f"exec ended ({state}): {reason}"[:200])

    def stop(self):
        """POST /stop: stop the running task, no resume. Planning: the task fails, the arm stays held at init. Moving:
        exec_pick opens the gripper if closed, goes back to init and holds. No task running: nothing happens."""
        if AUTO.on:   # Stop also ends Auto: no new order is sent until the page turns it on again
            AUTO.set(False, "Stop pressed")
        t = self.task
        if t is None or t["state"] not in ("running", "waiting"):
            return "No task running: nothing to stop"
        if t["state"] == "waiting":
            self._set("failed", error="stopped: Stop pressed")
            return f"Task #{t['id']} stopped (it had not started)"
        if t["stage"] == "approach":   # approach_basket gets SIGINT (as Ctrl-C): it stops the gait and gives the arms back
            sent = APPROACH.stop()
            self._set("failed", error="stopped: Stop pressed" + (" (approach: walking stopped)" if sent else ""))
            return f"Task #{t['id']} stopped while approaching" + (": the walk is stopped" if sent else "")
        if not EXEC.active() and t["stage"] == "plan":   # planning first: the arm has not moved; the plan is not used
            self._set("failed", error="stopped: Stop pressed")
            return f"Task #{t['id']} stopped while planning (the arm did not move)"
        if EXEC.state == "path":   # making the init path, exec_pick not started: nothing sent yet
            EXEC.cancel = True
            self._set("failed", error="stopped: Stop pressed")
            return f"Task #{t['id']} stopped before the arm moved"
        if EXEC.state == "waiting" or t["stage"] == "init":   # at init planning, or on the startup path to init (exec_pick ignores
            # "stop" there; the path ends at init): the task fails, the arm holds at init and no plan is sent
            self._set("failed", error="stopped: Stop pressed")
            return f"Task #{t['id']} stopped (the arm holds at init)"
        if EXEC.stop():   # exec_pick goes back to init and prints "task: failed stopped (Stop)"
            t["note"] = "Stop: going back to init"
            self._save()
            return f"Task #{t['id']}: stopping, the arm goes back to init"
        self._set("failed", error="stopped: Stop pressed")
        return f"Task #{t['id']} stopped"


CONDUCT = Conductor()


APPROACH_PY = TEAM / "code/real/s0a_connect/approach_basket.py"   # walks to the basket by its markers (kobakaku, 2026-12-20)
APPROACH_REACH = (-1.0, 0.62)   # approach_basket.ACCEPT_X: the far basket marker at x <= this: no more walking [m]
APPROACH_SKIP_DY = 0.15         # approach_basket.ACCEPT_DY: ... and within this sideways (else it stops: too far sideways) [m]
APPROACH_TARGET, APPROACH_CLOSE = (0.55, 0.0), 0.08   # approach_basket --target and CLOSE: an error under this is done [m]
APPROACH_NEAR = (0.70, 0.15)    # after walking, not in reach but the marker within x <= this and |y| <= this: plan anyway;
                                # the plan decides whether the hand reaches (it fails with the arm not moved). Task #56: the gait
                                # stopped at x 0.62 after 6 rounds (small steps hardly walk) [m]
_MARKER_RE = re.compile(r"marker (?:at )?x (-?[\d.]+), y ([+-]?[\d.]+)")
_TURNED_RE = re.compile(r"^align (start|end): turned ([+-]?[\d.]+) deg in all")
_WALK_RE = re.compile(r"^\s*walk ([+-][\d.]+) m forward, ([+-][\d.]+) m left")


class ApproachJob:
    """The task's first stage: approach_basket.py. Real: its dry run; in reach -> no walk; else --go (walks, holds the
    arms where they are), then the box table is moved by the walk. Sim: the dry run only (shown), never walks."""

    def __init__(self):
        self.p = None

    def active(self):
        return self.p is not None and self.p.poll() is None

    def stop(self):
        if self.active():
            self.p.send_signal(signal.SIGINT)
            return True
        return False

    def _run(self, t, args):
        cmd = [str(PY), "-u", str(APPROACH_PY)] + args
        print(time.strftime("%H:%M:%S"), "approach:", " ".join(cmd[2:]), flush=True)
        self.p = subprocess.Popen(cmd, cwd=str(TEAM), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        out = []
        for line in self.p.stdout:
            line = line.rstrip()
            if not line.strip():
                continue
            out.append(line)
            print("approach:", line, flush=True)
            REC.event("approach", line, owner=t)
            t["approach"] = ((t.get("approach") or []) + [line.strip()])[-6:]   # the page shows these lines
        code = self.p.wait()
        return code, out

    @staticmethod
    def _last_xy(out):
        xy = None
        for l in out:
            m = _MARKER_RE.search(l)
            if m:
                xy = (float(m.group(1)), float(m.group(2)))
        return xy

    @staticmethod
    def _in_reach(xy):
        """approach_basket.good_enough: the same check, so the dry run and the walk end where approach_basket ends."""
        if xy is None:
            return False
        return (np.hypot(xy[0] - APPROACH_TARGET[0], xy[1] - APPROACH_TARGET[1]) < APPROACH_CLOSE
                or (APPROACH_REACH[0] <= xy[0] <= APPROACH_REACH[1] and abs(xy[1]) <= APPROACH_SKIP_DY))

    def run(self, t, sim):
        """-> (ok, why). Not ok: the task fails; nothing was walked unless why says so."""
        stopped = lambda: CONDUCT.task is not t or not CONDUCT.controls()
        if not sim and (INIT.state in ("confirm", "holding") or (EXEC.p is not None and EXEC.p.poll() is None)):
            # the page holds the arm at init (approach_basket would refuse another sender): the robot stands where the
            # last task / the Init pose left it, so no approach
            t["approach"] = ["skipped: the arm is held at init (no walk; Release first to approach)"]
            return True, "skipped (the arm is held at init)"
        code, out = self._run(t, [])
        if stopped():
            return False, "stopped"
        xy = self._last_xy(out)
        if sim:
            return True, "Sim: dry run only (" + (f"marker x {xy[0]:.2f}, y {xy[1]:+.2f} m" if xy else "no marker") + ")"
        if code:   # refused (sys.exit): the reason is in the last lines
            return False, (" / ".join(l.strip() for l in out[-2:]) if out else f"dry run exit {code}")[:200]
        if xy is None:
            return False, "no basket marker seen: nothing walked"
        if any("outside the trusted range" in l for l in out):
            return False, f"marker x {xy[0]:.2f}, y {xy[1]:+.2f} m is outside the trusted range: nothing walked"
        if any("would stop" in l for l in out) and not any("would turn" in l for l in out):   # near, too far sideways, facing the
            # basket (a turn first may bring it within: --go turns at the start, then judges)
            return False, f"marker x {xy[0]:.2f}, y {xy[1]:+.2f} m: near but more than {APPROACH_SKIP_DY} m sideways: nothing walked"
        if (any("would not walk" in l for l in out) or self._in_reach(xy)) and not any("would turn" in l for l in out):
            # close enough and facing the basket: no walk (a turn to the basket runs --go: it turns, then round 1 is done)
            return True, f"in reach (marker x {xy[0]:.2f}, y {xy[1]:+.2f} m): no walk"
        code, out = self._run(t, ["--go", "--page-task", str(t["id"])])
        walked = self._shift_boxes(out)
        moved = f"; walked {walked[0]:+.2f}, {walked[1]:+.2f} m" if walked is not None else ""
        if code:
            return False, (" / ".join(l.strip() for l in out[-2:]) if out else f"exit {code}")[:200] + moved
        if any("Ctrl-C" in l for l in out) or stopped():
            return False, "stopped" + moved
        bad = [l for l in out if "refused the" in l or "no basket marker seen" in l or "outside the trusted range" in l
               or "no sideways steps near the basket" in l]
        if bad:
            return False, bad[-1].strip()[:160] + moved
        xy = self._last_xy(out)
        if any(l.strip().endswith(": done") for l in out) or self._in_reach(xy):
            return True, f"walked to the basket (marker x {xy[0]:.2f}, y {xy[1]:+.2f} m){moved}"
        if xy is not None and xy[0] <= APPROACH_NEAR[0] and abs(xy[1]) <= APPROACH_NEAR[1]:
            return True, f"near the basket, not in reach (marker x {xy[0]:.2f}, y {xy[1]:+.2f} m): the plan decides{moved}"
        return False, (f"not in reach after walking (marker x {xy[0]:.2f}, y {xy[1]:+.2f} m)" if xy else "marker lost") + moved

    @staticmethod
    def _shift_boxes(out):
        """The robot walked d (pelvis frame at the start): the basket marker moved by -d in the pelvis frame; the boxes
        stand still, so each box xyz moves by -d too. d from the marker first seen and last seen (measured), plus the
        commanded steps after the last look. -> d (x, y) or None if nothing was walked."""
        first, last, after, any_walk = None, None, np.zeros(2), False
        turned = {"start": 0.0, "end": 0.0}
        for l in out:
            m, w, tn = _MARKER_RE.search(l), _WALK_RE.search(l), _TURNED_RE.search(l)
            if tn:
                turned[tn.group(1)] = np.radians(float(tn.group(2)))
                any_walk = any_walk or abs(float(tn.group(2))) > 0.05
                continue
            if m and l.lstrip().startswith(("round", "after")):
                xy = np.array([float(m.group(1)), float(m.group(2))])
                first = xy if first is None else first
                last, after = xy, np.zeros(2)
            elif w:
                after += (float(w.group(1)), float(w.group(2)))
                any_walk = True
        if not any_walk:
            return None
        d = (first - last) + after if first is not None else np.zeros(2)

        def rot(v, a):   # the robot turned left by a: a point standing still turns by -a in the pelvis frame
            c, s_ = np.cos(-a), np.sin(-a)
            return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])
        if BOXES:
            for k, b in BOXES.items():
                v = rot(rot(np.array(b["xyz"][:2], float), turned["start"]) - d, turned["end"])
                b["xyz"] = [round(float(v[0]), 4), round(float(v[1]), 4), b["xyz"][2]]
                b["source"] = (b.get("source", "") + " + walk")[:60]
            save_json(BOXES_FILE, BOXES)
            print(time.strftime("%H:%M:%S"), f"boxes moved by the walk ({-d[0]:+.3f}, {-d[1]:+.3f}) m, turns "
                  f"{np.degrees(turned['start']):+.1f}/{np.degrees(turned['end']):+.1f} deg:",
                  {k: v["xyz"] for k, v in BOXES.items()}, flush=True)
        return d


APPROACH = ApproachJob()


DISPLAY_READER = "http://127.0.0.1:8077"   # display_reader.py (code/real/s1_read_number): the order on the display


class AutoMode:
    """Auto: read the order on the display (display_reader.py) and send it as a task (the same as POST /task), again
    and again. A read counts once the arm is free (no task, no plan, no scan, no Init pose, exec_pick at init or not
    running); two reads in a row of the same (item, box) send it, unless it is the order of the last task and no other
    order was read since (another order, or none, read twice in a row at any time). Off at start, off when the mode
    changes and on Stop; in Real only the page turns it on."""
    def __init__(self):
        self.on, self.state, self.msg, self.order = False, "off", "", {}
        self.prev_t, self.run_key, self.run_n, self.last_key, self.seen_other = None, None, 0, None, False
        self.sent = 0

    def set(self, on, why=""):
        on = bool(on)
        if on and not self.on:   # reads before this do not count
            self.run_key, self.run_n = None, 0
        self.on = on
        self.state = "reading" if on else "off"
        self.msg = why
        print(time.strftime("%H:%M:%S"), "auto", "on" if on else "off", why, flush=True)
        return ("Auto" if on else "Manual") + (f" ({why})" if why else "")

    def free(self):
        t = CONDUCT.task
        if t and t["state"] in ("running", "waiting"):
            return False, "task"
        if SCAN.state == "running" or JOB.active():
            return False, "busy"
        if INIT.state not in ("idle", "released", "failed", "done"):
            return False, "the Init pose holds (Release it)"
        if EXEC.active() and EXEC.state != "waiting":
            return False, "the arm is not at init" + (" (holding the item: Release)" if EXEC.state == "holding" else "")
        b = busy_others(INIT) + [l for l in pgrep("ik_pick.py|pick_target.py|check_grasp.py") if "pgrep" not in l and "python" in (l.split(" ", 2) + [""])[1]]
        if b:   # someone else's run (the task would be refused at once)
            return False, "another job is running: " + b[0].split(" ", 2)[-1][:50]
        return True, ""

    def view(self):
        o = self.order
        return {"on": self.on, "state": self.state, "msg": self.msg, "sent": self.sent, "run": self.run_n,
                "last": list(self.last_key) if self.last_key else None,
                "order": {"item": o.get("item"), "item_en": ITEM_EN.get(o.get("item")), "box": o.get("box"), "stable": o.get("stable", 0),
                          "text": o.get("text"), "error": o.get("error"), "src": o.get("src"),
                          "age": round(time.time() - o["t"], 1) if o.get("t") else None} if o else None}

    def run(self):
        while True:
            time.sleep(0.4)
            try:
                with urllib.request.urlopen(DISPLAY_READER + "/order", timeout=1.5) as r:
                    self.order = json.load(r)
            except Exception as e:
                self.order = {"error": "display_reader is not answering (" + type(e).__name__ + ")"}
                if self.on:
                    self.state = "no reader"
                continue
            o = self.order
            if o.get("t") == self.prev_t:
                continue   # no new read
            self.prev_t = o.get("t")
            key = (o["item"], int(o["box"])) if o.get("item") and o.get("box") else None
            if self.last_key and key != self.last_key and (o.get("stable") or 0) >= 2:
                self.seen_other = True   # another order (or none) was shown since the last task
            if not self.on:
                continue
            src = str(o.get("src") or "")
            if not src.startswith(("USB camera", "head camera")):   # display_reader reads a test image file: send nothing
                self.run_key, self.run_n = None, 0
                self.state = f"TEST IMAGE ({src}): not sending"
                continue
            free, why = self.free()
            if not free:
                self.run_key, self.run_n = None, 0
                self.state = "task" if why == "task" else "waiting: " + why
                continue
            self.run_n = self.run_n + 1 if key == self.run_key else 1
            self.run_key = key
            if key is None:
                self.state = "reading"
                continue
            if key == self.last_key and not self.seen_other:
                self.state = "same order as the last task: waiting for the display to change"
                continue
            if self.run_n < 2:
                self.state = "reading"
                continue
            code, out = CONDUCT.post_task({"item": key[0], "box": str(key[1]), "source": "auto"}, place=False)
            self.run_n, self.sent = 0, self.sent + 1
            if code == 200 and out.get("error") and str(out["error"]).startswith("Refused"):   # did not start: the order is not used up
                self.state = "reading"
            else:
                self.last_key, self.seen_other = key, False
                self.state = "task" if code == 200 and out.get("state") == "running" else "reading"
            self.msg = (f"sent task #{out.get('id')}" + (f": {out.get('error')}" if out.get("error") else "")) if code == 200 else "refused: " + str(out.get("error"))
            print(time.strftime("%H:%M:%S"), "auto: display", o.get("text"), "->", key, self.msg, flush=True)


AUTO = AutoMode()


def set_task(body):
    """The older manual / test input (POST /api/task): item, box, optional place {frame, xyz} given directly."""
    j, err = read_json(body)
    if err:
        return 400, {"error": err}
    place = None
    if j.get("place") is not None:
        pl = j["place"]
        if not isinstance(pl, dict):
            return 400, {"error": "place must be an object {frame, xyz}"}
        place, err = to_pelvis(str(pl.get("frame", "pelvis")), pl.get("xyz") or [])
        if err:
            return 400, {"error": "place: " + err}
    return CONDUCT.post_task(j, place=place or False)


class GripCheck:
    """The Check gripper button: open (hand.py --to 5.0), then close (--to 0.5), the team repo's
    code/real/hand.py as is. Pass: open > 4.5 rad and closed < 1.0 rad. Sends only to rt/dex1/left/cmd."""
    def __init__(self):
        self.state, self.result, self.p, self.t = "idle", "", None, 0

    def start(self):
        if self.state == "running":
            return "Already checking"
        if LOW.get("t_hand") is None or time.time() - LOW["t_hand"] > 2:
            return "Refused: no rt/dex1/left/state (is the gripper server running on PC2?)"
        if EXEC.active() or INIT.active() or INIT.state in ("confirm", "holding"):
            return "Refused: the robot flow is running (Release first)"
        b = busy_others(None)
        if b:
            return "Refused: another sender is running: " + b[0][:80]
        self.state, self.result, self.t = "running", "opening", time.time()
        threading.Thread(target=self._run, daemon=True).start()
        return "Checking the gripper: open, then close"

    def _step(self, q):
        r = subprocess.run([str(PY), "-u", "code/real/hand.py", "--to", str(q), "--side", "left", "--iface", "enP2p1s0"],
                           cwd=str(TEAM), capture_output=True, text=True, timeout=30)
        m = re.search(r"now (-?[\d.]+) rad\s*$", r.stdout.strip())
        time.sleep(0.3)
        now = LOW["hand"] if LOW.get("hand") is not None and time.time() - LOW["t_hand"] < 1 else (float(m.group(1)) if m else None)
        return now, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]

    def _run(self):
        hint = " (the gripper server may have stopped motion: check ~/dex1/server.log on PC2 and restart the server)"
        try:
            o, lo = self._step(5.0)
            if o is None or o < 4.5:
                self.state, self.result = "fail", f"❌ open stopped at {o if o is None else round(o, 2)} rad{hint}"
                return
            self.result = f"open {o:.2f} rad, closing"
            c, lc = self._step(0.5)
            if c is None or c > 1.0:
                self.state, self.result = "fail", f"❌ open {o:.2f} rad, close stopped at {c if c is None else round(c, 2)} rad{hint}"
                return
            self.state, self.result = "ok", f"✅ open {o:.2f} rad, closed {c:.2f} rad"
        except Exception as e:
            self.state, self.result = "fail", "❌ " + repr(e)[:120]
        finally:
            print(time.strftime("%H:%M:%S"), "gripper check:", self.result, flush=True)


INIT = InitFlow()
EXEC = ExecJob()
GRIP = GripCheck()
JOB = PlanJob()


def attempts():
    if not ROOT.exists():
        return []
    return sorted([p for p in ROOT.iterdir() if p.is_dir() and (p / "meta.json").exists()], key=lambda p: p.name)


def current():
    a = attempts()
    if SEL["name"] and (ROOT / SEL["name"]).is_dir():
        return ROOT / SEL["name"]
    return a[-1] if a else None


def signature(d):
    return tuple((f, (d / f).stat().st_mtime_ns) for f in FILES if (d / f).exists())


def read_meta(d):
    for _ in range(3):
        try:
            return json.loads((d / "meta.json").read_text())
        except (ValueError, OSError):
            time.sleep(0.05)
    return {}


def safe_load(d):
    for _ in range(3):
        try:
            return load(d)
        except Exception:
            time.sleep(0.1)
    return load(d)


def stage_table(m):
    """[{key, name, state: done|now|fail|todo, s}] from meta events, time_s, status."""
    ev = m.get("events", [])
    seen = {}
    for i, e in enumerate(ev):
        for key, _, al in STAGES:
            if e["stage"] in al:
                t_end = ev[i + 1]["t"] if i + 1 < len(ev) else None
                s = seen.setdefault(key, {"t0": e["t"], "t1": t_end})
                s["t1"] = t_end
    ts = m.get("time_s", {})
    for key, _, al in STAGES:
        s = sum(v for k, v in ts.items() if k in al)
        if s and key not in seen:
            seen[key] = {"t0": None, "t1": None, "s": s}
        elif s:
            seen[key]["s"] = s
    if m.get("counts", {}).get("masks") is not None:
        seen.setdefault("camera", {}).setdefault("s", None)
        seen.setdefault("sam3", {}).setdefault("s", None)
    if m.get("counts", {}).get("grasps_raw") is not None:
        seen.setdefault("graspgenx", {}).setdefault("s", None)
    if "ik_ok" in m.get("counts", {}) or "ik_checked" in m.get("counts", {}):
        seen.setdefault("ik", {}).setdefault("s", None)
    if m.get("status") in ("ok", "fail") and m.get("fail_stage") in (None, "curobo") and "chosen" in m.get("counts", {}) or m.get("fail_stage") == "curobo":
        seen.setdefault("plan", {}).setdefault("s", None)
    now = m.get("stage")
    fs = m.get("fail_stage")
    fs_key = next((k for k, _, al in STAGES if fs in al or fs == k), fs)
    now_key = next((k for k, _, al in STAGES if now in al), None)
    running = m.get("status") == "running" or (m.get("status") == "ok" and now_key in ("exec", "grip", "lift", "check", "place", "back") and now not in ("released", "cycle done"))
    out = []
    for key, name, _ in STAGES:
        s = seen.get(key)
        if s is None:
            st = "todo"
        elif m.get("status") == "fail" and key == fs_key:
            st = "fail"
        elif running and key == now_key:
            st = "now"
        else:
            st = "done"
        dur = s.get("s") if s else None
        if dur is None and s and s.get("t0"):
            dur = (s["t1"] or (time.time() if st == "now" else s["t0"])) - s["t0"]
        out.append({"key": key, "name": name, "state": st, "s": None if dur is None else round(dur, 1)})
    fi = next((i for i, x in enumerate(out) if x["state"] == "fail"), None)
    if fi is not None:  # nothing after the failed step ran
        for x in out[fi + 1:]:
            x["state"], x["s"] = "todo", None
    if m.get("status") == "fail" and fs_key not in [k for k, _, _ in STAGES]:
        out.append({"key": fs_key, "name": str(fs), "state": "fail", "s": None})
    return out



def reach_yaw(p, m):
    """Waist yaw (rad, relative to the frame's waist) the plan was solved at: plan.npz, else meta, else the exec event."""
    try:
        if "reach_yaw" in getattr(p, "files", p):
            return float(p["reach_yaw"])
    except Exception:
        pass
    v = (m.get("plan") or {}).get("reach_yaw_deg")
    if v is None:
        v = next((e.get("deg") for e in m.get("events", []) if e.get("stage") == "turning waist" and e.get("deg") is not None), None)
    return float(np.radians(v)) if v is not None else 0.0

