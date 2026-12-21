"""Live web viewer for g1replay attempt folders. Read-only: it never talks to the robot.

    cd ~/humanoid-hack-tokyo-3-sorting/logs/g1replay
    nohup ../../.venv/bin/python -u serve_attempts.py > serve.log 2>&1 &
    -> http://<thor>:8070   (page: head image, status, history; the 3D view is viser on :8071, embedded)

It follows the newest folder in attempts/ (or the one picked in the history) and redraws whenever a file in it
changes. The solid robot is the G1 now (rt/lowstate, rt/dex1/left/state, read only); the translucent one is the attempt
(its start pose and the plan, looped). One control: "init pose" runs logs/poses/goto_pose.py with the saved init pose
(both arms, held until "release"); it refuses while another arm_sdk sender runs.
Files: obs.npz -> image and point cloud, masks.npz -> masks, grasps.npz / ik.npz -> grasps by IK result,
plan.npz -> trajectory (looped), live.json -> the arm as it is now (exec_pick --record), meta.json -> status.
"""
import argparse
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attempt_log import load  # noqa: E402
import render_attempt as RA  # noqa: E402

ROOT = HERE / "attempts"
URDF = RA.URDF
FILES = ("meta.json", "obs.npz", "masks.npz", "scene.npz", "grasps.npz", "ik.npz", "plan.npz", "live.json")
STAGES = [("camera", "Camera", ("camera", "observe")), ("sam3", "SAM3", ("sam3",)),
          ("graspgenx", "GraspGenX", ("graspgenx", "graspgenx_load")), ("ik", "IK", ("ik",)),
          ("plan", "Plan", ("plan", "curobo", "curobo_load", "curobo_plan")),
          ("exec", "Execute", ("executing", "init path", "plan start", "open", "approach", "reach")),
          ("grip", "Grasp", ("close",)), ("lift", "Lift", ("lift", "lift (rest)")),
          ("check", "Check", ("checking grasp", "grasp check")), ("hold", "Hold", ("holding",)),
          ("place", "Place", ("turning waist", "waist turn skipped", "opening", "turning back")),
          ("back", "Return", ("returning to init", "returning the same way"))]
SEL = {"name": None}  # None = follow the newest
TEAM = Path.home() / "humanoid-hack-tokyo-3-sorting"
INIT_POSE = TEAM / "code/real/s0b_teleop/poses/saved/init.json"
POSES = HERE / "s0b/code/real/s0b_teleop/poses"   # make_path.py, goto_pose.py (copied unchanged from /tmp/s0btest)
G1PICK = Path.home() / "humanoid-hack-tokyo-3-sorting/logs/g1pick"   # grasp-plan's pipeline; restored here after the 23:00 reboot (was /tmp/g1pick). Not edited here
PY = TEAM / ".venv/bin/python"
PY_TELEOP = TEAM / ".conda-teleop/bin/python"     # make_path needs casadi + pinocchio
SENDERS = "web_teleop.py|teleop_hand_and_arm|hand.py|goto_pose.py|exec_pick.py"
ITEMS = ["ポテトチップス", "プリングルズ", "ミルクキャラメル"]   # chips first: kobakaku 2026-12-19 "chips only for now"   # ik_pick's item names
ITEM_EN = {"プリングルズ": "Pringles", "ポテトチップス": "Potato chips", "ミルクキャラメル": "Milk caramel"}
BOX_DEFAULT = "0.43,0.03,0.24,0.28,0.0,-0.12"   # run_real4.sh
TOKEN_FILE = HERE / "token.txt"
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
    goto_pose.py path_init (speed from the path json, held) -> release. Tools copied unchanged into s0b/ (from /tmp/s0btest)."""
    CHAIN = ["Path", "Confirm", "Moving", "Holding", "Release"]
    IDX = {"making": 0, "confirm": 1, "moving": 2, "holding": 3, "releasing": 4, "returning": 4, "released": 5}

    def __init__(self):
        self.state, self.p, self.log, self.info = "idle", None, [], {}
        self.path = None  # [N, 29]
        self.legs, self.t_eng, self.t_state, self.fail_at, self.reason = [], None, time.time(), None, ""

    def _set(self, st, reason=""):
        self.state, self.t_state = st, time.time()
        if reason:
            self.reason = reason

    def start(self):
        if self.state in ("making", "moving", "holding", "releasing"):
            return "already running: " + self.state
        if EXEC.active():
            return "Refused: Execute is running"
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
        try:
            r = subprocess.run([str(PY_TELEOP), "-u", "make_path.py", "init"],  # make_path's default path (side swing, kobakaku 2026-12-19)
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

    def release(self):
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

    def start(self, item, box, at_init=False, frame=None):
        """at_init: exec_pick --wait-plan holds the arm at init and waits for this plan (the frame is taken there)."""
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
        self.at_init, self.tcp = at_init, None
        self.saved = None
        if frame:   # plan from a recorded frame (no robot needed); never with the robot flow
            if at_init or MODE["move"]:
                return "Refused: a recorded frame is for planning only (Robot moves OFF)"
            f = HERE / "frames" / (Path(frame).name + ("" if frame.endswith(".npz") else ".npz"))
            if not f.exists():
                return "Unknown frame"
            self.saved = f
        self.extra = EXEC.plan_args(avoid=at_init)   # --waist-deg (reach yaws) always, as the cycle plans; --avoid only in the cycle
        self.t0 = time.time()
        self._set("frame")
        threading.Thread(target=self._run, daemon=True).start()
        return "Planning (nothing is sent to the robot)"

    def _set(self, st, reason=""):
        self.state, self.t_state = st, time.time()
        if reason:
            self.reason = reason

    def _run(self):
        ts = time.strftime("%Y%m%d-%H%M%S")
        (HERE / "frames").mkdir(exist_ok=True)
        f = HERE / "frames" / f"web_{ts}"
        try:
            if self.saved is not None:
                self.frame = self.saved
            else:
                r = subprocess.run([str(PY), "-u", str(G1PICK / "grab.py"), str(f)], cwd=str(G1PICK), capture_output=True, text=True, timeout=40)
                if r.returncode or not Path(str(f) + ".npz").exists():
                    return self._set("failed", "Camera: " + ((r.stdout + r.stderr).strip().splitlines() or ["?"])[-1][:120])
                self.frame = Path(str(f) + ".npz")
            self._set("loading")
            self.out = HERE / "plan_out" / ts
            cmd = [str(PY), "-u", "ik_pick.py", "--item", self.item, "--frame", str(self.frame), "--start-pose", str(INIT_POSE),
                   "--record", str(ROOT), "--out", str(HERE / "plan_out" / ts)]
            if self.box:
                cmd += ["--box", self.box]
            cmd += ["--soft"]  # drops only the other chips bags from the collision points (grasp-plan: harmless for every item)
            cmd += ["--grasps", "shape"]   # kobakaku 2026-12-19: every item without GraspGenX (core/shape_grasp.py)
            cmd += self.extra
            (HERE / "plan_out").mkdir(exist_ok=True)
            logf = open(HERE / "plan_out" / f"{ts}.log", "w")
            resident = planner_ready()
            if not resident and planner_up():   # 21:47: busy with another session's plan -> wait for it, do not fail / spawn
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
                self.p = subprocess.Popen(cmd, cwd=str(G1PICK), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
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
                        self.attempt_dir = j.get("attempt_dir") or self.attempt_dir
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
                return EXEC.plan_failed() if self.at_init else None
            SEL["name"] = None
            self.t_done = time.time()
            self._set("done")
            if EXEC.state == "waiting":   # exec_pick holds at init and waits: hand it this plan
                EXEC.send_plan()
        except Exception as e:
            self._set("failed", repr(e)[:160])
            if self.at_init:
                EXEC.plan_failed()

    def active(self):
        return self.state in ("frame", "loading", "planning")


MODE = {"move": False}   # the page's "Robot moves" toggle; off = plan only


class ExecJob:
    """Robot moves ON + Plan: make_path init, then ONE sender (grasp-plan's exec_pick.py --wait-plan): it goes to init and
    holds; when it says "waiting for plan" this page waits for the arm to be still, takes the head frame there, plans
    (--start-pose init) and writes "plan <npz> <attempt>" to its stdin. Then plan start -> open -> approach -> reach -> close
    -> lift -> hold. The frame is taken at init because moving the arm shifts the feet. Enter = release, SIGINT = stop."""
    def __init__(self):
        self.state, self.p, self.reason, self.log, self.t_state, self.cancel = "idle", None, "", [], 0, False
        self.item, self.box, self.sent = None, None, None
        self.avoid, self.sent_tcp, self.placed, self.empty, self.verdict = [], None, 0, 0, ""
        self.sent_attempt, self.last_yaw, self.t_task = None, None, 0.0

    def _follow_task(self):
        """A task POSTed after Plan was pressed switches the cycle's item (the Plan button's choice wins until then)."""
        if TASK.get("item") and TASK["t"] > self.t_task and TASK["item"] != self.item:
            print(time.strftime("%H:%M:%S"), "cycle item ->", TASK["item"], "(task from", TASK.get("source"), ")", flush=True)
            self.item, self.avoid = TASK["item"], []
        self.t_task = max(self.t_task, TASK["t"])

    def plan_args(self, avoid=True):
        a = ["--waist-deg", "-45"]   # non-zero: the plan may turn the waist (reach yaws)
        if self.last_yaw is not None:   # ik_pick remembers it too, but not across a reload of ik_pick.py / the server
            a += ["--yaw-first", f"{self.last_yaw:g}"]
        if avoid and self.avoid:   # grasps that came up empty since the last success
            a += ["--avoid", ";".join(",".join(f"{v:.3f}" for v in x) for x in self.avoid[-10:])]
        return a

    def plan_failed(self):
        """Cycle loop: a failed plan at init is retried from a new frame after a few seconds, until Release."""
        def later():
            time.sleep(3)
            if self.state == "waiting" and not JOB.active() and self.p is not None and self.p.poll() is None:
                self._follow_task()
                r = JOB.start(self.item, self.box, at_init=True)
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

    def ready(self):
        """None if Plan may start the robot flow, else why not (shown on the page)."""
        if not MODE["move"]:
            return "toggle is off"
        if self.state == "waiting":
            return None
        if self.active():
            return "already moving"
        if LOW["q"] is None or time.time() - LOW["t"] > 2:
            return "no rt/lowstate"
        if LOW.get("t_hand") is None or time.time() - LOW["t_hand"] > 2:   # 20:26: the arm ran with no Dex1 service
            return "no Dex1 gripper state (rt/dex1/left/state): is the hand service running?"
        if INIT.state in ("making", "moving", "releasing", "returning"):   # a held init (or a preview) is handed over in _run()
            return "the Init pose button is moving the arm"
        b = busy_others(INIT, fresh=False)   # display only; start() checks again fresh
        if b:
            return "another sender is running: " + b[0][:80]
        return None

    def plan(self, item, box):
        """The Plan button with the toggle on."""
        if self.state == "waiting":   # already at init: plan again from a new frame
            if self.p is None or self.p.poll() is not None:
                return "Refused: exec_pick is not running"
            self.item, self.box = item, box
            return JOB.start(item, box, at_init=True)
        if item not in ITEMS:
            return "Unknown item"
        why = self.ready()
        if not why:
            b = busy_others(INIT)   # the page's own init hold is released in _run()
            why = ("another sender is running: " + b[0][:80]) if b else None
        if why:
            return "Refused: " + why
        self.item, self.box, self.sent = item, box, None
        self.t_task = TASK["t"]   # the button's item wins over tasks that came before the press
        self.log, self.reason, self.cancel = [], "", False
        self.avoid, self.sent_tcp, self.placed, self.empty, self.verdict = [], None, 0, 0, ""
        self._set("path")
        threading.Thread(target=self._run, daemon=True).start()
        return "Moving to init, then planning there"

    def _still(self, tol=0.003, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            q0 = LOW["q"][15:29].copy()
            time.sleep(0.5)
            if np.abs(LOW["q"][15:29] - q0).max() < tol:
                return True
        return False

    def _run(self):
        try:
            if INIT.state == "confirm":   # a path preview waiting for Move: drop it
                INIT.release()
            if INIT.state == "holding":   # kobakaku 2026-12-19 "戻して": hand over the init hold instead of refusing
                self.reason = "releasing the init hold first"
                INIT.release()            # returns the same way, then weight -> 0
                t0 = time.time()
                while INIT.p is not None and INIT.p.poll() is None and time.time() - t0 < 60:
                    time.sleep(0.2)
                if INIT.p is not None and INIT.p.poll() is None:
                    return self._set("failed", "init hold did not release within 60 s")
                if not self._still():     # 20:20: a path made while the arm still settled was 0.35 rad off
                    return self._set("failed", "the arm did not settle within 10 s after the init release")
                self.reason = ""
            if self.cancel:
                return self._set("failed", "cancelled by Release before anything was sent")
            r = subprocess.run([str(PY_TELEOP), "-u", "make_path.py", "init"], cwd=str(POSES), capture_output=True, text=True, timeout=120)
            self.log = (r.stdout + r.stderr).strip().splitlines()[-4:]
            if r.returncode or not re.search(r"\d+ points; worst IK", r.stdout):
                return self._set("failed", "make_path.py failed: " + (self.log[-1] if self.log else "?"))
            pre = exec_path()
            cmd = [str(PY), "-u", "exec_pick.py", "--pre-path", str(pre), "--hold-pose", str(INIT_POSE), "--wait-plan", "--cycle", "--go"]
            if self.cancel:
                return self._set("failed", "cancelled by Release before anything was sent")
            b = busy_others(None)
            if b:
                return self._set("failed", "another sender is running: " + b[0][:80])
            print(time.strftime("%H:%M:%S"), "exec:", " ".join(cmd), flush=True)
            self.p = subprocess.Popen(cmd, cwd=str(G1PICK), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            self._set("moving")
            self._read()
        except Exception as e:
            self._set("failed", repr(e)[:160])

    def _plan_when_still(self):
        """At init: wait until arms and waist move < 0.003 rad over 0.5 s (10 s at most), then frame + plan."""
        t0 = time.time()
        while time.time() - t0 < 10 and self.state == "waiting":
            q0 = LOW["q"][12:29].copy()
            time.sleep(0.5)
            if np.abs(LOW["q"][12:29] - q0).max() < 0.003:
                break
        if self.state != "waiting":
            return
        self._follow_task()
        r = JOB.start(self.item, self.box, at_init=True)
        print(time.strftime("%H:%M:%S"), "plan at init ->", r, flush=True)
        if not r.startswith("Planning"):
            self.reason = r

    def send_plan(self):
        f = self.plan_file()
        if self.state != "waiting" or self.p is None or self.p.poll() is not None:
            return
        if f is None:
            self.reason = "no plan: trying again"
            return self.plan_failed()
        if JOB.basket_none:
            self.reason = "no basket found: the plan has no walls (not sent); trying again"
            return self.plan_failed()
        self.sent_tcp, self.sent_attempt = JOB.tcp, JOB.attempt_dir
        line = "plan " + shlex.quote(str(f)) + ((" " + shlex.quote(str(JOB.attempt_dir))) if JOB.attempt_dir else "")
        print(time.strftime("%H:%M:%S"), "exec <-", line, flush=True)
        self.sent = str(f)
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def _set(self, st, reason=""):
        self.state, self.t_state = st, time.time()
        if reason:
            self.reason = reason

    def _read(self):
        first = True
        for line in self.p.stdout:
            line = line.rstrip()
            self.log = (self.log + [line])[-15:]
            print("exec:", line, flush=True)
            if line.startswith("at init; waiting for plan"):
                self._set("waiting")
                if first:   # the first arrival and after each cycle: plan from a new frame; after a refused plan: try again
                    first = False
                    threading.Thread(target=self._plan_when_still, daemon=True).start()
                else:
                    self.plan_failed()
            elif line.startswith("plan refused"):
                self.reason = line
            elif line.startswith("checking grasp"):
                self._set("checking")
            elif line.startswith("grasp check:"):
                self.verdict = line.split(":", 1)[1].strip()[:60]
                if "empty" in line.split("(")[0] and self.sent_tcp:
                    self.avoid.append(self.sent_tcp)
                elif "held" in line.split("(")[0]:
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
                self._set("moving")
            elif line.startswith("holding"):
                self._set("holding")
            elif line.startswith("opening"):                  # Release while holding: open over the basket (the item drops in)
                self._set("opening")
            elif line.startswith("returning to init"):        # Release while holding: retreat over the basket, gripper closed
                self._set("ret_init")
            elif line.startswith("returning the same way"):   # then --pre-path backwards to where the arms started
                self._set("ret_path")
            elif line.startswith("released"):
                self._set("released")
        code = self.p.wait()
        if self.state != "released":
            self._set("failed", f"exec_pick.py exit {code}: " + (self.log[-1] if self.log else ""))

    def release(self):
        if self.state == "path":   # before exec_pick starts: cancel, nothing has been sent by exec
            self.cancel = True
            return "Cancelled (nothing sent)"
        if self.p is None or self.p.poll() is not None:
            return "Not moving"
        if self.state in ("waiting", "holding"):   # Enter: (holding: over the basket,) back the same way, then weight -> 0
            self.p.stdin.write("\n")
            self.p.stdin.flush()
            self._set("releasing")
            return "Returning, then weight -> 0"
        self.p.send_signal(signal.SIGINT)   # Stop at any other stage (returns included): weight -> 0 where the arm is
        self._set("releasing")
        return "Stopped (weight -> 0 here)"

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
        if "python" not in exe and not re.search(SENDERS, exe):   # 21:39: an ssh "bash -c ps … | grep -E '…goto_pose…'" counted as a sender
            continue
        if "exec_pick.py" in l and "--go" not in l:
            continue  # exec_pick without --go is a dry run
        out.append(l)
    return out


LIVECAM = {"jpg": None, "t": 0, "asked": 0}


def start_livecam(host="192.168.123.164"):
    """Read the head camera directly (real.camera.Camera, teleimager on PC2), ~5 Hz. Read-only."""
    def run():
        sys.path.insert(0, str(TEAM / "code"))
        from real.camera import Camera
        cam = None
        while True:
            try:
                if cam is None:
                    cam = Camera(host)
                if time.time() - LIVECAM["asked"] > 3:   # no page is showing the live image
                    time.sleep(0.3)
                    continue
                rgb = cam.read()[0]
                LIVECAM.update(jpg=cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), t=time.time())
                time.sleep(0.33)
            except Exception as e:
                print("livecam:", repr(e)[:160], flush=True)
                cam = None
                time.sleep(2)
    threading.Thread(target=run, daemon=True).start()


TASK = {"item": None, "box": None, "place": None, "source": "", "t": 0.0}   # from teammates: POST /api/task (TASK_API.md)
TASK_FILE = HERE / "task.json"   # the stored task, also read by exec_pick (grasp-plan) for the place step
ITEM_ALIAS = {"pringles": "プリングルズ", "chips": "ポテトチップス", "potato chips": "ポテトチップス", "caramel": "ミルクキャラメル",
              "milk caramel": "ミルクキャラメル"}
REACH_BOX = ((-0.1, 0.9), (-0.8, 0.8), (-0.6, 0.9))   # pelvis frame x, y, z (m): anything outside is a mistake
R_LINK_OPT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # D435 color optical in d435_link (as check_grasp.py)
_CAM = {}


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


def load_task():
    try:
        TASK.update(json.loads(TASK_FILE.read_text()))
    except Exception:
        pass


def set_task(body):
    """Validate and store a task. Returns (code, dict)."""
    try:
        j = json.loads(body or b"{}")
        assert isinstance(j, dict)
    except Exception:
        return 400, {"error": "body must be a JSON object"}
    it = str(j.get("item", "")).strip()
    item = it if it in ITEMS else ITEM_ALIAS.get(it.lower())
    if item is None:
        return 400, {"error": f"item must be one of {ITEMS} or {sorted(ITEM_ALIAS)}; got {it!r}"}
    box = j.get("box")
    if box is not None and not (isinstance(box, (int, str)) and str(box).strip()):
        return 400, {"error": "box must be a number or a short string"}
    place = None
    if j.get("place") is not None:
        pl = j["place"]
        if not isinstance(pl, dict):
            return 400, {"error": "place must be an object {frame, xyz[, stamp]}"}
        frame = str(pl.get("frame", "pelvis"))
        try:
            xyz = np.array([float(v) for v in pl.get("xyz")], float)
            assert xyz.shape == (3,) and np.all(np.isfinite(xyz))
        except Exception:
            return 400, {"error": "place.xyz must be 3 finite numbers (m)"}
        if frame == "pelvis":
            pv = xyz
        elif frame == "camera":
            try:
                pv = cam_to_pelvis(xyz)
            except Exception as e:
                return 400, {"error": f"camera -> pelvis failed: {e}"}
        else:
            return 400, {"error": "place.frame must be 'pelvis' or 'camera'"}
        for k, (lo, hi) in zip("xyz", REACH_BOX):
            v = pv["xyz".index(k)]
            if not lo <= v <= hi:
                return 400, {"error": f"place {k} = {v:.3f} m (pelvis) is outside {lo}..{hi}: wrong units or frame?"}
        stamp = pl.get("stamp")
        try:
            stamp = None if stamp is None else float(stamp)
        except Exception:
            return 400, {"error": "place.stamp must be unix time (s)"}
        place = {"frame": "pelvis", "xyz": [round(float(v), 4) for v in pv], "stamp": stamp,
                 "given": {"frame": frame, "xyz": xyz.round(4).tolist()}}
    TASK.update({"item": item, "item_en": ITEM_EN.get(item, item), "box": box, "place": place,
                 "source": str(j.get("source", ""))[:60], "t": time.time()})
    tmp = TASK_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(TASK, ensure_ascii=False, indent=1))
    tmp.replace(TASK_FILE)
    return 200, dict(TASK)


class GripCheck:
    """The Check gripper button (kobakaku 2026-12-19): open (hand.py --to 5.0), then close (--to 0.5), the team repo's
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


# ---------------------------------------------------------------- 3D (viser)
class Scene3D:
    def __init__(self, port):
        import viser
        import yourdfpy
        from viser.extras import ViserUrdf
        self.server = viser.ViserServer(host="0.0.0.0", port=port, label="g1replay 3D")
        self.server.scene.set_up_direction("+z")
        urdf = yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=True)
        self.urdf = urdf
        self.live = ViserUrdf(self.server, urdf, root_node_name="/robot_now")
        self.vu = ViserUrdf(self.server, yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=True),
                            root_node_name="/robot_plan", mesh_color_override=(0.3, 0.85, 1.0, 0.35))
        self.names = list(self.vu.get_actuated_joint_names())
        self.q = {n: 0.0 for n in self.names}
        self.qlive = {n: 0.0 for n in self.names}
        self.t_live = 0.0
        self.gui_filtered = self.server.gui.add_checkbox("show filtered grasps", False)
        self.gui_cloud = self.server.gui.add_checkbox("show scene cloud", True)
        self.gui_anim = self.server.gui.add_checkbox("animate plan", True)
        self.gui_ghost = self.server.gui.add_checkbox("show attempt robot (translucent)", True)
        self.gui_ghost.on_update(lambda _: self._ghost_visible())
        self.gui_info = self.server.gui.add_markdown("waiting for an attempt")
        self.gui_filtered.on_update(lambda _: self._draw_grasps())
        self.gui_cloud.on_update(lambda _: self._set_cloud_visible())
        self.sig, self.dir, self.d = None, None, None
        self.traj = None
        self.init_path_id, self.h_init = None, None
        self.handles, self.ghandles, self.h_cloud = [], [], None
        self.lock = threading.Lock()
        self.server.scene.add_frame("/pelvis", axes_length=0.1, axes_radius=0.004)

        @self.server.on_client_connect
        def _(client):  # start beside the robot, looking at the basket in front of its left hand
            client.camera.position = (-0.45, 0.95, 0.55)
            client.camera.look_at = (0.4, 0.05, -0.1)
            client.camera.up_direction = (0.0, 0.0, 1.0)
        threading.Thread(target=self._loop, daemon=True).start()

    def _ghost_visible(self):
        for f in getattr(self.vu, "_meshes", []) or []:
            f.visible = self.gui_ghost.value
        try:
            self.vu.show_visual = self.gui_ghost.value
        except Exception:
            pass

    def update_live(self):
        if LOW["q"] is None or LOW["t"] == self.t_live:
            return
        self.t_live = LOW["t"]
        for n, v in zip(RA.G1_JOINTS, LOW["q"]):
            if n + "_joint" in self.qlive:
                self.qlive[n + "_joint"] = float(v)
        h = LOW["hand"]
        if h is not None and time.time() - LOW["t_hand"] < 2:
            f = RA.Q_CLOSED + (RA.Q_OPEN - RA.Q_CLOSED) * min(1.0, max(0.0, h / 5.4))
            for n in self.qlive:
                if n.startswith("left_dex1_finger"):
                    self.qlive[n] = f
        self.live.update_cfg(np.array([self.qlive[n] for n in self.names]))

    def _cfg(self):
        self.vu.update_cfg(np.array([self.q[n] for n in self.names]))

    def set_joints(self, q29=None, left=None, fingers=None):
        if q29 is not None:
            for n, v in zip(RA.G1_JOINTS, q29):
                if n + "_joint" in self.q:
                    self.q[n + "_joint"] = float(v)
        if left is not None:
            for n, v in zip(RA.LEFT, left):
                self.q[n + "_joint"] = float(v)
        if fingers is not None:
            for n in self.q:
                if "dex1_finger" in n:
                    self.q[n] = fingers
        self._cfg()

    def _tcp(self, left):
        cfg = dict(self.q)
        for n, v in zip(RA.LEFT, left):
            cfg[n + "_joint"] = float(v)
        self.urdf.update_cfg(cfg)
        T = self.urdf.get_transform("left_dex1_base_link", "pelvis")
        return (T @ np.array([0.111, 0, 0, 1]))[:3]

    def _set_cloud_visible(self):
        h = getattr(self, "h_cloud", None)
        if h is not None:
            h.visible = self.gui_cloud.value

    def load(self, d):
        sc = self.server.scene
        self.d = d
        self.cl = RA.classes(d) if "grasps" in d else np.zeros(0, object)
        m = d["meta"]
        if "obs" in d:
            o = d["obs"]
            dep = o["depth"]
            v, u = np.nonzero((dep > 0.1) & (dep < 2.0))
            k = np.random.default_rng(0).choice(len(u), min(40000, len(u)), replace=False)
            v, u = v[k], u[k]
            z = dep[v, u]
            K = o["K"]
            P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
            pts = (o["T_base_cam"] @ P.T).T[:, :3]
            keep = np.linalg.norm(pts[:, :2], axis=1) < 1.3
            self.h_cloud = sc.add_point_cloud("/cloud", pts[keep].astype(np.float32), o["rgb"][v, u][keep], point_size=0.004)
            self.handles.append(self.h_cloud)
            self._set_cloud_visible()
            Tc = o["T_base_cam"]
            self.handles.append(sc.add_line_segments("/camera_axis", np.array([[Tc[:3, 3], Tc[:3, 3] + 0.12 * Tc[:3, 2]]]), (255, 220, 0), thickness=0.006))
            self.set_joints(q29=o["q"], fingers=RA.Q_OPEN)
        if "scene" in d and len(d["scene"]["item_pc"]):
            self.handles += [sc.add_point_cloud("/item", d["scene"]["item_pc"].astype(np.float32), (40, 255, 40), point_size=0.006)]
        if m.get("table_z") is not None:
            self.handles += [sc.add_box("/table_z", color=(80, 130, 255), dimensions=(0.6, 0.9, 0.002), position=(0.45, 0.1, float(m["table_z"])), opacity=0.25)]
        self._draw_grasps()
        # what to animate: the plan, else the arm at the start pose
        self.traj = None
        if "plan" in d:
            p = d["plan"]
            yaw = reach_yaw(p, m)   # the joint paths hold only with the waist turned to reach (grasp-plan, 2026-12-19)
            if yaw and "waist_yaw_joint" in self.q:
                self.q["waist_yaw_joint"] += yaw
                self._cfg()
            segs = [(k, p[k], float(p[f"dt_{k}"]) if f"dt_{k}" in p else float(p.get("dt", 0.05))) for k in ("approach", "reach", "lift") if k in p]
            self.traj = segs
            path = np.array([self._tcp(q) for _, tr, _ in segs for q in tr[:: max(1, len(tr) // 40)]])
            if len(path) > 1:
                self.handles += [sc.add_line_segments("/plan_path", np.stack([path[:-1], path[1:]], 1), (0, 255, 255), thickness=0.004)]
        elif "ik" in d:
            self.set_joints(left=d["ik"]["q0"])
        c = m.get("counts", {})
        self.gui_info.content = (f"**{m.get('name')}**  \n{m.get('target_name')} — {m.get('status')} {m.get('fail_stage') or ''}  \n"
                                 f"grasps {c.get('grasps_raw', '-')} → IK ok {c.get('ik_ok', '-')} → chosen {c.get('chosen', '-')}")

    def _draw_grasps(self):
        for h in self.ghandles:
            h.remove()
        self.ghandles = []
        if self.d is None or "grasps" not in self.d:
            return
        g = self.d["grasps"]
        sc = self.server.scene
        for k in RA.COL:
            idx = [i for i in range(len(self.cl)) if self.cl[i] == k]
            name = f"/grasps/{k}"
            if not idx or (k in ("not_down", "hits_scene") and not self.gui_filtered.value):
                continue
            segs = []
            for i in idx:
                T = g["T"][i]
                p, z, x, h = T[:3, 3], T[:3, 2], T[:3, 0], g["gap"][i] / 2
                b = p - 0.06 * z
                segs += [[p - RA.PRE_BACK * z, b], [b + h * x, b - h * x], [b + h * x, p + h * x], [b - h * x, p - h * x]]
            bgr = RA.COL[k]
            self.ghandles.append(sc.add_line_segments(name, np.array(segs), (bgr[2], bgr[1], bgr[0]), thickness=0.006 if k == "chosen" else 0.002))

    def _loop(self):
        t_anim, last_live, t_chk, d, sig = 0.0, 0.0, 0.0, None, None
        while True:
            if not self.server.get_clients():   # nobody looks at the 3D: do nothing (CPU on Thor is shared with planning)
                time.sleep(0.5)
                self.sig = None
                continue
            try:
                if time.time() - t_chk > 0.5:
                    t_chk = time.time()
                    d = current()
                    sig = signature(d) if d is not None else None
                if d is not None:
                    if sig != self.sig:
                        self.sig = sig
                        with self.lock:
                            for h in self.handles:
                                h.remove()
                            self.handles = []
                            self.h_cloud = None
                            self.load(safe_load(d))
                        t_anim = time.time()
                    self.update_live()
                    live = None
                    if (d / "live.json").exists():
                        try:
                            live = json.loads((d / "live.json").read_text())
                        except ValueError:
                            live = None
                    prev = INIT.path if INIT.state in ("confirm", "moving") else None
                    if (prev is None) != (self.init_path_id is None) or (prev is not None and id(prev) != self.init_path_id):
                        if self.h_init is not None:
                            self.h_init.remove()
                            self.h_init = None
                        self.init_path_id = None if prev is None else id(prev)
                        if prev is not None:
                            pts = np.array([self._tcp(q[15:22]) for q in prev])
                            self.h_init = self.server.scene.add_line_segments("/init_path", np.stack([pts[:-1], pts[1:]], 1), (255, 140, 0), thickness=0.006)
                        else:
                            self.sig = None  # back to the attempt's ghost
                    if prev is not None and len(prev):
                        k = int((time.time() * 6) % (len(prev) + 8))  # ~6 points/s, short pause at the end
                        self.set_joints(q29=prev[min(k, len(prev) - 1)])
                    elif live and time.time() - live["t"] < 3 and live.get("q_left") is not None:
                        if live["t"] != last_live:
                            last_live = live["t"]
                            h = live.get("hand")
                            self.set_joints(left=live["q_left"], fingers=None if h is None else RA.Q_CLOSED + (RA.Q_OPEN - RA.Q_CLOSED) * min(1, h / 5.0))
                    elif self.traj and self.gui_anim.value:
                        total = sum(len(tr) * dt for _, tr, dt in self.traj) + 1.5
                        t = (time.time() - t_anim) % total
                        for k, tr, dt in self.traj:
                            if t < len(tr) * dt:
                                self.set_joints(left=tr[min(len(tr) - 1, int(t / dt))], fingers=RA.Q_CLOSED if k == "lift" else RA.Q_OPEN)
                                break
                            t -= len(tr) * dt
            except Exception:
                traceback.print_exc()
                time.sleep(1)
            time.sleep(0.1)


def pick_chain():
    """The pick chain for the page: from the running plan job, else from the shown attempt folder."""
    names = [n for _, n, _ in STAGES]
    d0 = current()
    live_folder = (JOB.state in ("loading", "planning") and d0 is not None and SEL["name"] is None
                   and time.mktime(time.strptime(d0.name[:15], "%Y%m%d-%H%M%S")) >= JOB.t0 - 1)
    if live_folder:  # ik_pick writes its own stage events (grasp-plan's hook): show those
        pass
    elif JOB.t0 == 0 and SEL["name"] is None:  # nothing started from this page yet: idle
        return [{"name": n, "state": "todo", "note": "", "reason": ""} for n in names], ""
    elif JOB.active() or (JOB.state == "failed" and time.time() - JOB.t_state < 60 and JOB.state):
        el = round(time.time() - JOB.t0, 0)
        st = JOB.state
        out = [{"name": "Camera", "state": "now" if st == "frame" else "fail" if st == "failed" and JOB.frame is None else "done",
                "note": "", "reason": JOB.reason if st == "failed" and JOB.frame is None else ""}]
        for n in names[1:5]:
            if st == "loading":
                out.append({"name": n, "state": "now", "note": "", "reason": ""})
            elif st == "planning":
                out.append({"name": n, "state": "now", "note": "", "reason": ""})
            elif st == "failed" and JOB.frame is not None:
                out.append({"name": n, "state": "fail" if n == "SAM3" else "todo", "note": "", "reason": JOB.reason if n == "SAM3" else ""})
            else:
                out.append({"name": n, "state": "todo", "note": "", "reason": ""})
        out += [{"name": n, "state": "todo", "note": "", "reason": ""} for n in names[5:]]
        for x in out:   # --grasps shape: candidates from the mask and points, GraspGenX not run
            if x["name"] == "GraspGenX":
                x["name"] = "Shape"
        return out, f"Planning {ITEM_EN.get(JOB.item, JOB.item)} ({int(el)} s)" if JOB.active() else ""
    d = d0
    if d is None or (SEL["name"] is None and not live_folder and time.mktime(time.strptime(d.name[:15], "%Y%m%d-%H%M%S")) < JOB.t0 - 1):
        return [{"name": n, "state": "todo", "note": "", "reason": ""} for n in names], ""
    m = read_meta(d)
    c = m.get("counts", {})
    notes = {"sam3": f"{c['masks']} masks" if "masks" in c else "",
             "graspgenx": f"{c['grasps_raw']} grasps" if "grasps_raw" in c else "",
             "ik": f"{c['ik_ok']}/{c.get('ik_checked', c.get('grasps_raw', '?'))} ok" if "ik_ok" in c else "",
             "plan": f"#{c['chosen']}" if "chosen" in c else ""}
    out = []
    for s_ in stage_table(m):
        out.append({"name": s_["name"], "state": s_["state"], "note": "" if s_["state"] == "now" else " ".join(x for x in (notes.get(s_["key"], ""), f"{s_['s']} s" if s_["s"] else "") if x),
                    "reason": m.get("reason", "") if s_["state"] == "fail" else ""})
    gev = [e for e in m.get("events", []) if e.get("stage") == "graspgenx"]
    gm = gev[-1].get("mode") if gev else ("direct" if m.get("counts", {}).get("gen_direct") else None)
    if gm in ("direct", "shape"):
        for x in out:   # GraspGenX not run: chips press-in (direct) or --grasps shape (mask + points)
            if x["name"] == "GraspGenX":
                x["name"] = gm.capitalize()
    for x in out:   # the "plan" event only means the path check started
        if x["name"] == "Plan" and x["state"] == "done" and m.get("status") != "ok":
            x["state"] = "fail" if m.get("status") == "fail" else "now"
            x["reason"] = m.get("reason", "") if x["state"] == "fail" else ""
    run = m.get("status") == "running" and time.time() - (d / "meta.json").stat().st_mtime < 120
    if live_folder:
        return out, f"Planning {ITEM_EN.get(JOB.item, JOB.item)}: {m.get('stage', '')} ({int(time.time() - JOB.t0)} s)"
    return out, (f"Pipeline running: {m.get('stage')}" if run else "")


# ---------------------------------------------------------------- page
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>G1 pick</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#1d1f23;color:#ddd;font:15px -apple-system,Helvetica,sans-serif;height:100vh;display:flex;flex-direction:column}
.bar{display:flex;align-items:center;gap:8px;padding:7px 10px;background:#2a2d33;flex-wrap:wrap}
button,select,input{font-size:15px;padding:6px 11px;border-radius:5px;border:1px solid #555;background:#3a3f48;color:#eee}
button{cursor:pointer}button.go{background:#c55a2a;border-color:#c55a2a;color:#fff;font-weight:600}
button.plan{background:#2a6fc5;border-color:#2a6fc5;color:#fff;font-weight:600}
button:disabled{opacity:.4;cursor:default}
.sep{width:1px;height:28px;background:#555;margin:0 6px}
.chainrow{display:flex;align-items:flex-start;gap:4px;padding:6px 10px;background:#25282d;flex-wrap:wrap}
.chainrow .lab{font-size:15px;color:#aaa;width:90px;padding-top:9px}
.step{display:flex;flex-direction:column;align-items:center;min-width:92px}
.chip{font-size:21px;padding:6px 12px;border-radius:8px;background:#30333a;color:#777;white-space:nowrap}
.chip.done{background:#1f4527;color:#9f9}.chip.now{background:#5a4a12;color:#fe6}.chip.fail{background:#5a1f1f;color:#faa;font-weight:600}
.note{font-size:13px;color:#bbb;margin-top:2px;text-align:center;max-width:230px}
.reason{font-size:13px;color:#f99;margin-top:2px;max-width:340px;text-align:center}
.arrow{font-size:22px;color:#666;padding:7px 2px 0}
.spin{display:inline-block;animation:sp 1s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
#now{padding:6px 12px;font-size:17px;background:#2a2d33}
#main{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:6px;padding:6px;min-height:0}
#head{width:100%;height:100%;object-fit:contain;background:#000;border-radius:4px}
#v3{width:100%;height:100%;border:0;border-radius:4px;background:#fff}
.ok{color:#7e7}.fail{color:#f77}.nowc{color:#fd5}.dim{color:#999}
#confirm{display:none;background:#5a4a12;padding:6px 10px;border-radius:6px}
details{padding:4px 10px 8px;background:#2a2d33}summary{cursor:pointer;color:#aaa}
table{border-collapse:collapse;width:100%}td{padding:2px 6px;border-bottom:1px solid #333;white-space:nowrap}
#htab tr{cursor:pointer}#htab tr:hover{background:#333}#htab tr.sel{background:#3a4250}a{color:#8cf}
</style></head><body>
<div id="task" style="padding:6px 12px;font-size:22px;font-weight:700;background:#2a2f38"></div>
<div class="bar" id="ctls">
  <span class="ctl">Item <select id="item"></select>
  Basket <select id="boxmode" onchange="document.getElementById('box').style.display=this.value==='manual'?'':'none'"><option value="auto">from camera (SAM3)</option><option value="manual">manual (cardboard box etc.)</option></select>
  <input id="box" size="24" style="display:none" title="cx,cy,lx,ly,rim,floor (pelvis frame, m)">
  Image <select id="frame" title="live = take a new head frame; a recorded frame plans without the robot (Robot moves OFF)"><option value="">live camera</option></select>
  <button class="plan" id="bplan" onclick="plan()">Plan</button></span>
 <span class="sep ctl"></span>
 <span class="ctl"><label style="cursor:pointer;font-weight:600"><input type="checkbox" id="mv" onchange="mode()" style="transform:scale(1.4);margin-right:6px">Robot moves</label>
  <span id="bexec" style="display:none;font-weight:600"></span>
  <span id="bverd" style="display:none"><button onclick="call('/api/exec?do=held')">Held</button> <button onclick="call('/api/exec?do=empty')">Empty</button></span>
  <span id="bcount" class="dim"></span>
  <a id="hcl" href="/hand_check.png" target="_blank" style="display:none"><img id="hc" style="height:90px;vertical-align:middle;border:2px solid #888" title="gripper check (click: full size)"></a></span>
 <span class="sep ctl"></span>
 <span class="ctl"><button class="go" id="binit" onclick="initf('start')">Init pose</button>
  <span id="confirm"><span id="cinfo" class="dim" style="font-size:12px"></span> <button class="go" onclick="if(confirm('Move both arms to the init pose and hold (about 10 s), along the orange line in 3D. OK?'))initf('confirm')">Move</button></span>
  <button id="brel" onclick="initf('release')">Release</button>
  <button id="bgrip" onclick="if(confirm('Check gripper: the left gripper opens, then closes (about 8 s). Keep hands away from the fingers. OK?'))call('/api/exec?do=grip')">Check gripper</button>
  <span id="grip" style="font-size:13px"></span></span>
 <span id="atinit" title="both arms vs init.json (max joint error)"></span>
 <span style="flex:1"></span><span id="msg" class="nowc"></span><span id="low" class="dim"></span>
</div>
<div class="chainrow"><span class="lab"><span id="pname" class="dim"></span></span><div id="pchain" style="display:flex;flex-wrap:wrap;gap:2px"></div></div>
<div id="warn" style="display:none;padding:6px 12px;background:#6a2a10;color:#fc8;font-size:18px;font-weight:600"></div>
<div id="now"></div>
<div id="main"><img id="head" src=""><iframe id="v3"></iframe></div>
<details><summary>History <span id="follow" class="dim"></span> · <a id="v3link" target="_blank">open 3D in a new tab</a></summary><table id="htab"></table></details>
<script>
const V3=location.protocol+'//'+location.hostname+':__V3PORT__/';
document.getElementById('v3').src=V3; document.getElementById('v3link').href=V3;
let T=new URLSearchParams(location.search).get('t')||'';
if(T) localStorage.setItem('g1t',T); else T=localStorage.getItem('g1t')||'';
let ver='', inited=false;
function esc(s){return String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
async function call(u){const r=await (await fetch(u+(u.includes('?')?'&':'?')+'t='+encodeURIComponent(T))).json();document.getElementById('msg').textContent=r.result;setTimeout(()=>document.getElementById('msg').textContent='',4000);tick();}
function plan(){const m=document.getElementById('boxmode').value;call('/api/plan?item='+encodeURIComponent(document.getElementById('item').value)+'&box='+encodeURIComponent(m==='auto'?'auto':document.getElementById('box').value)+'&frame='+encodeURIComponent(document.getElementById('frame').value));}
function initf(a){ if(a==='release' && window._exec && ['path','moving','waiting','holding','releasing','checking','turning','opening','ret_init','ret_path'].includes(window._exec)) return call('/api/exec?do=release'); call('/api/init?do='+a);}
function mode(){const m=document.getElementById('mv');
 if(m.checked && !confirm('Robot moves ON: Plan starts a loop. The arms go to the init pose, then from a new head frame the waist may turn to reach and the left arm grasps, lifts, checks the gripper, THE WAIST TURNS clockwise (up to 45 deg before the grasp to reach, then 90 deg to place), the gripper opens, the waist turns back, and the arm returns to init. Then the next grasp, until Release. Stand clear of the arms and the waist. OK?')){m.checked=false;return;}
 call('/api/mode?move='+(m.checked?1:0));}
async function sel(n){await fetch('/api/select?a='+encodeURIComponent(n));tick();}
function chain(id,steps){
 const mk={done:'✅',now:'<span class="spin">⏳</span>',fail:'❌',todo:''};
 document.getElementById(id).innerHTML=steps.map((s,i)=>(i?'<span class="arrow">→</span>':'')+'<div class="step"><span class="chip '+s.state+'">'+(mk[s.state]?mk[s.state]+' ':'')+esc(s.name)+'</span>'+(s.note?'<span class="note">'+esc(s.note)+'</span>':'')+(s.reason?'<span class="reason">'+esc(s.reason)+'</span>':'')+'</div>').join('');
}
async function tick(){
 try{
 const r=await (await fetch('/api/state?t='+encodeURIComponent(T))).json(); const m=r.meta||{}, C=r.ctl||{};
 {const K=C.task||{}, e=document.getElementById('task');
  if(!K.item){e.innerHTML='<span class="dim" style="font-size:15px;font-weight:400">no task yet (POST /api/task)</span>';}
  else{const P=K.place, a=K.age==null?'':Math.round(K.age)+' s ago';
   e.innerHTML=esc(K.item)+(K.box!=null?' → 箱 '+esc(K.box):'')+' <span style="font-size:14px;font-weight:400">'+(P?'place ['+P.xyz.map(v=>v.toFixed(2)).join(', ')+'] m (pelvis'+(P.given&&P.given.frame==='camera'?', from camera':'')+')':'<span class="fail">no place target</span>')+' · '+esc(K.source||'?')+' · '+a+'</span>';
   const s=document.getElementById('item'); if(s.options.length && window._taskT!==K.t){window._taskT=K.t; s.value=K.item;}}}
 if(!inited){inited=true;
  document.getElementById('item').innerHTML=C.items.map(x=>'<option value="'+esc(x[0])+'">'+esc(x[1])+'</option>').join('');
  document.getElementById('box').value=C.box_default;
  document.getElementById('frame').innerHTML+=(C.frames||[]).map(x=>'<option value="'+esc(x)+'">'+esc(x)+'</option>').join('');
}
 {document.getElementById('cinfo').title='';const v=!C.shown?'live':C.head_v;
  if(v!==ver){ver=v;if(v!=='live')document.getElementById('head').src='/head.jpg?v='+encodeURIComponent(v);}
  if(v==='live')document.getElementById('head').src='/live.jpg?'+Date.now();}
 chain('pchain',C.pick_chain||[]);
 {const w=document.getElementById('warn'); w.textContent=C.warn||''; w.style.display=C.warn?'':'none';}
 document.getElementById('pname').textContent=C.shown?(m.target_name||''):'';
 document.getElementById('now').innerHTML=(C.others||[]).map(o=>'<span class="fail">⚠ '+esc(o.split(' ').slice(1).join(' ').slice(0,70))+'</span>').join(' ');
 document.getElementById('now').style.display=(C.others||[]).length?'':'none';
 const busyJob=['frame','loading','planning'].includes(C.job), ist=C.init;
 const exa=['path','moving','holding','releasing','checking','turning','opening','ret_init','ret_path'].includes(C.exec);   // waiting at init: Plan stays on
 document.getElementById('bplan').disabled=busyJob||exa;
 document.getElementById('binit').disabled=['making','confirm','moving','holding','releasing','returning'].includes(ist)||exa||C.exec==='waiting';
 document.getElementById('confirm').style.display=ist==='confirm'?'inline':'none';
 const I=C.init_info||{}; document.getElementById('cinfo').textContent=I.points? I.points+' pts · '+I.max_step_rad+' rad':'';
 window._exec=C.exec; const ex=C.exec;
 const mv=document.getElementById('mv'); if(document.activeElement!==mv) mv.checked=!!C.move;
 document.body.style.boxShadow=C.move?'inset 0 0 0 4px #c55a2a':'';
 {const G=C.grip||{}, g=document.getElementById('grip'); g.innerHTML=G.state==='running'?'<span class="spin">⏳</span> '+esc(G.result):(G.state!=='idle'&&G.age<600)?'<span class="'+(G.state==='ok'?'ok':'fail')+'">'+esc(G.result)+'</span>':'';
  document.getElementById('bgrip').disabled=G.state==='running'||exa||['making','confirm','moving','holding','releasing','returning'].includes(ist)||C.exec==='waiting';}
 document.getElementById('bverd').style.display=ex==='checking'?'':'none';
 {const Y=C.cycle||{}, hv=Y.check_v||0, hc=document.getElementById('hc'); document.getElementById('hcl').style.display=hv?'':'none';
  if(hv && hc.dataset.v!=String(hv)){hc.dataset.v=String(hv); hc.src='/hand_check.png?v='+hv;}
  hc.style.borderColor=/held/.test(Y.verdict||'')?'#2a2':/empty/.test(Y.verdict||'')?'#c33':'#888';}
 {const Y=C.cycle||{}; document.getElementById('bcount').textContent=(Y.placed||Y.empty)?('placed '+Y.placed+' · empty '+Y.empty+(Y.verdict?' · last: '+Y.verdict:'')):'';}
 const be=document.getElementById('bexec'); be.style.display=(C.move||ex!=='idle')?'':'none';
 be.innerHTML= ex==='checking'?'<span class="spin">⏳</span> checking grasp': ex==='turning'?'<span class="spin">⏳</span> turning waist': ex==='opening'?'<span class="spin">⏳</span> opening': ex==='ret_init'?'<span class="spin">⏳</span> returning to init': ex==='ret_path'?'<span class="spin">⏳</span> returning': ex==='path'?'<span class="spin">⏳</span> '+esc(C.exec_reason||'making path'):ex==='waiting'?(C.job==='frame'||C.job==='loading'||C.job==='planning'?'<span class="spin">⏳</span> at init: planning':'at init: planning again soon (<b>Release</b> to stop)'+(C.exec_reason?' <span class="fail" title="'+esc(C.exec_reason)+'">❌ '+esc(C.exec_reason.slice(0,70))+'</span>':'')): ex==='moving'?'<span class="spin">⏳</span> moving': ex==='holding'?'<span class="ok">holding object</span>': ex==='releasing'?'releasing': ex==='failed'?'<span class="fail" title="'+esc(C.exec_reason)+'">❌ '+esc((C.exec_reason||'').slice(0,60))+'</span>':'';
 document.getElementById('brel').textContent= ist==='confirm'?'Cancel': (ist==='moving'||ist==='returning'||['moving','path','checking','turning','opening','ret_init','ret_path','releasing'].includes(ex))?'Stop':'Release';
 document.getElementById('brel').style.background= (['moving','holding','returning'].includes(ist)||['moving','waiting','holding','checking','turning','opening','ret_init','ret_path','path'].includes(ex))?'#c33':'';
 document.getElementById('binit').innerHTML= ist==='making'?'<span class="spin">⏳</span> Init pose': ist==='moving'?'<span class="spin">⏳</span> Moving': ist==='holding'?'Holding': ist==='returning'?'<span class="spin">⏳</span> Returning':'Init pose';
 document.getElementById('bplan').innerHTML= busyJob?'<span class="spin">⏳</span>':'Plan';
 {const a=C.at_init, e=document.getElementById('atinit');
  e.innerHTML= a==null ? '' : a<=0.05 ? '<span class="ok" style="font-size:18px">✅ at init</span>' : '<span class="dim">not at init ('+a.toFixed(2)+' rad)</span>';}
 const L=r.low||{};
 document.getElementById('low').innerHTML= L.age==null ? ' <span class="fail">no lowstate</span>' : (L.age<2?' robot connected':' <span class="fail">lowstate '+L.age+' s old</span>')+' · left hand '+(L.hand==null?'-':L.hand.toFixed(1)+' rad');
 document.getElementById('follow').textContent= r.follow ? '(latest)' : '(past run)';
 document.getElementById('htab').innerHTML=(r.follow?'':'<tr onclick="sel(\'latest\')"><td colspan=5><a>back to latest</a></td></tr>')+r.list.map(a=>'<tr class="'+(a.name===r.current?'sel':'')+'" onclick="sel(\''+a.name+'\')"><td>'+esc(a.name)+'</td><td>'+esc(a.target)+'</td><td class="'+(a.status==='ok'?'ok':a.status==='fail'?'fail':'nowc')+'">'+esc(a.status)+' '+esc(a.fail_stage||'')+'</td><td>'+esc((a.reason||'').slice(0,80))+'</td><td><a href="/files/'+a.name+'/" onclick="event.stopPropagation()">folder</a>'+(a.video?' <a href="/files/'+a.name+'/attempt.mp4" onclick="event.stopPropagation()">video</a>':'')+'</td></tr>').join('');
 }catch(e){console.log(e)}
}
setInterval(tick,500);tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _same_origin(self):
        """Control calls must come from a page served here (Origin/Referer host = this server)."""
        host = self.headers.get("Host", "")
        ref = self.headers.get("Origin") or self.headers.get("Referer") or ""
        return urlparse(ref).netloc == host

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/task":
            return self._send(404, b"{}", "application/json")
        code, out = set_task(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)))
        print(time.strftime("%H:%M:%S"), "/api/task", code, json.dumps(out, ensure_ascii=False)[:200], "from", self.client_address[0], flush=True)
        return self._send(code, json.dumps(out, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        try:
            if u.path == "/":
                return self._send(200, PAGE.replace("__V3PORT__", str(ARGS.v3_port)).encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._send(200, json.dumps(state(qs.get("t", [""])[0] == TOKEN), default=str).encode(), "application/json")
            if u.path in ("/api/init", "/api/plan", "/api/exec", "/api/mode"):
                if not self._same_origin():  # only from a page served here (kobakaku 2026-12-19: no token)
                    return self._send(403, json.dumps({"result": "use the page on this server"}).encode(), "application/json")
                if u.path == "/api/mode":
                    if EXEC.active() and qs.get("move", ["0"])[0] != "1":
                        r = "Refused: Execute is running (Release first)"
                    else:
                        MODE["move"] = qs.get("move", ["0"])[0] == "1"
                        r = "Robot moves: " + ("ON" if MODE["move"] else "OFF")
                elif u.path == "/api/exec":
                    act = qs.get("do", [""])[0]
                    r = EXEC.release() if act == "release" else EXEC.verdict_override(act) if act in ("held", "empty") else GRIP.start() if act == "grip" else "?"
                elif u.path == "/api/plan":
                    box = qs.get("box", [""])[0].strip()
                    item, box = qs.get("item", [""])[0], (None if box in ("", "auto") else box)
                    fr = qs.get("frame", [""])[0].strip()
                    r = EXEC.plan(item, box) if MODE["move"] and not fr else JOB.start(item, box, frame=fr or None)
                else:
                    act = qs.get("do", [""])[0]
                    r = INIT.start() if act == "start" else INIT.confirm() if act == "confirm" else INIT.release() if act == "release" else "?"
                print(time.strftime("%H:%M:%S"), u.path, dict((k, v[0]) for k, v in qs.items() if k != "t"), "->", r, "from", self.client_address[0], flush=True)
                return self._send(200, json.dumps({"result": r}).encode(), "application/json")
            if u.path == "/api/select":
                a = qs.get("a", ["latest"])[0]
                SEL["name"] = None if a == "latest" else Path(a).name
                return self._send(200, b"{}", "application/json")
            if u.path == "/live.jpg":
                LIVECAM["asked"] = time.time()
                for _ in range(20):   # first request after idle: wait for a fresh frame
                    if LIVECAM["jpg"] is not None and time.time() - LIVECAM["t"] < 5:
                        break
                    time.sleep(0.1)
                if LIVECAM["jpg"] is None or time.time() - LIVECAM["t"] > 5:
                    return self._send(503, b"no camera", "text/plain")
                return self._send(200, LIVECAM["jpg"], "image/jpeg")
            if u.path == "/head.jpg":
                return self._send(200, head_jpg(), "image/jpeg")
            if u.path == "/api/task":
                return self._send(200, json.dumps(TASK, ensure_ascii=False).encode(), "application/json")
            if u.path == "/hand_check.png":   # exec_pick's gripper check picture of the last sent plan (hand_check.py)
                f = hand_check_file()
                if f is None:
                    return self._send(404, b"no check yet", "text/plain")
                return self._send(200, f.read_bytes(), "image/png")
            if u.path == "/render":
                d = ROOT / Path(qs.get("a", [""])[0]).name
                if d.is_dir():
                    subprocess.Popen([sys.executable, str(HERE / "render_attempt.py"), str(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     env={**os.environ, "MUJOCO_GL": "egl"})
                return self._send(200, b"{}", "application/json")
            if u.path.startswith("/files/"):
                rel = Path(unquote(u.path[len("/files/"):]))
                p = (ROOT / rel).resolve()
                if ROOT.resolve() not in p.parents and p != ROOT.resolve():
                    return self._send(403, b"no", "text/plain")
                if p.is_dir():
                    items = "".join(f'<li><a href="{f.name}">{f.name}</a> {f.stat().st_size // 1024} kB</li>' for f in sorted(p.iterdir()) if not f.name.startswith("."))
                    return self._send(200, f"<html><body><h3>{rel}</h3><ul>{items}</ul></body></html>".encode(), "text/html; charset=utf-8")
                if p.is_file():
                    ct = {".mp4": "video/mp4", ".png": "image/png", ".gif": "image/gif", ".json": "application/json"}.get(p.suffix, "application/octet-stream")
                    return self._send(200, p.read_bytes(), ct)
            self._send(404, b"not found", "text/plain")
        except BrokenPipeError:
            pass
        except Exception:
            traceback.print_exc()
            self._send(500, traceback.format_exc().encode(), "text/plain")


_HEAD = {"sig": None, "jpg": b""}


def show_result():
    """Head image: the plan's picture while planning / executing and for 60 s after; otherwise the live camera."""
    if SEL["name"] is not None or JOB.active() or EXEC.active():
        return True
    return JOB.state in ("done", "failed") and time.time() - JOB.t_state < 60


def job_folder():
    """The attempt folder of the plan started from this page (ik_pick opens it at the start and fills it stage by stage)."""
    d = current()
    if d is None or SEL["name"] is not None or JOB.t0 == 0:
        return None
    return d if time.mktime(time.strptime(d.name[:15], "%Y%m%d-%H%M%S")) >= JOB.t0 - 1 else None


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


def hand_check_file():
    d = EXEC.sent_attempt
    f = Path(d) / "hand_check.png" if d else None
    return f if f is not None and f.exists() else None


def head_version():
    jf = job_folder()
    if JOB.active() and (jf is None or not (jf / "obs.npz").exists()):
        return "job" + str(JOB.frame)
    d = current()
    return "" if d is None else d.name + str(signature(d))


def head_jpg():
    jf = job_folder()
    if JOB.active() and JOB.frame is not None and JOB.frame.exists() and (jf is None or not (jf / "obs.npz").exists()):
        key = ("job", str(JOB.frame))
        if _HEAD["sig"] != key:
            img = cv2.cvtColor(np.load(JOB.frame)["rgb"], cv2.COLOR_RGB2BGR)
            cv2.putText(img, "planning...", (10, 30), 0, 0.9, (0, 220, 255), 2)
            _HEAD.update(sig=key, jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        return _HEAD["jpg"]
    d = current()
    if d is None:
        return cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
    sig = (d.name, signature(d))
    if sig != _HEAD["sig"]:
        dd = safe_load(d)
        if "obs" in dd:
            img = RA.head_panel(dd, RA.classes(dd) if "grasps" in dd else np.zeros(0, object))
        else:
            img = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(img, "waiting for the camera frame", (150, 240), 0, 0.8, (200, 200, 200), 2)
        hhmmss = f"{d.name[9:11]}:{d.name[11:13]}:{d.name[13:15]}"
        cv2.putText(img, "frame " + hhmmss, (img.shape[1] - 200, 28), 0, 0.75, (0, 0, 0), 4)
        cv2.putText(img, "frame " + hhmmss, (img.shape[1] - 200, 28), 0, 0.75, (255, 255, 255), 2)
        _HEAD.update(sig=sig, jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
    return _HEAD["jpg"]


def state(token_ok=False):
    d = current()
    lst = []
    for p in reversed(attempts()):
        m = read_meta(p)
        lst.append({"name": p.name, "target": m.get("target_name"), "status": m.get("status"), "stage": m.get("stage"),
                    "fail_stage": m.get("fail_stage"), "reason": m.get("reason"), "video": (p / "attempt.mp4").exists()})
    low = {"age": None if LOW["q"] is None else round(time.time() - LOW["t"], 1), "hand": LOW["hand"],
           "waist": None if LOW["q"] is None else np.round(LOW["q"][12:15], 3).tolist()}
    others = busy_others(INIT, fresh=False)
    at_init = None
    if LOW["q"] is not None and time.time() - LOW["t"] < 2:
        try:
            qi = np.array(json.loads(INIT_POSE.read_text())["q"])
            at_init = float(np.abs(LOW["q"][15:29] - qi[15:29]).max())  # both arms, rad
        except Exception:
            pass
    pc, pnow = pick_chain()
    now = [x for x in (pnow, ({"making": "Init: making the path", "confirm": "Init: waiting for confirm (orange line in 3D)",
                                "moving": f"Init: moving leg {INIT.progress()}", "holding": "Init: holding (Release to let go)",
                                "releasing": "Releasing", "returning": "Init: returning the same way"}.get(INIT.state, ""))) if x]
    now += ["Other sender: " + o.split(" ", 1)[-1][:70] for o in others]
    ctl = {"init": INIT.state, "init_info": INIT.info, "init_log": INIT.log[-4:], "job": JOB.state, "job_reason": JOB.reason,
           "pick_chain": pc, "init_chain": INIT.chain(), "now": now or ["idle"], "items": [[x, ITEM_EN[x]] for x in ITEMS], "box_default": BOX_DEFAULT,
           "others": others, "at_init": at_init, "move": MODE["move"], "exec": EXEC.state, "exec_ready": EXEC.ready(),
           "frames": [f.stem for f in sorted((HERE / "frames").glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)[:30]],
           "task": dict(TASK, age=(time.time() - TASK["t"]) if TASK["t"] else None),
           "grip": {"state": GRIP.state, "result": GRIP.result, "age": time.time() - GRIP.t},
           "cycle": {"placed": EXEC.placed, "empty": EXEC.empty, "verdict": EXEC.verdict,
                     "check_v": (lambda f: f.stat().st_mtime if f else 0)(hand_check_file())},
           "exec_reason": EXEC.reason, "head_v": head_version(), "shown": show_result(), "warn": "⚠ no basket found: planned without walls (will not move)" if JOB.basket_none and JOB.state == "done" else ""}
    if d is None:
        return {"token_ok": token_ok, "low": low, "ctl": ctl, "list": lst, "meta": {}, "stages": [], "version": "", "current": None, "follow": SEL["name"] is None}
    m = read_meta(d)
    age = int(time.time() - (d / "meta.json").stat().st_mtime)
    return {"token_ok": token_ok, "low": low, "ctl": ctl, "list": lst, "meta": m, "stages": stage_table(m), "current": d.name, "follow": SEL["name"] is None,
            "version": d.name + str(signature(d)), "age": age, "stale": m.get("status") == "running" and age > 120}


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8070)
    ap.add_argument("--v3-port", type=int, default=8071)
    ap.add_argument("--iface", default="enP2p1s0")
    ARGS = ap.parse_args()
    global TOKEN
    if not TOKEN_FILE.exists():
        TOKEN_FILE.write_text(secrets.token_urlsafe(6))
        TOKEN_FILE.chmod(0o600)
    TOKEN = TOKEN_FILE.read_text().strip()
    start_lowstate(ARGS.iface)
    load_task()
    start_livecam()
    Scene3D(ARGS.v3_port)
    srv = ThreadingHTTPServer(("0.0.0.0", ARGS.port), H)
    print(f"g1replay viewer on :{ARGS.port} (3D on :{ARGS.v3_port}), watching {ROOT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
