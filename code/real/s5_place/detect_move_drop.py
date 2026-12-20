"""Standalone drop test: the G1 faces the boxes with an item in the LEFT Dex1-1. Read the box markers, walk so the
gripper is over the target box opening, open, walk back.

  python code/real/s5_place/detect_move_drop.py --box 4         # dry run: camera + joints -> plan; sends nothing
  python code/real/s5_place/detect_move_drop.py --box 4 --go    # sends (gantry, a person at the e-stop, FSM 501)

--go sequence (Enter at each prompt goes on; "q" + Enter or Ctrl-C stops):
  1. weight 0 -> 1 holding the measured arms; arms down -> init along --pre-path (skipped if already at init)
  2. load: gripper opens to --open-to; Enter closes it on the item (--no-load: keep the gripper as it is)
  3. markers in --frames head frames -> target opening (pelvis frame); hand position from the measured joints
  4. side step + forward step (LocoClient) so the point between the pads is over the opening; arm and waist held
  5. markers again (logged only), gripper opens, wait
  6. walk back the same steps (--no-return: stay), then init -> arms down along --pre-path, weight 1 -> 0
Ctrl-C: walking stops, weight 1 -> 0 where the arm is.
"""
import argparse
import json
import signal
import threading
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import hand_view as hv  # noqa: E402
from real import walk as real_walk  # noqa: E402
from real.s2b_find_boxes import boxes_in_view as BV  # noqa: E402

HERE = Path(__file__).resolve().parent
SAVED = HERE.parent / "s0b_teleop" / "poses" / "saved"
LEFT = slice(0, 7)
HAND_CLOSED, HAND_MAX = 0.0, 5.4
PERIOD = 0.02
SIDE_SPEED_MAX, FWD_SPEED_MAX = 0.20, 0.20
SENDERS = "web_teleop.py|teleop_hand_and_arm|hand.py|goto_pose.py|exec_pick.py.*--go"


class Quit(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box", type=int, required=True, help="target box 1..6")
    ap.add_argument("--go", action="store_true", help="send to the robot (else dry run)")
    ap.add_argument("--pre-path", default=str(SAVED / "path_init.json"), help="arms down -> init path")
    ap.add_argument("--path-speed", type=float, default=0.6, help="along --pre-path, largest joint [rad/s]")
    ap.add_argument("--start-tol", type=float, default=0.15, help="arm must be this close to either end of --pre-path [rad]")
    ap.add_argument("--open-to", type=float, default=4.6, help="gripper angle for loading the item [rad]")
    ap.add_argument("--no-load", action="store_true", help="skip the load step")
    ap.add_argument("--frames", type=int, default=3, help="head frames to read markers from")
    ap.add_argument("--side-speed", type=float, default=0.10, help="[m/s]")
    ap.add_argument("--fwd-speed", type=float, default=0.10, help="[m/s]")
    ap.add_argument("--settle", type=float, default=1.5, help="hold still after each walk [s]")
    ap.add_argument("--drop-clear", type=float, default=0.12, help="pads centre must be this far above the rim [m]")
    ap.add_argument("--max-side", type=float, default=0.45, help="[m]")
    ap.add_argument("--max-fwd", type=float, default=0.15, help="[m]")
    ap.add_argument("--box-offset", default="0,0,-0.08", help="opening from the marker centre, marker frame x,y,z [m]")
    ap.add_argument("--rim-dz", type=float, default=-0.0415, help="rim height from the offset point, pelvis z [m]")
    ap.add_argument("--no-return", action="store_true", help="do not walk back after the drop")
    ap.add_argument("--out", default=str(HERE / "out" / "drop_test"), help="frames and pictures go here")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    if not 1 <= a.box <= BV.BOX_COUNT:
        sys.exit(f"--box is 1..{BV.BOX_COUNT}")
    if not (0 < a.side_speed <= SIDE_SPEED_MAX and 0 < a.fwd_speed <= FWD_SPEED_MAX):
        sys.exit(f"--side-speed and --fwd-speed are 0..{SIDE_SPEED_MAX} m/s")
    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def say(*t):
        line = " ".join(str(x) for x in t)
        print(line, flush=True)
        log_f.write(time.strftime("%H:%M:%S ") + line + "\n"); log_f.flush()

    busy = subprocess.run(["pgrep", "-af", SENDERS], capture_output=True, text=True).stdout.strip()
    if a.go and busy:
        sys.exit("other senders are running:\n  " + busy.replace("\n", "\n  ") + "\nnot sending")

    from real.arm_sdk import ARM_IDS, ArmSdkSender
    from real.camera import Camera
    s = ArmSdkSender(iface=a.iface, ramp_time=2.0, hand_side="left")
    if not s.wait_state(3.0):
        sys.exit("no rt/lowstate")
    time.sleep(0.3)
    cam = Camera()
    off = [float(v) for v in a.box_offset.split(",")]
    offsets = {k: {"offset": off, "rim_dz": a.rim_dz} for k in range(1, BV.BOX_COUNT + 1)}
    from real.s2b_find_boxes.marker_pose import MarkerPoser, draw
    poser = MarkerPoser()

    def q29():
        return s.measured_q(list(range(29)))

    def hand_tcp():
        q = q29()
        T = hv.gripper_base(q_left=q[15:22], qw=q[12:15])
        return T[:3, 3] + hv.TCP_X * T[:3, 0]

    def look(tag, tick=None):
        """Markers in a.frames head frames -> (best box entries, target opening or None, why)."""
        import cv2
        best, n = {}, 0
        t_end = time.monotonic() + 6.0
        while n < a.frames and time.monotonic() < t_end:
            rgb, depth, K, _ = cam.read()
            q = q29()
            poses = poser.detect(rgb, K, depth)
            for k, b in BV.boxes_from(poses, q, offsets).items():
                old = best.get(k)
                if old is None or (b["ok"], -b["err"]) > (old["ok"], -old["err"]):
                    best[k] = b
            n += 1
            if n == a.frames:
                img = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), poses, np.asarray(K, np.float64))
                cv2.imwrite(str(out / f"{tag}.jpg"), img)
                np.savez_compressed(out / f"{tag}.npz", rgb=rgb, depth=depth, K=K, q=q)
            if tick:
                tick()
        for k in sorted(best):
            b = best[k]
            say(f"  box {k}: opening {b['xyz']}, err {b['err']} px, ambiguity {b['ambiguity']}" + ("" if b["ok"] else "  NOT TRUSTED"))
        if a.box in best and best[a.box]["ok"]:
            return best, np.array(best[a.box]["xyz"]), f"box {a.box} seen"
        xyz, why = BV.predict(best, a.box)
        return best, (None if xyz is None else np.asarray(xyz, float)), f"box {a.box} not seen: {why}"

    def plan_step(xyz):
        tcp = hand_tcp()
        dx, dy, above = float(xyz[0] - tcp[0]), float(xyz[1] - tcp[1]), float(tcp[2] - xyz[2])
        say(f"plan: opening {np.round(xyz, 3).tolist()}, pads centre {np.round(tcp, 3).tolist()} -> "
            f"side {dy:+.3f} m, forward {dx:+.3f} m, pads {above:.3f} m above the rim")
        why = (f"pads only {above:.2f} m above the rim (needs {a.drop_clear:.2f})" if above < a.drop_clear else
               f"side {dy:+.2f} m is past {a.max_side:.2f}" if abs(dy) > a.max_side else
               f"forward {dx:+.2f} m is past {a.max_fwd:.2f}" if abs(dx) > a.max_fwd else None)
        return dx, dy, why

    if not a.go:
        q = q29()
        say(f"dry run, nothing sent. waist {np.round(q[12:15], 3).tolist()}, left arm {np.round(q[15:22], 3).tolist()}, "
            f"gripper {s.measured_hand()}")
        _, xyz, why = look("dry")
        say(why)
        if xyz is not None:
            _, _, bad = plan_step(xyz)
            say("would refuse: " + bad if bad else "would walk and drop")
        say(f"pictures: {out}")
        return

    # ---------------- --go
    d = json.load(open(a.pre_path))
    pre = np.array(d["path"], float)[:, 15:29]
    if d.get("arms", "left") == "left":
        pre[:, 7:] = np.nan
    cur = s.measured_q(ARM_IDS)
    sel0, sel1 = ~np.isnan(pre[0]), ~np.isnan(pre[-1])
    e_down = float(np.abs(cur[sel0] - pre[0][sel0]).max())
    e_init = float(np.abs(cur[sel1] - pre[-1][sel1]).max())
    if min(e_down, e_init) > a.start_tol:
        sys.exit(f"arm is {e_down:.2f} rad from arms-down and {e_init:.2f} rad from init (tolerance {a.start_tol}): not sending")
    at_init = e_init <= a.start_tol
    loco = real_walk.connect()
    why = real_walk.not_walking(loco)
    if why:
        sys.exit(why + ": not sending")
    say(f"walking service in FSM {loco.fsm_id}")

    last = {"q": cur.copy(), "h": s.measured_hand(), "t": 0.0}
    walked = []
    stop = {"now": False}
    lock = threading.Lock()

    def send(q, h=None):
        if stop["now"]:
            raise KeyboardInterrupt
        with lock:
            last["q"] = np.asarray(q, float).copy()
            if h is not None:
                last["h"] = float(h)
            s.update(last["q"], last["h"])
            last["t"] = time.monotonic()

    def keeper():
        # Resend the held pose while the main thread waits on the camera or detection
        while True:
            time.sleep(PERIOD)
            with lock:
                if s.busy() and time.monotonic() - last["t"] > 2 * PERIOD:
                    s.update(last["q"], last["h"])
                    last["t"] = time.monotonic()
    threading.Thread(target=keeper, daemon=True).start()

    def hold(sec):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            send(last["q"]); time.sleep(PERIOD)

    def along(points, h1=None):
        pts = [last["q"].copy()]
        for p in points:
            pts.append(np.where(np.isnan(p), pts[-1], p))
        pts = np.array(pts)
        seg = np.abs(np.diff(pts, axis=0)).max(1)
        h0 = last["h"]
        for k in range(len(seg)):
            n = max(1, int(np.ceil(seg[k] / (a.path_speed * PERIOD))))
            for j in range(1, n + 1):
                x = (k + j / n) / len(seg)
                send(pts[k] + (j / n) * (pts[k + 1] - pts[k]), None if h1 is None or h0 is None else h0 + x * (h1 - h0))
                time.sleep(PERIOD)

    def hand_to(h1, dur=1.0):
        h0 = last["h"] if last["h"] is not None else h1
        t0 = time.monotonic()
        while True:
            x = min(1.0, (time.monotonic() - t0) / dur)
            send(last["q"], h0 + x * (h1 - h0))
            if x >= 1.0:
                return
            time.sleep(PERIOD)

    def ask(text):
        """Hold until a line: Enter -> True, q -> Quit."""
        import select
        say(text)
        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if r:
                ln = sys.stdin.readline().strip().lower()
                if ln == "q":
                    raise Quit()
                return True
            send(last["q"]); time.sleep(PERIOD)

    def imu_yaw():
        msg = getattr(s, "_state_msg", None)
        return None if msg is None else float(msg.imu_state.rpy[2])

    def walk(kind, amount, speed):
        if abs(amount) < 0.01:
            return
        say(f"walk: {kind} {amount:+.3f} m at {speed} m/s")
        tick = lambda: (send(last["q"]), time.sleep(PERIOD))  # noqa: E731
        try:
            done = (walk_side(amount, speed, tick) if kind == "side" else
                    real_walk.move(loco, kind, amount, speed, tick, imu_yaw, log=say))
        except BaseException as e:
            walked.append((kind, getattr(e, "done", 0.0), speed))
            raise
        walked.append((kind, done, speed))
        hold(a.settle)

    def walk_side(amount, speed, tick):
        """Sideways by time: + left. As real_walk.move with vy."""
        T, v, t0, t_cmd = abs(amount) / speed, float(np.sign(amount)) * speed, time.monotonic(), None
        try:
            while (t := time.monotonic() - t0) < T:
                if t_cmd is None or t - t_cmd >= real_walk.CMD_EVERY:
                    code = loco.SetVelocity(0.0, v, 0.0, real_walk.CMD_LASTS)
                    t_cmd = t
                    if code != 0:
                        raise real_walk.Refused(f"the walking service refused the side step (code {code})")
                tick()
        except BaseException as e:
            e.done = amount * min(1.0, (time.monotonic() - t0) / T)
            raise
        finally:
            loco.StopMove()
        say(f"side: ended after {time.monotonic() - t0:.1f} s")
        return amount

    def on_sigint(sig, frame):
        stop["now"] = True
    signal.signal(signal.SIGINT, on_sigint)

    try:
        s.engage()
        hold(2.2)
        if not at_init:
            say("arms down -> init"); along(pre, float(np.clip(d.get("dex1_left_q") or a.open_to, 0, HAND_MAX)))
        if not a.no_load:
            hand_to(a.open_to)
            ask("load: put the item between the pads, Enter closes the gripper (q quits)")
            hand_to(HAND_CLOSED, 1.0); hold(1.0)
            say(f"gripper at {s.measured_hand()}")
        say("looking at the markers")
        _, xyz, why = look("before", tick=lambda: send(last["q"]))
        say(why)
        if xyz is None:
            raise Quit()
        dx, dy, bad = plan_step(xyz)
        if bad:
            say("refused: " + bad)
            raise Quit()
        ask(f"Enter: side {dy:+.2f} m, forward {dx:+.2f} m, then open (q quits)")
        walk("side", dy, a.side_speed)
        walk("step", dx, a.fwd_speed)
        say("after the walk:")
        _, xyz2, why2 = look("after", tick=lambda: send(last["q"]))
        if xyz2 is not None:
            tcp = hand_tcp()
            say(f"{why2}; pads centre is {xyz2[0] - tcp[0]:+.3f} m forward, {xyz2[1] - tcp[1]:+.3f} m side of the opening")
        hand_to(HAND_MAX, 1.0); hold(1.0)
        say(f"released, gripper at {s.measured_hand()}")
        if not a.no_return:
            ask("Enter walks back (q quits here)")
            for kind, done, speed in walked[::-1]:
                walk(kind, -done, speed)
            walked.clear()
        ask("Enter: arm back down, weight 0")
        along(pre[::-1])
    except (KeyboardInterrupt, Quit) as e:
        try:
            loco.StopMove()
        except Exception:
            pass
        if isinstance(e, KeyboardInterrupt):
            say("Ctrl-C: weight 1 -> 0 here")
        else:
            stop["now"] = False
            say("quit: holding; Enter: arm back down along the path, weight 0; Ctrl-C: weight 0 here")
            try:
                import select
                while not select.select([sys.stdin], [], [], 0)[0]:
                    send(last["q"]); time.sleep(PERIOD)
                sys.stdin.readline()
                if walked:
                    say("not walked back: " + ", ".join(f"{k} {v:+.2f}" for k, v, _ in walked))
                along(pre[::-1])
            except KeyboardInterrupt:
                say("Ctrl-C: weight 1 -> 0 here")
    finally:
        with lock:
            s.release()
        while s.busy():
            with lock:
                s.update(last["q"], last["h"])
            time.sleep(PERIOD)
        say(f"weight 0. log and pictures: {out}")


if __name__ == "__main__":
    main()
