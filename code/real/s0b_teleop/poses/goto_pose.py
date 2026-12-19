"""Move the G1 arm to a pose saved by save_pose.py, over rt/arm_sdk, and hold it.

  goto_pose.py <name>             # left arm (and the left Dex1-1) to saved/<name>.json
  goto_pose.py <name> --dry-run   # print the plan, send nothing
  goto_pose.py <name> --arms both # both arms

The weight ramps 0 -> 1 holding the current arm (no motion), then the arm moves in a straight line in
joint space at --speed rad/s (the joint that has farthest to go sets the time). The pose is held until
Enter or Ctrl-C; then the weight ramps 1 -> 0 and Unitree's own arm control takes over again
(the arm goes back to where Unitree's controller puts it).
Only the arm(s) chosen by --arms move; the other arm and the waist are held where they are at the start.
Do not run together with web_teleop.py, xr_teleoperate or hand.py: they send on the same topics.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "web_teleop"))
from arm_sdk import ARM_IDS, ArmSdkSender

LEFT = slice(0, 7)    # motor 15-21 inside ARM_IDS (15-28)
RIGHT = slice(7, 14)  # motor 22-28


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pose", help="name in saved/ (or a path to a json) written by save_pose.py")
    p.add_argument("--arms", choices=["left", "right", "both"], default="left")
    p.add_argument("--speed", type=float, default=0.5, help="max joint speed, rad/s")
    p.add_argument("--no-hand", action="store_true", help="leave the Dex1-1 alone")
    p.add_argument("--iface", default="enP2p1s0")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    path = Path(args.pose) if args.pose.endswith(".json") else HERE / "saved" / f"{args.pose}.json"
    pose = json.loads(path.read_text())
    target_all = np.array([pose["q"][i] for i in ARM_IDS])

    s = ArmSdkSender(iface=args.iface, ramp_time=2.0, hand_side="left")
    if not s.wait_state(3.0):
        sys.exit("no rt/lowstate: is the G1 LAN up?")
    time.sleep(0.5)
    start = s.measured_q(ARM_IDS)
    target = start.copy()
    if args.arms in ("left", "both"):
        target[LEFT] = target_all[LEFT]
    if args.arms in ("right", "both"):
        target[RIGHT] = target_all[RIGHT]
    hand_target = None if args.no_hand else pose.get("dex1_left_q")
    sample, problem = s.hand_feedback.read()
    hand_now = sample.q if sample else None

    dist = np.abs(target - start)
    duration = max(float(dist.max()) / args.speed, 0.5)
    print(f"pose {pose['name']} saved {pose['time']}")
    print("joint   now     target   diff")
    for k, mid in enumerate(ARM_IDS):
        if dist[k] > 1e-3:
            print(f"  {mid:2d}  {start[k]:+.3f}  {target[k]:+.3f}  {target[k] - start[k]:+.3f}")
    print(f"largest move {dist.max():.3f} rad -> {duration:.1f} s at {args.speed} rad/s")
    print(f"Dex1-1 left: now {hand_now}, target {hand_target}")
    if args.dry_run:
        return
    if hand_target is not None and hand_now is None:
        sys.exit(f"Cannot start hand motion: {problem}. Use --no-hand for arms only.")
    if hand_target is not None and not np.isfinite(hand_target):
        sys.exit("Non-finite hand target")

    period = 1.0 / args.hz
    last = {"q": start, "h": hand_now}

    def send(q, h):
        last["q"], last["h"] = q, h
        s.update(q, h)
        if hand_target is not None and s.hand_blocked:
            sys.exit("Hand feedback lost; aborting pose and ramping down.")

    try:
        if not s.engage():
            sys.exit("No arm state at engage")
        if hand_target is not None and s.hand_stream != sample.stream:
            sys.exit("Hand feedback changed before engage")
        # ramp up holding the current pose: no motion while the weight rises
        while s.mode != "engaged":
            send(start, hand_now if hand_target is not None else None)
            time.sleep(period)
        print("engaged; moving")
        t0 = time.monotonic()
        while True:
            a = min(1.0, (time.monotonic() - t0) / duration)
            q = start + a * (target - start)
            h = None if hand_now is None or hand_target is None else hand_now + a * (hand_target - hand_now)
            send(q, h)
            if a >= 1.0:
                break
            time.sleep(period)

        print("at the pose; holding. Press Enter (or Ctrl-C) to release.")
        done = threading.Event()
        threading.Thread(target=lambda: (sys.stdin.readline(), done.set()), daemon=True).start()
        while not done.is_set():
            send(target, hand_target)
            time.sleep(period)
    except KeyboardInterrupt:
        pass
    finally:
        # always ramp the weight back to 0 from wherever the arm was last sent
        s.release()
        while s.busy():
            s.update(last["q"])
            time.sleep(period)
        print("released (weight 0)")

if __name__ == "__main__":
    main()
