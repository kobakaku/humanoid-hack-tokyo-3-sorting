"""Move the G1 arm through poses saved by save_pose.py, over rt/arm_sdk, and hold the last one.

  goto_pose.py <name>                     # left arm (and the left Dex1-1) to saved/<name>.json; a make_path.py path: the arms it names
  goto_pose.py <name> --dry-run           # print the plan from measured state, send nothing
  goto_pose.py path_init --dry-run --from-pose start  # offline, no DDS or SDK
  goto_pose.py <name> --arms both         # both arms
  goto_pose.py arms_up init --arms both   # via arms_up, then to init (waypoints, in order)

The weight ramps 0 -> 1 holding the current arm (no motion). Then the arm goes to each pose in turn,
each leg a straight line in joint space at --speed rad/s (default 0.5, or the speed a make_path.py path names) (the joint that has farthest to go sets its time).
The last pose is held until Enter or Ctrl-C. Enter first goes back the same way (every leg in reverse, so a
make_path.py path is retraced) to where the arm was at the start, then the weight ramps 1 -> 0 and Unitree's own
arm control takes over again from there (--no-return: ramp down at once). Ctrl-C at any time ramps down at once.
Only the arm waypoints are reversed. A commanded hand holds its last target on return.
Only the arm(s) chosen by --arms move; the other arm and the waist are held where they are at the start. Do not run together with web_teleop.py, xr_teleoperate or hand.py: they send on the same topics.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARM_IDS = list(range(15, 29))

LEFT = slice(0, 7)    # motor 15-21 inside ARM_IDS (15-28)
RIGHT = slice(7, 14)  # motor 22-28


def load(name):
    """A saved pose, or the points of a path from make_path.py (each point becomes one leg)."""
    path = Path(name) if name.endswith(".json") else HERE / "saved" / f"{name}.json"
    pose = json.loads(path.read_text())
    if "path" not in pose:
        return [pose]
    points = pose.pop("path")
    if not points:
        sys.exit(f"Empty path: {path}")
    return [dict(pose, q=q, name=f"{pose['name']}[{k + 1}/{len(points)}]", point=True) for k, q in enumerate(points)]


def arm_values(pose):
    q = np.asarray(pose["q"], dtype=float)
    if q.shape != (29,) or not np.isfinite(q[ARM_IDS]).all():
        sys.exit(f"Invalid arm positions: {pose['name']}")
    return q[ARM_IDS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("poses", nargs="+", help="names in saved/ (or paths to json) written by save_pose.py, visited in order")
    p.add_argument("--arms", choices=["left", "right", "both"], default=None, help="default: the path json's arms (make_path.py), else left")
    p.add_argument("--speed", type=float, default=None, help="max joint speed, rad/s (default: the path json's speed (make_path.py), else 0.5)")
    p.add_argument("--no-hand", action="store_true", help="leave the Dex1-1 alone")
    p.add_argument("--iface", default="enP2p1s0")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--no-return", action="store_true", help="on Enter, release at the pose instead of going back the same way first")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--from-pose", help="offline dry run only: use a saved start instead of reading the robot")
    args = p.parse_args()
    if args.from_pose is not None and not args.dry_run:
        p.error("--from-pose requires --dry-run")
    poses = [pose for name in args.poses for pose in load(name)]
    if args.arms is None:
        args.arms = poses[0].get("arms", "left")
        print(f"arms: {args.arms}")
    if args.speed is None:
        args.speed = poses[0].get("speed", 0.5)
        print(f"speed: {args.speed} rad/s")
    if args.arms not in ("left", "right", "both"):
        p.error("invalid arm selection in path")
    if not all(isinstance(x, (float, int)) and np.isfinite(x) and x > 0 for x in (args.speed, args.hz)):
        p.error("speed and frequency must be finite and positive")
    use_hand = not args.no_hand and any(pose.get("dex1_left_q") is not None for pose in poses)
    if args.from_pose is not None:
        initial = load(args.from_pose)[-1]
        start = arm_values(initial)
        hand_now = initial.get("dex1_left_q") if use_hand else None
    else:
        sys.path.insert(0, str(HERE.parent / "web_teleop"))
        from arm_sdk import ArmSdkSender

        s = ArmSdkSender(iface=args.iface, ramp_time=2.0, hand_side="left")
        if not s.wait_state(3.0):
            sys.exit("no rt/lowstate: is the G1 LAN up?")
        time.sleep(0.5)
        start, arm_stream = s.measured_arms()
        if start is None:
            sys.exit("No fresh, valid rt/lowstate before planning")
        sample, problem = s.hand_feedback.read()
        if use_hand and sample is None:
            sys.exit(f"Cannot start hand motion: {problem}. Use --no-hand for arms only.")
        hand_now = sample.q if use_hand else None

    # legs: (from q, to q, from hand, to hand, duration)
    legs = []
    q_prev, h_prev = start, hand_now
    for pose in poses:
        target_all = arm_values(pose)
        target = q_prev.copy()
        if args.arms in ("left", "both"):
            target[LEFT] = target_all[LEFT]
        if args.arms in ("right", "both"):
            target[RIGHT] = target_all[RIGHT]
        h = h_prev if not use_hand or pose.get("dex1_left_q") is None else pose["dex1_left_q"]
        if h is not None and (not isinstance(h, (int, float)) or not np.isfinite(h)):
            sys.exit("Non-finite hand target")
        dist = np.abs(target - q_prev)
        duration = max(float(dist.max()) / args.speed, 0.02 if pose.get("point") else 0.5)
        legs.append((q_prev, target, h_prev, h, duration))
        if pose.get("point"):
            print(f"-> {pose['name']}  largest move {dist.max():.3f} rad, {duration:.2f} s")
        else:
            print(f"-> {pose['name']} (saved {pose['time']})")
            print("   joint   from    to      diff")
            for k, mid in enumerate(ARM_IDS):
                if dist[k] > 1e-3:
                    print(f"     {mid:2d}  {q_prev[k]:+.3f}  {target[k]:+.3f}  {target[k] - q_prev[k]:+.3f}")
            print(f"   largest move {dist.max():.3f} rad -> {duration:.1f} s at {args.speed} rad/s; Dex1-1 left {h_prev} -> {h}")
        q_prev, h_prev = target, h
    if args.dry_run:
        print(f"{len(legs)} legs, planned outbound {sum(leg[-1] for leg in legs):.2f} s; "
              f"return: {'disabled' if args.no_return else 'reverse arms only'}; hand: {h_prev}")
        return

    period = 1.0 / args.hz

    def send(q, h):
        if use_hand and s.hand_feedback.read(sample.stream)[0] is None:
            sys.exit("Hand feedback lost; aborting pose and ramping down.")
        s.update(q, h)
        if s.arm_fault:
            sys.exit("Arm feedback interrupted; aborting pose and ramping down.")
        if use_hand and s.hand_blocked:
            sys.exit("Hand feedback lost; aborting pose and ramping down.")

    def move(q0, q1, h0, h1, duration):
        t0 = time.monotonic()
        while True:
            a = min(1.0, (time.monotonic() - t0) / duration)
            h = None if h0 is None or h1 is None else h0 + a * (h1 - h0)
            send(q0 + a * (q1 - q0), h)
            if a >= 1.0:
                return
            time.sleep(period)

    try:
        if not s.engage(arm_stream):
            sys.exit("Arm feedback interrupted before engage")
        if use_hand and s.hand_stream != sample.stream:
            sys.exit("Hand feedback changed before engage")
        # ramp up holding the current pose: no motion while the weight rises
        while s.mode != "engaged":
            send(start, hand_now)
            time.sleep(period)
        for leg, pose in zip(legs, poses, strict=True):
            if not pose.get("point") or "[1/" in pose["name"]:
                print(f"engaged; moving to {pose['name']}")
            move(*leg)

        q_end, h_end = legs[-1][1], legs[-1][3]
        print("at the pose; holding. Press Enter to go back the same way and release (Ctrl-C: release here).")
        done = threading.Event()
        entered = False

        def wait_enter():
            nonlocal entered
            try:
                entered = sys.stdin.readline() == "\n"
            finally:
                done.set()

        threading.Thread(target=wait_enter, daemon=True).start()
        while not done.is_set():
            send(q_end, h_end)
            time.sleep(period)
        if entered and not args.no_return:
            print("returning the same way, keeping the final hand target")
            for q0, q1, _, _, duration in reversed(legs):
                move(q1, q0, h_end, h_end, duration)
            print("back at the start")
    except KeyboardInterrupt:
        pass
    finally:
        # always ramp the weight back to 0 from wherever the arm was last sent
        s.release()
        while s.busy():
            s.update(None)
            time.sleep(period)
        print("released (weight 0)")


if __name__ == "__main__":
    main()
