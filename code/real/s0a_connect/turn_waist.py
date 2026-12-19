"""Turn the G1's waist (yaw only) to look sideways with the head camera, hold, then turn back.

  turn_waist.py --deg -15            # 15 degrees to the robot's right, hold until Enter, turn back
  turn_waist.py --deg -15 --dry-run  # print the plan, send nothing
  turn_waist.py --deg 30 --speed 8   # to the left, 8 deg/s
  turn_waist.py --deg -15 --hold 10  # hold for 10 s instead of waiting for Enter (no keyboard needed)

Positive is to the robot's left (counter-clockwise seen from above), negative to its right.
Run it with the robot on the gantry and a person holding the remote. Locked Standing or Regular mode.

The weight on rt/arm_sdk ramps 0 -> 1 while both arms and the waist are held where they are (no motion).
Then only the waist yaw target moves, at --speed, to start + --deg. Waist roll and pitch and both arms stay
at the angles they had at the start. Enter (or Ctrl-C) turns the waist back to where it started and the
weight ramps 1 -> 0, so Unitree's own control takes over again. A second Ctrl-C skips the turn back and
ramps the weight down at once.
If the measured yaw falls more than --lag degrees behind the target, the target stops advancing: the
joint is not pushed further.
Do not run together with web_teleop.py, goto_pose.py or xr_teleoperate: they send on the same topic.
"""
import argparse
import math
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "s0b_teleop" / "web_teleop"))

MAX_DEG = 90.0     # largest turn from the start angle
MAX_SPEED = 20.0   # deg/s
YAW_LIMIT = 2.4    # rad, inside the joint range of the waist yaw (2.618)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deg", type=float, required=True, help="turn from the current yaw; + left, - right")
    p.add_argument("--speed", type=float, default=10.0, help="deg/s")
    p.add_argument("--hold", type=float, default=None, help="turn back after this many seconds instead of on Enter")
    p.add_argument("--lag", type=float, default=8.0, help="stop advancing when the joint is this far behind, deg")
    p.add_argument("--iface", default="enP2p1s0")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if abs(a.deg) > MAX_DEG:
        sys.exit(f"--deg is limited to +-{MAX_DEG:.0f}")
    if not 0 < a.speed <= MAX_SPEED:
        sys.exit(f"--speed must be in (0, {MAX_SPEED:.0f}] deg/s")

    from arm_sdk import ARM_IDS, WAIST_IDS, ArmSdkSender
    sender = ArmSdkSender(a.iface)
    if not sender.wait_state(3.0):
        sys.exit("no rt/lowstate. Is the G1 on and the LAN cable in?")
    arms = sender.measured_q(ARM_IDS)
    yaw0 = float(sender.measured_q(WAIST_IDS)[0])
    goal = yaw0 + math.radians(a.deg)
    if abs(goal) > YAW_LIMIT:
        sys.exit(f"goal {math.degrees(goal):+.1f} deg is outside +-{math.degrees(YAW_LIMIT):.0f} deg")
    print(f"waist yaw now {math.degrees(yaw0):+.1f} deg -> {math.degrees(goal):+.1f} deg at {a.speed:.0f} deg/s "
          f"({abs(a.deg) / a.speed:.1f} s). Arms and waist roll/pitch are held.")
    if a.dry_run:
        print("dry run: nothing sent")
        return

    done = threading.Event()   # Enter pressed: turn back
    if a.hold is None:
        threading.Thread(target=lambda: (sys.stdin.readline(), done.set()), daemon=True).start()
    dt, step = 1.0 / a.hz, math.radians(a.speed) / a.hz
    lag = math.radians(a.lag)
    target = yaw0

    def tick():
        sender.waist_hold[0] = target
        sender.update(arms)
        time.sleep(dt)

    def move_to(q):
        """Step the yaw target towards q. Returns False if the joint stopped following."""
        nonlocal target
        while abs(q - target) > 1e-9:
            measured = float(sender.measured_q(WAIST_IDS)[0])
            if abs(target - measured) > lag:
                print(f"joint is {math.degrees(abs(target - measured)):.1f} deg behind the target: stopped advancing")
                return False
            target += max(-step, min(step, q - target))
            tick()
        return True

    sender.engage()
    interrupted = 0
    try:
        try:
            while not sender.arm_may_move():   # weight 0 -> 1, nothing moves
                tick()
            if move_to(goal):
                print("holding. Enter turns back." if a.hold is None else f"holding for {a.hold:.0f} s.", flush=True)
            t_end = None if a.hold is None else time.monotonic() + a.hold
            while not done.is_set() and (t_end is None or time.monotonic() < t_end):
                tick()
        except KeyboardInterrupt:
            interrupted += 1
            print("turning back (Ctrl-C again releases at once)")
        move_to(yaw0)
        for _ in range(int(0.5 * a.hz)):       # let the joint settle before the release
            tick()
    except KeyboardInterrupt:
        interrupted += 1
        print("releasing at once")
    finally:
        sender.release()
        while sender.busy():
            try:
                tick()
            except KeyboardInterrupt:
                pass
        measured = float(sender.measured_q(WAIST_IDS)[0])
        print(f"released. waist yaw {math.degrees(measured):+.1f} deg")


if __name__ == "__main__":
    main()
