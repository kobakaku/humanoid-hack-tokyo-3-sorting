"""Turn the G1's waist (yaw, and optionally lean forward) to look sideways with the head camera, hold, then turn back.

  turn_waist.py --deg -15            # 15 degrees to the robot's right, hold until Enter, turn back
  turn_waist.py --deg -15 --dry-run  # print the plan, send nothing
  turn_waist.py --deg 30 --speed 8   # to the left, 8 deg/s
  turn_waist.py --deg -15 --hold 10  # hold for 10 s instead of waiting for Enter (no keyboard needed)
  turn_waist.py --deg 0 --pitch 8    # lean the trunk 8 degrees forward (waist pitch), no turn

Positive is to the robot's left (counter-clockwise seen from above), negative to its right.
Run it with the robot on the gantry and a person holding the remote. Locked Standing or Regular mode.

The weight on rt/arm_sdk ramps 0 -> 1 while both arms and the waist are held where they are (no motion).
Then the waist yaw target moves, at --speed, to start + --deg, and the waist pitch to start + --pitch (forward
is positive). Waist roll and both arms stay at the angles they had at the start. Enter (or Ctrl-C) turns the waist back to where it started and the
weight ramps 1 -> 0, so Unitree's own control takes over again. A second Ctrl-C skips the turn back and
ramps the weight down at once.
If a measured waist angle falls more than --lag degrees behind its target, the target stops advancing: the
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
MAX_PITCH = 25.0   # largest forward lean from the start angle, deg
YAW_LIMIT = 2.4    # rad, inside the joint range of the waist yaw (2.618)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deg", type=float, default=0.0, help="turn from the current yaw; + left, - right")
    p.add_argument("--pitch", type=float, default=0.0, help="lean from the current waist pitch; + forward")
    p.add_argument("--speed", type=float, default=10.0, help="deg/s")
    p.add_argument("--hold", type=float, default=None, help="turn back after this many seconds instead of on Enter")
    p.add_argument("--lag", type=float, default=8.0, help="stop advancing when the joint is this far behind, deg")
    p.add_argument("--iface", default="enP2p1s0")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if abs(a.deg) > MAX_DEG:
        sys.exit(f"--deg is limited to +-{MAX_DEG:.0f}")
    if not -5.0 <= a.pitch <= MAX_PITCH:
        sys.exit(f"--pitch must be in [-5, {MAX_PITCH:.0f}] deg")
    if not 0 < a.speed <= MAX_SPEED:
        sys.exit(f"--speed must be in (0, {MAX_SPEED:.0f}] deg/s")

    from arm_sdk import ARM_IDS, WAIST_IDS, ArmSdkSender
    sender = ArmSdkSender(a.iface)
    if not sender.wait_state(3.0):
        sys.exit("no rt/lowstate. Is the G1 on and the LAN cable in?")
    arms = sender.measured_q(ARM_IDS)
    yaw0, _, pitch0 = (float(v) for v in sender.measured_q(WAIST_IDS))
    goal = yaw0 + math.radians(a.deg)
    pitch_goal = pitch0 + math.radians(a.pitch)
    if abs(goal) > YAW_LIMIT:
        sys.exit(f"goal {math.degrees(goal):+.1f} deg is outside +-{math.degrees(YAW_LIMIT):.0f} deg")
    print(f"waist yaw now {math.degrees(yaw0):+.1f} deg -> {math.degrees(goal):+.1f} deg, pitch {math.degrees(pitch0):+.1f} deg -> "
          f"{math.degrees(pitch_goal):+.1f} deg at {a.speed:.0f} deg/s ({max(abs(a.deg), abs(a.pitch)) / a.speed:.1f} s). Arms and waist roll are held.")
    if a.dry_run:
        print("dry run: nothing sent")
        return

    done = threading.Event()   # Enter pressed: turn back
    if a.hold is None:
        threading.Thread(target=lambda: (sys.stdin.readline(), done.set()), daemon=True).start()
    dt, step = 1.0 / a.hz, math.radians(a.speed) / a.hz
    lag = math.radians(a.lag)
    target = [yaw0, pitch0]   # waist yaw and pitch targets

    def tick():
        sender.waist_hold[0], sender.waist_hold[2] = target
        sender.update(arms)
        time.sleep(dt)

    def move_to(yaw, pitch):
        """Step the yaw and pitch targets towards (yaw, pitch). Returns False if a joint stopped following."""
        while abs(yaw - target[0]) > 1e-9 or abs(pitch - target[1]) > 1e-9:
            measured = sender.measured_q(WAIST_IDS)
            behind = max(abs(target[0] - float(measured[0])), abs(target[1] - float(measured[2])))
            if behind > lag:
                print(f"joint is {math.degrees(behind):.1f} deg behind the target: stopped advancing")
                return False
            target[0] += max(-step, min(step, yaw - target[0]))
            target[1] += max(-step, min(step, pitch - target[1]))
            tick()
        return True

    sender.engage()
    interrupted = 0
    try:
        try:
            while not sender.arm_may_move():   # weight 0 -> 1, nothing moves
                tick()
            if move_to(goal, pitch_goal):
                print("holding. Enter turns back." if a.hold is None else f"holding for {a.hold:.0f} s.", flush=True)
            t_end = None if a.hold is None else time.monotonic() + a.hold
            while not done.is_set() and (t_end is None or time.monotonic() < t_end):
                tick()
        except KeyboardInterrupt:
            interrupted += 1
            print("turning back (Ctrl-C again releases at once)")
        move_to(yaw0, pitch0)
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
        measured = sender.measured_q(WAIST_IDS)
        print(f"released. waist yaw {math.degrees(float(measured[0])):+.1f} deg, pitch {math.degrees(float(measured[2])):+.1f} deg")


if __name__ == "__main__":
    main()
