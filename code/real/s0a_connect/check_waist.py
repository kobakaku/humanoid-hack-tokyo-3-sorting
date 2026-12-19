"""Does the waist move? Turns one waist joint a few degrees over rt/arm_sdk and brings it back.

A person starts it next to the robot, hung on the hoist, with the remote's stop in hand. Needs Locked Standing or
Regular: rt/arm_sdk does nothing in debug mode. The arms are held where they are while it runs.

  python code/real/s0a_connect/check_waist.py                       # yaw, 5 deg and back
  python code/real/s0a_connect/check_waist.py --joint pitch --deg 3
  python code/real/s0a_connect/check_waist.py --fake                # no robot

The command waits while the joint is more than LAG behind it, so a joint fixed by its lock is pushed only lightly.
Ctrl+C brings the joint back and gives the arms back.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.jog import G1, FakeG1  # noqa: E402

JOINT = {"yaw": 12, "roll": 13, "pitch": 14}
LIMIT = {"yaw": 2.618, "roll": 0.52, "pitch": 0.52}   # from Unitree's g1_29dof urdf [rad]
MAX_DEG = 10.0
SPEED = np.radians(5.0)    # [rad/s]
LAG = np.radians(2.0)      # the command waits when the joint is this far behind
WAIT_S = 1.0               # give up when the joint has not caught up for this long
STALE_S = 0.2
RAMP_S = 2.0               # time to take the arms and to give them back
HZ = 100


def check(robot, joint, deg, out=print):
    """Turn `joint` by `deg` and back. Returns how far it went [deg], or None if there is no robot state."""
    i = JOINT[joint]
    t0 = time.monotonic()
    while robot.state is None:
        if time.monotonic() - t0 > 5:
            out("no rt/lowstate. Check the cable and the port name (check_g1.py)")
            return None
        time.sleep(0.05)
    cmd = robot.state[1].copy()
    start, goal = cmd[i], cmd[i] + np.radians(deg)
    if abs(goal) > LIMIT[joint] - 0.05:
        out(f"{deg:+.1f} deg from {np.degrees(start):+.1f} deg would pass the joint limit")
        return None
    weight, went = 0.0, 0.0

    def fresh():
        return time.monotonic() - robot.state[0] < STALE_S

    def tick():
        robot.send(cmd, weight)
        time.sleep(1 / HZ)

    try:
        for weight in np.linspace(0, 1, int(RAMP_S * HZ)):
            tick()
        behind = 0
        while abs(cmd[i] - goal) > 1e-4 and behind < WAIT_S * HZ and fresh():
            if abs(cmd[i] - robot.state[1][i]) < LAG:
                cmd[i] += np.clip(goal - cmd[i], -SPEED / HZ, SPEED / HZ)
                behind = 0
            else:
                behind += 1
            tick()
        for _ in range(HZ):
            tick()
        went = np.degrees(robot.state[1][i] - start)
    except KeyboardInterrupt:
        out("stopped; going back")
    finally:
        while abs(cmd[i] - start) > 1e-4:
            cmd[i] += np.clip(start - cmd[i], -SPEED / HZ, SPEED / HZ)
            tick()
        for weight in np.linspace(weight, 0, int(RAMP_S * HZ)):
            tick()
    return float(went)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--joint", choices=list(JOINT), default="yaw")
    ap.add_argument("--deg", type=float, default=5.0, help=f"how far to turn, at most {MAX_DEG:.0f} either way")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    if not 0 < abs(a.deg) <= MAX_DEG:
        ap.error(f"--deg is not 0 and at most {MAX_DEG:.0f} either way")
    if not a.fake:
        input(f"The waist {a.joint} will turn {a.deg:+.1f} deg and come back. Robot on the hoist, stop in hand, "
              "nothing near the arms? Enter to start, Ctrl+C to leave: ")
    went = check(FakeG1() if a.fake else G1(a.iface), a.joint, a.deg)
    if went is None:
        return
    print(f"waist {a.joint}: commanded {a.deg:+.1f} deg, went {went:+.1f} deg")
    if abs(went) > 0.7 * abs(a.deg):
        print("it moves")
    else:
        print("it does not follow: the joint is fixed, or the robot is not in Locked Standing or Regular")


if __name__ == "__main__":
    main()
