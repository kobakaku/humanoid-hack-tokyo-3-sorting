"""Open or close one Dex1-1 hand through the hand server (see docs/setup/thor.md, section 5), and print where it is.

Start the hand server first. 0 rad is closed (after the server's calibration) and 5.4 rad is open, about 9 cm
(comment in Unitree's xr_teleoperate, robot_hand_unitree.py). Unitree's own test (dex1_1_service/test/test_gripper.cpp)
moves it between 0.5 and 5.5 rad.

  python code/real/hand.py                 # print the current angle only (sends nothing)
  python code/real/hand.py --to 5.0        # open
  python code/real/hand.py --to 0.5        # close
  python code/real/hand.py --to 2.0 --side left --iface enP2p1s0
"""
import argparse
import math
import sys
import time
from pathlib import Path

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.hand_feedback import HandFeedback

Q_MIN, Q_MAX = 0.0, 5.4
KP, KD = 5.0, 0.05   # same as Unitree's dex1_1_service/test and xr_teleoperate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["right", "left"], default="right")
    ap.add_argument("--to", type=float, help="target angle [rad]; leave out to only read")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--seconds", type=float, default=4.0, help="how long to keep sending the target")
    a = ap.parse_args()
    if a.to is not None and not math.isfinite(a.to):
        ap.error("--to must be finite")
    if not math.isfinite(a.seconds) or a.seconds <= 0:
        ap.error("--seconds must be finite and positive")
    try:
        ChannelFactoryInitialize(0, a.iface)
    except Exception as exc:
        raise SystemExit(f"Cannot open {a.iface}. Check the G1 LAN connection: {exc}") from exc
    feedback = HandFeedback()
    sub = ChannelSubscriber(f"rt/dex1/{a.side}/state", MotorStates_)
    sub.Init(feedback.update, 1)

    def current(stream=None):
        sample, problem = feedback.read(stream)
        if sample is None:
            raise SystemExit(f"rt/dex1/{a.side}/state: {problem}")
        return sample

    time.sleep(1.0)
    sample = current()
    print(f"{a.side} hand now {sample.q:.2f} rad, sample {sample.sequence}, rejected {sample.lost}")
    if a.to is None:
        return
    q = min(max(a.to, Q_MIN), Q_MAX)
    pub = ChannelPublisher(f"rt/dex1/{a.side}/cmd", MotorCmds_)
    pub.Init()
    msg = MotorCmds_()
    msg.cmds = [unitree_go_msg_dds__MotorCmd_()]
    c = msg.cmds[0]
    c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, q, 0.0, 0.0, KP, KD   # mode 1 as in Unitree's test_gripper2.cpp
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < a.seconds:
            current(sample.stream)
            pub.Write(msg)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    print(f"{a.side} hand target {q:.2f} rad, now {current(sample.stream).q:.2f} rad")


if __name__ == "__main__":
    main()
