"""Check that Thor hears the G1: print the joint angles from rt/lowstate. Read-only: sends nothing to the robot.

  python code/real/s0a_connect/check_g1.py [--iface enP2p1s0] [--seconds 3]
"""
import argparse
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

NAMES = {12: "waist_yaw", 13: "waist_roll", 14: "waist_pitch",
         22: "r_shoulder_pitch", 23: "r_shoulder_roll", 24: "r_shoulder_yaw", 25: "r_elbow",
         26: "r_wrist_roll", 27: "r_wrist_pitch", 28: "r_wrist_yaw"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    try:
        ChannelFactoryInitialize(0, a.iface)
    except Exception:
        print(f"cannot open {a.iface}. Is the LAN cable to the G1 plugged in? (`ip -br link` shows the ports)")
        return
    msgs = []
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: msgs.append(m), 10)
    time.sleep(a.seconds)
    if not msgs:
        print(f"no rt/lowstate in {a.seconds:.0f} s on {a.iface}. Check the cable, `ping 192.168.123.161`, and the port name")
        return
    m = msgs[-1]
    print(f"rt/lowstate: {len(msgs) / a.seconds:.0f} Hz, mode_machine {m.mode_machine}")
    for i, n in NAMES.items():
        print(f"  {i:2d} {n:17s} {m.motor_state[i].q:+.3f} rad")


if __name__ == "__main__":
    main()
