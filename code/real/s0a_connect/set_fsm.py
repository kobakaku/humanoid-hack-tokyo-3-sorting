"""Switch the G1's walking service to another FSM id (LocoClient.SetFsmId) and watch how the robot stands for a while:
the FSM id read back and the pelvis roll and pitch from the IMU. Some firmware takes velocity commands from a program
only in FSM 501, not in the FSM 802 that the remote's R2+A gives (unitree_sdk2_python issue #170).

  python code/real/s0a_connect/set_fsm.py                 # nothing sent: the FSM id now and the pelvis
  python code/real/s0a_connect/set_fsm.py --go --fsm 501  # changes the robot's mode: gantry, a person at the emergency stop

To go back, use the remote (R2+A), or --go --fsm 802. Ctrl-C only stops watching; the mode stays as it is.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import walk as real_walk

ALLOWED = (500, 501, 801, 802)   # walking modes only: not damping or zero torque, which drop the robot
TILT_WARN = 8.0                  # pelvis roll or pitch swinging more than this while standing is printed [deg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="really send SetFsmId")
    ap.add_argument("--fsm", type=int, default=501, choices=ALLOWED)
    ap.add_argument("--watch", type=float, default=8.0, help="watch the robot this long after the switch [s]")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    try:
        ChannelFactoryInitialize(0, a.iface)
    except Exception:
        sys.exit(f"cannot open {a.iface}. Is the LAN cable to the G1 plugged in?")
    state = []
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: state.append(np.degrees(np.array(m.imu_state.rpy[:2], dtype=float))), 10)
    try:
        loco = real_walk.connect()
    except RuntimeError as e:
        sys.exit(str(e))
    time.sleep(0.5)
    if not state:
        sys.exit("no rt/lowstate")
    print(f"FSM id now {loco.fsm_id}; pelvis roll {state[-1][0]:+.1f} deg, pitch {state[-1][1]:+.1f} deg")
    if not a.go:
        print(f"nothing sent (add --go to switch to FSM {a.fsm})")
        return
    if loco.fsm_id == a.fsm:
        print(f"already FSM {a.fsm}: nothing sent")
        return

    n0 = len(state)
    code, _ = loco._Call(7101, '{"data": %d}' % a.fsm)   # SetFsmId, with its answer code (the SDK method drops it)
    print(f"SetFsmId({a.fsm}): code {code}")
    t0, last = time.monotonic(), None
    try:
        while time.monotonic() - t0 < a.watch:
            c, fsm = loco.GetFsmId()
            if (c, fsm) != last:
                print(f"  {time.monotonic() - t0:4.1f} s: FSM id {fsm if c == 0 else f'(code {c})'}", flush=True)
                last = (c, fsm)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    rpy = np.array(state[n0:])
    if len(rpy):
        swing = rpy.max(0) - rpy.min(0)
        print(f"pelvis over {time.monotonic() - t0:.1f} s: roll {rpy[:, 0].min():+.1f}..{rpy[:, 0].max():+.1f} deg, "
              f"pitch {rpy[:, 1].min():+.1f}..{rpy[:, 1].max():+.1f} deg")
        if swing.max() > TILT_WARN:
            print(f"  the pelvis swung more than {TILT_WARN:g} deg: look at the robot before walking")
    c, fsm = loco.GetFsmId()
    print(f"FSM id at the end: {fsm if c == 0 else f'(code {c})'}")


if __name__ == "__main__":
    main()
