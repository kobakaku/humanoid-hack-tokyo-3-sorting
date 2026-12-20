"""Check whether the G1's own controller can be asked to stand without stepping, and whether its feet move while the arm
moves. Read-only: it asks Unitree's services for their state and listens to rt/lowstate; it sends no command and changes
no mode.

  python code/real/s0a_connect/check_stance.py                  # ask the services, then watch the legs until Ctrl-C
  python code/real/s0a_connect/check_stance.py --seconds 60     # watch for 60 s
  python code/real/s0a_connect/check_stance.py --no-watch       # only ask the services

1. Services: MotionSwitcher CheckMode, and the walking service's getters (FSM id and mode, balance mode, stand height).
   Code 3104 means the service did not answer in time. If the balance mode is read, LocoClient.SetBalanceMode can be
   tried next (a separate step: this check does not set it).
2. Legs: while the arm moves (run init from the page, or exec_pick, in another terminal), each leg's 6 joints are
   watched. A leg whose joints move faster than --move-dq is reported as moving; when it is still again, how far
   its joints ended from where they were before is printed. A real step shows as a short burst of hip and knee speed
   with a lasting change in the joints; the sway of balancing shows as small, slow changes.
   Everything is also saved to <repo>/logs/stance/<time>.npz (t, q[29], dq[12], rpy) for a closer look.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

LEGS = {"left": range(0, 6), "right": range(6, 12)}
JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
NO_ANSWER = 3104      # unitree_sdk2py RPC_ERR_CLIENT_API_TIMEOUT
RATE = 100.0          # samples kept per second (rt/lowstate comes at about 1 kHz)
STILL_TIME = 0.3      # a leg counts as still again after this long below --move-dq [s]


def ask_services(timeout):
    """Print what MotionSwitcher and the walking service answer. Getters only."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.g1.loco import g1_loco_api as api
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

    ms = MotionSwitcherClient()
    ms.SetTimeout(timeout)
    ms.Init()
    code, data = ms.CheckMode()
    print(f"MotionSwitcher CheckMode: {'no answer' if code == NO_ANSWER else f'code {code}'}" + (f", {data}" if data else ""))

    loco = LocoClient()
    loco.SetTimeout(timeout)
    loco.Init()
    codes = {}
    for name, api_id in (("fsm id", api.ROBOT_API_ID_LOCO_GET_FSM_ID), ("fsm mode", api.ROBOT_API_ID_LOCO_GET_FSM_MODE),
                         ("balance mode", api.ROBOT_API_ID_LOCO_GET_BALANCE_MODE), ("stand height", api.ROBOT_API_ID_LOCO_GET_STAND_HEIGHT)):
        code, data = loco._Call(api_id, json.dumps({}))
        codes[name] = code
        if code == 0:
            try:
                data = json.loads(data).get("data")
            except (ValueError, AttributeError):
                pass
            print(f"  walking service {name}: {data}")
        else:
            print(f"  walking service {name}: {'no answer' if code == NO_ANSWER else f'code {code}'}")
    if codes["balance mode"] == 0:
        print("the balance mode can be read: SetBalanceMode can be tried as the next step")
    elif any(c == 0 for c in codes.values()):
        print(f"the walking service answers, but refuses the balance mode in this state (code {codes['balance mode']}): "
              "run this again in Regular mode (R2+A)")
    else:
        print("the walking service does not answer in this mode: SetBalanceMode cannot be used from here")


def watch(seconds, move_dq, out):
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    lock = threading.Lock()
    rows, last = [], [0.0]
    t0 = time.monotonic()

    def on_state(m):
        t = time.monotonic() - t0
        if t - last[0] < 1.0 / RATE:
            return
        last[0] = t
        with lock:
            rows.append((t, [m.motor_state[i].q for i in range(29)], [m.motor_state[i].dq for i in range(12)], list(m.imu_state.rpy)))

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)
    time.sleep(1.0)
    with lock:
        if not rows:
            print("no rt/lowstate in 1 s. Check the cable, `ping 192.168.123.161`, and the port name")
            return
    print(f"watching the legs{f' for {seconds:g} s' if seconds else ' (Ctrl-C ends)'}; a leg faster than {move_dq} rad/s counts as moving")
    state = {leg: {"moving": False, "since": None, "before": None, "peak": (0.0, "")} for leg in LEGS}
    seen = 0
    try:
        while not seconds or time.monotonic() - t0 < seconds + 1.0:
            time.sleep(0.05)
            with lock:
                new = rows[seen:]
                seen = len(rows)
            for t, q, dq, rpy in new:
                q, dq = np.asarray(q), np.asarray(dq)
                for leg, ids in LEGS.items():
                    s = state[leg]
                    speed = np.abs(dq[list(ids)])
                    k = int(speed.argmax())
                    if s["before"] is None:
                        s["before"] = q[list(ids)].copy()
                    if speed[k] > move_dq:
                        if not s["moving"]:
                            s["moving"], s["peak"] = True, (0.0, "")
                            print(f"{t:7.2f} s  {leg} leg moving ({JOINTS[k]} {speed[k]:.2f} rad/s)")
                        if speed[k] > s["peak"][0]:
                            s["peak"] = (float(speed[k]), JOINTS[k])
                        s["since"] = t
                    elif s["moving"] and t - s["since"] > STILL_TIME:
                        d = q[list(ids)] - s["before"]
                        j = int(np.abs(d).argmax())
                        print(f"{t:7.2f} s  {leg} leg still again: peak {s['peak'][1]} {s['peak'][0]:.2f} rad/s; "
                              f"joints moved by up to {abs(d[j]):.3f} rad ({JOINTS[j]}), knee {d[3]:+.3f}, hip pitch {d[0]:+.3f}")
                        s["moving"], s["before"] = False, q[list(ids)].copy()
                    elif not s["moving"]:
                        s["before"] = q[list(ids)].copy()
    except KeyboardInterrupt:
        pass
    sub.Close()
    with lock:
        t = np.array([r[0] for r in rows])
        q = np.array([r[1] for r in rows])
        dq = np.array([r[2] for r in rows])
        rpy = np.array([r[3] for r in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, t=t, q=q, dq=dq, rpy=rpy)
    print(f"\n{len(t)} samples over {t[-1] - t[0]:.1f} s, saved to {out}")
    for leg, ids in LEGS.items():
        d = q[-1, list(ids)] - q[0, list(ids)]
        span = q[:, list(ids)].max(0) - q[:, list(ids)].min(0)
        j = int(span.argmax())
        print(f"  {leg} leg: start to end up to {np.abs(d).max():.3f} rad; widest range {span[j]:.3f} rad ({JOINTS[j]}); "
              f"fastest {np.abs(dq[:, list(ids)]).max():.2f} rad/s")
    yaw = np.unwrap(rpy[:, 2])
    print(f"  pelvis: yaw {np.degrees(yaw[-1] - yaw[0]):+.1f} deg start to end; roll range {np.degrees(np.ptp(rpy[:, 0])):.1f} deg, "
          f"pitch range {np.degrees(np.ptp(rpy[:, 1])):.1f} deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--timeout", type=float, default=2.0, help="seconds to wait for each service answer")
    ap.add_argument("--no-watch", action="store_true", help="only ask the services")
    ap.add_argument("--seconds", type=float, default=0.0, help="watch the legs this long (0: until Ctrl-C)")
    ap.add_argument("--move-dq", type=float, default=0.5, help="a leg joint faster than this counts as moving [rad/s]")
    ap.add_argument("--out", default=None, help="npz of the samples (default <repo>/logs/stance/<time>.npz)")
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    try:
        ChannelFactoryInitialize(0, a.iface)
    except Exception:
        print(f"cannot open {a.iface}. Is the LAN cable to the G1 plugged in? (`ip -br link` shows the ports)")
        return
    ask_services(a.timeout)
    if not a.no_watch:
        out = Path(a.out) if a.out else Path(__file__).resolve().parents[3] / "logs" / "stance" / time.strftime("%Y%m%d-%H%M%S.npz")
        watch(a.seconds, a.move_dq, out)


if __name__ == "__main__":
    main()
