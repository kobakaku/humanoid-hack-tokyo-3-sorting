"""Keep what the head camera, the joints and the Dex1-1 show at every stage of the conductor's tasks.

  python record_checks.py [--out records/checks] [--url http://127.0.0.1:8070]

Reading only: it subscribes to rt/lowstate, rt/dex1/left/state and the head camera, and asks the conductor's page
for GET /task. It publishes nothing and posts nothing. While a task runs, hand.csv gets a line every 0.3 s (time, task,
stage, finger angle, waist and left-arm joints). One npz per stage change (and one a second during "check"):
rgb, depth, K, q [29], hand (Dex1-1 angle, nan if none), task (the page's JSON as text), stage, t.
The frames are for measuring a grasp check off the robot: what an empty and a full gripper look like at the check pose.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parents[2] / "records/checks"))
    ap.add_argument("--url", default="http://127.0.0.1:8070")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--camera-host", default="192.168.123.164")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(HERE.parents[1]))   # code/: real.*
    from real.camera import Camera
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, a.iface)
    now = {"q": None, "hand": float("nan")}

    def on_low(m):
        now["q"] = np.array([m.motor_state[i].q for i in range(29)])

    def on_hand(m):
        now["hand"] = float(m.states[0].q)

    low = ChannelSubscriber("rt/lowstate", LowState_)
    low.Init(on_low, 10)
    hand = ChannelSubscriber("rt/dex1/left/state", MotorStates_)
    hand.Init(on_hand, 10)
    cam = Camera(host=a.camera_host)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    last, last_save, n = None, 0.0, 0
    print(f"recording to {out} (Ctrl-C ends)", flush=True)
    while True:
        time.sleep(0.3)
        try:
            with urllib.request.urlopen(a.url + "/task", timeout=1.0) as r:
                task = json.loads(r.read().decode())
        except Exception:
            continue
        key = (task.get("id"), task.get("state"), task.get("stage"))
        if task.get("state") == "running" and now["q"] is not None:   # the finger angle and the arm through the whole task: a drop on the way shows here
            with open(out / "hand.csv", "a", encoding="utf-8") as f:
                f.write(f"{time.time():.2f},{task.get('id')},{task.get('stage')},{now['hand']:.3f}," + ",".join(f"{v:.3f}" for v in now["q"][12:22]) + "\n")
        again = task.get("stage") == "check" and task.get("state") == "running" and time.time() - last_save > 1.0
        if (key == last and not again) or now["q"] is None:
            continue
        last = key
        try:
            rgb, depth, K, _ = cam.read()
        except Exception as e:      # the stream does not come back by itself after its sender was started again: connect anew
            print(f"no frame: {e}; connecting again", flush=True)
            try:
                cam = Camera(host=a.camera_host)
            except Exception:
                pass
            last = None
            continue
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{task.get('id')}_{task.get('stage')}_{task.get('state')}.npz"
        np.savez_compressed(out / name, rgb=rgb, depth=depth, K=K, q=now["q"], hand=now["hand"], task=json.dumps(task, ensure_ascii=False),
                            stage=str(task.get("stage")), t=time.time())
        last_save, n = time.time(), n + 1
        print(f"{name}  hand {now['hand']:.2f} rad  ({n} kept)", flush=True)


if __name__ == "__main__":
    main()
