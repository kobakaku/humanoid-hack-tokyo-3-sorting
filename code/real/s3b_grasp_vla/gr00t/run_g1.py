"""Run a fine-tuned GR00T N1.6 policy on the G1 (arms + Dex1-1), or replay a dataset through it.

The policy runs in GR00T's own server (Isaac-GR00T .venv, Python 3.12):
    python gr00t/eval/run_gr00t_server.py --model-path <checkpoint> --embodiment-tag NEW_EMBODIMENT --port 5556

This script runs in .conda-lerobot (Python 3.10, unitree_IL_lerobot with the team patch) and talks to the
server over ZeroMQ with GR00T's message format, so it does not import gr00t.

Robot mode (stays in Regular; arms through rt/arm_sdk via unitree_IL_lerobot's G1_29_ArmController):
    G1_IFACE=enP2p1s0 python run_g1.py --robot --task "pick up the bag" --image-host 192.168.123.164
Dataset mode (no robot; feeds a LeRobot v2 episode and compares the policy's actions with the recorded ones):
    python run_g1.py --dataset <dataset dir> --episode 0
"""

import argparse
import io
import json
import time
from pathlib import Path

import cv2
import msgpack
import numpy as np
import zmq

# Index ranges in the 16-number state/action of Unitree_G1_Dex1_Mono (same as modality.json).
PARTS = {"left_arm": (0, 7), "right_arm": (7, 14), "left_gripper": (14, 15), "right_gripper": (15, 16)}
LANGUAGE_KEY = "annotation.human.task_description"


def _encode(obj):
    if isinstance(obj, np.ndarray):
        buf = io.BytesIO()
        np.save(buf, obj, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
    return obj


def _decode(obj):
    if isinstance(obj, dict) and "__ndarray_class__" in obj:
        return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
    return obj


class Gr00tClient:
    """Minimal client for gr00t/eval/run_gr00t_server.py (same wire format as gr00t.policy.server_client)."""

    def __init__(self, host, port, timeout_ms=15000):
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.connect(f"tcp://{host}:{port}")

    def call(self, endpoint, data=None):
        request = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        self.socket.send(msgpack.packb(request, default=_encode))
        reply = self.socket.recv()
        if reply == b"ERROR":
            raise RuntimeError("policy server error")
        out = msgpack.unpackb(reply, object_hook=_decode)
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(f"policy server error: {out['error']}")
        return out

    def get_action(self, rgb, state16, task):
        """rgb: HxWx3 uint8 RGB. state16: 16 floats. Returns (horizon, 16) actions."""
        obs = {
            "video": {"ego_view": rgb[None, None].astype(np.uint8)},
            "state": {k: np.asarray(state16[a:b], np.float32)[None, None] for k, (a, b) in PARTS.items()},
            "language": {LANGUAGE_KEY: [[task]]},
        }
        action, _info = self.call("get_action", {"observation": obs, "options": None})
        return np.concatenate([np.asarray(action[k], np.float32)[0] for k in PARTS], axis=-1)


def read_episode(dataset, episode):
    """States, recorded actions, RGB frames and task text of one episode of a LeRobot v2 dataset."""
    import pyarrow.parquet as pq

    root = Path(dataset)
    info = json.loads((root / "meta" / "info.json").read_text())
    chunk = episode // info.get("chunks_size", 1000)
    table = pq.read_table(root / info["data_path"].format(episode_chunk=chunk, episode_index=episode)).to_pydict()
    video = root / info["video_path"].format(episode_chunk=chunk, video_key="observation.images.cam_high",
                                             episode_index=episode)
    cap, frames = cv2.VideoCapture(str(video)), []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    tasks = [json.loads(line) for line in (root / "meta" / "tasks.jsonl").read_text().splitlines() if line]
    task = {t["task_index"]: t["task"] for t in tasks}[table["task_index"][0]]
    return np.array(table["observation.state"], np.float32), np.array(table["action"], np.float32), frames, task


def run_dataset(client, args):
    states, actions, frames, task = read_episode(args.dataset, args.episode)
    task = args.task or task
    errors, times = [], []
    for t in range(0, min(len(states), len(frames)) - args.chunk, args.chunk):
        t0 = time.perf_counter()
        pred = client.get_action(frames[t], states[t], task)
        times.append(time.perf_counter() - t0)
        n = min(args.chunk, len(pred))
        errors.append(np.abs(pred[:n] - actions[t:t + n]).mean(axis=0))
    err = np.mean(errors, axis=0)
    print(f"task: {task!r}, {len(times)} inferences, {args.chunk} actions each")
    print(f"inference time: median {np.median(times) * 1000:.0f} ms, max {np.max(times) * 1000:.0f} ms")
    for k, (a, b) in PARTS.items():
        print(f"mean |action - recorded| {k}: {err[a:b].mean():.4f}")


def run_robot(client, args):
    from types import SimpleNamespace

    from unitree_lerobot.eval_robot.make_robot import setup_image_client, setup_robot_interface

    cfg = SimpleNamespace(image_host=args.image_host, arm="G1_29", ee="dex1", motion=True, sim=False,
                          frequency=args.hz, base_type="legs")
    img_client, cam_cfg = setup_image_client(cfg)
    robot = setup_robot_interface(cfg)
    arm_ctrl, arm_ik, ee = robot["arm_ctrl"], robot["arm_ik"], robot["ee_shared_mem"]

    def observe():
        frame = img_client.get_head_frame()
        if frame is None:
            return None, None
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        with ee["lock"]:
            grip = np.array(ee["state"][:2], np.float32)  # left, right (a missing hand stays 0)
        return rgb, np.concatenate([arm_ctrl.get_current_dual_arm_q(), grip]).astype(np.float32)

    input(f"Policy server {args.host}:{args.port}, task {args.task!r}. Press Enter to start, Ctrl-C to stop: ")
    period = 1.0 / args.hz
    try:
        while True:
            rgb, state = observe()
            if rgb is None:
                time.sleep(period)
                continue
            for a in client.get_action(rgb, state, args.task)[:args.chunk]:
                t0 = time.perf_counter()
                arm_ctrl.ctrl_dual_arm(a[:14], arm_ik.solve_tau(a[:14]))
                ee["left"].value, ee["right"].value = float(a[14]), float(a[15])
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        print("stopping: arms go home and hand the arms back to Unitree's controller")
        arm_ctrl.ctrl_dual_arm_go_home()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--robot", action="store_true", help="drive the G1 (rt/arm_sdk and the Dex1-1)")
    mode.add_argument("--dataset", help="LeRobot v2 dataset dir (after prepare_dataset.sh)")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--task", default="", help="language instruction (dataset mode default: the recorded one)")
    p.add_argument("--host", default="127.0.0.1", help="GR00T policy server")
    p.add_argument("--port", type=int, default=5556)
    p.add_argument("--image-host", default="192.168.123.164", help="PC2 running teleimager")
    p.add_argument("--hz", type=float, default=30.0)
    p.add_argument("--chunk", type=int, default=8, help="actions executed per inference (of 16)")
    args = p.parse_args()
    client = Gr00tClient(args.host, args.port)
    print("policy server:", client.call("ping"))
    run_dataset(client, args) if args.dataset else run_robot(client, args)


if __name__ == "__main__":
    main()
