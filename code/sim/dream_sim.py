"""Dream-1 custom IK protocol for a virtual G1. Never connects to robot hardware."""

import base64
import getpass
import io
import os
import sys
import time

import numpy as np
from PIL import Image


def jpeg(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).resize((640, 360), Image.Resampling.BILINEAR).save(
        stream, "JPEG", quality=85
    )
    return base64.b64encode(stream.getvalue()).decode("ascii")


BLACK = jpeg(np.zeros((360, 640, 3), dtype=np.uint8))


def feed(client, ep, rgb, prompt, timestamp):
    # Missing wrist views are black. The stationary right wrist is not a second actuator.
    frames = {
        "video.overhead": jpeg(rgb),
        "video.wrist_l": BLACK,
        "video.wrist_r": BLACK,
    }
    state = {"prompt": prompt}
    for side in ("left", "right"):
        pos, rot = ep.pose(side)
        grip = (
            float(np.clip((ep.d.qpos[ep.q[7:]].mean() + 0.02) / 0.0445, 0, 1))
            if side == "left"
            else 0.0
        )
        state[f"state.{side}_arm"] = [
            0.0
        ] * 6  # Required placeholder slots for other_embodiment.
        state[f"state.{side}_grip"] = [grip]
        state[f"state.{side}_gripper"] = [grip]
        state[f"state.{side}_eef_xyz"] = pos.tolist()
        state[f"state.{side}_eef_rot6"] = rot[:, :2].T.ravel().tolist()
    client.set_observation(frames, state, timestamp=timestamp)


def decode(answer):
    parts = answer["per_key"]
    xyz, rot, grip = [
        np.asarray(parts["action.left_" + key], dtype=float)
        for key in ("eef_xyz", "eef_rot6", "grip")
    ]
    if (
        xyz.shape != (48, 3)
        or rot.shape != (48, 6)
        or grip.shape not in ((48,), (48, 1))
    ):
        raise ValueError(
            "Expected 48 left TCP poses and grip values, not YAM joint commands"
        )
    if not all(np.isfinite(x).all() for x in (xyz, rot, grip)):
        raise ValueError("Nonfinite Dream prediction")
    if np.any(np.linalg.norm(np.cross(rot[:, :3], rot[:, 3:]), axis=1) < 1e-7):
        raise ValueError("Degenerate rotation")
    return xyz, rot, grip.ravel()


def run(ep, frame, prompt, calls, folder):
    import dream

    key = os.environ.get("DREAM_API_KEY")
    if not key and sys.stdin.isatty():
        key = getpass.getpass("Dream API key (hidden, one simulation only): ").strip()
    if not key:
        raise RuntimeError("Set DREAM_API_KEY temporarily in your shell")
    client = dream.DreamClient(api_key=key)
    info = {
        "stop": "call_budget",
        "latency_s": [],
        "ticks": 0,
        "checkpoint": "dreamlabs/dream-1-beta",
    }
    try:
        client.policy(
            {
                "checkpoint": info["checkpoint"],
                "strict": False,
                "robot": "other_embodiment",
                "action_hz": 20,
                "timeout_ms": 45000,
                "_record": False,
            }
        )
        first = frame()
        for t in range(9):
            feed(client, ep, first, prompt, t / 5)
        for index in range(calls):
            start = time.monotonic()
            answer = client.get_action()
            info["latency_s"].append(time.monotonic() - start)
            xyz, rot, grip = decode(answer)
            np.savez_compressed(
                folder / f"chunk-{index}.npz", xyz=xyz, rot=rot, grip=grip
            )
            # Execute 20 rows (one simulated second) then replan from fresh observations.
            for i in range(20):
                ep.move6(xyz[i], rot[i], grip[i])
                info["ticks"] += 1
                if ep.collisions:
                    info["stop"] = "obstacle_contact"
                    return info
                if info["ticks"] % 4 == 0:
                    rgb = frame()
                    feed(client, ep, rgb, prompt, 1.6 + info["ticks"] / 20)
                    Image.fromarray(rgb).save(folder / f"tick-{info['ticks']:04d}.jpg")
    finally:
        client.close()
    return info
