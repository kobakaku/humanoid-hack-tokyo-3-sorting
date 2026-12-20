"""Passive measured trajectories and aligned head RGB-D. No command topics or replay."""

import argparse
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from real.hand_feedback import HandFeedback

JOINTS = range(12, 29)  # Waist, left arm, right arm, in LowState order.


class Measurements:
    """Keep the small state streams in memory; never do disk I/O in DDS callbacks."""

    def __init__(self):
        self.lock = threading.Lock()
        self.feedback = HandFeedback()
        self.joints = []
        self.hand = []
        self.next_sample = 0.0

    def lowstate(self, msg):
        with self.lock:
            now = time.monotonic()
            if now < self.next_sample:
                return
            self.next_sample = (
                self.next_sample if now - self.next_sample < 0.010 else now
            ) + 0.010
            motors = [msg.motor_state[i] for i in JOINTS]
            self.joints.append(
                (
                    time.time(),
                    now,
                    msg.tick,
                    msg.mode_machine,
                    [m.q for m in motors],
                    [m.dq for m in motors],
                )
            )

    def dex1(self, msg):
        with self.lock:
            wall, now = time.time(), time.monotonic()
            self.feedback.update(msg)
            sample, _ = self.feedback.read()
            if len(msg.states) != 1 or len(msg.states[0].reserve) != 2:
                self.hand.append((wall, now, np.nan, np.nan, np.nan, -1, 0, 0, 0))
                return
            m = msg.states[0]
            # Retain raw diagnostics on a fault, but never mark them as trusted.
            self.hand.append(
                (
                    wall,
                    now,
                    m.q,
                    m.dq,
                    m.tau_est,
                    *m.reserve,
                    m.lost,
                    sample.stream if sample else 0,
                )
            )

    def snapshot(self):
        with self.lock:
            joints, hand = self.joints.copy(), self.hand.copy()
        return {
            "joint_ids": np.array(JOINTS),
            "joint_time": np.array([j[:4] for j in joints], float).reshape(-1, 4),
            "q": np.array([j[4] for j in joints], float).reshape(-1, len(JOINTS)),
            "dq": np.array([j[5] for j in joints], float).reshape(-1, len(JOINTS)),
            "hand": np.array(hand, float).reshape(-1, 9),
        }


def brackets(times, frames):
    """Indices bracketing both arrivals, or -1 when no such pair exists."""
    result = np.full(frames.shape, -1, dtype=int)
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        return result
    before = np.searchsorted(times, frames.min(axis=1), side="right") - 1
    after = np.searchsorted(times, frames.max(axis=1))
    ok = (before >= 0) & (after < len(times))
    # Never bridge a long gap on either side of a frame, even when both streams resume.
    valid = np.flatnonzero(ok)
    ok[valid] = (times[after[valid]] - times[before[valid]]) < 0.1
    result[ok] = np.column_stack((before[ok], after[ok]))
    return result


def summarize(data):
    joints, hand, frames = data["joint_time"], data["hand"], data["frame_time"]
    verified = 0
    hand_gaps = 0
    intervals = data["hand_bracket"]
    if len(intervals) and np.all(intervals >= 0):
        streams = hand[intervals[0, 0] : intervals[-1, 1] + 1, 8]
        hand_gaps = int(np.count_nonzero(np.diff(streams)))
    for first, last in intervals:
        if first >= 0 and hand[first, 8] > 0 and hand[first, 8] == hand[last, 8]:
            verified += 1
    return {
        "joint_samples": len(joints),
        "joint_hz": float(1 / np.mean(np.diff(joints[:, 1])))
        if len(joints) > 1
        else None,
        "max_joint_gap_ms": float(np.diff(joints[:, 1]).max() * 1000)
        if len(joints) > 1
        else None,
        "finite_joints": bool(
            len(joints)
            and np.isfinite(data["q"]).all()
            and np.isfinite(data["dq"]).all()
        ),
        "hand_samples": len(hand),
        "hand_stream_changes": hand_gaps,
        "unverified_hand_samples": int((hand[:, 8] == 0).sum()),
        "frames": len(frames),
        "rgb_hz": float(1 / np.mean(np.diff(frames[:, 0])))
        if len(frames) > 1
        else None,
        "max_frame_gap_ms": float(np.diff(frames, axis=0).max() * 1000)
        if len(frames) > 1
        else None,
        "max_skew_ms": float(abs(frames[:, 0] - frames[:, 1]).max() * 1000)
        if len(frames)
        else None,
        "joint_bracketed_frames": int((data["joint_bracket"][:, 0] >= 0).sum()),
        "verified_hand_bracketed_frames": verified,
    }


def capture(folder, label, states, camera, seconds):
    frames = []
    status = "incomplete"
    try:
        camera.read()  # Discard startup packets before timing the demonstration.
        print(f"Recording {label} in {folder}. Ctrl-C ends the clip.", flush=True)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rgb, depth, K, t = camera.read()
            pair = (t, t - camera.skew)
            if not np.isfinite(pair).all() or (
                frames and np.any(np.array(pair) <= frames[-1])
            ):
                raise ValueError("Camera arrival times did not advance")
            if not np.any(np.isfinite(depth) & (depth > 0)):
                raise ValueError("Frame has no valid depth")
            tmp = folder / ".frame.npz"
            # Avoid blocking the 30 Hz camera loop on lossless deflate compression.
            np.savez(tmp, rgb=rgb, depth=depth, K=K, rgb_time=t, depth_time=pair[1])
            tmp.replace(folder / f"{len(frames):06d}.npz")
            frames.append(pair)
        status = "elapsed"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        time.sleep(0.03)  # Allow the final pair to acquire trailing state samples.
        data = states.snapshot()
        pairs = np.asarray(frames, float).reshape(-1, 2)
        data.update(
            frame_time=pairs,
            joint_bracket=brackets(data["joint_time"][:, 0], pairs),
            hand_bracket=brackets(data["hand"][:, 0], pairs),
        )
        np.savez_compressed(folder / "states.npz", **data)
        report = dict(label=label, status=status, outcome="unknown", **summarize(data))
        (folder / "clip.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--capture", metavar="LABEL")
    action.add_argument("--inspect", type=Path, metavar="CLIP_DIR")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--iface", default="enP2p1s0")
    args = parser.parse_args()
    if args.inspect:
        with np.load(args.inspect / "states.npz", allow_pickle=False) as data:
            print(json.dumps(summarize(data), indent=2))
        return
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 120:
        parser.error("--seconds must be in (0, 120]")
    from real.camera import Camera
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

    root = ROOT / "records"
    root.mkdir(exist_ok=True)
    # Allow for a 640x480 RGB8 + float32 depth pair at 30 Hz and reserve disk space.
    if shutil.disk_usage(root).free < 2_000_000_000 + args.seconds * 70_000_000:
        raise SystemExit("Insufficient free space for the requested clip")
    ChannelFactoryInitialize(0, args.iface)
    states = Measurements()
    arm = ChannelSubscriber("rt/lowstate", LowState_)
    hand = ChannelSubscriber("rt/dex1/left/state", MotorStates_)
    arm.Init(states.lowstate, 1)
    hand.Init(states.dex1, 1)
    folder = Path(mkdtemp(dir=root, prefix="trajectory-"))
    report = capture(folder, args.capture, states, Camera(), args.seconds)
    if (
        not report["finite_joints"]
        or not report["frames"]
        or report["joint_bracketed_frames"] != report["frames"]
    ):
        raise SystemExit("No usable synchronized trajectory; diagnostic files retained")
    if (
        report["hand_stream_changes"]
        or report["verified_hand_bracketed_frames"] != report["frames"]
    ):
        raise SystemExit("Missing or unverified hand data; diagnostic files retained")


if __name__ == "__main__":
    main()
