"""Check xr_teleoperate recordings, convert them to a LeRobot dataset, and upload it to the Hugging Face Hub.

Input is the folder xr_teleoperate --record writes to (--task-dir): <raw-dir>/<task-name>/episode_XXXX/data.json
with colors/*.jpg. Episodes that fail the checks are listed and left out; the rest are converted with
unitree_IL_lerobot's converter into $HF_LEROBOT_HOME/<repo-id>, read back, and with --push uploaded as a
private dataset. The upload replaces the files of the same names in the Hub repo.

Run with .conda-lerobot:
  .conda-lerobot/bin/python code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir records --repo-id <user>/<name> [--push]
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_LEROBOT_HOME", str(REPO / "records" / "lerobot"))
sys.path.insert(0, str(REPO / "external" / "unitree_IL_lerobot"))

# Parts of each frame the Unitree_G1_Dex1 converter reads, and their lengths.
PARTS = {
    ("states", "left_arm"): 7,
    ("states", "right_arm"): 7,
    ("states", "left_ee"): 1,
    ("states", "right_ee"): 1,
    ("actions", "left_arm"): 7,
    ("actions", "right_arm"): 7,
    ("actions", "left_ee"): 1,
    ("actions", "right_ee"): 1,
}
HEAD_CAMERA = "color_0"


def check_episode(path: Path, min_frames: int) -> tuple[str | None, dict]:
    """Return (reason it fails or None, summary) for one episode folder."""
    json_path = path / "data.json"
    if not json_path.exists():
        return "no data.json", {}
    try:
        episode = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "data.json is not complete (recording was not saved with s)", {}
    frames = episode.get("data", [])
    if len(frames) < min_frames:
        return f"{len(frames)} frames, fewer than {min_frames}", {}
    for i, frame in enumerate(frames):
        for (key, part), length in PARTS.items():
            qpos = (frame.get(key) or {}).get(part, {}).get("qpos")
            if qpos is None or len(qpos) != length:
                return f"frame {i}: {key}.{part}.qpos is not {length} values", {}
        image = frame.get("colors", {}).get(HEAD_CAMERA)
        if not image or not (path / image).exists():
            return f"frame {i}: head image missing", {}
    grip = [f["actions"]["left_ee"]["qpos"][0] for f in frames]
    arm = [f["states"]["left_arm"]["qpos"] for f in frames]
    arm_travel = max(max(a[j] for a in arm) - min(a[j] for a in arm) for j in range(7))
    return None, {
        "frames": len(frames),
        "seconds": len(frames) / episode.get("info", {}).get("image", {}).get("fps", 30),
        "task": episode.get("text", {}).get("goal", ""),
        "left_gripper_action": (min(grip), max(grip)),
        "left_arm_max_joint_travel": arm_travel,
    }


def find_episodes(raw_dir: Path, tasks: list[str] | None) -> list[Path]:
    task_dirs = [raw_dir / t for t in tasks] if tasks else sorted(p for p in raw_dir.iterdir() if p.is_dir())
    return [e for t in task_dirs for e in sorted(t.glob("episode_*")) if e.is_dir()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="xr_teleoperate --task-dir (holds one folder per --task-name)")
    parser.add_argument("--task", action="append", help="only this task folder under --raw-dir (repeatable; default all)")
    parser.add_argument("--repo-id", required=True, help="Hub dataset id, <user or org>/<name>")
    parser.add_argument("--robot-type", default="Unitree_G1_Dex1_Mono")
    parser.add_argument("--min-frames", type=int, default=30, help="leave out episodes shorter than this")
    parser.add_argument("--check-only", action="store_true", help="check the episodes and stop")
    parser.add_argument("--push", action="store_true", help="upload to the Hub after converting")
    parser.add_argument("--public", action="store_true", help="create the Hub repo as public (default private)")
    parser.add_argument("--tag", action="append", default=[], help="extra tag for the dataset card (repeatable)")
    args = parser.parse_args()

    episodes = find_episodes(args.raw_dir, args.task)
    if not episodes:
        sys.exit(f"no episode_* folders under {args.raw_dir}")

    good, total_frames = [], 0
    for path in episodes:
        reason, info = check_episode(path, args.min_frames)
        name = path.relative_to(args.raw_dir)
        if reason:
            print(f"SKIP {name}: {reason}")
            continue
        good.append(path)
        total_frames += info["frames"]
        lo, hi = info["left_gripper_action"]
        print(f"OK   {name}: {info['frames']} frames ({info['seconds']:.1f} s), task {info['task']!r}, "
              f"left gripper action {lo:.2f}..{hi:.2f}, left arm max joint travel {info['left_arm_max_joint_travel']:.2f} rad")
    print(f"{len(good)} of {len(episodes)} episodes pass, {total_frames} frames")
    if not good:
        sys.exit("nothing to convert")
    if args.check_only:
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from unitree_lerobot.utils.convert_unitree_json_to_lerobot import json_to_lerobot

    # The converter reads <dir>/<task>/<episode>; link only the episodes that passed.
    with tempfile.TemporaryDirectory() as staging:
        for path in good:
            task_dir = Path(staging) / path.parent.name
            task_dir.mkdir(exist_ok=True)
            (task_dir / path.name).symlink_to(path.resolve())
        json_to_lerobot(raw_dir=Path(staging), repo_id=args.repo_id, robot_type=args.robot_type, push_to_hub=False)

    root = Path(os.environ["HF_LEROBOT_HOME"]) / args.repo_id
    dataset = LeRobotDataset(repo_id=args.repo_id, root=root)
    if dataset.meta.total_episodes != len(good) or dataset.meta.total_frames != total_frames:
        sys.exit(f"converted dataset has {dataset.meta.total_episodes} episodes / {dataset.meta.total_frames} frames, "
                 f"expected {len(good)} / {total_frames}")
    sample = dataset[0]
    print(f"converted to {root}: {dataset.meta.total_episodes} episodes, {dataset.meta.total_frames} frames, "
          f"features {sorted(k for k in sample if k.startswith(('observation', 'action')))}")

    if not args.push:
        print("not uploaded (add --push)")
        return
    from huggingface_hub import HfApi

    tags = ["unitree-g1", "dex1", "teleoperation", *args.tag]  # LeRobot adds its own "LeRobot" tag
    dataset.push_to_hub(tags=tags, private=not args.public, license=None, upload_large_folder=True)
    info = HfApi().repo_info(args.repo_id, repo_type="dataset")
    print(f"uploaded to https://huggingface.co/datasets/{args.repo_id} ({'private' if info.private else 'PUBLIC'})")
    if info.private == args.public:
        print("note: the repo already existed, so its visibility was not changed")


if __name__ == "__main__":
    main()
