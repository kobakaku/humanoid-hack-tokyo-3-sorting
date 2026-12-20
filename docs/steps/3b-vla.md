# 3-B. Grasping with a VLA

[日本語](3b-vla.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Grasp items with no fixed shape (bags), learned from teleoperation |
| **📥 Input** | Head camera image and arm state |
| **📤 Output** | Right arm and gripper motion |
| **🛠 Uses** | [PICO](https://www.picoxr.com/global) + [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) (data), [LeRobot](https://github.com/huggingface/lerobot), [GR00T](https://github.com/NVIDIA/Isaac-GR00T) ([pi0.5](https://github.com/Physical-Intelligence/openpi) as backup) |
| **✅ Done when** | Collect → train → run on Thor works within the event |

## Running it on Thor ([unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot), LeRobot 0.4.1)

It is in Thor's `.conda-lerobot` (Python 3.10, torch 2.14.1 CUDA 13, Pinocchio 3.1). [s3b_grasp_vla/unitree_IL_lerobot.patch](../../code/real/s3b_grasp_vla/unitree_IL_lerobot.patch) is applied:

| Change | Why |
|---|---|
| robot_type `Unitree_G1_Dex1_Mono` (one head camera, `cam_high`) | The original `Unitree_G1_Dex1` cuts the head image in half as a stereo pair; the D435i is one camera |
| At inference, a non-stereo head image goes straight to `cam_high` | Same |
| Read teleimager 2.x's `{"camera": ...}` config. Map the 2.1 keys (`enable_color_zmq`, `color_zmq_port`) to the 2.0 names and mark absent wrist cameras off | Otherwise `head_camera` is not found. With teleimager 2.1.2 on PC2 it stopped at `KeyError: 'enable_zmq'` |
| With one hand, use the state of the side that publishes | The original updates only when both arrive (stays 0 with one hand) |
| `G1_IFACE` picks the DDS port; add `--image_host` | The original picks a port automatically; `--image_host` was read but not defined |

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/unitree_IL_lerobot
export HF_LEROBOT_HOME=~/humanoid-hack-tokyo-3-sorting/records/lerobot
PY=~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/python
# convert (see Collecting data below; --push also uploads it)
$PY ~/humanoid-hack-tokyo-3-sorting/code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir ~/humanoid-hack-tokyo-3-sorting/records --repo-id team/pick_bag
# train: ACT (0.15 s per step on Thor, batch 8)
~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/lerobot-train --dataset.repo_id=team/pick_bag --policy.type=act --policy.push_to_hub=false --output_dir=<out>
# train: SmolVLA (0.45 s per step on Thor, batch 8; head camera passed as camera1, the other two left empty)
~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/lerobot-train --dataset.repo_id=team/pick_bag --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
  --rename_map='{"observation.images.cam_high": "observation.images.camera1"}' --policy.empty_cameras=2 --steps=5000 --batch_size=8 --output_dir=<out>
# run on the robot (stays in Regular, rt/arm_sdk)
G1_IFACE=enP2p1s0 $PY unitree_lerobot/eval_robot/eval_g1.py --policy.path=<out>/checkpoints/last/pretrained_model --repo_id=team/pick_bag --root="" \
  --arm=G1_29 --ee=dex1 --motion=true --send_real_robot=true --image_host=192.168.123.164 --frequency=30
```

- The policy runs on Thor's GPU; PC2 only sends images with teleimager. No async inference
- Checked without the G1: fake data in xr_teleoperate's recording format (4 episodes, 360 frames) converts; ACT trains 200 steps (0.15 s per step); inference on the recorded data runs at 30 Hz; `cam_high` (480×640) comes from a stand-in camera server
- `eval_g1.py` on the real robot needs the G1. From reading the code, its robot path (`eval_policy`) does not match the current arguments of `setup_image_client` and `process_images_and_observations` in `make_robot.py` (it reads a tuple as a dict). If it fails, call them the way `run_robot` in the GR00T [run_g1.py](../../code/real/s3b_grasp_vla/gr00t/run_g1.py) does

## Collecting data and uploading it to Hugging Face

1. **Record** with the teleop command in [0-B](0b-teleop.md#running-it-on-thor), adding the recording options. `--task-goal` is the sentence the policy is trained with:

   ```bash
   ... --record --task-dir ~/humanoid-hack-tokyo-3-sorting/records --task-name pick_bag --task-goal "pick up the bag"
   ```

   After `r`, press `s` to start an episode and `s` again to save it. Each episode goes to `records/pick_bag/episode_XXXX/` (`data.json` and `colors/*.jpg`)
2. **Check, convert and upload** with [s3b_grasp_vla/dataset_to_hub.py](../../code/real/s3b_grasp_vla/dataset_to_hub.py) (`.conda-lerobot`):

   ```bash
   cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-lerobot/lib
   .conda-lerobot/bin/hf auth login                     # once, with a write token
   .conda-lerobot/bin/python code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir records --repo-id <user or org>/pick_bag --check-only
   .conda-lerobot/bin/python code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir records --repo-id <user or org>/pick_bag --push
   ```

- It checks every episode first and prints one line each: frames, length, task, the left gripper's range and how far the left arm moved. Episodes whose `data.json` is not complete (teleop quit before the second `s`), that are shorter than `--min-frames` (default 30, 1 s), or that lack a value or a head image are left out with the reason
- The rest go through unitree_IL_lerobot's converter (robot_type `Unitree_G1_Dex1_Mono`, 30 fps, head image as AV1 video) into `records/lerobot/<repo-id>`. It rebuilds that folder from all passing episodes each time, then reads it back and checks the episode and frame counts
- `--push` uploads it as a **private** dataset (`--public` for public). The upload replaces the Hub repo's files, so the Hub has what was converted last. If the repo already exists, its visibility is not changed
- `--task <name>` takes only some task folders; `--tag` adds tags to the dataset card
- Checked without the G1 (fake recordings, 5 episodes): 3 pass, an unsaved one and a 10-frame one are left out with the reason, and the 3 convert (270 frames) and read back. With `--push` they uploaded as a private dataset, and loading it from the Hub into an empty folder gave the same 3 episodes and 270 frames. Not yet checked: recordings from the real G1

## GR00T N1.6 ([Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) branch `gr00t_1d6`)

Installed in Thor's `external/Isaac-GR00T/.venv` (Python 3.12, torch 2.10) with the [official Thor steps](https://github.com/NVIDIA/Isaac-GR00T/tree/gr00t_1d6#jetson-agx-thor). For our G1 we use `NEW_EMBODIMENT` with the config in [gr00t/](../../code/real/s3b_grasp_vla/gr00t/), not `UNITREE_G1` (that one is for whole-body data): 14 arm joints and both grippers, one head camera, 16 future actions; arms relative to the current pose, grippers absolute.

```bash
cd ~/humanoid-hack-tokyo-3-sorting
G=code/real/s3b_grasp_vla/gr00t
# 1. LeRobot v3 (from the convert above) -> GR00T layout (v2 + meta/modality.json)
$G/prepare_dataset.sh records/lerobot team/pick_bag $PWD/records/gr00t
# 2. train (short checks on Thor; the real run goes to an H100 on Vast through kobakaku)
cd external/Isaac-GR00T && source .venv/bin/activate && source scripts/activate_thor.sh
python gr00t/experiment/launch_finetune.py --base-model-path nvidia/GR00T-N1.6-3B --dataset-path ../../records/gr00t/team/pick_bag \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path ../../$G/g1_dex1_config.py --num-gpus 1 --output-dir ../../records/gr00t_train \
  --max-steps 5000 --save-steps 1000 --global-batch-size 64 --dataloader-num-workers 8 --no-use-wandb
# 3. policy server (GR00T env)
python gr00t/eval/run_gr00t_server.py --model-path ../../records/gr00t_train/checkpoint-5000 --embodiment-tag NEW_EMBODIMENT --port 5556
# 4. in another terminal, drive the G1 (.conda-lerobot; stays in Regular, rt/arm_sdk; Enter starts, Ctrl-C sends the arms home)
cd ~/humanoid-hack-tokyo-3-sorting
G1_IFACE=enP2p1s0 .conda-lerobot/bin/python $G/run_g1.py --robot --task "pick up the bag" --image-host 192.168.123.164
# without the G1: feed a recorded episode and compare the policy's actions with the recording
.conda-lerobot/bin/python $G/run_g1.py --dataset records/gr00t/team/pick_bag --episode 0
```

| Checked without the G1 (Thor, 2026-12-19) | Result |
|---|---|
| Official example (`GR00T-N1.6-3B`, GR1 demo, 8-step actions) | 0.158 s per inference (6.3 Hz); using 8 steps per inference covers 30 Hz control |
| Fake data (4 episodes, 360 frames) through `prepare_dataset.sh`, then 20 training steps (batch 8) | Loads and trains. About 1.1 s per step; memory peaks at 49 GB (Thor has 122 GB) |
| `run_g1.py --dataset` against a policy server with that checkpoint | 139 ms per inference (median) |

- For 50 episodes (about 30k frames), batch 64 for 5,000 steps covers the data about 10 times. Expected 25–40 min on an H100 (from the official H100 numbers, not measured). On Thor it would take about half a day
- `run_g1.py --robot` needs the G1
