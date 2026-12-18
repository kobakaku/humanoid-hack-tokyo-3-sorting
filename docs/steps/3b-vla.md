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
| Read teleimager 2.x's `{"camera": ...}` config | Otherwise `head_camera` is not found |
| With one hand, use the state of the side that publishes | The original updates only when both arrive (stays 0 with one hand) |
| `G1_IFACE` picks the DDS port; add `--image_host` | The original picks a port automatically; `--image_host` was read but not defined |

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/unitree_IL_lerobot
export HF_LEROBOT_HOME=~/humanoid-hack-tokyo-3-sorting/records/lerobot
PY=~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/python
# convert (--raw-dir is the folder above the task folder)
$PY unitree_lerobot/utils/convert_unitree_json_to_lerobot.py --raw-dir ~/humanoid-hack-tokyo-3-sorting/records --repo-id team/pick_bag --robot-type Unitree_G1_Dex1_Mono
# train (works on Thor; long runs on Vast)
~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/lerobot-train --dataset.repo_id=team/pick_bag --policy.type=act --policy.push_to_hub=false --output_dir=<out>
# run on the robot (stays in Regular, rt/arm_sdk)
G1_IFACE=enP2p1s0 $PY unitree_lerobot/eval_robot/eval_g1.py --policy.path=<out>/checkpoints/last/pretrained_model --repo_id=team/pick_bag --root="" \
  --arm=G1_29 --ee=dex1 --motion=true --send_real_robot=true --image_host=192.168.123.164 --frequency=30
```

- The policy runs on Thor's GPU; PC2 only sends images with teleimager. No async inference
- Checked without the G1: fake data in xr_teleoperate's recording format (4 episodes, 360 frames) converts; ACT trains 200 steps (0.15 s per step); inference on the recorded data runs at 30 Hz; `cam_high` (480×640) comes from a stand-in camera server
- `eval_g1.py` on the real robot needs the G1
