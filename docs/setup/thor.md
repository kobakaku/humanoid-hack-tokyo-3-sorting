# Jetson Thor

[日本語](thor.ja.md)

![Thor on the G1 network](../images/thor/thor_network.svg)

## 1. Log in

| | |
|---|---|
| Wired (on the G1 LAN) | `ssh user@192.168.123.222` |
| USB-C (backup) | `ssh user@192.168.55.1` |
| User | `user` (ask kobakaku for the password; no sudo) |

## 2. Start

```bash
cd ~/humanoid-hack-tokyo-3-sorting && git pull
```

```bash
source .venv/bin/activate
```

- Work inside this folder. Code comes from GitHub with `git pull` (Thor cannot push)
- The port to the G1 is `enP2p1s0`. Pass it where a program asks (`-n`, `--iface`)
- Product classifier (trained on Thor, kept out of git): for each of `can`, `bag`, `caramel`, put only that product in the basket and run `python code/real/s6_integration/record_products.py <kind>`. Then run `python code/real/s6_integration/product_classifier.py train records/products`. sort_loop's `classify_items` picks up `records/products/model.npz` at its next start
- Hand shots (PC or phone camera, many angles) add to the head-camera recordings, they do not replace them: `shoot_products.py shoot <kind>`, `shoot_products.py label` (the LLM finds and names the product), `shoot_products.py sheet` to look the cut-outs over, then `product_classifier.py train records/products --hand records/products_hand`. `classify_items` leaves out a model trained on hand shots alone, and shows example shots to the LLM only when `PRODUCT_REFS` is set

## 3. What is inside

```
~/humanoid-hack-tokyo-3-sorting/   this repo
  .venv/                           Python 3.12 environment (the table below, except teleoperation and VLA)
  .conda-teleop/                   teleoperation (xr_teleoperate)
  .conda-lerobot/                  VLA (unitree_IL_lerobot)
  external/                        outside libraries (not in git). pc2/ holds wheels for PC2 ([G1](g1.md#3-head-camera))
```

| Step | Library | Version |
|---|---|---|
| Talking to the G1 | [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) (CycloneDDS 0.10.2) | |
| Head camera ([code/real/camera.py](../../code/real/camera.py), from teleimager on PC2) | [pyzmq](https://github.com/zeromq/pyzmq), [zstandard](https://github.com/indygreg/python-zstandard) | 27.3.0 / 0.26.0 |
| [1. Number reading](../steps/1-read-number.md) | [easyocr](https://github.com/JaidedAI/EasyOCR) | 1.7.2 |
| [2-A. Item detection](../steps/2a-find-items.md) | [sam3](https://github.com/facebookresearch/sam3) (weights included) | `e5c4f02` |
| [2-B. Box detection](../steps/2b-find-boxes.md) | [pupil-apriltags](https://github.com/pupil-labs/apriltags) | 1.0.4 |
| [3-A. Grasping](../steps/3a-graspgenx.md) | [graspgenx](https://github.com/NVlabs/GraspGenX) (weights included) | `16349a5` |
| [3-A](../steps/3a-graspgenx.md), [5. Arm motion](../steps/5-place.md) | [cuRobo](https://github.com/NVlabs/curobo) | `057a96f` |
| [4. Grasp check, hand](../steps/4-check.md) | [Dex1-1 hand server](#5-dex1-1-hand) | |
| [0-B. Teleoperation](../steps/0b-teleop.md#running-it-on-thor) | [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) (`.conda-teleop`, Python 3.10) | `7e5026e` |
| [0-B. Web teleop](../steps/0b-teleop.md#web-teleop-browser-without-pico) | [viser](https://github.com/viser-project/viser), [MuJoCo](https://github.com/google-deepmind/mujoco) (`.conda-teleop`; installing them changed rich 15.0.0 → 14.3.4) | 1.1.1 / 3.17.0 |
| [3-B. VLA](../steps/3b-vla.md#running-it-on-thor-unitree_il_lerobot-lerobot-041) | [unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot) (`.conda-lerobot`, Python 3.10, LeRobot 0.4.1) | `41c2805` |
| [3-B. GR00T N1.6](../steps/3b-vla.md#gr00t-n16-isaac-gr00t-branch-gr00t_1d6) | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) (`external/Isaac-GR00T/.venv`, Python 3.12, torch 2.10) | `9b37aa1` |
| All | [torch / torchvision](https://pytorch.org/) (CUDA 13) | 2.15.0 / 0.29.2 |

- Machine: Jetson Thor (JetPack 7.1, Ubuntu 24.04, CUDA 13.0, 122 GB memory)
- numpy is pinned to 1.26.4 (GraspGenX and SAM3 need 1.x). Do not upgrade it
- `activate` sets `HF_HUB_OFFLINE=1`. The SAM3 weights are local, so it loads without internet (11 s)

## 4. What was checked (2026-12-18, without the G1)

| Check | How | Result |
|---|---|---|
| G1 messages (DDS) | `unitree_sdk2_python` sends and receives a G1 `LowState` inside Thor | 20 of 20 received |
| GPU | torch: 20 matrix multiplies of 4096² | 0.51 s |
| [1. Number reading](../steps/1-read-number.md) | EasyOCR on the GPU reads a white "4" on a dark screen | read "4", 22 ms |
| [2-A. Item detection](../steps/2a-find-items.md) | SAM3 with text prompts on a simulation head-camera image | 0.25 s per prompt (9.6 s first load). Found 1 of 3 items in this rendered image |
| [2-B. Box detection](../steps/2b-find-boxes.md) | read tag36h11 IDs 1–6 from a generated image | all 6, 33 ms |
| [3-A. Grasping](../steps/3a-graspgenx.md) | GraspGenX on the point cloud from the SAM3 mask + depth | 40 grasps, 0.23 s |
| [3-A](../steps/3a-graspgenx.md), [5. Arm motion](../steps/5-place.md) | cuRobo's inverse-kinematics example (with an obstacle, and 50 at once) | solved, 0.000 mm error; 50 of 50 |
| [Hand server](#5-dex1-1-hand) | started with `DEX1_DETECT_ONLY=1` and no hand | stops with "Motors not found", as expected without a hand |
| Full run (simulation) | one simulated attempt (read the number, find the boxes, SAM3, GraspGenX with Dex1-1, cuRobo on the G1 right arm, place), same code as the simulation machine, 3 seeds | all 3 ran to the end, 20 to 60 s each. All 3 failed, as did the same 3 on the simulation machine (2 for the same reason: number not read, no arm path). The simulated pipeline itself is still being fixed |

**1. Number reading**

![EasyOCR](../images/thor/easyocr.png)

**2-A. Item detection** (colored: what SAM3 found)

![SAM3](../images/thor/sam3.png)

**2-B. Box detection**

![AprilTag](../images/thor/apriltag.png)

**3-A. Grasping** (gray: item points, green: gripper approach, red: finger tips)

![GraspGenX](../images/thor/graspgenx.png)

## 5. Dex1-1 hand

The hand server runs on PC2, not on Thor ([G1, section 4](g1.md#4-dex1-1-hand)). Thor's `external/dex1/` keeps a Thor build and the ch343 driver built for Thor's kernel; they are not used.
