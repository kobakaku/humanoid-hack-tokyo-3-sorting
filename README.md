<div align="center">

# 🤖📦 humanoid-hack-tokyo-3-sorting

**A Unitree G1 that reads a number, picks an item from a messy basket, and drops it in the right box, on its own.**

[![Event](https://img.shields.io/badge/Humanoid%20Hack%20Tokyo%203-2026--12--19%E2%80%9320-1f6feb)](docs/event/README.md)
[![Task](https://img.shields.io/badge/Task%202-Sorting%20by%20display-e36209)](docs/event/README.md)
[![Robot](https://img.shields.io/badge/Robot-Unitree%20G1%20%2B%20Dex1--1-2da44e)](docs/steps/0a-connect.md)
[![Compute](https://img.shields.io/badge/Compute-Jetson%20Thor-76b900)](docs/README.md)

[日本語](README.ja.md) · [Docs](docs/README.md) · [Run the MuJoCo simulation](docs/simulation.md) · [Team](docs/team.md)

<img src="docs/images/grasp_pair.png" width="720" alt="Grasping in simulation">

</div>

## ✨ What it does

1. 🔢 **Reads** the box number shown on a display with the head camera
2. 👀 **Finds** the items in the basket and the six numbered boxes
3. ✋ **Grasps** one item: can, chip bag or candy box
4. ✅ **Checks** that it is really held
5. 📦 **Places** it in the box with that number, and repeats

## 🧭 How it works

![states](docs/images/states.svg)

| Step | Built with |
|---|---|
| [1. Number reading](docs/steps/1-read-number.md) | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| [2-A. Item detection](docs/steps/2a-find-items.md) | [SAM3](https://github.com/facebookresearch/sam3) + depth |
| [2-B. Box detection](docs/steps/2b-find-boxes.md) | [AprilTag](https://april.robotics.umich.edu/software/apriltag) |
| [3-A. Grasping](docs/steps/3a-graspgenx.md) | [GraspGenX](https://github.com/NVlabs/GraspGenX) + [cuRobo](https://github.com/NVlabs/curobo) |
| [3-B. Grasping (option)](docs/steps/3b-vla.md) | VLA trained from [PICO](https://www.picoxr.com/global) teleoperation |
| [4. Grasp check](docs/steps/4-check.md) | Dex1-1 finger position |
| [5. Placing](docs/steps/5-place.md) | [cuRobo](https://github.com/NVlabs/curobo) |
| [6. Integration](docs/steps/6-integration.md) | State machine with retries |

## 🗂️ Repository layout

```
code/sim/    offline MuJoCo scenes and left-hand reach checks
code/real/   the system that runs on the G1, one directory per step
  s0a_connect/  s0b_teleop/  s0c_calibration/
  s1_read_number/  s2a_find_items/  s2b_find_boxes/
  s3a_grasp_graspgenx/  s3b_grasp_vla/
  s4_check/  s5_place/  s6_integration/
docs/
  README.md   overview: states, steps, machines
  steps/      one page per step (same numbers as code/real/)
  event/      the event rules: task, levels, schedule
  team.md     who does what
```

## 👥 Team Pickers

[@kobakaku](https://github.com/kobakaku) · [@SatArw](https://github.com/SatArw) · [@Sourish0911](https://github.com/Sourish0911) · [@toba007](https://github.com/toba007) · [@ash-ishh](https://github.com/ash-ishh)
