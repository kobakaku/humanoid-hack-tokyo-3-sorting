# 0-B. Teleoperation test

[日本語](0b-teleop.ja.md) · [0. Setup](0-setup.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Know how the G1 must move for this task (waist yaw, walking, grasp direction) |
| **📥 Input** | A person drives the G1 with PICO |
| **📤 Output** | Where to stand, joint angles for the ready and place poses, first VLA training data |
| **🛠 Uses** | [PICO](https://www.picoxr.com/global) + [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) |
| **✅ Done when** | A way to reach the basket bottom and all 6 boxes is decided |

## Running it on Thor

It is in Thor's `.conda-teleop` (Python 3.10, Pinocchio 3.1 with casadi). [s0b_teleop/xr_teleoperate.patch](../../code/real/s0b_teleop/xr_teleoperate.patch) is applied so it runs with one hand on the G1 (the original waits forever for both hands' state).

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/xr_teleoperate/teleop
export LD_LIBRARY_PATH=~/humanoid-hack-tokyo-3-sorting/.conda-teleop/lib
~/humanoid-hack-tokyo-3-sorting/.conda-teleop/bin/python teleop_hand_and_arm.py --arm G1_29 --ee dex1 --motion \
  --network-interface enP2p1s0 --display-mode pass-through --record --task-dir ~/humanoid-hack-tokyo-3-sorting/records --task-name pick_bag
```

- `--motion` uses `rt/arm_sdk` (stays in Regular). The xr_teleoperate README gives Regular as R1+X; Running mode (R2+A) is not supported
- In the PICO browser open `https://<Thor IP>:8012/?ws=wss://<Thor IP>:8012` ([xr_teleoperate README](https://github.com/unitreerobotics/xr_teleoperate)). With `pass-through`, PICO only needs to reach Thor
- In the terminal: `r` starts, `s` starts and saves a recording, `q` quits. It reads keys, so run it under `ssh -t` or tmux
- PC2 must run [teleimager](https://github.com/unitreerobotics/teleimager). PC2 has v2.1.2 ([G1](../setup/g1.md#3-head-camera)). xr_teleoperate reads the 2.0 config keys, so [xr_teleoperate.patch](../../code/real/s0b_teleop/xr_teleoperate.patch) maps them. With it the head image arrived at 30 frames/s (2026-12-19, no headset)
- Checked without the G1: the arm IK solves (2 ms per solve), and it gets the camera config from a stand-in server that speaks teleimager's protocol
