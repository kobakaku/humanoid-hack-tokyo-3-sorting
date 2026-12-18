# 3-B. Grasping with a VLA

[日本語](3b-vla.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Grasp items with no fixed shape (bags), learned from teleoperation |
| **📥 Input** | Head camera image and arm state |
| **📤 Output** | Right arm and gripper motion |
| **🛠 Uses** | [PICO](https://www.picoxr.com/global) + [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) (data), [LeRobot](https://github.com/huggingface/lerobot), [GR00T](https://github.com/NVIDIA/Isaac-GR00T) ([pi0.5](https://github.com/Physical-Intelligence/openpi) as backup) |
| **✅ Done when** | Collect → train → run on Thor works within the event |
