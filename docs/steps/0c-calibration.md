# 0-C. Calibration

[日本語](0c-calibration.ja.md) · [0. Setup](0-setup.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | The hand goes to where the camera found the item |
| **📥 Input** | Head camera image, arm joint angles |
| **📤 Output** | Camera mount values, gripper open/closed values |
| **🛠 Uses** | URDF values, [cuRobo](https://github.com/NVlabs/curobo); [AprilTag](https://april.robotics.umich.edu/software/apriltag) only if off |
| **✅ Done when** | Fingertips 5 cm above an item, within about 1 cm (3 places) |
