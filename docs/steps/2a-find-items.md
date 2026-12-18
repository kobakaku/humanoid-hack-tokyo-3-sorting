# 2-A. Item detection

[日本語](2a-find-items.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Know where each item in the basket is, in 3D |
| **📥 Input** | RGB and depth from the head [D435i](https://www.intelrealsense.com/depth-camera-d435i/) |
| **📤 Output** | A point cloud per item |
| **🛠 Uses** | [SAM3](https://github.com/facebookresearch/sam3) + depth |
| **✅ Done when** | Items on the white cloth are found every time |

![SAM3 masks](../images/sam3_pair.png)
