# 3-A. Grasping with GraspGenX + cuRobo

[日本語](3a-graspgenx.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Grasp from the item's point cloud, without training |
| **📥 Input** | Item point cloud from 2-A, box positions from 2-B |
| **📤 Output** | Gripper closed on an item |
| **🛠 Uses** | [GraspGenX](https://github.com/NVlabs/GraspGenX) (grasp poses), [cuRobo](https://github.com/NVlabs/curobo) (collision-free arm motion) |
| **✅ Done when** | Grasps the can, box and bag on the real robot |

![grasp in sim](../images/grasp_pair.png)
