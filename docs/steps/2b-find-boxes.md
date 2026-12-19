# 2-B. Box detection

[日本語](2b-find-boxes.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Know where each numbered box is |
| **📥 Input** | RGB from the head camera |
| **📤 Output** | The position of each box, by number |
| **🛠 Uses** | An [AprilTag](https://april.robotics.umich.edu/software/apriltag) on each box (36h11, ID = box number) |
| **✅ Done when** | All 6 boxes are found every time |

![boxes found](../images/boxes_found.png)

## Marker poses

[`code/real/s2b_find_boxes/marker_pose.py`](../../code/real/s2b_find_boxes/marker_pose.py) gives the pose of each marker in the head camera optical frame (x right, y down, z forward), with its ID, box number, reprojection error and ambiguity.

```bash
python code/real/camera.py --save frame.npz                                    # save a frame
python code/real/s2b_find_boxes/marker_pose.py --npz frame.npz --out poses.png # from a saved frame
python code/real/s2b_find_boxes/marker_pose.py --n 0                           # live, until Ctrl-C
```

In code: `MarkerPoser().detect(rgb, K, depth)` returns a list of `real.types.MarkerPose`.

Settings are in [`code/real/config/markers.yaml`](../../code/real/config/markers.yaml):

- `family`: `tag36h11` (the printed tags) or an OpenCV ArUco dictionary such as `DICT_4X4_50`
- `boxes`: marker ID → box number and black-square side [m]. Several IDs may share a box; an ID may appear only once
- `calibration`: IDs on the calibration sheet with their size; they must not be box IDs
- The size cannot be seen in the image: a wrong size scales the distance by the same factor. With depth, a marker whose depth disagrees with its pose by more than `depth_tolerance` is flagged

An ambiguity near 1 means the marker's tilt is not well fixed (small, far, or facing the camera straight on); its position is still usable.

Test: `python -m pytest code/real/s2b_find_boxes/test_marker_pose.py` (markers rendered at known poses).
