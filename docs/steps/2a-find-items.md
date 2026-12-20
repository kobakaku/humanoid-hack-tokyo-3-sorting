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

## Astra review of saved frames: exposed can lids only

Use two consecutive frames from a [stationary recording](0b-teleop.md). [astra.py](../../code/real/s2a_find_items/astra.py) fits a red ellipse, checks depth against the inclined face of a 69 mm lid and requires agreement within 5 mm across frames. These are experimental proposal filters, not a localization accuracy claim. Duplicate streams stop the review. Old RGB-D archives without arrival times support retrospective review only.

```bash
clip=records/trajectory-EXAMPLE
PYTHONPATH=code .venv/bin/python -m real.s2a_find_items.astra "$clip/000000.npz" "$clip/000001.npz" --preview "$clip/options.png"
```

By default this stays offline. For manual review, repeat with `--answer TOKEN:A` using the printed token and selected letter or `--answer NONE` to abstain. For automatic review on the operator’s Mac, use `--astra` instead. This sends the marked RGB image and allowed answers to `openai-codex/gpt-6.3-astra` via authenticated Pi without tools or session storage. Use only images approved for sharing. No depth, joint data or clip files are sent. No candidates means no call. A timeout, unknown label or mismatched token stops review without a fallback. Never run Pi on Thor.

`selected_lid` is a camera-frame observation (metres right, down, forward). It does not establish fingertip clearance, calibration, reachability or a grasp pose. Do not feed it to a motor controller.
