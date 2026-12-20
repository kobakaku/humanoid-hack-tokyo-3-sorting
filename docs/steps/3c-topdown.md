# 3-C. Top-down grasp from depth (left hand)

[日本語](3c-topdown.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Pick the item named on the screen out of the basket with the left Dex1-1, without training |
| **📥 Input** | Head camera color + depth, the item name (from the screen or typed) |
| **📤 Output** | Gripper closed on the item, lifted 15 cm |
| **🛠 Uses** | [Claude API](https://platform.claude.com/docs) (read the screen, pick the instance), [SAM3](https://github.com/facebookresearch/sam3) (item mask), xr_teleoperate's G1_29_ArmIK (arm joints), rt/arm_sdk |
| **✅ Done when** | Picks the requested item on the real robot. Not tried on the robot yet: only planning and perception on a live frame have run |

The split into small tools (observe, locate, pixel to point, move with a dry run, gripper) follows the pattern of [rax](https://github.com/robot-agent-exploration/rax). rax itself runs the G1 only in Isaac Sim on x86_64, so none of its code is used.

## How it works

1. **perceive.py** (`.venv`) reads one head-camera frame. Claude reads the item name off the screen (`--screen`) and gives a pixel box for the most reachable instance in the basket. SAM3 masks that instance, and depth turns the mask into points in the pelvis frame G1_29_ArmIK solves in (camera mount from the URDF `d435_link`, not calibrated). The top 4 cm of the item gives the grasp point (2 cm below its top) and the closing axis (its narrowest horizontal direction). It writes `logs/grasp_target.json` and an annotated `logs/grasp_target.jpg`.
2. **pick.py** (`.conda-teleop`) solves IK for the pre-grasp (12 cm back along the approach), a straight move in, and a 15 cm lift. It tries straight down first, then tilts of 15, 30 and 45°, and takes the first that stays within 1 cm and 10° along every move. Each move waits for Enter.

## Run

The G1 stands in balance mode with the basket in front, within left-hand reach. The hand server runs on PC2 ([G1, section 4](../setup/g1.md#4-dex1-1-hand)), and teleimager serves the head camera. Someone holds the remote's emergency stop.

Claude runs either on the Claude API (`ANTHROPIC_API_KEY`) or on Amazon Bedrock (a Bedrock API key in `AWS_BEARER_TOKEN_BEDROCK`, region `AWS_REGION`, default `ap-northeast-1`). Bedrock is used whenever `AWS_BEARER_TOKEN_BEDROCK` is set. Keep the key in a file only you can read (`install -m 600 /dev/null ~/.bedrock_key`, then write it in), and load it only for the command that needs it. Do not export it from `~/.bashrc`.

```bash
cd ~/humanoid-hack-tokyo-3-sorting && AWS_BEARER_TOKEN_BEDROCK=$(cat ~/.bedrock_key) .venv/bin/python code/real/s3c_grasp_topdown/perceive.py --screen
```

A short-term Bedrock API key lasts at most 12 hours and works only in the region that issued it.

Check `logs/grasp_target.jpg`: the green mask must be the requested item. Then plan without moving:

```bash
.conda-teleop/bin/python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json --via init --dry-run
```

Then run it. Each move waits for Enter. `s` skips a move, and `q` stops and holds:

```bash
.conda-teleop/bin/python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json --via init
```

- `--via init` first raises the left arm to the saved `init` pose, so it reaches over the basket rim instead of sweeping across it
- `--item "red Pringles can"` instead of `--screen` names the item directly. `--frame f.npz` uses a frame saved by `code/real/camera.py --save`
- Do not run it together with web_teleop.py, goto_pose.py, xr_teleoperate or hand.py: they send on the same topics

## Not checked yet

- The camera mount comes from the URDF. Floor points on a live frame came out at about -0.84 m in the pelvis frame. Check the error (step [0-C](0c-calibration.md)) by stopping at the pre-grasp and measuring where the fingers are against the item
- `HAND_EMPTY_BELOW` in pick.py (the angle below which the hand closed on nothing) has not been measured
- `TCP_FROM_EE` (pad centre ahead of G1_29_ArmIK's L_ee) is from the URDF and mesh sizes
