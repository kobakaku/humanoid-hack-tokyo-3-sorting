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

## Web teleop (browser, without PICO)

[s0b_teleop/web_teleop/](../../code/real/s0b_teleop/web_teleop/) shows the G1 model in the browser. Drag a wrist gizmo, or use the wrist roll/pitch/yaw sliders and buttons, to move the arm; the gripper has a slider. The arm is solved with xr_teleoperate's `G1_29_ArmIK`, and every joint is limited to 1 rad/s.

![web teleop page](../images/web_teleop/page.png)

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/web_teleop/web_teleop.py --port 8090 --send --iface enP2p1s0 --hand-side left
```

- Open `http://<Thor IP>:8090` (8080 is used by the head camera's [view_server.py](../../code/real/view_server.py)). Without `--send` it runs on the model only
- Nothing is sent before **Engage**. Engage starts from the measured arm and ramps the `rt/arm_sdk` weight 0→1 over 2 s; **Release**, closing the browser or Ctrl-C ramps it 1→0 over 2 s
- Leave the right-arm gizmo alone (it holds where it was at Engage). Do not run it together with xr_teleoperate, hand.py or goto_pose.py below
- `--record` adds a recording button (xr_teleoperate's `EpisodeWriter` format; the image is rendered from the model)

## Saving a pose and going back to it

[s0b_teleop/poses/](../../code/real/s0b_teleop/poses/): `save_pose.py <name>` saves the current joints (`rt/lowstate`) and the left Dex1-1 to `saved/<name>.json` (read only). `goto_pose.py <name>` moves the arm to that pose and holds it.

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/save_pose.py above_basket          # save
# Offline only, with a saved start and a precomputed path (no SDK, no DDS):
python code/real/s0b_teleop/poses/goto_pose.py path_init --from-pose above_basket --dry-run
```

- While the weight ramps up over 2 s the arm holds where it is. Then the joints move in a straight line (default 0.5 rad/s; the joint with the farthest to go sets the time) and the pose is held
- Enter retraces the **arm** waypoints to the start, then ramps the weight to 0 over 2 s. The hand keeps its final target; it does not undo a grasp. `--no-return`, Ctrl-C or closed input ramps down without a reverse traversal. This is not an emergency stop.
- A path with a hand target needs [verified PC2 feedback](../setup/g1.md) before engaging and throughout the forward, hold and reverse phases. A fault aborts playback, suppresses hand commands and ramps down the arms. `--no-hand` sends no hand commands at any phase. Never use the empty-hand return as a validated loaded path.
- `--arms left|right|both` (default left). The other arm and the waist hold where they were at the start. `--no-hand` leaves the gripper alone
- `saved/init.json` is the initial pose: the left arm raised forward (`left_raised_1713`) with the right arm from `right_moved_1723`
- A previous Regular-mode trial held the arm after ramp-down. `mode_machine` alone does not confirm the operating mode.

### To the initial pose (around the box in front, from the side)

`make_path.py init` makes a path from the current arm to the initial pose and writes `saved/path_init.json` (read only, sends nothing). The left hand rises and goes out to the robot's side, then swings 90 degrees around the shoulder into the initial pose. The right arm moves to the initial pose's right arm in a straight joint line over the same time. `goto_pose.py path_init` runs the path (both arms, as the path says, unless `--arms` is given). Enter goes back the same way before releasing.

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/make_path.py init                          # make the path (again after the arm moved)
.conda-teleop/bin/python code/real/s0b_teleop/poses/render_path.py path_init --out /tmp/path_init.mp4  # watch it in MuJoCo
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py path_init                      # move (about 10 s)
```

- `--side 90` (default) is the swing angle and `--top 0.20` (default) the first rise height (m above the pelvis; from 0.25 up the path does not reach the initial pose). `--side 0`: straight up, then a straight line forward. `--right hold`: leave the right arm. `--speed` (default 0.47 rad/s) is written into the path; `goto_pose.py` uses it when `--speed` is not given
- For the left-only sorting setup generate the path with `--right hold`. New paths save `start_q` so the preview and largest joint step include the initial leg. Older previews may omit it. Regenerate after any posture change. Playback still starts from the measured arms; `--from-pose` on the player is only legal with `--dry-run`.
- The IK matches the wrist, so the elbow can differ from the saved joints. Neither IK error nor a rendered path establishes clearance. Check the actual start, arms, gripper and workspace in both directions before a supervised trial. A direct `init` move bypasses the side approach.
- In a previous G1 pose test both arms reached the saved values within 0.02 rad across all 14 joints. That test predates the feedback integration.
