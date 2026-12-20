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

It is in Thor's `.conda-teleop` (Python 3.10, Pinocchio 3.1 with casadi). [s0b_teleop/xr_teleoperate.patch](../../code/real/s0b_teleop/xr_teleoperate.patch) is applied to `external/xr_teleoperate`. It makes xr_teleoperate run with one gripper (each gripper's state is read in its own thread, so a missing right gripper no longer blocks startup), maps the teleimager 2.1 config keys, and adds the options below.

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/xr_teleoperate/teleop && LD_LIBRARY_PATH=~/humanoid-hack-tokyo-3-sorting/.conda-teleop/lib \
  ~/humanoid-hack-tokyo-3-sorting/.conda-teleop/bin/python -u teleop_hand_and_arm.py --arm G1_29 --ee dex1 --gripper-hold \
  --input-mode controller --motion --network-interface enP2p1s0 --display-mode ego --relay-video --lock-right-arm --no-walk \
  2>&1 | tee -i ~/humanoid-hack-tokyo-3-sorting/logs/teleop_run.log
```

This drives the left arm and the left Dex1-1 with the PICO controllers. The right arm holds still and walking is off. To record training data and upload it to Hugging Face, see [3-B](3b-vla.md#collecting-data-and-uploading-it-to-hugging-face).

| Option (added by the patch) | What it does |
|---|---|
| `--relay-video` | The head image goes PC2 → Thor (ZMQ) → PICO, instead of PC2 → PICO over WebRTC. PICO is on Wi-Fi and cannot reach PC2, so without it the headset shows no image. Use with `--display-mode ego` |
| `--lock-right-arm` | The right arm holds the angles it had at startup, with gravity torque from Pinocchio. It does not go home on start or quit. G1_29 only |
| `--no-walk` | Does not start the walking client: the thumbsticks do not walk, and the right controller's A only quits. Without it, a G1 whose walking service does not answer prints `[ClientStub] send request error` over and over |
| `--gripper-hold` | Left gripper from the left controller: it starts fully open, closes while the index trigger is held and stops where it is when released; the grip button opens it again. Needs `--ee dex1` and `--input-mode controller` |
| `--gripper-travel-seconds` | Seconds for the gripper to go fully open to fully closed while the trigger is held (default 3.0) |

- `--motion` uses `rt/arm_sdk` (stays in Regular). Put the G1 in Regular with R1+X before starting; Running mode (R2+A) is not supported. If the arm does not move, check that the G1 is in Regular
- At start the left arm goes to its home pose. Press `r` in the terminal to start following, `s` to start and save a recording, `q` to quit (the right controller's A also quits). It reads keys, so run it under `ssh -t` or tmux
- In the PICO browser open `https://<Thor IP>:8012/?ws=wss://<Thor IP>:8012` ([xr_teleoperate README](https://github.com/unitreerobotics/xr_teleoperate)). Thor's Wi-Fi address is the one PICO reaches. If the page stops loading, check the log for `[Errno 11] write could not complete without blocking`: the web server has died, so restart teleop
- PC2 must run [teleimager](https://github.com/unitreerobotics/teleimager) (v2.1.2, [G1](../setup/g1.md#3-head-camera)) and the gripper server ([G1](../setup/g1.md#4-dex1-1-hand))
- If the gripper does not move: the server may be holding a serial port that has gone away. Run `ls /dev/ttyCH343USB*` on PC2 and restart the server with `DEX1_PORTS=-,<that port>` (check first with `DEX1_DETECT_ONLY=1`). If the server log shows a motor error (`MError 0x8`), power-cycle the gripper
- Checked on the real G1 (2026-12-19): the head image reaches the headset; the left arm follows the left controller while the right arm stays still; the trigger closes the gripper and the grip button opens it. Hand tracking sent no hand data, so it uses the controllers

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
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py init --arms both --dry-run   # show the move only
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py init --arms both --speed 0.3  # move
```

- While the weight ramps up over 2 s the arm holds where it is. Then the joints move in a straight line (default 0.5 rad/s; the joint with the farthest to go sets the time) and the pose is held
- Enter goes back the same way to the starting pose, then ramps the weight to 0 over 2 s (`--no-return`: ramp down right there). Ctrl-C ramps down right where the arm is, at any time
- `--arms left|right|both` (default left). The other arm and the waist hold where they were at the start. `--no-hand` leaves the gripper alone
- `saved/init.json` is the initial pose: the left hand raised over the basket with the right arm from `right_moved_1723`
- In Regular mode (mode_machine 5) the arm stayed where it was after the weight went back to 0

### To the initial pose (around the box in front, from the side)

`make_path.py init` makes a path from the current arm to the initial pose and writes `saved/path_init.json` (read only, sends nothing). The left hand rises and goes out to the robot's side, then swings 60 degrees around the shoulder into the initial pose. The right arm moves to the initial pose's right arm in a straight joint line over the same time. `goto_pose.py path_init` runs the path (both arms, as the path says, unless `--arms` is given). Enter goes back the same way before releasing.

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/make_path.py init                          # make the path (again after the arm moved)
.conda-teleop/bin/python code/real/s0b_teleop/poses/render_path.py path_init --out /tmp/path_init.mp4  # watch it in MuJoCo
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py path_init                      # move (about 10 s)
```

- `--side 60` (default) is the swing angle and `--top 0.20` (default) the first rise height (m above the pelvis; from 0.25 up the path does not reach the initial pose). `--side 0`: straight up, then a straight line forward. `--right hold`: leave the right arm. `--speed` (default 0.47 rad/s) is written into the path; `goto_pose.py` uses it when `--speed` is not given
- Each point's hand position is solved by damped least squares IK on the 7 left-arm joints. Hand error on the path 0.1 mm, at most 0.19 rad joint change between points (2026-12-19, from the arms down). The elbow can differ from the saved joints by about 0.1 rad
- Run on the real G1 (2026-12-19)

 moves the left and the right arm. `goto_pose.py` reached all 14 joints within 0.02 rad of the saved values
