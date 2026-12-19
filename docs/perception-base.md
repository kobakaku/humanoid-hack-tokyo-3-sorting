# Perception base

[日本語](perception-base.ja.md) · [Back to the docs](README.md)

One read-only process on Thor that turns the head camera, the joint state and the left Dex1-1 state into time-stamped **snapshots**, and a browser page to watch them. Three steps read it: [4. Grasp check](steps/4-check.md) (visual check), [2-B. Box detection](steps/2b-find-boxes.md) (markers) and [5. Placing](steps/5-place.md) (waist turn, side step, cuRobo). It never commands the robot.

Status: built and tested off the robot (synthetic frames, rendered recordings, a saved real frame). Not yet run on the G1.

## 1. Run it

On Thor, in `.venv`, with teleimager running on PC2 and the G1 LAN up:

```sh
cd ~/humanoid-hack-tokyo-3-sorting && source .venv/bin/activate
python code/real/perception.py --http 8082                     # add --markers-on to start with markers on
```

Open `http://<Thor IP>:8082/` from any laptop on the same network (8080 is `view_server.py` and web teleop, 8081 is `live_view.py`). The page shows:

- color with the box markers (ID, box number, torso-frame position) and the left TCP cross and finger box, next to depth
- a top view in the torso frame: TCP, feet, boxes
- tables: markers, TCP, raw Dex1-1 values, waist and left-arm joints, timing, flags
- switches for the runtime parameters (section 4)
- a SAM3 panel: "What is between the fingers" and text prompts, when `segment_server.py` runs (section 7)

`view_server.py` can run at the same time: both subscribe to teleimager.

Other modes:

```sh
python code/real/perception.py --http 8082 --record records/perception/run1   # also save frames and state
python code/real/perception.py --replay records/perception/run1 --http 8082 [--loop]   # off the robot, Mac too
python code/real/perception.py --replay frame.npz --http 8082                 # a saved frame (rgb, depth, K[, q])
python code/real/perception.py --param markers.enabled=true                   # set a parameter; NAME gets, list lists
python code/real/segment_server.py                                            # SAM3 on request (section 7)
python code/real/s0c_calibration/calibrate_camera.py records/perception/calib1 --latency   # section 5
python -m pytest code/real/                                                   # tests, no robot or GPU
```

On a Mac, pass `--urdf` (the URDF is under `external/` on Thor) and set `G1_URDF` for the tests.

## 2. Facts it builds on

| Fact | Source |
|---|---|
| teleimager on PC2: color JPEG (ZMQ 55555), depth aligned to color (ZMQ 56001), 640x480, no capture time. `real.camera.Camera` stamps the Thor arrival time | `code/real/camera.py` |
| Only one program on PC2 opens the D435i; on Thor any number can subscribe to teleimager | ZMQ PUB/SUB |
| `d435_link` is a **fixed** child of `torso_link` (xyz 0.0576, 0.0175, 0.4299 m, pitch 0.8308 rad). Camera → torso is constant; joints matter for torso → TCP (left arm), pelvis → torso (waist), pelvis → feet (legs) | URDF @ `42af079` |
| Left TCP: `left_dex1_base_link` + 0.110 m along x | project chat |
| `rt/lowstate` 29 motors (0–11 legs, 12–14 waist, 15–21 left arm); `rt/dex1/left/state` `q`, `dq`, `tau_est`, `temperature`, `reserve`, 500 Hz | `check_g1.py`, hand server |
| SAM3 `e5c4f02`: 0.25 s per text prompt with the image encode, 11 s load, 4/21 instances on saved real views, SAM 1 box predictor `predict_inst` with `enable_inst_interactivity` | [setup/thor.md](setup/thor.md), `external/sam3` |

## 3. Snapshot

`Snapshot` in `code/real/types.py`, one per color frame. Frames: camera optical, `torso` (`torso_link`), `pelvis`.

| Field | Meaning |
|---|---|
| `seq`, `t`, `t_arrival` | Frame counter; frame time = color arrival − `camera_latency_s` |
| `skew_s` | Color − depth arrival time |
| `q`, `dq`, `t_joints` | 29 joints interpolated to `t`, time of the nearest sample |
| `T_pelvis_torso`, `T_torso_tcp`, `T_pelvis_tcp`, `T_pelvis_lfoot`, `T_pelvis_rfoot` | From the joints at `t` |
| `markers_state` | `disabled` (parameter off), `skipped` (rate limit, not run on this frame), `detected` (ran; an empty list means none seen) |
| `markers`, `T_torso_markers` | `MarkerPose` list (camera frame) and each marker in the torso frame |
| `tcp_px`, `tcp_roi` | TCP in the image; pixel box around the fingers, `None` out of view |
| `tcp_cloud`, `between_fingers`, `roi_depth_valid` | Depth points near the TCP (TCP frame), how many lie between the fingers (−1 without hand or ROI), share of ROI pixels with depth |
| `hand` | Newest raw `rt/dex1/left/state` sample at or before `t`: `q`, `dq`, `tau_est`, `temperature`, `reserve`, and its arrival time `t` |
| `flags` | `stale_joints`, `stale_hand`, `stale_camera`, `no_joints`, `no_hand`, `skew`, `moving`, `hand_error` |
| `rgb`, `depth` | Only on the `frame` topic |

**Not in the snapshot:**

- **Camera → torso and K.** They do not change, so `PerceptionStatic` (`K`, `T_torso_cam`, `tcp_offset`, `camera_latency_s`, `urdf`) comes once from the control service: `Subscriber.static()`. `T_torso_cam` is the URDF value times `T_cam_correction` from config (identity until section 5 says otherwise)
- **Masks.** From `segment_server.py` on request (section 7)
- **The grasp monitor's HOLDING decision.** The monitor stays its own process

**Dex1-1 values: raw, not re-derived.** The snapshot carries the hand server's own fields under their own names, from the newest sample at or before the frame time, plus that sample's arrival time. No gap, no command, no filtering. Consumers that only need the hand (the grasp monitor) subscribe to `rt/dex1/left/state` directly at 500 Hz. The snapshot keeps the raw sample because "the hand at the moment of this image" needs a buffer and the camera latency, which a direct subscriber does not have, and the visual grasp check needs `q` at the frame time for the finger gap.

## 4. Transport, parameters and time

**Snapshots.** ZMQ PUB on `tcp://127.0.0.1:5591`, multipart `[topic, json header, blobs]`, no pickle, so `.venv`, `.conda-lerobot` and GR00T can all read it. Topic `snap`: header and the TCP points, a few kB. Topic `frame`: the same plus rgb and depth (uint16 mm). `Subscriber(pixels=False).latest()` returns the newest one.

**Parameters.** Like ROS2 parameters, on the existing transport: a REQ/REP control service on `tcp://127.0.0.1:5593` with `list`, `get`, `set` (typed, checked, all or nothing) and `static`. The viewer's switches use the same store. From Python: `Control().set(markers_enabled=True)`; from a shell: `perception.py --param markers.enabled=true`.

| Parameter | Default | Meaning |
|---|---|---|
| `markers.enabled` | false (`config/perception.yaml`) | Run box-marker detection |
| `markers.rate_hz` | 5 | Detections per second; 0 = every frame |
| `tcp_cloud.enabled` | true | Collect depth points near the TCP |

ROS2 Jazzy is installed on Thor (`/opt/ros/jazzy`) but nothing in this repo uses it and it is not on the `.venv` path. A real `rclpy` parameter server can be added later if the team moves to ROS2; the ZMQ service needs nothing extra and works from every Python environment here.

**Time.** Everything is stamped with Thor `time.time()` on arrival. Joints for a frame are interpolated at `t_arrival − camera_latency_s` from a 2 s buffer (500 Hz). `camera_latency_s` starts at 0.05 s until section 5 measures it. `moving` flags arm or waist speed above the config limit; precise uses (placing, calibration) wait for a snapshot without it. With `--server`, `camera_server.py` frames are re-stamped on arrival (it sends the PC2 clock).

## 5. Calibration check

`code/real/s0c_calibration/calibrate_camera.py` on a recording, robot read-only, a person moves the arm:

1. Mount one tag (an ID under `calibration:` in `markers.yaml`) on the left Dex1-1, measure its pose in `left_dex1_base_link`, set `gripper_tag` in `config/perception.yaml`
2. `perception.py --record records/perception/calib1 --markers-on`, then `--param markers.rate_hz=0`. Hold the arm still in 10+ poses **spread over the image and depths** (close poses leave rotation and translation of the correction trading off). Then move it slowly back and forth for the latency
3. `calibrate_camera.py records/perception/calib1 --latency` prints the static position and rotation error, a `T_cam_correction` fitted on half the still frames and checked on the other half, and the error for each latency from 0 to 0.2 s

People decide whether to apply the correction and the latency (0-C asks about 1 cm). Tested on rendered recordings: it recovers a known 6 mm / 1° camera offset within 3 mm / 0.3° and a known 80 ms latency.

## 6. Visual grasp check (no SAM)

`between_fingers` counts depth points in the space between the fingers: a box in the TCP frame, as wide as the gap from the hand's `q` minus a margin, `between_fingers` in config. Points from the fingers themselves are not removed yet. It needs a **check pose** with the left fingers in the head camera view (still to be found). Record empty, box, can and bag at that pose; people set the threshold. The grasp check step combines it with the grasp monitor.

## 7. SAM3

The snapshot feeds SAM3 but does not contain its results. `segment_server.py` loads SAM3 once, keeps the last 30 `frame` messages and answers on REQ/REP `tcp://127.0.0.1:5592`:

| Call | Use | SAM3 |
|---|---|---|
| `Segmenter().tcp()` | What is between the fingers: box = the snapshot's `tcp_roi` | `predict_inst` with a box, one object, no text |
| `Segmenter().box(seq, xyxy)` | Any pixel box | same |
| `Segmenter().text(seq, prompts, roi)` | Items in a region (cropped before SAM3) | `set_image` once, `set_text_prompt` per prompt |

Each answer is a list of `ObjectMask`: mask, score, bounding box, and the mask's depth points in the torso frame (via the static `T_torso_cam`), with the frame's `T_pelvis_torso` in `Segmenter.last`. Masks are not in the snapshot because snapshots come at the camera rate and SAM3 takes about 0.3 s on the GPU GR00T also uses.

`segment_server.py --bench --frame f.npz` times load, encode, each text prompt and a box prompt. Tested with a stand-in for SAM3; **the SAM3 calls themselves have not run yet**: the first run on Thor checks them.

## 8. Build status

| # | Milestone | Status |
|---|---|---|
| 1 | `kinematics.py`: URDF FK in numpy | Done. Matches MuJoCo on 50 random joint sets (< 1e-6 m, < 0.01°) and the camera pose saved with a real frame |
| 2 | Snapshot builder, buffers, wire format, parameters, control service | Done, pytest |
| 3 | `perception.py` live, `--record`, `--replay` | Replay checked on the Mac with the viewer. **Live: first run on the G1** |
| 4 | Calibration | Script done, tested on rendered recordings. **Needs the tag on the gripper** |
| 5 | Viewer | Done, checked on a replay |
| 6 | Visual grasp metric | Done. **Needs the check pose and recordings** |
| 7 | `segment_server.py` | Done with a stand-in. **SAM3 calls and `--bench` on Thor** |
| 8 | Box poses after the waist turn and the side step | Fields are there (`T_torso_markers`, `T_pelvis_torso`, feet). **Check against a tape measure on the robot** |

## 9. Files

`code/real/`: `perception.py`, `perception_view.py`, `kinematics.py`, `segment_server.py`, `config/perception.yaml`, types in `types.py`, tests `test_*.py`. `code/real/s0c_calibration/calibrate_camera.py`. Recordings go to `records/perception/` (ignored by git). Marker detection is `s2b_find_boxes/marker_pose.py`; since two steps now use it, it should move to `code/real/markers.py`.

## 10. Decisions for people

- Pass criteria for the calibration and the grasp check
- The check pose where the left fingers are visible
- Whether SAM3 may run while GR00T is running
- Moving `marker_pose.py` to `code/real/markers.py`
