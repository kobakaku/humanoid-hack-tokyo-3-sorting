# 6. Integration

[日本語](6-integration.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Run 1 to 5 again and again without a person, and recover from failures |
| **📥 Input** | Display and head camera |
| **📤 Output** | Sorted items |
| **🛠 Uses** | State machine, the remote (emergency stop), lower body if needed (waist yaw, walking) |
| **✅ Done when** | Runs event level 3 (continuous sorting) without stopping |

![states](../images/states.svg)

## Review runs in RoboTrail

On Thor, start the [RoboTrail](../../packages/robotrail/README.md) observer from the checkout containing the adapter. `--data` points to the live checkout even if you run from a separate worktree.

```sh
T=/home/user/humanoid-hack-tokyo-3-sorting
"$T/.venv/bin/python" -B code/real/s6_integration/run_review.py --data "$T/logs/g1replay"
```

To share with the team, append `--share <Thor-IP>` to the observer command. Use Thor's Wi-Fi IPv4 address. Anyone who can reach `http://<Thor-IP>:8078` can view recordings, metadata and notes without signing in. Both dashboard links use the current host.

To edit reviews from your laptop, run `ssh -N -L 8078:127.0.0.1:8078 user@<Thor-IP>` and open http://127.0.0.1:8078. Stop the observer with Ctrl-C; it never sends robot commands. No additional dependencies are needed in Thor's `.venv`.

Add `--model qwen3-vl:2b-instruct` for local AI review using Thor's display-reader Ollama service. A separate thread waits at least 10 seconds after the run and checks that `task.json` says `done` or `failed` before each request. A new task can overlap an already running request. The model selects a recorded fact and an offline check from a bounded list; it cannot generate commands or change outcomes or reviews. Results are cached in `logs/robotrail/analysis/`. Without Ollama the evidence view still works.

**Camera review** uses the head-camera panel of completed real replays. Click a frame to seek or use **Replay moment** to start just before the event. Below the player, use **Jump to event**, the previous/next arrows or a stage shortcut. Timeline timestamps are also clickable when the event is in the recording. Playback defaults to 2×. The captions use actual task time while seeking uses the renderer's frame index, because sample intervals vary. Only fresh frames count toward the image change score. Camera motion can also change the image.

RoboTrail highlights a rapid arm joint change after a steady interval during planning, excluding samples from the first logged Stop or Release onward. It shows measured angles and four nearby frames. With `--model`, the local vision model also compares those frames for apparent basket displacement. This is retrospective evidence, not a safety interlock or a diagnosis of what caused the movement. Simulation replays use a still image and are excluded.

**Box drops:** The page reports `carried` before automatic placement. The recorder follows the same executor through return, refusal, exit or a 180 s recording limit. RoboTrail keeps the carry outcome separate from release evidence and shows target source, pad error, rim clearance, commanded steps and nearby camera frames when available. With older recordings, events can outlast the replay. Standalone `detect_move_drop.py` tests appear as separate **Drop test** entries from `code/real/s5_place/out/drop_test/`, with annotated JPEGs and a distinct dry-run mode. The observer needs no access to robot control services.

**Run diagnosis** shows the termination reason separately from planner results. Expand the tables for retries, collisions, placement yaw checks, operator events, and arm endpoints. The log close time is an estimate, not proof of dispatch. Plan versus measured joints use the nearest sample within 300 ms of a recorded phase boundary, not continuous tracking error. The existing recordings do not contain a gripper command stream.

Each `tasks/*/rec.jsonl` becomes one run. New planner records link retries to their attempt folders. For older recordings, the observer matches explicit planner starts in the task's service log to `plan_out` logs and their attempt paths. Without these logs only the render folder may be available via `video.txt`. Images and video appear when available. An observed working-tree fingerprint is not proof of the code already loaded by a running process. Inspect the timeline for later recovery events, then label the actual result. Neither `carried` nor a gripper release proves delivery. Reviews and generated overlays stay in `logs/robotrail/`; keep the original recordings for playback.

## Carry with a walk

The venue configuration enables `--carry-walk` in `code/real/config/carry_walk.yaml`. In Real mode the conductor automatically requests a drop into the target box after the turn. Set `HHT_DROP_BOX=0` before starting the conductor for hold-only behavior. The page reads the walking configuration at the start of each run.

1. After a passed lift check, the rest of the lift and the planned raise lift the item clear of the basket rim
2. The G1 steps `back_m` (0.10 m) backwards, then turns `turn_deg` (−90: right) on the spot with Unitree's gait (`LocoClient`). The arm, waist and gripper are held, and the waist does not turn. The turn stops at the angle on the pelvis IMU, or at 1.3 times its time
3. `task: carried <item>` marks the task done on the page. Motion can continue: the executor estimates the opening from box markers, walks to align the pads, then reports release or refuses and holds. A release does not confirm landing.
4. In the carried hold without an automatic drop, **Release** walks back the same way, moves the arm back over the basket, opens there, goes back to init and lets go (weight 0).
5. For Pringles and caramel, fingers that closed below 0.8 rad during the walk mean the item fell: the G1 walks back and the task is retried

- Needs the walking service in FSM 501. In the FSM 802 that the remote's R2+A gives, it takes the velocity commands and does not walk. Switch with `python code/real/s0a_connect/set_fsm.py --go --fsm 501` (the robot stays standing; the pelvis sways a few degrees more than in 802). exec_pick refuses to start when the walking service does not answer or is not in FSM 501. If the service refuses a step part way, the arm holds the item where it is until Release
- In Sim the walk is only printed and timed: the simulated robot does not move
- Speeds 0.2 m/s and 0.4 rad/s (`walk_speed`, `turn_speed`). On this G1 in FSM 501 the turn ended between −84° and −90° on the IMU (the gait turns slower than asked and the time limit can end it first), and the robot faced −86° to −100° from where it started
- Try the walk alone with `code/real/s0a_connect/check_walk.py --go --no-return` ([G1 setup](../setup/g1.md)), with a person at the remote's emergency stop
