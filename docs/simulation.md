# MuJoCo: G1 and six boxes

[日本語](simulation.ja.md) · [Repository](../README.md)

Run from the repository root on a laptop. The preview and reach check use no robot, camera, cloud policy or API key. The first G1 run downloads the [Unitree URDF](../code/sim/g1.py), verifies its SHA-256 and caches it in `external/g1/`. Keep this environment separate from the robot software.

```sh
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r code/sim/requirements.txt
python code/sim/test_benchmark.py
```

## Level 1: one mixed-basket pick to the bare table

```bash
python code/sim/chair_loop.py --table --riser --seed 4
mjpython code/sim/chair_loop.py --table --riser --seed 4 --view
```

`--table` loads 20 mixed products without destination boxes. It bypasses the display, takes two simulated RGB-D observations and uses the existing contact, test-lift and slip checks. After returning to raised home it turns to zero yaw, stops above the bare table and releases. A pass requires direct table contact, the full product footprint inside the edge, settling and a second check after retracting and turning back. The printed drop is the gap below the product before opening. A pass is not proof of gentle placement or hardware safety. Omit `--riser` to compare seat height. `--table` and `--tasks` are mutually exclusive.

This uses simulation geometry by default, not the [offline Astra review](steps/2a-find-items.md). No robot commands are generated.

## Continuous two-task replay

```sh
mjpython code/sim/chair_loop.py --tasks 3 5 --view
HF_HUB_OFFLINE=1 mjpython code/sim/chair_loop.py --tasks 3 5 --vlm "$MODEL" --view
```

The first command uses geometry. The second uses the optional local MLX setup below for selection and a second look above each target. The simulated number display uses template matching, not a feed from the competition screen. The lower-left preview marks the product, the green box is the destination, and the current phase appears at top left. The viewer replays one computed run at 2×. **Space** pauses and **R** restarts playback. The replay repeats after the last task, not between picks.

The default 20-product fixture exposes a carton over a can. After the carton goes to box 3, the arm retracts, the waist turns back, and a new head image shows the newly exposed can for box 5. Both tasks use the same physics state. Each placement rechecks earlier deliveries. `--mixed` uses the loose pile instead; a second reachable target is not guaranteed. The loop retries recoverable misses up to three total attempts per task. Unstable contact, slip or a collision stops the run. Placement uses precomputed per-product, per-slot targets with a shared carrying pose. No VLM runs after grasp verification until the next pick.

## One raised home pose for inspection and transfer

The `inspect` keyframe uses the same seven left-arm targets as loaded home and the empty return. The left arm reaches forward with a slight elbow bend and the gripper angled down. The right arm stays parked. In the centered model, at zero yaw, the grip center is about 42 cm forward and 15 cm left of the pelvis, 118 cm above the floor. This puts the hand slightly above shoulder height, not overhead. The [joint targets](../code/sim/chair.py) are simulation settings, not commands for the real G1.

After a verified lift, the arm retracts to home and settles before the waist turns. The simulator requires **at least 10 cm from the bottom of the tilted product to the highest box rim** before and throughout loaded yaw, including the settling interval. `min turn gap` reports the smallest vertical separation, not the distance from the wrist or a general collision margin. A violation stops the run. The arm can descend for placement only after yaw settles.

After release and placement verification, the continuous loop retracts to the same arm pose before turning back. The next image is taken there, without a trip down to the hip. A recoverable empty close also returns to this pose before retrying. An arm-down carry would put the product below the rims, while a straight overhead carry would invert the gripper and require overhead clearance the scene does not model.

## Pick, verify, turn and place

```sh
mjpython code/sim/chair_pick.py --box 5 --view
python code/sim/chair_pick.py --seed 4 --suite
python code/sim/chair_pick.py --staged --suite
```

Use `python` instead of `mjpython` on Linux. `--box` means the **printed number**. From the G1, left to right, the near row reads `? 3 1` and the far row `? 4 5`. The two unseen numbers are not inferred: `--box 2` and `--box 6` are rejected. `--slot 1` through `--slot 6` and the viewer keys select **physical positions**, near row first. For example, box 5 is slot 6. The mapping is configured, not read by OCR.

The default starts facing a seeded 20-product pile. Six cans, six cartons and eight rigid bag proxies settle under gravity. The starting arrangement favors cans at one end, with one can dropped onto another, and overlapping bags at the other. Seeds vary offsets and angles within this pattern, not arbitrary competition piles. The head RGB-D detector fits visible red lid discs and exposed narrow carton tops. Without `--vlm`, the highest candidate pinch is selected geometrically. The can planner tries several jaw angles and pinch depths before moving. No supported product or clear approach means a stop. See `results/chair-pick/mixed-4/choices.png` for seed 4. A rendering backend is required even without the viewer.

`--staged` keeps the carton-on-cans regression. Without `--vlm` it reuses one recorded choice only if both expected image regions match, then computes the motion anew. `--staged --riser` uses geometry instead of that recording because raising the basket changes the view.

For live selection on Apple Silicon, use a separate simulation environment with the base requirements and the following optional dependencies. Point `MODEL` at a local MLX-format Qwen3.5-0.8B-bf16 model directory. No model weights are included.

```sh
python -m pip install mlx-vlm==0.4.4 transformers==5.27.1 torch==2.16.0 torchvision==0.29.2
HF_HUB_OFFLINE=1 mjpython code/sim/chair_pick.py --vlm "$MODEL" --suite --view
```

With `--vlm`, the model picks a candidate letter from the annotated image. Local IK controls the approach. Both pads must hold the same product and a test lift must raise it at least 3 cm before the handoff. The arm returns to a fixed elevated carry pose. The waist turns to the requested heading with the arm targets held constant, then stays there for the box approach. The gripper opens only after the object and arm settle over the opening. The simulation checks slip, collisions, final containment and the other 19 products. The right arm remains parked relative to the torso.

`--suite` uses **one** selection and resets the same pile for each of six slots. It reports each stop and exits nonzero if any trial fails. The can gets extra settling time because it can roll after impact. Contact parameters and grasp feedback are simulated. The viewer shows successful simulated trajectories only. No hardware is connected.

## Replay the six empty-hand reaches

On macOS use `mjpython` for `--view`. On Linux use `python` instead. Without `--view`, the reach check needs no display and prints results per box.

```sh
mjpython code/sim/chair_reach.py --view
```

If macOS reports `Library not loaded: @rpath/libpython3.12.dylib` with a uv-managed Python, run this once in the activated simulation environment, then retry `mjpython`:

```sh
lib="$(python -c 'import sys; print(sys.base_prefix)')/lib/libpython3.12.dylib"
test -f "$lib" && ln -s "$lib" "$VIRTUAL_ENV/"
```

Wait for planning and physics checks before the window opens. Select a successful physical slot with **1–6**, press **E** for the endpoint, **R** to restart or **Space** to pause. The blue gripper reaches toward the green destination. Playback runs at 2× speed. Each trial starts empty-handed, turns the waist, then moves the left arm with the yaw target held fixed. The right arm stays parked relative to the torso.

Targets are 7 cm above the rim, 5 cm toward the G1 from the box center (6 cm for the far right) and up to 1.5 cm toward its midline. The solver tries vertical, 30°, 50° and 60° approaches. It checks sampled paths with simplified geometry, then runs the MuJoCo actuators and checks contact and final position (1 cm tolerance). A miss means this search did not find a passing path. A hit does **not** establish payload retention, placement, physical clearance or balance. Never send replay data to hardware.

## White support box under the basket

```sh
mjpython code/sim/venue.py --layout chair-boxes --centered --riser --view
mjpython code/sim/chair_loop.py --riser --tasks 3 5 --view
```

`--riser` centers a white box on the 45 cm chair seat. We interpret 28 × 15 cm as the long side and height, with **20 cm depth estimated** from the photo. The [dimensions in cm](../code/sim/config/layout-estimate.json) are ordered width, depth, height. The basket base rises to 60 cm and the rim to 85 cm. Both the box and basket are fixed collision geometry, so this does not test tipping or sliding. All 20 products remain free to move.

The option works with `chair` and `chair-boxes`, `chair_reach.py`, `chair_pick.py` and `chair_loop.py`. The raised scene tries a higher diagonal pinch on cans first. The carry pose, release programs and clearance checks are unchanged. Omit `--riser` to put the basket directly on the seat.

## Inspect the scene

```sh
mjpython code/sim/venue.py --layout chair-boxes --centered --view
python code/sim/venue.py --layout chair-boxes --centered
```

In the scene viewer, **H** switches between the head camera and free view. **Y** turns between the basket and the case. Without `--view` the scene command saves XML, JSON and images under `results/venue/`. Use `--export-only` for XML and assets without rendering. The chair scene's initial keyframe is `inspect`.

- `chair-boxes` uses the printed 246 × 166 × 162 mm dimensions as a 16.6 cm wide, 24.6 cm deep box with a 16.2 cm body. Upright flaps add an estimated 8.3 cm; `--folded` omits them. The [slot centers, wall thickness and robot offsets](../code/sim/config/layout-estimate.json) are estimates. Paper numbers face outward; the original non-chair layouts retain AprilTags.
- The reach check defaults to the centered case. To compare the offset case, run `python code/sim/chair_reach.py --offset` or omit `--centered` in the scene viewer. Use `--layout chair` for the bare Level 1 tabletop.
- `python code/sim/benchmark.py --box 5` previews a separate six-bin benchmark. Its optional Dream policy requires extra packages and paid credentials; the commands above never invoke it.
