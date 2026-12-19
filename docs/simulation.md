# MuJoCo: G1 and six boxes

[日本語](simulation.ja.md) · [Repository](../README.md)

Run from the repository root on a laptop. The preview and reach check use no robot, camera, cloud policy or API key. The first G1 run downloads the [Unitree URDF](../code/sim/g1.py), verifies its SHA-256 and caches it in `external/g1/`. Keep this environment separate from the robot software.

```sh
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r code/sim/requirements.txt
python code/sim/test_benchmark.py
```

## Pick, verify, turn and place

```sh
mjpython code/sim/chair_pick.py --box 5 --view
python code/sim/chair_pick.py --suite
```

Use `python` instead of `mjpython` on Linux. The default replays a recorded VLM **selection**, not a recorded trajectory. The simulation starts facing the chair, renders head RGB-D and finds exposed narrow carton tops using metric depth. The recorded choice is accepted only for the expected pair of image regions. See `results/chair-pick/choices.png`. A rendering backend is required even without the viewer.

For live selection on Apple Silicon, use a separate simulation environment with the base requirements and the following optional dependencies. Point `MODEL` at a local MLX-format Qwen3.5-0.8B-bf16 model directory. No model weights are included.

```sh
python -m pip install mlx-vlm==0.4.4 transformers==5.27.1 torch==2.16.0 torchvision==0.29.2
HF_HUB_OFFLINE=1 mjpython code/sim/chair_pick.py --vlm "$MODEL" --suite --view
```

The VLM picks a label from the annotated image. Local IK controls approach and closure. Both pads must hold the same carton and a test lift must raise it at least 3 cm before the handoff. The arm returns to a fixed elevated carry pose. The waist turns to the requested heading with the arm targets held constant, then stays there for the box approach. The gripper opens only after the object and arm settle over the opening. The simulation checks slip, collisions, final containment and the other 19 products. The right arm remains parked relative to the torso.

This is a staged 20-product fixture with exposed cartons on cans, simplified contact parameters and simulated grasp feedback. `--suite` uses **one** selection and resets the same fixture for each box. It tests six destinations, not six independent perception trials or random pile pickup. The viewer shows successful simulated trajectories only. No hardware is connected.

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

Wait for planning and physics checks before the window opens. Select a successful box with **1–6**, press **E** for the endpoint, **R** to restart or **Space** to pause. The blue gripper reaches toward the green destination. Playback runs at 2× speed. Each trial starts empty-handed, turns the waist, then moves the left arm with the yaw target held fixed. The right arm stays parked relative to the torso.

Targets are 7 cm above the rim, 5 cm toward the G1 from the box center and up to 4 cm toward its midline. The solver tries vertical, 30° and 50° approaches. It checks sampled paths with simplified geometry, then runs the MuJoCo actuators and checks contact and final position (1 cm tolerance). A miss means this search did not find a passing path. A hit does **not** establish payload retention, placement, physical clearance or balance. Never send replay data to hardware.

## Inspect the scene

```sh
mjpython code/sim/venue.py --layout chair-boxes --centered --view
python code/sim/venue.py --layout chair-boxes --centered
```

In the scene viewer, **H** switches between the head camera and free view. **Y** turns between the basket and the case. Without `--view` the scene command saves XML, JSON and images under `results/venue/`. Use `--export-only` for XML and assets without rendering. The chair scene's initial keyframe is `inspect`.

- The basket on the G1's left holds 20 products. From the robot's perspective the near row is 1–3 and the far row 4–6, both left to right. The [layout dimensions and numbering](../code/sim/config/layout-estimate.json) are provisional.
- The reach check defaults to the centered case. To compare the offset case, run `python code/sim/chair_reach.py --offset` or omit `--centered` in the scene viewer. Use `--layout chair` for the bare Level 1 tabletop.
- `python code/sim/benchmark.py --box 5` previews a separate six-bin benchmark. Its optional Dream policy requires extra packages and paid credentials; the commands above never invoke it.
