# MuJoCo: G1 and six boxes

[日本語](simulation.ja.md) · [Repository](../README.md)

Run from the repository root on a laptop. The preview and reach check use no robot, camera, cloud policy or API key. The first G1 run downloads the [Unitree URDF](../code/sim/g1.py), verifies its SHA-256 and caches it in `external/g1/`. Keep this environment separate from the robot software.

```sh
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r code/sim/requirements.txt
python code/sim/test_benchmark.py
```

## Replay the six reaches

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
