# Left-hand sorting benchmark

[日本語](benchmark.ja.md) · [Local setup](measurements.md#test-the-layout-locally) · [SAM3 baseline](testing.md)

Every episode starts with 20 mixed products in the basket. Move **one** item using the left Dex1-1 to the requested AprilTag-labeled box. The default accepts any product; `--item can`, `chips` or `caramel` requires that class. The prompt supplies the box number, so this tests manipulation, not display reading. `--box 1` through `--box 6` refer to [AprilTag 36h11 IDs](../print/README.md) in layout center order. Each robot-facing wall has one 80 mm tag with a 10 mm white border, centered 6 cm below the rim. There are no digits or floor labels. `tags.png` is an external inspection view, not policy input. Compare it with `head.png` to check visibility. The scripted policy still uses known box positions; Dream receives the requested ID in text, not decoded locations.

## Offline tests

Run at the repo root with the simulation environment active. The first run fetches and hash-checks the Unitree URDF. No robot, camera or cloud policy is required.

```sh
python code/sim/test_benchmark.py
python code/sim/benchmark.py --box 5 --item can --seed 4
mjpython code/sim/benchmark.py --box 5 --item can --seed 4 --policy scripted --view
python code/sim/benchmark.py --policy scripted --suite any
python code/sim/benchmark.py --policy scripted --suite products
```

Use `python` instead of `mjpython` on Linux. `--view` replays a simulated trial after scoring. `scripted` uses privileged positions to reach for the highest eligible item. It is a diagnostic, not a perception baseline. The six seeds map to boxes 1, 4, 2, 5, 3, 6. `any` runs six trials, `products` repeats each for all three classes. These are development cases, not independent validation. Each trial starts fresh; it does not model a continuously emptying basket.

Inspect `results/benchmark/<run>/result.json`, `head.png`, `wide.png` and `final.png`. The judge checks a simulated two-pad lift of more than 3 cm, release, and exactly one product center in the correct bin below its rim after one second, with linear speed below 3 cm/s. Other products must remain over the basket. Contact between the robot and static workspace fails the trial. These are simulation diagnostics, not competition criteria or physical safety checks.

The model uses the G1 left arm joint frames and limits, primitive link shapes, approximate fingers, fixed torso pose and a parked right arm. It does not check robot self-collisions. `--center`, `--gap`, `--height` are provisional pelvis measurements in cm and `--pitch` is waist pitch in degrees. The simulated head view may not include the boxes. `--camera wide` provides an external view for separate Dream diagnostics, not a G1 result.

## Dream-1 Beta (optional, paid)

Install in a separate laptop environment. Set `DREAM_API_KEY` privately; never paste credentials into Git. Only an explicit `--policy dream` run calls the model. Each call sends simulated RGB, prompt and simulated hand state to Dream Labs; absent wrist views are black. The custom IK adapter uses only the left TCP predictions. One request executes up to one simulated second, not a complete benchmark. Increase `--calls` deliberately (maximum 40); the suites cannot submit paid calls.

```sh
python -m pip install -r code/sim/requirements-dream.txt
python code/sim/benchmark.py --policy dream --item can --box 5 --seed 4 --camera wide --calls 1
```

## Images and labels

Use `--suite any` without `--policy` to export six simulated views without moving the arm. `head.npz` contains simulated RGB, depth in metres and K; `head-gt.npz` contains visible instance masks for scoring only. No ground truth goes to Dream. Keep earlier renders for regression. Evaluate real D435i scenes separately, including different layouts, occluded targets, partially emptied baskets and an empty control. Don't count the product photo used for textures as a held-out example.
