# G1 sorting workspace measurements

[日本語](measurements.ja.md) · [Picking plan](README.md) · [Event specifications](../event/README.md)

All lengths are in **centimetres**. Use this layout for simulation only. The G1 base and camera poses have not been measured, so these coordinates are not robot motion targets.

## Dimensions and sources

| Object | Dimensions | Source and uncertainty |
|---|---|---|
| Tabletop | 178 wide × 90 deep | Measured at the venue |
| Table height | 73 above the floor | Measured at the venue |
| Basket, venue | 47 wide × 32 deep × 25 high | Treated as exterior in simulation; confirm whether the width and depth are inside measurements. Basket and box rims are both 98 cm above the floor. |
| Basket exterior, catalog | 51.6 wide × 36 deep × 25.3 high | Organizer item list, SPB33 |
| Basket interior, catalog | 47 wide × 32.8 deep × 22.1 high | Organizer item list |
| Destination box | 25 wide × **25 deep (assumed)** × 17 high | Venue report: 25 cm horizontal dimension, 17 cm wall, 8 cm flap. Verify depth and clear opening. The organizer list says 12.5 cm cubes, which conflicts with the venue report. |
| Box clearance | 17 high with flaps folded clear; up to 25 with flaps upright | 17 + 8 = 25. Use the reported 25 cm overall height by default. An inward flap can narrow the opening. |
| Box array | 2 across × 3 deep; 50 × 75 footprint | Arrangement from venue video. Assumes 25 × 25 boxes with zero gap; number order unknown. |

## Products

The [organizer item list](https://docs.google.com/document/d/1U0IDeoh1R_RwfBYTVKLQPR1noYknkv4KwJCaVUlC2O4/edit) gives the following nominal sizes and weights. The basket holds 20 mixed products; the exact mix is not specified.

| Product | Size (cm) | Mass (g) |
|---|---|---:|
| Pringles S can | Diameter 7.3 × height 11.7; another listing gives 12.1 high | 85 |
| Koikeya chips bag | 4 × 16 × 21, flexible | 27 |
| Morinaga caramel box | 8.7 × 4.5 × 2.2 | 60 |

## Estimated tabletop positions

Stand in the G1's position facing the table. The origin is the **nearest right-hand tabletop corner**. Measure x to the robot's left and y away from the robot. Positions are footprint centers, not corners. This is a 2D layout convention, not the G1 base frame.

| Object | x | y |
|---|---:|---:|
| Basket | 74 | 19 |
| Nearest pair of boxes | 139.5, 164.5 | 20 |
| Middle pair | 139.5, 164.5 | 45 |
| Farthest pair | 139.5, 164.5 | 70 |

These are provisional simulation inputs based on the venue video `VID_20261219_120032560.mp4` (especially 6 s and 10 s), adjusted for the reported box width. The decimals come from the geometry, not measurement precision. The basket would sit **3 cm from the near edge** (19 − 32/2) and **50.5 cm from the right edge** (74 − 47/2). The lateral gap to the box array would be **29.5 cm** (139.5 − 25/2 − 74 − 47/2). Verify these offsets at the venue.

## Test the layout locally

From the repository root on your laptop, use a separate Python 3.12 environment. No robot, API key, ZIP or Thor is needed. If you have a previous simulation copy at `code/sim/`, move it aside before switching branches.

```sh
git fetch origin
git switch pickers/ash-satwik
git pull --ff-only
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r code/sim/requirements.txt
python code/sim/venue.py --layout arc --seed 4
mjpython code/sim/venue.py --layout arc --seed 4 --view  # macOS
```

On Linux use `python` instead of `mjpython`. The first run renders top and overview images in `results/venue/`. Expect 20/20 product centers over the basket footprint after five simulated seconds. Compare `venue`, `practice`, `line` and `arc`. The default rim is 25 cm; use `--folded` for 17 cm box walls. The viewer shows only the tabletop. The close-up `arc-upright-basket.png` is not a calibrated G1 camera view. The bags are rigid proxies and the slotted basket has solid collision walls. Edit `code/sim/config/layout-estimate.json` to change the geometry.

For the optional G1 reach check, generate the eight layouts first. The first run downloads the official Unitree URDF to `external/g1/` and checks its hash.

```sh
for layout in venue practice line arc; do
  python code/sim/venue.py --layout "$layout"
  python code/sim/venue.py --layout "$layout" --folded
done
python code/sim/reach.py --help
python code/sim/reach.py
```

This checks only right gripper base position within 1 cm using assumed robot poses. It does not validate gripper orientation, grasping or collision-free motion.

## Measurements still needed

Record these in the intended operating posture. Keep measured values separate from the estimates above.

- [x] Floor to tabletop: 73 cm.
- [ ] Floor to pelvis center: ___ cm. Floor to D435i optical center: ___ cm.
- [ ] Horizontal distance from pelvis center to the near table edge: ___ cm. From robot centerline to the table's right edge: ___ cm. Robot yaw relative to the table: ___°.
- [ ] Camera downward tilt: ___°. Record the joint state and verify the camera-to-base transform with the [calibration team](../steps/0c-calibration.md).
- [ ] Basket exterior to near edge: ___ cm. To right edge: ___ cm. To nearest box: ___ cm.
- [ ] Box outer width × depth: ___ × ___ cm. Clear opening: ___ × ___ cm. Flap orientation: ___. Gaps between columns/rows: ___ / ___ cm. Number order: ___.
