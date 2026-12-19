# Ash + Satwik | Picking

[日本語](README.ja.md) · [Left-hand sorting benchmark](benchmark.md) · [Measurements and local MuJoCo test](measurements.md) · [Run the detection test](testing.md) · [Team assignments](../team.md) · [Thor](../setup/thor.md)

Our first milestone is L1: pick one item from the basket and place it on the table. The display selects the destination, not the item. Prefer an exposed rigid box when the approach and lift are clear. A good mask alone doesn't prove we can pick it.

## Practice scenes: basket on the left chair

With the [simulation environment](measurements.md) active, run:

```sh
python code/sim/venue.py --layout chair --seed 4
mjpython code/sim/venue.py --layout chair --seed 4 --view
mjpython code/sim/venue.py --layout chair-boxes --centered --seed 4 --view
```

Use `python` for the viewer on Linux. The first run fetches the pinned G1 URDF if missing. The first command writes `results/venue/chair.xml` (start from keyframe `inspect`), layout JSON and overview, top, basket and head PNGs. In the viewer, **H** switches between the head and free cameras; **Y** turns the empty-handed torso between the basket and the black case. Only the left hand has a gripper. The right arm stays fixed relative to the torso, and the legs are visual only.

The [chair_layout estimates](../../code/sim/config/layout-estimate.json) put a 47 × 32 × 25 cm basket on a 45 cm seat to the G1's left. The 91 × 66 × 73 cm case has a clear top, without the six bins. The 72° view angle, offsets and heights are simulation assumptions, not calibrated motion targets. The chair, basket and case are fixed; only the products and upper body move.

`chair` leaves the top clear for L1. `chair-boxes` adds six 25 cm square boxes with 25 cm rims (17 cm with `--folded`). Looking from the G1, the near row is 1–3 from left to right and the far row is 4–6. This numbering is provisional. `--centered` moves the case 24 cm to the G1's left to align its center with the pelvis, and moves the chair 18 cm back to clear the case. The basket center is then 46 cm left and 6 cm behind the pelvis. These previews are separate from the scored benchmark.

Planned handoff: the VLM-guided picker selects and lifts one product, verifies retention and returns to a repeatable home pose with both arms roughly straight. After waist yaw toward the case, a separate placement routine stops above a clear patch and releases while stationary. The preview does not implement the pick, loaded home pose or release. The six-bin benchmark is separate.

## Work together

Use `pickers/ash-satwik` for shared plans and agreed interfaces. On your laptop, from an existing clone:

```sh
git fetch origin
git switch pickers/ash-satwik
git pull --ff-only
```

Before editing, claim a task in team chat and agree who has Thor's GPU or the robot slot. For parallel changes, branch from the updated shared branch (`git switch -c ash/basket-crop` or `git switch -c satwik/grasp-input`), push your branch and open a PR targeting `pickers/ash-satwik`. Ask the other person to review. Coordinate merging into `main` with the integration owner. Don't switch the shared Thor checkout during another person's run.

Keep shared decisions here in English and Japanese. Post experiment results in team chat, not in Git: **commit, input IDs, prompts, thresholds, hits/total, false positives, warm latency, overlay path, next action**. Put recordings and overlays in ignored `records/` and `results/` folders. Don't commit credentials, organizer documents, weights, generated simulation outputs or raw data.

## Proposed split and order

1. **Both:** [reproduce the baseline](testing.md) before changing anything. Agree on the cloud frame, transform owner, timestamp and rejection behavior before connecting the two steps.
2. **Ash — [2-A detection](../steps/2a-find-items.md):** vary prompts first, then confidence, then basket crop, one change per comparison. Restore masks to the original RGB coordinates. Remove invalid depth and inspect edges for cloth, rim and neighbors. Keep obstacle geometry separate.
3. **Satwik — [3-A grasp planning](../steps/3a-graspgenx.md):** verify Dex1-1 geometry and wrist offset. Check candidate clearance, reachability and collision-free approach and lift in simulation. Report why a target was rejected.
4. **Both — [hold check](../steps/4-check.md):** agree on measured empty versus held readings with the team. A stale or ambiguous reading blocks transfer. Integrate with step 6 only after supervised validation.

Proposed handoff: one N×3 cloud per visible instance, metres, camera axes right/down/forward, with capture time and frame ID. Apply the synchronized camera-to-base transform exactly once. Use `code/real/types.py` and `code/real/config/` as agreed with integration; don't invent a second interface. The simulator's `T_base_cam` isn't supplied by the live camera client.

## First physical slot

- Follow staff instructions, use the gantry and verify emergency stop before motion. Confirm calibration with its owner. Never connect replay to live motion.
- [Check both camera streams](#verify-the-head-camera) before selecting an item. A browser preview can keep showing the last image after the stream stops.
- Collect an empty basket, individual products and several mixed arrangements, including clutter and occlusion. Reserve unseen layouts for final evaluation. Inspect masks and clouds offline before testing physical picks. Follow the [event rules](../event/README.md) and keep the team's pass criteria unchanged.

## Verify the head camera

Run this read-only check in the activated Thor repo. Use a new filename for each capture.

```sh
mkdir -p records
python code/real/camera.py --n 30 --save records/b01.npz
```

The default client waits for new color and depth messages on every read. Check the reported frame rate, valid depth fraction and arrival skew. If the viewer looks frozen, compare it with the saved RGB image. A colorized preview cannot replace metric depth.

- **Timeout on port 55555 (color) or 56001 (depth):** check [PC2's camera service](../setup/g1.md#3-head-camera). After a reboot, confirm the D435i is available and no other service owns it before starting Teleimager. Don't run both camera servers at once.
- **Direct capture works but the viewer is stale:** reconnect the viewer to the publisher rather than restarting a working camera.

The archive contains only `rgb`, aligned `depth` in metres (zero means missing) and `K` for 640×480. For a robot-frame grasp, separately record the joint state and timing. `Camera.read()` reports color arrival time on Thor, not sensor exposure time. A saved point in camera coordinates alone isn't a motion target.
