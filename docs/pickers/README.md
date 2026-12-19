# Ash + Satwik | Picking

[日本語](README.ja.md) · [Left-hand sorting benchmark](benchmark.md) · [Measurements and local MuJoCo test](measurements.md) · [Run the detection test](testing.md) · [Team assignments](../team.md) · [Thor](../setup/thor.md)

Our first milestone is L1: pick one item from the basket and place it on the table. The display selects the destination, not the item. Prefer an exposed rigid box when the approach and lift are clear. A good mask alone doesn't prove we can pick it.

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
- With the PC2 camera server streaming, run `mkdir -p records` then `python code/real/camera.py --n 1 --save records/b01.npz` from the Thor repo with its environment active. Use a new filename per capture. This saves **only** `rgb`, `depth` in metres and `K`. For synchronized 3D work, record the timestamp returned by `Camera.read()` and matching joint state separately.
- Collect an empty basket, individual products and several mixed arrangements, including clutter and occlusion. Reserve unseen layouts for final evaluation. Inspect masks and clouds offline before testing physical picks. Follow the [event rules](../event/README.md) and keep the team's pass criteria unchanged.
