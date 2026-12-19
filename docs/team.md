# Sorting loop and owners

[日本語](team.ja.md) · [Overview](README.md)

The display tells us where to drop. Ash’s VLM chooses what to pick. Once Satwik confirms the grasp, the robot follows a predefined motion sequence without asking the VLM to plan the transfer.

## One cycle

| Stage | Owner | What to deliver |
|---|---|---|
| 1. [Read the display](steps/1-read-number.md) | Sourish | Read the number with the G1 camera. If it’s unclear, read again before starting a pick. |
| 2. [Resolve the box](steps/2b-find-boxes.md) | Satwik | Match the number to a confirmed physical slot. Don’t assume slot order matches the printed numbers. |
| 3. [Select an item](steps/2a-find-items.md) | Ash | Use the VLM to choose an accessible item from the current basket view. |
| 4. Show the task preview | Kakuto (kobakaku) | In the first view, highlight Ash’s selected item and Satwik’s destination box together before motion. |
| 5. [Pick](steps/3-grasp.md) | Ash | Use fresh camera views in the VLM loop to guide the approach, grasp and test lift. Refresh the preview if the target changes. |
| 6. [Verify the grasp](steps/4-check.md) | Satwik | Confirm the hold from gripper feedback. If empty, return to Ash for a fresh pick at the same destination. Stop on stale or ambiguous feedback. |
| 7. Carry and turn | Kakuto | Retract to the common carrying pose (home), then yaw the waist toward the table. Hand off at the agreed pose for that slot. |
| 8. [Place and release](steps/5-place.md) | Satwik | With the waist stationary, execute the validated trajectory for that slot, release and retract clear of the rim. |
| 9. [Reset and repeat](steps/6-integration.md) | Kakuto | Return the arm home, turn back to the basket and restore the starting view. Wait for Sourish to read the next number before starting another cycle. |

## Integration checks

Kakuto owns the end-to-end loop and coordinates [connection](steps/0a-connect.md) and [calibration](steps/0c-calibration.md) with Satwik and toba. Sourish and toba cover [teleoperation](steps/0b-teleop.md) and the optional [VLA fallback](steps/3b-vla.md).

- **Before motion:** Satwik confirms all six labels, openings and flap heights at the table. Kakuto and Satwik validate the home pose, yaw and handoff clearances on the G1. Never replay simulation trajectories on hardware.
- **L1:** Pick one item, verify the hold and release it on the clear tabletop.
- **L2:** Show the preview, place one item in the displayed box and reset without manual repositioning.
- **L3:** Complete five consecutive correct placements, reading each new number and selecting from a fresh basket view.
