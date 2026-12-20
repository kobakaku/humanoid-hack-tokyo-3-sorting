# 4. Grasp check

[日本語](4-check.ja.md) · [Back to the overview](../README.md)

| Item | What |
|---|---|
| **🎯 What it makes possible** | Know whether the item is really held before carrying it |
| **📥 Input** | Gripper finger position |
| **📤 Output** | Held / not held |
| **🛠 Uses** | Dex1-1 finger position (hand server: [dex1_server in g1-teleop-console](https://github.com/team-WAZA/g1-teleop-console/tree/main/scripts/teleop/dex1_server); the official dex1_1_service does not search motor ID 7, so it does not work) |
| **✅ Done when** | Tells held from not held for the can, box and bag |

## First measurement: empty left hand

Use [open_test.py](../../code/real/s4_check/open_test.py) on Thor only after the team hands over control. Check that the [guarded PC2 server](../setup/g1.md) is running and that the left hand is empty. No other controller may be active. A quiet DDS window cannot prove ownership, and `mode_machine` cannot verify Locked Standing.

1. **Read only.** Run `.venv/bin/python code/real/s4_check/open_test.py` from the project root. It creates no command publisher. Check the position, advancing sample numbers and serial reject count. Investigate a stop before continuing.
2. **Supervised opening.** With separate motion approval, gantry support, Locked Standing, a clear area and a person ready at the emergency stop, run `.venv/bin/python code/real/s4_check/open_test.py --open-empty` in a terminal. Confirm `OPEN LEFT` only when ready. The tool repeats the passive check, requests up to +0.20 rad over one second and watches the hand for another 1.2 s. It cannot close the hand or command the arm. It refuses an endpoint above 5.1 rad.
3. **Check the result.** Read the actual change and final error in radians. `results/dex1-open-*/response.csv` records the observations and planned positions. `sent` means the write returned without reporting failure, not proof that the motor moved. There is no automatic retry. Feedback loss, conflicting traffic, excessive lag or a motor fault stops new writes. PC2 may keep the last target for up to one second. Ctrl-C is not an emergency stop.

This measures empty-hand response only. It does not establish a grasp, force, calibrated opening width or safe arm trajectory.
