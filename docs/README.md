# Architecture

[日本語](README.ja.md)

The robot reads a number on a display, picks one item from a loose pile in a basket, and puts it in the box with that number. It repeats this on its own. Step 0 is preparation at the venue; steps 1 to 6 run on their own. Each step page says what it makes possible, its input and output, what it uses, and when it is done.

![states](images/states.svg)

| Step | What it makes possible |
|---|---|
| [0. Setup](steps/0-setup.md) | Ready to run 1 to 6 at the venue: 0-A connection, 0-B teleoperation test, 0-C calibration |
| [1. Number reading](steps/1-read-number.md) | Know which box (1 to 6) the next item goes to |
| [2. Detection](steps/2-find.md) | Know where the items, the basket and the six boxes are, in 3D |
| [3. Grasping](steps/3-grasp.md) | Hold one item in the gripper: [3-A. GraspGenX + cuRobo](steps/3a-graspgenx.md) or [3-B. VLA](steps/3b-vla.md) |
| [4. Grasp check](steps/4-check.md) | Know whether the item is really held |
| [5. Placing](steps/5-place.md) | Drop the held item into the box with the number |
| [6. Integration](steps/6-integration.md) | Run 1 to 5 again and again without a person, and recover from failures |

Only the VLA (one option in step 3) is learned.

## Machines

![machines](images/machines.svg)

Heavy work runs on [Jetson Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/). PC2 inside the G1 only streams the head camera. The G1, Thor and Mac share one network (192.168.123.x) through a switch; [PICO](https://www.picoxr.com/global) joins through a Wi-Fi router on that switch.

The event rules (task, levels, schedule) are in [event/](event/README.md).

Who does what: [team.md](team.md). Jetson Thor: [setup/thor.md](setup/thor.md). G1 APIs and camera: [setup/g1.md](setup/g1.md). Tags to print: [print/README.md](print/README.md).
