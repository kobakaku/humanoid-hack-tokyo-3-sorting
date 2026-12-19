# Setup and integration

[日本語](README.ja.md) · [Repository](../README.md)

Use the [sorting loop and owners](team.md) for the current plan. The step pages describe individual interfaces and alternative implementations. Their pass criteria still apply.

## How the parts connect

![architecture](images/architecture.svg)

The display reader and the box finder talk to the robot only through `POST /task` and `POST /boxes`: see [TASK_API.md](../code/real/s6_integration/TASK_API.md). The conductor, the page and how to start them are in [s6_integration](../code/real/s6_integration/README.md).

## On the G1

- Follow the [G1 setup guide](setup/g1.md) for the head camera and left Dex1-1 hand on PC2. Use the [Thor guide](setup/thor.md) for the team environment.
- Check [connectivity](steps/0a-connect.md) and [calibration](steps/0c-calibration.md) before using image coordinates for motion. Confirm the six printed labels against the physical slots at the venue.
- Use the [event rules](event/README.md) for scoring, deadlines and submission requirements.

## Offline

Run the [MuJoCo scene and reach check](simulation.md) on a laptop. Keep simulation geometry and replay data out of the robot control path. `code/real/` must run without `code/sim/`.
