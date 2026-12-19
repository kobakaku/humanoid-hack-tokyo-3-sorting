# Humanoid Hack Tokyo 3 · Team Pickers

[日本語](README.ja.md) · [Sorting loop and owners](docs/team.md) · [Setup](docs/README.md) · [MuJoCo](docs/simulation.md) · [Event rules](docs/event/README.md)

Our goal is for a Unitree G1 with a left Dex1-1 gripper to sort items from a basket into six boxes. The display selects the destination. A vision-language model (VLM) selects an accessible item.

## Planned demo

1. **Preview the task.** Show the selected item and the box matching the displayed number before the robot moves.
2. **Pick and verify.** Use fresh camera views to guide the pick. Retry an empty grasp at the same destination. Stop if the hold is uncertain.
3. **Transfer and reset.** Retract to the carrying pose, turn the waist toward the table and follow the validated motion for that box. Release, retract and turn back for the next number.

The [offline reach check](docs/simulation.md) tests empty-hand motion. It doesn't verify a physical pickup or a complete sorting cycle.

## Team

[@kobakaku](https://github.com/kobakaku) · [@SatArw](https://github.com/SatArw) · [@Sourish0911](https://github.com/Sourish0911) · [@toba007](https://github.com/toba007) · [@ash-ishh](https://github.com/ash-ishh)
