# Rules for agents working in this repo

## Code
- Write all comments, docstrings and commit messages in English.
- Write docs (README and docs/) in both English (name.md) and Japanese (name.ja.md), linked to each other. Images in docs use English text only.
- Only add what is needed to run on the robot, to calibrate, or to reproduce the shared tabletop simulation. One-off checks, plots, renders, overnight runners and experiment history stay out of this repo.
- Layout: `code/real/` is the system that runs on the G1; `docs/` holds the docs. `code/sim/` tracks the shared MuJoCo tabletop, its layout, package textures and reach check. Keep generated scenes and renders in `results/`, and other simulation experiments out of Git.
- Directories in `code/real/` carry the step numbers of `docs/steps/` (`s0a_connect/` ... `s6_integration/`), one directory per step page. Code used by only one step goes in that step's directory. Code used by two or more steps (camera, hand, robot I/O) goes directly in `code/real/` and is imported as `real.<name>` with `code/` on `sys.path`. Nothing else carries stage numbers or experiment names; name things by what they do.
- `code/real/` never imports `code/sim/` and runs without it. `code/sim/` may import `code/real/` steps to try them. Only `code/sim/` may read simulation ground truth.
- Steps in `code/real/` pass data only through the types in `code/real/types.py`.
- Swap a step through `code/real/config/` (e.g. `grasp: graspgenx` or `grasp: vla`), not by editing callers. Put gripper differences in config, not in code.
- Comments say what the code does or why. No dates, no who-decided-what, no history of earlier attempts.
- Pass criteria are fixed by people. Do not change thresholds to make a test pass.
- Keep weights, external repos and recordings out of git.

## Thor (company-lent Jetson Thor)
Thor is lent by kobakaku's employer on these conditions: work in a hackathon account and restore the machine afterwards, use no company code, share the results internally afterwards.
- Team members and agents work only as the user `user`, inside `/home/user/humanoid-hack-tokyo-3-sorting/` (dependencies in its `external/` and `.venv/`). kobakaku also logs in with the company account; agents do not use it except to read. Do not touch other users' files or any company code or data.
- No Claude Code or other agent runs on Thor. Agents run on the Mac or Spark and send commands over ssh.
- Agents do not run sudo. When something needs sudo, write the exact command and let kobakaku run it.
- Write what is installed for the team (Python packages, built programs) in `docs/setup/thor.md`. Changes to the machine itself (users, apt packages, network settings) and how to undo them go in kobakaku's own notes, not this repo.
- Code reaches Thor only by `git pull` from this repo (read-only deploy key under `user`).
