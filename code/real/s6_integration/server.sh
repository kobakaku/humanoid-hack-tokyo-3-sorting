#!/bin/bash
# start | stop | restart the page and the conductor (:8070, 3D :8071). Log: logs/g1replay/serve.log
cd "$(dirname "$0")"
T=~/humanoid-hack-tokyo-3-sorting
stop() { for p in $(pgrep -f "[s]erve_attempts.py|s6_integration/[p]age.py"); do kill "$p"; done; sleep 1; }
start() { MUJOCO_GL=egl setsid nohup $T/.venv/bin/python -u "$PWD/page.py" > $T/logs/g1replay/serve.log 2>&1 < /dev/null & }
case "$1" in stop) stop ;; restart) stop; start ;; *) start ;; esac
