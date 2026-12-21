#!/bin/bash
# start | stop | restart the g1replay web viewer (:8070, 3D :8071). Log: serve.log
cd "$(dirname "$0")"
stop() { for p in $(pgrep -f "[s]erve_attempts.py"); do kill "$p"; done; sleep 1; }
start() { MUJOCO_GL=egl setsid nohup ../../.venv/bin/python -u serve_attempts.py > serve.log 2>&1 < /dev/null & }
case "$1" in stop) stop ;; restart) stop; start ;; *) start ;; esac
