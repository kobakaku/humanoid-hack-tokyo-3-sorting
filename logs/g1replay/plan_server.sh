#!/bin/bash
# start / stop / restart the resident planner (plan_server.py, 127.0.0.1:8075). Log: plan_server.log
cd "$(dirname "$0")"
stop() { for p in $(pgrep -f "[p]lan_server.py"); do kill "$p"; done; sleep 1; }
start() { setsid nohup ../../.venv/bin/python -u plan_server.py > plan_server.log 2>&1 < /dev/null & }
case "$1" in stop) stop;; start) start;; *) stop; start;; esac
