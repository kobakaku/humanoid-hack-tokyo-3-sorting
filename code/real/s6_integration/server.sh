#!/bin/bash
# start | stop | restart the page and the conductor (:8070, 3D :8071) and the display reader (127.0.0.1:8077).
# reader [args]: restart only the display reader (default: USB camera 0), e.g. `server.sh reader --display /tmp/d1.png`
# Logs: logs/g1replay/serve.log, logs/g1replay/display_reader.log
cd "$(dirname "$0")"
T=~/humanoid-hack-tokyo-3-sorting
R=$T/code/real/s1_read_number/display_reader.py
stop_reader() { for p in $(pgrep -f "s1_read_number/[d]isplay_reader.py"); do kill "$p"; done; }
start_reader() { setsid nohup $T/.venv/bin/python -u "$R" "$@" > $T/logs/g1replay/display_reader.log 2>&1 < /dev/null & }
stop() { for p in $(pgrep -f "[s]erve_attempts.py|s6_integration/[p]age.py"); do kill "$p"; done; stop_reader; sleep 1; }
start() { MUJOCO_GL=egl setsid nohup $T/.venv/bin/python -u "$PWD/page.py" > $T/logs/g1replay/serve.log 2>&1 < /dev/null & start_reader; }
case "$1" in
  stop) stop ;;
  restart) stop; start ;;
  reader) shift; stop_reader; sleep 0.5; start_reader "$@" ;;
  *) start ;;
esac
