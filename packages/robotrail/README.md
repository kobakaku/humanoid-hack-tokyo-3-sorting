# RoboTrail

[日本語](README.ja.md)

Record a robot run locally, inspect events and images in a browser, and save a human assessment without changing the machine outcome. Python 3.10+, SQLite, no cloud service. The dashboard has no robot controls.

```sh
python -m pip install -e packages/robotrail
robotrail serve --root logs/robotrail
```

Open http://127.0.0.1:8078. Use the same working directory or `ROBOTRAIL_HOME` for the SDK and server. The server listens on loopback by default. Local users and SSH tunnel users can view data and change labels. Add `--share <LAN-IPv4>` to also serve a read-only dashboard on that interface at the same port. Anyone who can reach it can see recordings, configuration and notes without authentication.

```python
import robotrail as rt

run = rt.start_run('pick and carry', 'G1', mode='real', config={'item': 'chips'})
with run.stage('planning'):
    run.log(candidates=96, ik_valid=58)
    run.image('head camera', 'frame.png')  # supply an existing PNG or JPEG
run.finish('carried')
run.flush(timeout=5)  # optional, outside the control loop
print(run.dropped)
```

Use `mode='real'`, `'sim'` or `'unknown'`. A run's single producer queues up to 256 pending records and reserves space for `finish`. Call `finish` once per run. The background writer drops invalid or excess records rather than waiting on the caller. `flush` waits for pending writes, including failed ones; check `dropped`. Use JSON-compatible fields and leave queued data unchanged until flushed. `image` also accepts PNG/JPEG bytes or an RGB array if OpenCV is installed. This SDK is for sparse events, not high-rate video or hard real-time control.

Runs and reviews live in `runs.sqlite3`; SDK images live under `media/`. Keep the database and media together. There is no automatic deletion. `GET /api/runs` returns summaries, and `GET /api/runs/<id>` returns events, measurements and media links. Reviewers can assign success, partial, failure or unreviewed, with an optional category and notes. Success rate uses reviewed runs only, including partials in the denominator. Search and mode filters scope the metrics; the label filter only changes the list.

From the package directory, run `python -m unittest discover -s tests` after installation.
