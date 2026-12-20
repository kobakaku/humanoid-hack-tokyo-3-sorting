"""Index G1 task recordings in RoboTrail. Reads files only; never imports the conductor or robot SDK."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'packages/robotrail/src'))
from robotrail import Store
from robotrail.server import dashboards
from diagnostics import diagnose, planner_logs, service_events
from post_run import Analyst
from visual_review import operator_cutoff


def fingerprint(repo):
    """Hash the observed working files, including uncommitted code, not just HEAD."""
    root = repo / 'code/real'
    sha = hashlib.sha256()
    config = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix not in ('.py', '.yaml', '.sh') and path.name != 'init.json':
            continue
        content = path.read_bytes()
        name = str(path.relative_to(root))
        sha.update(name.encode() + b'\0' + hashlib.sha256(content).digest())
        if path.suffix == '.yaml' and path.parent == root / 'config':
            config[path.name] = content.decode()
    return {'observed_at': time.time(), 'source_sha256': sha.hexdigest(), 'config_files': config}


def overlay(attempt, output, meta):
    """Reuse the offline renderer for a labeled mask and candidate-grasp image."""
    import cv2
    import numpy as np
    import render_attempt as renderer

    output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {'meta': meta}
    for name in ('obs', 'masks', 'grasps', 'ik', 'plan'):
        path = attempt / (name + '.npz')
        if path.is_file() and not path.is_symlink():
            with np.load(path, allow_pickle=False) as data:
                snapshot[name] = dict(data)
    image = renderer.head_panel(snapshot, renderer.classes(snapshot))
    if cv2.imwrite(str(output.with_suffix('.tmp.jpg')), image):
        output.with_suffix('.tmp.jpg').replace(output)


def add_media(run, path, title):
    if path.is_file() and not path.is_symlink():
        run['media'].append({'title': title, 'kind': 'video' if path.suffix == '.mp4' else 'image', 'path': str(path)})


def add_attempt(run, directory, number, root):
    meta = json.loads((directory / 'meta.json').read_text())
    prefix = f'Plan {number} · '
    counts = meta.get('counts', {})
    run['config']['attempts'].append({'folder': directory.name, 'status': meta.get('status'), 'counts': counts,
                                      'failure': meta.get('fail_stage'), 'reason': meta.get('reason')})
    events = meta.get('events', [])
    if events:
        run['events'].append(dict(t=events[0]['t'], stage='plan', message=prefix + (meta.get('reason') or 'Planning'), data=counts))
    for event in events:
        # Include recovery events after the task recorder closes, keeping their original timestamps.
        stage = event.get('stage', '')
        if stage in ('camera', 'sam3', 'graspgenx', 'ik', 'plan', 'close', 'lift', 'grasp check', 'walk',
                     'carried', 'place check', 'release', 'released', 'task', 'stop', 'refused', 'walk refused'):
            data = {k: v for k, v in event.items() if k not in ('t', 'stage')}
            if stage == 'graspgenx' and event.get('mode') == 'shape':
                stage = 'shape'
            message = event.get('why') or event.get('verdict') or event.get('result') or stage
            run['events'].append(dict(t=event['t'], stage=stage, message=prefix + str(message), data=data))
    add_media(run, directory / 'rgb.png', prefix + 'Head camera')
    if (directory / 'masks.npz').exists() and meta.get('status') in ('ok', 'fail'):
        image = root / 'media' / run['id'] / (directory.name + '.jpg')
        if not image.exists():
            try:
                overlay(directory, image, meta)
            except Exception:
                logging.exception('Could not render %s', directory.name)
        add_media(run, image, prefix + 'Masks & grasps')
    checks = sorted(directory.glob('hand_check_*.png')) or [directory / 'hand_check.png']
    for check in checks:
        add_media(run, check, prefix + check.stem.replace('_', ' '))
    add_media(run, directory / 'place_markers.jpg', prefix + 'Box markers')
    add_media(run, directory / 'carried_markers.jpg', prefix + 'After carry')


def read_task(folder, store, environment):
    with (folder / 'rec.jsonl').open() as recording:
        rows = []
        for line in recording:
            if not line.endswith('\n'):
                break  # A writer may be in the middle of appending the next sample.
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and isinstance(row.get('t'), (int, float)):
                rows.append(row)
    if not rows or 'task' not in rows[0]:
        return None, []
    task = rows[0]['task']
    start = rows[0]['t']
    mode = {True: 'sim', False: 'real'}.get(task.get('sim'), 'unknown')
    title = f"#{task['id']} · {task.get('item_en') or task.get('item')} → box {task.get('box') or '?'}"
    run = dict(id='g1-' + folder.name, task=title, robot='Unitree G1', mode=mode, started=start, ended=None,
               outcome='running', events=[], samples=[], media=[], config=dict(task, attempts=[], environment=environment))
    attempts = []
    stage = 'init'
    carried = False
    for row in rows[1:]:
        t = row['t']
        data = {}
        if 'plan' in row:
            data = row['plan']
            if data.get('attempt') and data['attempt'] not in attempts:
                attempts.append(data['attempt'])
            stage = 'plan'
            message = data.get('reason') or f"Planner: {data['state']}"
        elif 'side_step' in row:
            message, data = 'Side step', {'step': row['side_step']}
        elif 'line' in row:
            message = row['line']
            if message.startswith('stage: '):
                stage = message[7:].strip()
            carried |= message.startswith('task: carried')
        elif 'note' in row:
            message = row['note']
        elif 'end' in row:
            data = row['end']
            run['ended'] = t
            state = data.get('state', 'unknown')
            if state == 'done':
                state = 'carried' if carried else 'completed (unverified)'
            run['outcome'] = state
            message = data.get('error') or state
        else:
            run['samples'].append({'t': t, 'hand': row.get('hand'), 'q': row.get('q', []),
                                   'stage': row.get('stage'), 'camera': bool(row.get('img'))})
            continue
        run['events'].append(dict(t=t, stage=stage, message=message, data=data))
    if run['ended'] is None and time.time() - rows[-1]['t'] > 30:
        run['outcome'] = 'incomplete'
    # Older recorders identify only the render folder. Never guess retries by timestamp.
    base = folder.parent.parent / 'attempts'
    pointer = folder / 'video.txt'
    if pointer.is_file():
        video = Path(pointer.read_text().strip()).resolve()
        if video.name == f"task_{task['id']}.mp4" and (video.parent == folder or video.parent.parent == base):
            add_media(run, video, 'Task replay')
            if video.parent == folder:
                add_media(run, video.with_suffix('.png'), 'Replay preview')
            if not task.get('schema') and video.parent.parent == base:
                # The renderer can reuse the previous task's last attempt after an early failure.
                stamp = video.parent.name[:15]
                if re.fullmatch(r'\d{8}-\d{6}', stamp):
                    when = time.mktime(time.strptime(stamp, '%Y%m%d-%H%M%S'))
                    if int(start) <= when <= (run['ended'] or time.time()):
                        attempts.append(video.parent.name)
                        run['config']['link'] = 'Render folder only; earlier attempts unknown'
    sources = []
    data = base.parent
    service = service_events(data / 'serve.log', run)
    logs = planner_logs(data, run, attempts, service, sources)
    if not task.get('schema') and logs:
        attempts = sorted(set(attempts) | set(logs))
        if service:
            run['config']['link'] = 'Task service log and render folder; earlier retries may be missing'
    for number, name in enumerate(attempts, 1):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            continue
        directory = base / name
        if directory.is_symlink():
            continue
        meta = directory / 'meta.json'
        sources.extend((meta, directory / 'carried_markers.jpg'))
        if meta.is_file() and not meta.is_symlink():
            add_attempt(run, directory, number, store.root)
    run['events'].sort(key=lambda e: e['t'])
    try:
        run['debug'] = diagnose(run, data, logs, service)
        if run['ended']:
            run['debug']['cutoff'], run['debug']['operator'] = operator_cutoff(run, service)
    except Exception:
        logging.exception('Incomplete diagnostics: %s', folder.name)
    return run, sources


def modified(path):
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


class Recorder:
    """Refresh changed source files only. Existing reviews survive updates and restarts."""
    def __init__(self, data, store, analyst=None):
        self.data, self.store = data.resolve(), store
        self.analyst = analyst
        self.seen = {}

    def scan(self):
        for folder in sorted((self.data / 'tasks').glob('*'), reverse=True):
            if not re.fullmatch(r'\d+_\d{8}-\d{6}', folder.name) or folder.is_symlink():
                continue
            try:
                sources, prior, environment = self.seen.get(folder, ([], None, None))
                files = [folder / 'rec.jsonl', folder / 'video.txt']
                stamp = [modified(p) for p in files + sources]
                if not stamp[0] or stamp == prior:
                    continue
                if folder not in self.seen:
                    try:
                        environment = self.store.get('g1-' + folder.name)['config'].get('environment')
                    except KeyError:
                        if time.time() - stamp[0] / 1e9 < 10:
                            environment = fingerprint(self.data.parents[1])
                run, linked = read_task(folder, self.store, environment)
                if run:
                    if self.analyst:
                        self.analyst.attach(run, linked)
                    self.store.save(run)
                    # Read again when an attempt becomes linked or the recorder stops without a terminal event.
                    if linked == sources and run['outcome'] != 'running':
                        self.seen[folder] = (linked, stamp, environment)
                    else:
                        self.seen[folder] = (linked, None, environment)
            except Exception:
                logging.exception('Skipping unreadable recording: %s', folder.name)

    def watch(self):
        while True:
            self.scan()
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO / 'logs/g1replay')
    parser.add_argument('--port', type=int, default=8078)
    parser.add_argument('--share', metavar='IP', help='Also serve read-only on this LAN IPv4 address')
    parser.add_argument('--model', help='Optional local Ollama model for post-run review')
    args = parser.parse_args()
    data = args.data.resolve()
    store = Store(data.parent / 'robotrail')
    with dashboards(store, args.port, [data / 'tasks', data / 'attempts'], share=args.share) as server:
        analyst = Analyst(args.model, data, store.root)
        threading.Thread(target=analyst.watch, daemon=True).start()
        threading.Thread(target=Recorder(data, store, analyst).watch, daemon=True).start()
        server.serve_forever()


if __name__ == '__main__':
    main()
