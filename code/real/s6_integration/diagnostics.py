"""Read saved planner and executor evidence. Never contact a robot service."""
from collections import Counter
import json
from pathlib import Path
import re
import time


def records(path):
    if not path.is_file() or path.is_symlink():
        return
    with path.open(errors='replace') as src:
        for line in src:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except ValueError:
                continue


def service_events(path, run):
    # Service lines lack a date. Require a matching task ID AND its recorded start clock.
    if not path.is_file() or path.is_symlink():
        return []
    start = time.strftime('%H:%M:%S', time.localtime(run['started']))
    task_id = run['config']['id']
    active, result = False, []
    # Legacy recorders stop at carry. Only collect drop lines after an explicit task-owned handoff.
    after_carry = any(e['message'].startswith('carried: walking to box') for e in run['events']) and not run['config'].get('follow_drop')
    dropping = False
    with path.open('rb') as src:
        src.seek(max(0, path.stat().st_size - 2_000_000))
        for line in src.read().decode(errors='replace').splitlines():
            clock, msg = line[:8], line[9:]
            if re.match(r'task \d+ .* -> box ', msg):
                dropping = False
                active = clock == start and msg.startswith(f'task {task_id} ')
                if active:
                    result = []
            if not active:
                continue
            if after_carry and msg.startswith(f'task {task_id} done'):
                dropping = True
                continue
            if dropping:
                if line.startswith(('exec: task: done', 'exec: task: failed', 'exec: released')):
                    break
                if line.startswith(('exec: drop', 'exec: release: opened', 'exec: back: walk')):
                    result.append(['After carry', line[6:406]])
                continue
            if msg.startswith((f'task {task_id} failed', f'task {task_id} done')):
                break
            if msg.startswith('plan again (before moving) -> Planning'):
                result.append([clock, 'Preplan retry -> Planning'])
            elif msg.startswith(('plan at init ->', 'plan again ->')):
                result.append([clock, msg.split(' (')[0]])
            elif msg.startswith('POST /api/stop'):
                result.append([clock, 'Operator: Stop'])
            elif msg.startswith('/api/exec ') and "'release'" in msg:
                result.append([clock, 'Operator: Release'])
            elif msg.startswith('exec <- plan '):
                result.append([clock, 'Plan sent to executor'])
            elif re.match(r'^\w+(?:Error|Exception):', line):
                result.append(['Time unavailable', line[:150]])
    return result


def planner_logs(data, run, attempts, service, sources):
    # Legacy retries must have an explicit planning start in this task's service log.
    # Never assign a job by completion time: a cancelled job may finish in the next run.
    start = time.strftime('%Y%m%d-%H%M%S', time.localtime(run['started']))
    end = time.strftime('%Y%m%d-%H%M%S', time.localtime(run['ended'] or time.time()))
    starts = {clock.replace(':', '') for clock, msg in service if msg.endswith('-> Planning')}
    paths = [p for p in (data / 'plan_out').glob('*.log') if start <= p.stem <= end]
    found = {}
    for path in sorted(paths):
        sources.append(path)
        output = {}
        for row in records(path):
            output.update(row)
        name = Path(output.get('attempt_dir') or '').name
        if not re.fullmatch(r'[\w-]+', name):
            continue
        if name not in attempts and (run['config'].get('schema') or path.stem[9:] not in starts):
            continue
        if 'plan_server' in output:
            # Last write is an estimate, not an executor acknowledgement.
            modified = path.stat().st_mtime
            if run['started'] <= modified < (run['ended'] or time.time()) + 600:
                output['finished'] = modified
        found[name] = (path.stem, output)
    return found


def table(title, headings, rows):
    return {'title': title, 'columns': headings.split('|'), 'rows': rows}


def execution(run, directory, meta):
    # Compare endpoints, not a made-up command stream. Samples are roughly 5 Hz.
    rows = []
    events = meta.get('events', [])
    samples = [s for s in run['samples'] if len(s.get('q') or []) >= 22]
    plan = directory / 'plan.npz'
    if not samples or not plan.is_file() or plan.is_symlink():
        return rows
    import numpy as np
    with np.load(plan, allow_pickle=False) as p:
        for ev, following in zip(events, events[1:]):
            stage, t = ev.get('stage'), following['t']
            if (stage, following.get('stage')) not in [('approach', 'reach'), ('reach', 'close')]:
                continue
            if stage not in p or not len(p[stage]):
                continue
            nearest = min(samples, key=lambda s: abs(s['t'] - t))
            if abs(nearest['t'] - t) > 0.3:
                continue
            for joint, goal, actual in zip(('Shoulder pitch', 'Shoulder roll', 'Shoulder yaw', 'Elbow', 'Wrist roll', 'Wrist pitch', 'Wrist yaw'), p[stage][-1], nearest['q'][15:22]):
                rows.append([stage, joint, round(float(goal), 3), round(actual, 3), round(actual - float(goal), 3), round(nearest['t'] - t, 2)])
    return rows


def diagnose(run, data, logs, service):
    config = run['config']
    termination = next((e['message'] for e in run['events'] if 'state' in e['data'] and e['t'] == run['ended']), run['outcome'])
    facts, plans, trials, rejected, poses, joints, checks = [], [], [], [], [], [], []
    box = str(config.get('box'))
    xyz = (config.get('boxes') or {}).get(box)
    if xyz:
        line = f'Box {box} · pelvis XYZ {xyz} m'
        try:
            entry = json.loads((data / 'boxes.json').read_text())[box]
            age = run['started'] - entry['t']
            if entry['xyz'] == xyz and age >= 0:
                line += f" · matching entry: {entry['source']}, {age / 60:.0f} min old at start"
        except (OSError, ValueError, KeyError, TypeError):
            pass
        facts.append(line)
    outcomes = Counter()
    heights = set()
    for number, attempt in enumerate(config['attempts'], 1):
        folder = attempt['folder']
        key, log = logs.get(folder, (folder[:15], {}))
        counts = attempt['counts']
        duration = log.get('plan_server', {}).get('s')
        finished = log.get('finished')
        finish_clock = time.strftime('%H:%M:%S', time.localtime(finished)) if finished else None
        if finished and run['ended'] and finished > run['ended'] + 1:
            facts.append(f'Plan {number} log closed ~{finished - run["ended"]:.0f} s after the task ended.')
        if finish_clock and log.get('result') == 'planned':
            facts.append(f'Plan {number} result available around {finish_clock} (last log write).')
        plans.append([number, f'{key[9:11]}:{key[11:13]}:{key[13:15]}' if log else None, duration, log.get('result', attempt['status']),
                      counts.get('masks'), counts.get('grasps_raw'), counts.get('ik_ok'), counts.get('chosen'),
                      'Yes' if log.get('budget_hit') else '—', finish_clock])
        for tr in log.get('tries', []):
            ref = f"{number} / {tr.get('target')} / {tr.get('yaw')}°"
            trials.append([ref, tr.get('n_raw'), tr.get('ik_pre'), tr.get('ik_grasp'), tr.get('ik_both'), tr.get('tried'), tr.get('lift_m'), tr.get('check_ok'), tr.get('carry', {}).get('ok'), tr.get('place', {}).get('ok')])
            for reason in tr.get('why', []):
                if isinstance(reason, dict):
                    rejected.append([ref, reason.get('grasp'), '; '.join(f'{k}: {v}' for k, v in reason.items() if k != 'grasp')])
            place = tr.get('place', {})
            tried = place.get('tried', {})
            if tried:
                clear = tr.get('hang', {}).get('place_clear')
                if clear is not None and xyz:
                    heights.add(round(xyz[2] + clear, 3))
                outcomes.update(v if isinstance(v, str) else 'solved' for v in tried.values())
                poses.append([ref, clear, place.get('yaw_deg'), place.get('up'), ', '.join(f'{float(k):g}°: {v}' for k, v in tried.items())])
        directory = data / 'attempts' / folder
        meta = json.loads((directory / 'meta.json').read_text())
        joints.extend(execution(run, directory, meta))
        for ev in meta.get('events', []):
            if ev.get('stage') in ('grasp check', 'open', 'close', 'opening', 'release', 'released', 'drop', 'carried', 'task'):
                checks.append([round(ev['t'] - run['started'], 2), ev.get('stage'), ev.get('where'), ev.get('verdict') or ev.get('result'), ev.get('info') or ev.get('why')])
    if heights:
        facts.append(f'Minimum transfer height from recorded box Z + clearance: {", ".join(map(str, sorted(heights)))} m.')
    if outcomes:
        facts.append('Placement yaw checks: ' + '; '.join(f'{count} × {reason}' for reason, count in outcomes.items()) + '.')
    if service:
        facts.extend(f'{clock} · {msg}' for clock, msg in service if 'Already planning' in msg or msg == 'Operator: Release')
    if plans:
        facts.append('Planner results: ' + ', '.join(f'{r[1]}: {r[3]}' for r in plans) + '.')
    hands = [s['hand'] for s in run['samples'] if isinstance(s.get('hand'), (int, float))]
    if hands:
        facts.append(f'Measured gripper: {min(hands):.3f}–{max(hands):.3f} rad. No continuous command trace recorded.')
    stages = [e['message'][7:] for e in run['events'] if e['message'].startswith('stage: ')]
    facts.append('Executor stages: ' + (' → '.join(stages) if stages else 'none recorded') + '.')
    for _, stage, where, verdict, _ in checks:
        if stage == 'grasp check':
            facts.append(f'Grasp check at {where}: {verdict or "unknown"}.')
    if outcomes and len(outcomes) == 1 and 'no IK above the point' in outcomes:
        facts.insert(0, 'Placement blocked: no inverse kinematics solution above the box at any tested yaw.')
    elif any(r[3] == 'planned' for r in plans) and 'pick' not in stages and run['ended']:
        release = next((clock for clock, msg in service if msg == 'Operator: Release'), None)
        ready = next((row[-1] for row in plans if row[3] == 'planned' and row[-1]), None)
        if release and ready and release < ready:
            facts.insert(0, f'Operator Release at {release} preceded the successful plan log closing around {ready}. No pickup stage recorded.')
        else:
            facts.insert(0, 'A plan was found, but no pickup stage was recorded.')
    if config.get('sim_samples_excluded'):
        facts.insert(0, f"Recorder mode mismatch: excluded {config['sim_samples_excluded']} simulated samples from this real task. The rendered robot may show simulated poses.")
    if config.get('link') and not service:
        facts.append(config['link'])
    approach = [[round(e['t'] - run['started'], 2), e['message']] for e in run['events'] if e['stage'] == 'approach']
    tables = [table('Planning attempts · saved snapshot counts', '#|Log start|Server s|Result|Masks|Grasps|IK valid|Chosen|Budget hit|Log closed ~', plans),
              table('Basket approach · marker readings and commanded steps', 'Time s|Observation', approach),
              table('Service log · operator and planner', 'Time|Event', service),
              table('Grasp and lift search', 'Plan / target / yaw|Raw|Pre IK|Grip IK|Both|Tried|Lift m|View OK|Carry|Place', trials),
              table('Candidate notes · collisions and rejections', 'Plan / target / yaw|Grasp|Reason', rejected),
              table('Placement · numeric values are solved scores', 'Plan / target / yaw|Clearance m|Chosen °|Release offset m|Waist yaw results', poses),
              table('Gripper actions and verification', 'Time s|Event|Where|Verdict|Evidence', checks),
              table('Left arm endpoints · nearest measured sample', 'Phase|Joint|Plan rad|Actual rad|Δ rad|Sample offset s', joints)]
    return {'headline': termination, 'facts': facts, 'tables': [t for t in tables if t['rows']]}
