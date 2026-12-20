"""Offline box alignment, release and recovery evidence from the two G1 drop paths."""
import re
import time

from diagnostics import table


def drop_diagnosis(run):
    """Keep the conductor's carry result independent of the executor's later drop."""
    config = run['config']
    standalone = config.get('source') == 'detect_move_drop'
    looks, steps = [], []
    refused = released = opened = last = None
    dry = run['mode'] == 'dry run'
    active = standalone
    requested = bool(config.get('follow_drop'))
    target = None
    drop_at = None
    for event in run['events']:
        stage, data, text = event['stage'], event['data'], event['message']
        elapsed = round(event['t'] - run['started'], 2)
        if stage in ('drop look', 'drop refused', 'placed', 'box drop') or text.startswith('carried: walking to box'):
            active = True
        if not active:
            continue
        look = data if stage == 'drop look' else data.get('final_look')
        if look:
            xy = look.get('err') or [None, None]
            looks.append([round(look.get('t', event['t']) - run['started'], 2), look.get('source'),
                          look.get('opening'), look.get('pads'), *xy, look.get('above')])
            if data.get('final_look') and look.get('opening') is None:
                last = 'Final look returned no opening. The previous alignment was not reverified.'
        if stage == 'walk' and data.get('kind') == 'xy':
            steps.append([elapsed, data.get('dx'), data.get('dy')])
        if stage == 'drop refused' or (stage == 'box drop' and ('still holding' in text or text.startswith('refused:'))):
            refused = data.get('why') or (text if stage == 'box drop' else refused or 'executor refused')
            drop_at = event['t']
        if standalone:
            if re.match(r'box \d+ (?:not )?seen', text):
                target = last = text
            if text.startswith('opening '):
                alignment = re.match(r'opening (\[.*?\]), pads centre (\[.*?\]): error ([+\d.-]+) forward, ([+\d.-]+) left; pads ([+\d.-]+) m above the rim', text)
                if alignment:
                    looks.append([elapsed, target, *alignment.groups()])
            if text.startswith('released, gripper at'):
                released = elapsed
            if text.startswith('walk '):
                step = re.match(r'walk ([+\d.-]+) m forward, ([+\d.-]+) m left', text)
                if step:
                    steps.append([elapsed, *step.groups()])
        if stage == 'placed' or text == 'drop: released over the box':
            released = elapsed
            drop_at = drop_at or event['t']
        if stage == 'release' or text.startswith('release: opened'):
            drop_at = event['t']
            if data.get('angle') is not None:
                opened = data['angle']
    if not active and not requested:
        return
    debug = run['debug']
    if released is not None:
        finding = f'Release reported at +{released:.1f} s. Landing in the target box is unverified.'
    elif refused:
        finding = 'Drop refused: ' + refused
    elif dry:
        finding = 'Dry run: no release attempted.'
    elif run['ended'] or run['outcome'] == 'incomplete':
        finding = 'No box release recorded.'
    else:
        finding = 'Waiting for drop evidence.'
    if config.get('drop_recording_incomplete'):
        debug['facts'].append('Drop recording stopped without an executor end event.')
    if drop_at is not None:
        debug['drop_at'] = drop_at
        if run['ended'] and drop_at > run['ended']:
            debug['facts'].append('The task ended at carry. Drop events continued after the task recording ended.')
    debug['drop'] = finding
    debug['facts'][:0] = [s for s in (finding, last) if s]
    if opened is not None:
        debug['facts'].append(f'Gripper at release: {opened:.2f} rad.')
    tables = [table('Box alignment · pelvis frame', 'Time s|Target|Opening XYZ m|Pads XYZ m|Forward error m|Left error m|Above rim m', looks),
              table('Commanded steps · not measured travel', 'Time s|Forward m|Left m', steps)]
    debug['tables'][:0] = [t for t in tables if t['rows']]


def standalone_run(folder):
    """Read detect_move_drop's own log and annotated frames, never the raw depth archives."""
    log = folder / 'log.txt'
    if not log.is_file() or log.is_symlink():
        return
    start = time.mktime(time.strptime(folder.name, '%Y%m%d-%H%M%S'))
    events, media = [], []
    dry = closed = released = False
    box = None
    with log.open(errors='replace') as lines:
        for line in lines:
            if not line.endswith('\n') or not re.match(r'\d\d:\d\d:\d\d ', line):
                continue
            stamp = time.mktime(time.strptime(folder.name[:8] + line[:8], '%Y%m%d%H:%M:%S'))
            if stamp < start:
                stamp += 86400
            text = line[9:].strip()
            dry |= text.startswith('dry run,')
            closed |= text.startswith(('weight 0. log and pictures:', 'pictures:'))
            released |= text.startswith('released, gripper at')
            target = re.match(r'box (\d+) (?:not )?seen', text)
            if target:
                box = int(target[1])
            if 'pictures:' in text:
                text = 'Dry run ended' if dry else 'Arm control weight 0'
            events.append(dict(t=stamp, stage='box drop', message=text[:400], data={}))
    if not events:
        return
    for path in sorted(folder.glob('*.jpg'), key=lambda p: (p.stem == 'final', len(p.stem), p.stem)):
        if re.fullmatch(r'dry|round\d+|final', path.stem) and path.is_file() and not path.is_symlink():
            media.append(dict(title='Head camera · ' + path.stem, kind='image', path=str(path)))
    end = events[-1]['t'] if closed else None
    outcome = 'incomplete' if time.time() - events[-1]['t'] > 300 else 'running'
    if closed:
        outcome = 'dry run' if dry else 'release reported' if released else 'ended'
    run = dict(id='g1-drop-' + folder.name, task='Drop test' + (f' → box {box}' if box else ''),
               robot='Unitree G1', mode='dry run' if dry else 'real', started=start, ended=end,
               outcome=outcome, config={'source': 'detect_move_drop', 'box': box}, events=events,
               samples=[], media=media, debug={'headline': outcome, 'facts': [], 'tables': []})
    drop_diagnosis(run)
    return run
