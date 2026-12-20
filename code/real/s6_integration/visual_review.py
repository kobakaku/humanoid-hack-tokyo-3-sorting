"""Post-run head-camera evidence aligned to the G1 task recorder, never to planner timestamps."""
import base64
import json
import time
from urllib.request import Request, urlopen

# render_task.py encodes one frame per sample followed by two seconds of frozen video.
FPS, WIDTH, HEIGHT = 5, 640, 480
JOINTS = ('shoulder pitch', 'shoulder roll', 'shoulder yaw', 'elbow', 'wrist roll', 'wrist pitch', 'wrist yaw')


def operator_cutoff(run, service):
    """Service clocks have second precision. Exclude the entire second of the first stop."""
    start = run['started']
    end = run['ended']
    for clock, message in service:
        if message not in ('Operator: Release', 'Operator: Stop'):
            continue
        stamp = time.strftime('%Y%m%d ', time.localtime(start)) + clock
        when = time.mktime(time.strptime(stamp, '%Y%m%d %H:%M:%S'))
        if when < int(start):
            when += 86400
        if when <= end:
            return when, message.split(': ')[1]
    return end, None


def arm_motion(samples, cutoff):
    """Find the first rapid change after a stationary interval in a recorded planning phase.

    These are replay bookmarks, not a controller limit or a fault diagnosis.
    """
    import numpy as np
    recent = []
    for i, s in enumerate(samples):
        if s['t'] >= cutoff:
            break
        if s.get('stage') != 'plan' or len(s.get('q') or []) < 29:
            recent.clear()
            continue
        q = np.asarray(s['q'][15:29], dtype=float)
        if not np.isfinite(q).all():
            recent.clear()
            continue
        recent = [j for j in recent if s['t'] - samples[j]['t'] <= 1.6]
        if recent and s['t'] - samples[recent[-1]]['t'] > 0.6:
            recent.clear()
        if recent and s['t'] - samples[recent[0]]['t'] >= 1.0:
            baseline = [samples[j]['q'][15:29] for j in recent if s['t'] - samples[j]['t'] >= .4]
            if len(baseline) >= 3:
                delta = np.abs(q - np.median(baseline, axis=0))
                joint = int(delta.argmax())
                if delta[joint] >= .25 and np.ptp(baseline, axis=0)[joint] <= .08:
                    return i, joint + 15, float(np.median(baseline, axis=0)[joint])
        recent.append(i)
    return None


def scan(video, samples, cutoff, destination, idle, drop_at=None):
    """Score fresh camera frames only. Ignore the rendered robot, UI and repeated frames."""
    import cv2
    import numpy as np
    trigger = arm_motion(samples, cutoff)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if (not cap.isOpened() or cap.get(3) != 1700 or cap.get(4) != HEIGHT or cap.get(5) != FPS
                or int(cap.get(7)) != len(samples) + 2 * FPS):
            return {'unavailable': 'Replay layout or frame count does not match the recording.'}
        previous, frames = None, []
        for i, s in enumerate(samples):
            if s['t'] >= cutoff:
                break
            if i % 50 == 0 and not idle():
                return None
            if not cap.grab():
                return {'unavailable': 'Incomplete video.'}
            if not s.get('camera'):
                continue
            ok, image = cap.retrieve()
            if not ok:
                continue
            patch = cv2.resize(image[:, :WIDTH], (160, 120), interpolation=cv2.INTER_AREA)
            patch = cv2.GaussianBlur(patch, (5, 5), 0)
            changed = 0 if previous is None else float(np.mean(cv2.absdiff(patch, previous).mean(axis=2) > 25))
            previous = patch
            frames.append((i, s['t'], changed))
        if len(frames) < 2:
            return {'unavailable': 'Not enough fresh camera frames.'}
        peak = max(frames[1:], key=lambda f: f[2])
        drop = not trigger and drop_at is not None and frames[0][1] <= drop_at <= frames[-1][1]
        focus = trigger[0] if trigger else peak[0]
        if drop:
            nearest = min(frames, key=lambda f: abs(f[1] - drop_at))
            drop = abs(nearest[1] - drop_at) < 1
            if drop:
                focus = nearest[0]
        when = samples[focus]['t']
        if trigger or drop:
            near = [f for f in frames if when - .3 <= f[1] <= when + 2]
            peak = max(near, key=lambda f: f[2], default=None)
        result = {'frames': [], 'seek': max(0, focus / FPS - 2), 'phase': samples[focus].get('stage'),
                  'peak': round(100 * peak[2], 1) if peak else None}
        if trigger:
            joint = trigger[1]
            baseline = trigger[2]
            window = [s for s in samples[focus:] if s['t'] < min(when + 7, cutoff) and s.get('stage') == 'plan' and len(s.get('q') or []) > joint]
            end = max((s['q'][joint] for s in window), key=lambda q: abs(q - baseline))
            side = 'Left' if joint < 22 else 'Right'
            label = f'{side} {JOINTS[(joint - 15) % 7]}'
            result['motion'] = f'{label} changed by {abs(end - baseline):.2f} rad during planning.'
            result['at'] = when
            result['joint'] = joint
            result['label'] = label
        if drop:
            result['phase'] = 'box drop'
            picks = [min(frames, key=lambda f: abs(f[1] - when - offset)) for offset in (-2, -1, 0, 1)]
        elif not trigger and peak[2] < .10:
            picks = [frames[round(k * (len(frames) - 1) / 3)] for k in range(4)]
        else:
            picks = [min(frames, key=lambda f: abs(f[1] - when - offset)) for offset in (-1, .45, 2, 5)]
        destination.mkdir(exist_ok=True, parents=True)
        for i, t, _ in dict.fromkeys(picks):
            if not idle():
                return None
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, image = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i + 1:
                continue
            image = cv2.resize(image[:, :WIDTH], (400, 300), interpolation=cv2.INTER_AREA)
            name = f'head-{i}.jpg'
            tmp = destination / 'head.tmp.jpg'
            if cv2.imwrite(str(tmp), image):
                tmp.replace(destination / name)
                result['frames'].append({'name': name, 'time': t, 'seek': i / FPS})
        return result
    finally:
        cap.release()


def center_view(model, image):
    """Classify each image independently. Use recording timestamps, not model-inferred order."""
    encoded = base64.b64encode(image.read_bytes()).decode('ascii')
    prompt = ('What occupies the center of the photo? Choose groceries for a large white plastic basket full of colorful snack bags, '
              'cartons for a blue chair with exposed brown cardboard boxes in the middle, otherwise unclear. Ignore the extreme edges.')
    body = {'model': model, 'stream': False, 'options': {'temperature': 0, 'num_predict': 32},
            'messages': [{'role': 'user', 'content': prompt, 'images': [encoded]}],
            'format': {'type': 'object', 'properties': {'center': {'type': 'string', 'enum': ['groceries', 'cartons', 'unclear']}}, 'required': ['center']}}
    req = Request('http://127.0.0.1:11434/api/chat', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=20) as response:
        return json.loads(json.load(response)['message']['content'])['center']


def basket_view(model, directory, visual, idle):
    first, last = visual['frames'][0], visual['frames'][-1]
    if not first['time'] < visual['at'] < last['time'] or (visual['peak'] or 0) < 10:
        return ''
    if center_view(model, directory / first['name']) != 'groceries' or not idle():
        return ''
    if center_view(model, directory / last['name']) == 'cartons':
        return 'Possible basket displacement: the basket was centered before the movement. The chair and boxes are exposed afterward.'
    return ''
