"""Best-effort run logging. Keep image buffers unchanged until flush()."""

import atexit
import json
import queue
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from pathlib import Path

from .storage import Store


_runs = weakref.WeakSet()


@atexit.register
def _drain():
    deadline = time.monotonic() + 5
    for run in list(_runs):
        run.flush(max(0, deadline - time.monotonic()))


def _image_bytes(image):
    if isinstance(image, (str, Path)):
        image = Path(image).read_bytes()
    elif not isinstance(image, bytes):
        import cv2

        ok, encoded = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError('Image encoding failed')
        image = encoded.tobytes()
    if image.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'png', image
    if image.startswith(b'\xff\xd8\xff'):
        return 'jpg', image
    raise ValueError('Expected PNG or JPEG')


def start_run(task, robot, config=None, *, mode='unknown', root=None):
    return Run(task, robot, config, mode, root)


class Run:
    def __init__(self, task, robot, config, mode, root):
        self.id = uuid.uuid4().hex
        self.dropped = 0
        self._stage = 'run'
        self._queue = queue.Queue(maxsize=257)  # Reserve one slot for finish.
        self._finished = False
        self._idle = threading.Event()
        self._pending = 0
        self._lock = threading.Lock()
        record = dict(id=self.id, task=task, robot=robot, mode=mode,
                      started=time.time(), ended=None, outcome='running',
                      config={}, events=[], samples=[], media=[])
        self._submit('config', config if config is not None else {})
        try:
            threading.Thread(target=self._write, args=(root, record), daemon=True).start()
            _runs.add(self)
        except Exception:
            self.dropped += 1
            self._finished = True
            self._idle.set()

    def _submit(self, kind, value):
        with self._lock:
            if self._finished or (kind != 'finish' and self._pending >= 256):
                self.dropped += 1
                return
            self._pending += 1
            self._idle.clear()
            self._queue.put_nowait((kind, value))

    @contextmanager
    def stage(self, name):
        previous, self._stage = self._stage, name
        start = time.monotonic()
        self.event(name, 'start')
        try:
            yield
        except BaseException as exc:
            self.event(name, 'failure', duration_s=time.monotonic() - start,
                       error=type(exc).__name__)
            raise
        else:
            self.event(name, 'end', duration_s=time.monotonic() - start)
        finally:
            self._stage = previous

    def log(self, **fields):
        self._submit('event', dict(t=time.time(), stage=self._stage, message='log', data=fields))

    def event(self, stage, message, **data):
        self._submit('event', dict(t=time.time(), stage=stage, message=message, data=data))

    def image(self, name, image):
        self._submit('image', (name, image))

    def finish(self, outcome):
        if not self._finished:
            self._submit('finish', (time.time(), outcome))
            self._finished = True

    def flush(self, timeout=5):
        return self._idle.wait(timeout)

    def _write(self, root, record):
        store = None
        while True:
            kind, value = self._queue.get()
            try:
                if store is None:
                    store = Store(root)
                if kind == 'image':
                    title, image = value
                    ext, content = _image_bytes(image)
                    directory = store.root / 'media' / self.id
                    if directory.resolve() != store.root.resolve() / 'media' / self.id:
                        raise ValueError('Unsafe media directory')
                    directory.mkdir(parents=True, exist_ok=True)
                    path = directory / f'{uuid.uuid4().hex}.{ext}'
                    with path.open('xb') as file:
                        file.write(content)
                    record['media'].append(dict(title=str(title), kind='image', path=str(path)))
                elif kind == 'finish':
                    record['ended'], record['outcome'] = value
                else:
                    # Detach mutable fields and reject bad payloads before appending.
                    payload = json.loads(json.dumps(value, allow_nan=False))
                    if kind == 'config':
                        record['config'] = payload
                    else:
                        record['events'].append(payload)
                store.save(record)
            except Exception:
                with self._lock:
                    self.dropped += 1
            with self._lock:
                self._pending -= 1
                if not self._pending:
                    self._idle.set()
            if kind == 'finish':
                return
