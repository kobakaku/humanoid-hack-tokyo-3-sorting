import base64
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from robotrail.sdk import start_run
from robotrail.storage import Store


PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk'
    '+A8AAQUBAScY42YAAAAASUVORK5CYII='
)


class SDKTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = Store(self.root)

    def start(self, **kwargs):
        run = start_run('sort', 'G1', root=self.root, **kwargs)
        self.addCleanup(run.flush)
        self.addCleanup(run.finish, 'cleanup')
        return run

    def test_running_and_finished_snapshots(self):
        run = self.start(config={'speed': 0.2}, mode='sim')
        self.assertRegex(run.id, r'^[0-9a-f]{32}$')
        with run.stage('pick'):
            run.log(force=3)
            run.event('hand', 'closed', fingers=2)
        self.assertTrue(run.flush())
        record = self.store.get(run.id)
        self.assertEqual(record['outcome'], 'running')
        self.assertIsNone(record['ended'])
        self.assertEqual(record['config'], {'speed': 0.2})
        self.assertEqual(record['mode'], 'sim')
        self.assertEqual(record['samples'], [])
        events = record['events']
        self.assertEqual([(e['stage'], e['message']) for e in events], [
            ('pick', 'start'), ('pick', 'log'), ('hand', 'closed'), ('pick', 'end')])
        self.assertEqual(events[1]['data'], {'force': 3})
        self.assertEqual(events[2]['data'], {'fingers': 2})
        self.assertGreaterEqual(events[-1]['data']['duration_s'], 0)
        run.finish('success')
        self.assertTrue(run.flush())
        record = self.store.get(run.id)
        self.assertEqual(record['outcome'], 'success')
        self.assertLessEqual(record['started'], events[0]['t'])
        self.assertGreaterEqual(record['ended'], events[-1]['t'])
        self.assertEqual(run.dropped, 0)

    def test_stage_propagates_failure_and_restores_parent(self):
        run = self.start()
        with run.stage('sort'):
            with self.assertRaisesRegex(RuntimeError, 'jam'):
                with run.stage('pick'):
                    raise RuntimeError('jam')
            run.log(retry=True)
        run.finish('failed')
        self.assertTrue(run.flush())
        events = self.store.get(run.id)['events']
        self.assertEqual(events[2]['message'], 'failure')
        self.assertGreaterEqual(events[2]['data']['duration_s'], 0)
        self.assertEqual(events[3]['stage'], 'sort')

    def test_media_uses_generated_names_and_copies_bytes(self):
        run = self.start()
        source = self.root / 'input.png'
        source.write_bytes(PNG)
        run.image('../../escape', source)
        run.image('/absolute', PNG)
        run.finish('success')
        self.assertTrue(run.flush())
        media = self.store.get(run.id)['media']
        self.assertEqual([m['title'] for m in media], ['../../escape', '/absolute'])
        self.assertNotEqual(media[0]['path'], media[1]['path'])
        for item in media:
            path = Path(item['path'])
            self.assertEqual(item['kind'], 'image')
            self.assertEqual(path.parent, self.root / 'media' / run.id)
            self.assertRegex(path.name, r'^[0-9a-f]{32}\.png$')
            self.assertEqual(path.read_bytes(), PNG)

    def test_bad_inputs_do_not_stop_writer(self):
        run = self.start()
        run.image('bad', b'not an image')
        run.log(value=object())
        run.log(value=42)
        run.finish('success')
        self.assertTrue(run.flush())
        self.assertEqual(run.dropped, 2)
        record = self.store.get(run.id)
        self.assertEqual(record['media'], [])
        self.assertEqual(record['events'][0]['data'], {'value': 42})

    def test_backpressure_preserves_finish(self):
        blocked = threading.Event()
        release = threading.Event()
        save = Store.save

        def slow_save(store, record):
            blocked.set()
            release.wait(5)
            return save(store, record)

        with patch.object(Store, 'save', slow_save):
            run = self.start()
            try:
                self.assertTrue(blocked.wait(2))
                for i in range(1000):
                    run.log(i=i)
                run.finish('success')
                self.assertFalse(run.flush(timeout=0.01))
                self.assertGreater(run.dropped, 0)
            finally:
                release.set()
        self.assertTrue(run.flush())
        record = self.store.get(run.id)
        self.assertEqual(record['outcome'], 'success')
        self.assertEqual(len(record['events']) + run.dropped, 1000)
