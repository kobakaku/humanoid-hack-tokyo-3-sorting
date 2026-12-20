import http.client
import json
import tempfile
import threading
import unittest

from robotrail import Store
from robotrail.server import make_server


class DashboardTests(unittest.TestCase):
    def start(self, **kwargs):
        self.server = make_server(self.store, 0, **kwargs)
        self.addCleanup(self.server.server_close)
        worker = threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        self.addCleanup(self.server.shutdown)
        self.host = f'127.0.0.1:{self.server.server_port}'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(tmp.name)
        self.start()
        self.record = dict(id='demo', task='pick', robot='test', started=1, ended=None, mode='real',
                           outcome='running', events=[], config={}, samples=[], media=[])
        self.store.save(self.record)

    def request(self, path, body=None, status=200, **headers):
        conn = http.client.HTTPConnection(self.host, timeout=2)
        try:
            if body is not None:
                headers.setdefault('Origin', 'http://' + self.host)
                headers['Content-Type'] = 'application/json'
            conn.request('GET' if body is None else 'POST', path, json.dumps(body) if body is not None else None, headers)
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(response.status, status, raw[:200])
            return json.loads(raw) if response.getheader('Content-Type') == 'application/json' else raw
        finally:
            conn.close()

    def test_reviews_survive_ingestion_and_detect_stale_edits(self):
        url = '/api/runs/demo/label'
        data = dict(verdict='partial', category='missed', notes='Held, not placed', updated=None)
        self.request(url, data, 403, Origin='http://elsewhere')
        self.request(url, dict(data, verdict='bad'), 400)
        self.request('/api/runs/missing/label', data, 404)
        saved = self.request(url, data)
        self.request(url, data, 409)
        self.record.update(outcome='carried', ended=3)
        self.store.save(self.record)
        self.store.save(self.record)
        latest = self.request('/api/runs')['runs'][0]
        self.assertEqual(latest['label'], saved)
        self.assertEqual(latest['outcome'], 'carried')
        self.assertEqual(latest['revision'], 3)
        self.request(url, dict(saved, verdict='success'))
        self.assertEqual(Store(self.store.root).get('demo')['label']['verdict'], 'success')

    def test_shared_listener_cannot_write_even_with_matching_origin(self):
        self.assertFalse(self.request('/api/runs')['read_only'])
        with self.assertRaises(ValueError):
            make_server(self.store, 0, share='0.0.0.0')
        self.start(share='127.0.0.1')
        self.assertTrue(self.request('/api/runs')['read_only'])
        self.request('/api/runs', status=403, Host='other.example')
        self.assertEqual(self.request('/api/runs/demo')['task'], 'pick')
        data = dict(verdict='success', category='', notes='', updated=None)
        self.request('/api/runs/demo/label', data, 403)
        self.assertEqual(self.store.get('demo')['label']['verdict'], 'unreviewed')

    def test_media_confined_and_seekable(self):
        video = self.store.root / 'media' / 'demo.mp4'
        video.parent.mkdir()
        video.write_bytes(b'0123456789')
        link = video.parent / 'link.jpg'
        link.symlink_to(self.store.root / 'private.jpg')
        link.resolve().write_bytes(b'not for sharing')
        self.record['media'] = [dict(path=str(path), title='test', kind='video') for path in (video, link)]
        self.store.save(self.record)
        media = self.request('/api/runs/demo')['media']
        self.assertNotIn('path', media[0])
        self.assertEqual(self.request(media[0]['url'], status=206, Range='bytes=2-4'), b'234')
        self.assertEqual(self.request(media[0]['url'], status=206, Range='bytes=-2'), b'89')
        self.request(media[0]['url'], status=416, Range='bytes=10-')
        self.request(media[1]['url'], status=404)
        self.request('/api/runs/demo/media/../private.jpg', status=404)
        self.assertIn(b'RoboTrail', self.request('/'))
