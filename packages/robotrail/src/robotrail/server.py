"""Serve recorded runs and manual reviews. No access to robot interfaces."""
import argparse
from contextlib import contextmanager
from ipaddress import IPv4Address
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .storage import Conflict, Store


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def parse_request(self):
        if not super().parse_request():
            return False
        if self.headers.get('Host') not in self.server.allowed_hosts:
            self.send_error(403)
            return False
        return True

    def _headers(self, status, mime, size, **headers):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()

    def _json(self, data, status=200):
        content = json.dumps(data, allow_nan=False).encode()
        self._headers(status, 'application/json', len(content))
        self.wfile.write(content)

    def _media(self, path):
        path = Path(path).resolve()
        mime = {'.mp4': 'video/mp4', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png'}.get(path.suffix.lower())
        if not mime or not any(path.is_relative_to(root) for root in self.server.media_roots) or not path.is_file():
            return self.send_error(404)
        size = path.stat().st_size
        start, end = 0, size - 1
        headers = {'Accept-Ranges': 'bytes'}
        requested = self.headers.get('Range')
        if requested:
            match = re.fullmatch(r'bytes=(\d{0,18})-(\d{0,18})', requested)
            if match and match[1]:
                start = int(match[1])
                if match[2]:
                    end = min(int(match[2]), end)
            elif match and match[2]:
                start = max(0, size - int(match[2]))
            else:
                start = size
            if start > end:
                return self._headers(416, mime, 0, **{'Content-Range': f'bytes */{size}'})
            headers['Content-Range'] = f'bytes {start}-{end}/{size}'
        remaining = end - start + 1
        with path.open('rb') as src:
            src.seek(start)
            self._headers(206 if requested else 200, mime, remaining, **headers)
            while remaining:
                block = src.read(min(remaining, 128 * 1024))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/':
            self._headers(200, 'text/html; charset=utf-8', len(self.server.html))
            self.wfile.write(self.server.html)
            return
        if path == '/api/runs':
            return self._json({'runs': self.server.store.list_runs(), 'read_only': self.server.read_only})
        match = re.fullmatch(r'/api/runs/([\w-]{1,128})(?:/media/(\d{1,6}))?', path)
        if not match:
            return self.send_error(404)
        try:
            run = self.server.store.get(match[1])
            if match[2] is not None:
                return self._media(run['media'][int(match[2])]['path'])
            for i, item in enumerate(run['media']):
                item.pop('path')
                item['url'] = f'{path}/media/{i}'
            self._json(run)
        except (KeyError, IndexError, FileNotFoundError):
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A video player may seek before the previous range finished.

    def do_POST(self):
        if self.server.read_only:
            return self._json({'error': 'Shared dashboard is read-only'}, 403)
        match = re.fullmatch(r'/api/runs/([\w-]{1,128})/label', self.path)
        if not match:
            return self.send_error(404)
        if self.headers.get('Origin') != 'http://' + self.headers.get('Host', ''):
            return self._json({'error': 'Save from this dashboard only'}, 403)
        if self.headers.get_content_type() != 'application/json':
            return self._json({'error': 'Expected JSON'}, 415)
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 32768:
                raise ValueError('Invalid review size')
            label = self.server.store.review(match[1], json.loads(self.rfile.read(size)))
            self._json(label)
        except Conflict as exc:
            self._json({'error': str(exc)}, 409)
        except ValueError as exc:
            self._json({'error': str(exc)}, 400)
        except KeyError:
            self._json({'error': 'Unknown run'}, 404)

    def log_message(self, *args):
        pass


def make_server(store, port=8078, media_roots=(), *, share=None):
    host = '127.0.0.1' if share is None else str(IPv4Address(share))
    if host == '0.0.0.0':
        raise ValueError('Use the specific IPv4 address of the network interface to share')
    server = ThreadingHTTPServer((host, port), Handler)
    server.read_only = share is not None
    names = [host] if server.read_only else [host, 'localhost']
    server.allowed_hosts = {f'{name}:{server.server_port}' for name in names}
    if server.server_port == 80:
        server.allowed_hosts.update(names)
    server.store = store
    server.html = files('robotrail').joinpath('dashboard.html').read_bytes()
    server.media_roots = [store.root / 'media', *(Path(p).resolve() for p in media_roots)]
    return server


@contextmanager
def dashboards(store, port, media_roots=(), *, share=None):
    """Keep review writes on loopback even when sharing the same store on a LAN."""
    with make_server(store, port, media_roots) as local:
        port = local.server_port
        print(f'RoboTrail: http://127.0.0.1:{port}', flush=True)
        if share is None:
            yield local
            return
        with make_server(store, port, media_roots, share=share) as viewer:
            thread = Thread(target=viewer.serve_forever, daemon=True)
            thread.start()
            print(f'RoboTrail (read-only): http://{share}:{port}', flush=True)
            try:
                yield local
            finally:
                viewer.shutdown()
                thread.join()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=['serve'])
    cli.add_argument('--root')
    cli.add_argument('--port', type=int, default=8078)
    cli.add_argument('--share', metavar='IP', help='Also serve read-only on this LAN IPv4 address')
    args = cli.parse_args()
    with dashboards(Store(args.root), args.port, share=args.share) as server:
        server.serve_forever()
