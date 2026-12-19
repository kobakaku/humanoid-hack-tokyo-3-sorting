"""Serve the G1 RGB and depth preview on a trusted LAN. Run with PYTHONPATH=code."""

import argparse
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from real.camera import Camera

PAGE = Path(__file__).with_suffix('.html').read_bytes()
FPS = 15
ready = threading.Condition()
latest = None


def capture():
    global latest
    cam = Camera(timeout=2)
    while True:
        start = time.monotonic()
        try:
            rgb, depth, _, _ = cam.read()
            color = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            levels = np.clip(depth * (255 / 3), 0, 255).astype(np.uint8)
            heat = cv2.applyColorMap(levels, cv2.COLORMAP_TURBO)
            heat[depth <= 0] = 0
            ok, jpg = cv2.imencode('.jpg', np.hstack((color, heat)), [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with ready:
                    latest = time.monotonic_ns(), jpg.tobytes(), abs(cam.skew) > 1
                    ready.notify_all()
        except (TimeoutError, cv2.error, ValueError) as exc:
            logging.warning('Camera: %s', exc)
        time.sleep(max(0, 1 / FPS - (time.monotonic() - start)))


class Viewer(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 5

    def log_request(self, *args):
        pass  # Avoid logging every preview frame.

    def do_GET(self):
        try:
            if self.path == '/':
                self.reply('text/html; charset=utf-8', PAGE)
            elif self.path == '/frame.jpg':
                last = self.headers.get('X-Last-Frame')
                frame = self.next_frame(last)
                if frame is None:
                    self.reply('text/plain', b'', 503)
                else:
                    self.reply('image/jpeg', frame[1], frame=frame)
            elif self.path == '/stream.mjpg':
                self.stream()
            else:
                self.send_error(404)
        except (ConnectionError, TimeoutError):
            self.close_connection = True

    def next_frame(self, last):
        with ready:
            def fresh():
                return (latest and str(latest[0]) != last
                        and time.monotonic_ns() - latest[0] < 1_000_000_000)
            return latest if ready.wait_for(fresh, timeout=2) else None

    def reply(self, mime, body, status=200, frame=None):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        if frame:
            self.send_header('X-Frame', str(frame[0]))
            self.send_header('X-Depth-Stale', str(int(frame[2])))
        self.end_headers()
        self.wfile.write(body)

    def stream(self):
        self.close_connection = True
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Connection', 'close')
        self.end_headers()
        last = None
        while (frame := self.next_frame(last)) is not None:
            last, jpg = str(frame[0]), frame[1]
            header = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n'
            self.wfile.write(header.encode() + jpg + b'\r\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.bind, args.port), Viewer) as server:
        threading.Thread(target=capture, daemon=True).start()
        server.serve_forever()
