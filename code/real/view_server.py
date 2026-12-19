"""Watch the G1 head camera in a browser: Thor reads it (real.camera.Camera, teleimager on PC2) and serves color | depth as MJPEG.

Run on Thor, then open http://<Thor's Wi-Fi IP>:8080/ from any laptop on the same network. Read-only: sends nothing to the robot.

  python code/real/view_server.py [--port 8080] [--max-depth 3.0] [--server]
"""
import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.camera import Camera, ServerCamera  # noqa: E402

PAGE = b"""<!doctype html><meta charset=utf-8><title>G1 head camera</title>
<body style="margin:0;background:#111;color:#ddd;font:14px sans-serif">
<p style="margin:6px">G1 head camera: color | depth (0 to MAXm, black = no depth)</p>
<img src="/stream.mjpg" style="width:100%;max-width:1280px"></body>"""


class Grabber(threading.Thread):
    def __init__(self, cam, max_depth):
        super().__init__(daemon=True)
        self.cam, self.max_depth = cam, max_depth
        self.jpg, self.n, self.cond = None, 0, threading.Condition()

    def run(self):
        t_last, fps = time.time(), 0.0
        while True:
            try:
                rgb, depth, _, _ = self.cam.read()
            except Exception as e:   # keep serving the last frame; retry
                print("camera:", e)
                time.sleep(1)
                continue
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-3)
            t_last = now
            d8 = np.clip(depth / self.max_depth * 255, 0, 255).astype(np.uint8)
            dcol = cv2.applyColorMap(d8, cv2.COLORMAP_JET)
            dcol[depth <= 0] = 0
            h, w = depth.shape
            cx, cy = w // 2, h // 2
            c = depth[cy - 2:cy + 3, cx - 2:cx + 3]
            dc = float(np.median(c[c > 0])) if (c > 0).any() else 0.0
            img = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dcol])
            for x0 in (0, w):
                cv2.drawMarker(img, (x0 + cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)
            cv2.putText(img, f"{fps:4.1f} fps  centre {dc:.3f} m", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.cond:
                    self.jpg, self.n = buf.tobytes(), self.n + 1
                    self.cond.notify_all()


def handler(grab, page):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                n = 0
                try:
                    while True:
                        with grab.cond:
                            grab.cond.wait_for(lambda: grab.n > n, 5)
                            jpg, n = grab.jpg, grab.n
                        if jpg is None:
                            continue
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.123.164", help="PC2")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-depth", type=float, default=3.0, help="depth colour scale [m]")
    ap.add_argument("--server", action="store_true", help="read camera_server.py (TCP 5555) instead of teleimager")
    a = ap.parse_args()
    grab = Grabber(ServerCamera(a.host) if a.server else Camera(a.host), a.max_depth)
    grab.start()
    page = PAGE.replace(b"MAX", f"{a.max_depth:g}".encode())
    print(f"open http://<Thor IP>:{a.port}/  (Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", a.port), handler(grab, page)).serve_forever()


if __name__ == "__main__":
    main()
