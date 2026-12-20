"""Watch the box markers live in a browser: the head camera with every detected marker drawn, each box opening in the
pelvis frame, and (with --target) which way to side-step. Read-only: reads the camera and rt/lowstate, sends nothing
to the robot, so it can run next to exec_pick and the conductor.

Run on Thor, then open http://<Thor's Wi-Fi IP>:8081/ from a laptop on the same network:

  python code/real/s2b_find_boxes/marker_view.py [--port 8081] [--target 4] [--fps 5]

Box positions use the waist joints read at each frame (the same camera chain as boxes_in_view.py and the box scan)
and the per-box offsets in config/box_scan.yaml. Without rt/lowstate the markers are still drawn, without positions.
"""
import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real.camera import Camera  # noqa: E402
from real.s2b_find_boxes.boxes_in_view import SCAN_CFG, boxes_from, decide  # noqa: E402
from real.s2b_find_boxes.marker_pose import MarkerPoser, draw  # noqa: E402

PAGE = b"""<!doctype html><meta charset=utf-8><title>G1 box markers</title>
<body style="margin:0;background:#111;color:#ddd;font:14px sans-serif">
<p style="margin:6px">G1 head camera: box markers (green), box openings in the pelvis frame (x forward, y left, z up, m)</p>
<img src="/stream.mjpg" style="width:100%;max-width:960px"></body>"""


class Joints(threading.Thread):
    """Keep the newest 29 joint angles from rt/lowstate (subscriber only)."""

    def __init__(self, iface="enP2p1s0"):
        super().__init__(daemon=True)
        self.iface, self.q, self.t = iface, None, 0.0

    def run(self):
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
            ChannelFactoryInitialize(0, self.iface)
            sub = ChannelSubscriber("rt/lowstate", LowState_)

            def got(m):
                self.q, self.t = np.array([m.motor_state[i].q for i in range(29)]), time.time()
            sub.Init(got, 10)
            while True:
                time.sleep(1)
        except Exception as e:
            print("rt/lowstate:", e)


class Grabber(threading.Thread):
    def __init__(self, cam, joints, target, fps):
        super().__init__(daemon=True)
        self.cam, self.joints, self.target, self.period = cam, joints, target, 1.0 / fps
        self.poser = MarkerPoser()
        cfg = yaml.safe_load(SCAN_CFG.read_text()) if SCAN_CFG.exists() else {}
        self.offsets = {int(k): v for k, v in (cfg.get("boxes") or {}).items()}
        self.jpg, self.n, self.cond = None, 0, threading.Condition()

    def run(self):
        while True:
            t0 = time.time()
            try:
                rgb, depth, K, _ = self.cam.read()
            except Exception as e:   # keep serving the last frame; retry
                print("camera:", e)
                time.sleep(1)
                continue
            poses = self.poser.detect(rgb, K, depth)
            img = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), poses, np.asarray(K, np.float64))
            q = self.joints.q if self.joints.q is not None and time.time() - self.joints.t < 1.0 else None
            lines = [f"markers {[p.id for p in poses]}"]
            if q is None:
                lines.append("no rt/lowstate: positions not shown")
            else:
                boxes = boxes_from(poses, q, self.offsets)
                for k in sorted(boxes):
                    b = boxes[k]
                    lines.append(f"box {k}: {b['xyz'][0]:+.3f} {b['xyz'][1]:+.3f} {b['xyz'][2]:+.3f}" + ("" if b["ok"] else "  NOT TRUSTED"))
                if self.target:
                    s = decide(boxes, self.target)
                    lines.append(f"target {self.target}: {s['action']} {s['dy']:+.2f} m")
                lines.append(f"waist yaw {np.degrees(q[12]):+.0f} deg")
            for i, text in enumerate(lines):
                y = 22 + 20 * i
                cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.cond:
                    self.jpg, self.n = buf.tobytes(), self.n + 1
                    self.cond.notify_all()
            time.sleep(max(0.0, self.period - (time.time() - t0)))


def handler(grab):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(PAGE)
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
    ap.add_argument("--host", default="192.168.123.164", help="PC2 (teleimager)")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--target", type=int, default=0, help="box number: also show the side-step for it")
    ap.add_argument("--fps", type=float, default=5.0)
    a = ap.parse_args()
    joints = Joints()
    joints.start()
    grab = Grabber(Camera(a.host), joints, a.target, a.fps)
    grab.start()
    print(f"open http://<Thor IP>:{a.port}/  (Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", a.port), handler(grab)).serve_forever()


if __name__ == "__main__":
    main()
