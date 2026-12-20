"""Live G1 dashboard in a browser: head camera (color and depth) plus joint angles, IMU and Dex1-1 hand state.

Thor reads the camera (real.camera.Camera, teleimager on PC2) and rt/lowstate, and serves one page on --port.
Open http://<Thor IP>:<port>/ from any laptop on the same network (Wi-Fi or Tailscale).
Read-only: it only subscribes, and sends nothing to the robot.

  python code/real/dashboard.py [--port 8090] [--iface enP2p1s0] [--server] [--max-depth 3.0]

Endpoints: /  page, /color.mjpg and /depth.mjpg  MJPEG, /state  Server-Sent Events (JSON, --rate Hz), /state.json  one snapshot.
"""
import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.camera import Camera, ServerCamera  # noqa: E402

PAGE = Path(__file__).with_name("dashboard.html")

# rt/lowstate motor_state order on the 29-DoF G1, with URDF limits [rad] (g1_29dof).
JOINTS = [
    ("left_hip_pitch", -2.5307, 2.8798), ("left_hip_roll", -0.5236, 2.9671), ("left_hip_yaw", -2.7576, 2.7576),
    ("left_knee", -0.0873, 2.8798), ("left_ankle_pitch", -0.8727, 0.5236), ("left_ankle_roll", -0.2618, 0.2618),
    ("right_hip_pitch", -2.5307, 2.8798), ("right_hip_roll", -2.9671, 0.5236), ("right_hip_yaw", -2.7576, 2.7576),
    ("right_knee", -0.0873, 2.8798), ("right_ankle_pitch", -0.8727, 0.5236), ("right_ankle_roll", -0.2618, 0.2618),
    ("waist_yaw", -2.618, 2.618), ("waist_roll", -0.52, 0.52), ("waist_pitch", -0.52, 0.52),
    ("left_shoulder_pitch", -3.0892, 2.6704), ("left_shoulder_roll", -1.5882, 2.2515), ("left_shoulder_yaw", -2.618, 2.618),
    ("left_elbow", -1.0472, 2.0944), ("left_wrist_roll", -1.9722, 1.9722), ("left_wrist_pitch", -1.6144, 1.6144),
    ("left_wrist_yaw", -1.6144, 1.6144),
    ("right_shoulder_pitch", -3.0892, 2.6704), ("right_shoulder_roll", -2.2515, 1.5882), ("right_shoulder_yaw", -2.618, 2.618),
    ("right_elbow", -1.0472, 2.0944), ("right_wrist_roll", -1.9722, 1.9722), ("right_wrist_pitch", -1.6144, 1.6144),
    ("right_wrist_yaw", -1.6144, 1.6144),
]


class Robot:
    """Newest rt/lowstate (and Dex1-1 state, if a hand server runs) as a JSON-ready dict."""

    def __init__(self, iface, hands=("left", "right")):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        ChannelFactoryInitialize(0, iface)
        self.lock = threading.Lock()
        self.low, self.t_low, self.count, self.hz = None, 0.0, 0, 0.0
        self.hand, self.t_hand = {}, {}
        self._subs = [ChannelSubscriber("rt/lowstate", LowState_)]
        self._subs[0].Init(self._on_low, 10)
        for side in hands:
            s = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_)
            s.Init(lambda m, side=side: self._on_hand(side, m), 10)
            self._subs.append(s)
        threading.Thread(target=self._rate, daemon=True).start()

    def _on_low(self, m):
        with self.lock:
            self.low, self.t_low, self.count = m, time.time(), self.count + 1

    def _on_hand(self, side, m):
        with self.lock:
            self.hand[side], self.t_hand[side] = float(m.states[0].q), time.time()

    def _rate(self):
        last = 0
        while True:
            time.sleep(1.0)
            with self.lock:
                self.hz, last = float(self.count - last), self.count

    def snapshot(self):
        now = time.time()
        with self.lock:
            m, t, hz = self.low, self.t_low, self.hz
            hand = {s: q for s, q in self.hand.items() if now - self.t_hand[s] < 1.0}
        out = {"t": now, "ok": m is not None and now - t < 0.5, "hz": hz, "hand": hand}
        if m is None:
            return out
        ms = m.motor_state
        n = len(JOINTS)
        out.update({
            "age": now - t,
            "mode_machine": int(m.mode_machine),
            "q": [round(float(ms[i].q), 4) for i in range(n)],
            "dq": [round(float(ms[i].dq), 3) for i in range(n)],
            "tau": [round(float(ms[i].tau_est), 2) for i in range(n)],
            "temp": [int(max(ms[i].temperature)) for i in range(n)],
            "rpy": [round(float(v), 4) for v in m.imu_state.rpy],
        })
        return out


class Grabber(threading.Thread):
    """Read the head camera and keep the newest color and depth JPEGs."""

    def __init__(self, cam, max_depth):
        super().__init__(daemon=True)
        self.cam, self.max_depth = cam, max_depth
        self.jpg = {"color": None, "depth": None}
        self.n, self.fps, self.centre, self.t = 0, 0.0, 0.0, 0.0
        self.cond = threading.Condition()

    def run(self):
        t_last = time.time()
        while True:
            try:
                rgb, depth, _, _ = self.cam.read()
            except Exception as e:   # keep serving the last frame; retry
                print("camera:", e)
                time.sleep(1)
                continue
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 / max(now - t_last, 1e-3)
            t_last = now
            d8 = np.clip(depth / self.max_depth * 255, 0, 255).astype(np.uint8)
            dcol = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
            dcol[depth <= 0] = 0
            h, w = depth.shape
            c = depth[h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3]
            self.centre = float(np.median(c[c > 0])) if (c > 0).any() else 0.0
            ok1, cj = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
            ok2, dj = cv2.imencode(".jpg", dcol, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok1 and ok2:
                with self.cond:
                    self.jpg = {"color": cj.tobytes(), "depth": dj.tobytes()}
                    self.n, self.t = self.n + 1, now
                    self.cond.notify_all()

    def info(self):
        live = time.time() - self.t < 2.0
        return {"ok": live, "fps": round(self.fps, 1) if live else 0.0, "centre_m": round(self.centre, 3)}


def handler(robot, grab, rate):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _head(self, ctype, extra=()):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()

        def _state(self):
            s = robot.snapshot() if robot else {"ok": False, "hand": {}}
            s["camera"] = grab.info() if grab else {"ok": False}
            return json.dumps(s).encode()

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    self._head("text/html; charset=utf-8")
                    self.wfile.write(PAGE.read_bytes())
                elif path == "/joints.json":
                    self._head("application/json")
                    self.wfile.write(json.dumps([[n, lo, hi] for n, lo, hi in JOINTS]).encode())
                elif path == "/state.json":
                    self._head("application/json")
                    self.wfile.write(self._state())
                elif path == "/state":
                    self._head("text/event-stream")
                    while True:
                        self.wfile.write(b"data: " + self._state() + b"\n\n")
                        self.wfile.flush()
                        time.sleep(1.0 / rate)
                elif path in ("/color.mjpg", "/depth.mjpg") and grab:
                    key = path[1:-5]
                    self._head("multipart/x-mixed-replace; boundary=f")
                    n = 0
                    while True:
                        with grab.cond:
                            grab.cond.wait_for(lambda: grab.n > n, 5)
                            jpg, n = grab.jpg[key], grab.n
                        if jpg is None:
                            continue
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090, help="HTTP port on Thor")
    ap.add_argument("--bind", default="0.0.0.0", help="address to listen on")
    ap.add_argument("--host", default="192.168.123.164", help="PC2 (camera)")
    ap.add_argument("--iface", default="enP2p1s0", help="Thor's G1 LAN port")
    ap.add_argument("--server", action="store_true", help="read camera_server.py (TCP 5555) instead of teleimager")
    ap.add_argument("--max-depth", type=float, default=3.0, help="depth colour scale [m]")
    ap.add_argument("--rate", type=float, default=30.0, help="joint updates sent to the page per second")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--no-robot", action="store_true")
    a = ap.parse_args()
    if a.rate <= 0:
        ap.error("--rate must be positive")

    robot = None
    if not a.no_robot:
        try:
            robot = Robot(a.iface)
        except Exception as e:
            print(f"cannot open {a.iface} ({e}); joints off. Is the LAN cable to the G1 plugged in?")
    grab = None
    if not a.no_camera:
        grab = Grabber(ServerCamera(a.host) if a.server else Camera(a.host), a.max_depth)
        grab.start()

    srv = ThreadingHTTPServer((a.bind, a.port), handler(robot, grab, a.rate))
    srv.daemon_threads = True
    print(f"G1 dashboard on http://<Thor IP>:{a.port}/  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
