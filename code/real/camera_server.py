"""Send the G1 head camera (RealSense D435i, plugged into PC2) to Thor: color + depth aligned to color + intrinsics.

Runs on PC2 (192.168.123.164). Needs only numpy and pyrealsense2 (Python 3.8+), no other packages.
The official image service (teleimager) sends JPEG color only; grasping needs depth, so this sends both.

  python3 camera_server.py                  # on PC2
  python3 camera_server.py --fake obs.npz   # anywhere, serves a saved frame (rgb, depth, K) to test the link

Protocol (TCP, port 5555 by default): the client sends one byte, the server answers with the newest frame:
an 8-byte length, then a JSON header line, then the color bytes (H*W*3, RGB uint8) and the depth bytes (H*W, uint16 mm).
"""
import argparse
import json
import socket
import struct
import threading
import time

import numpy as np


class RealSense:
    def __init__(self, w, h, fps):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        prof = self.pipe.start(cfg)
        self.scale_mm = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0
        self.align = rs.align(rs.stream.color)
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]]

    def read(self):
        f = self.align.process(self.pipe.wait_for_frames())
        rgb = np.asanyarray(f.get_color_frame().get_data())
        depth = np.asanyarray(f.get_depth_frame().get_data()).astype(np.float32) * self.scale_mm
        return rgb, depth.astype(np.uint16), self.K


class Fake:
    def __init__(self, path):
        o = np.load(path)
        self.rgb, self.depth, self.K = o["rgb"], (o["depth"] * 1000).astype(np.uint16), o["K"].tolist()

    def read(self):
        time.sleep(1 / 30)
        return self.rgb, self.depth, self.K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--fake", help="npz with rgb, depth [m], K: serve it instead of the camera")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    cam = Fake(a.fake) if a.fake else RealSense(w, h, a.fps)
    latest = {}
    lock = threading.Lock()

    def grab():
        while True:
            rgb, depth, K = cam.read()
            with lock:
                latest.update(rgb=rgb, depth=depth, K=K, t=time.time())

    threading.Thread(target=grab, daemon=True).start()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", a.port))
    srv.listen(4)
    print(f"camera server on port {a.port}", flush=True)

    def serve(conn):
        with conn:
            while conn.recv(1):
                while "rgb" not in latest:
                    time.sleep(0.01)
                with lock:
                    rgb, depth, K, t = latest["rgb"], latest["depth"], latest["K"], latest["t"]
                head = json.dumps({"h": rgb.shape[0], "w": rgb.shape[1], "K": K, "t": t}).encode() + b"\n"
                body = head + np.ascontiguousarray(rgb).tobytes() + np.ascontiguousarray(depth).tobytes()
                conn.sendall(struct.pack("!Q", len(body)) + body)

    while True:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=serve, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
