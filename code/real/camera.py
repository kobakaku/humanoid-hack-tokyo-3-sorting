"""Get the newest head-camera frame from code/real/camera_server.py running on PC2.

  from real.camera import Camera     # with code/ on sys.path
  cam = Camera()                 # PC2 at 192.168.123.164:5555
  rgb, depth, K, t = cam.read()  # RGB uint8 [H,W,3], depth float32 [m] (0 = no reading), K 3x3, capture time

  python code/real/camera.py [--host 127.0.0.1] [--save frame.npz]   # quick check: prints the frame size and the rate
"""
import argparse
import json
import socket
import struct
import time

import numpy as np


class Camera:
    def __init__(self, host="192.168.123.164", port=5555, timeout=5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _recv(self, n):
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = self.sock.recv_into(view[got:], n - got)
            if not k:
                raise ConnectionError("camera server closed the connection")
            got += k
        return bytes(buf)

    def read(self):
        self.sock.sendall(b"g")
        body = self._recv(struct.unpack("!Q", self._recv(8))[0])
        nl = body.index(b"\n")
        head = json.loads(body[:nl])
        h, w = head["h"], head["w"]
        rgb = np.frombuffer(body, np.uint8, h * w * 3, nl + 1).reshape(h, w, 3)
        depth = np.frombuffer(body, np.uint16, h * w, nl + 1 + h * w * 3).reshape(h, w).astype(np.float32) / 1000.0
        return rgb, depth, np.array(head["K"]), head["t"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.123.164")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--save", help="save the last frame as npz (rgb, depth, K)")
    a = ap.parse_args()
    cam = Camera(a.host, a.port)
    t0 = time.time()
    for _ in range(a.n):
        rgb, depth, K, t = cam.read()
    dt = (time.time() - t0) / a.n
    print(f"{rgb.shape[1]}x{rgb.shape[0]}, depth valid {np.mean(depth > 0):.0%}, median {np.median(depth[depth > 0]):.3f} m, "
          f"{1 / dt:.1f} frames/s, age {time.time() - t:.3f} s")
    if a.save:
        np.savez_compressed(a.save, rgb=rgb, depth=depth, K=K)


if __name__ == "__main__":
    main()
