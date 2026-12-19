"""Get the newest head-camera frame (color + depth aligned to color) on Thor.

Default source: teleimager on PC2 (color JPEG on ZMQ 55555, depth on ZMQ 56001).
teleimager does not send intrinsics, so K is the D435i color K at 640x480 read on PC2 (2026-12-19).
`ServerCamera` reads code/real/camera_server.py instead (only one of the two can hold the D435i).

  from real.camera import Camera     # with code/ on sys.path
  cam = Camera()                 # teleimager on PC2 (192.168.123.164)
  rgb, depth, K, t = cam.read()  # RGB uint8 [H,W,3], depth float32 [m] (0 = no reading), K 3x3, Thor time the color arrived

  python code/real/camera.py [--server] [--save frame.npz]   # quick check: frame size, rate, depth range
"""
import argparse
import json
import socket
import struct
import threading
import time

import cv2
import numpy as np

# D435i 254322070259 color stream, 640x480 (pyrealsense2 intrinsics, read on PC2 2026-12-19)
K_640x480 = np.array([[606.4, 0.0, 324.3], [0.0, 606.0, 256.6], [0.0, 0.0, 1.0]])


class _Latest(threading.Thread):
    """Subscribe to one teleimager ZMQ port and keep only the newest message and the Thor time it arrived."""

    def __init__(self, ctx, host, port):
        super().__init__(daemon=True)
        import zmq
        self.sock = ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.CONFLATE, 1)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.endpoint = f"tcp://{host}:{port}"
        self.sock.connect(self.endpoint)
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.msg, self.t, self.n = None, 0.0, 0
        self.cond = threading.Condition()
        self.start()

    def run(self):
        while True:
            m = self.sock.recv()
            with self.cond:
                self.msg, self.t, self.n = m, time.time(), self.n + 1
                self.cond.notify_all()

    def wait_newer(self, n, timeout):
        with self.cond:
            if not self.cond.wait_for(lambda: self.n > n, timeout):
                raise TimeoutError(f"no new frame from {self.endpoint}. Is teleimager-server running on PC2?")
            return self.msg, self.t, self.n


def _decode_depth(packet):
    w, h, scale = struct.unpack_from("<HHf", packet)   # teleimager DepthPacket header
    import zstandard
    z16 = np.frombuffer(zstandard.ZstdDecompressor().decompress(packet[8:], max_output_size=w * h * 2), np.uint16)
    return z16.reshape(h, w).astype(np.float32) * scale


class Camera:
    """Wait for both teleimager streams to advance. Arrival times are not hardware timestamps."""

    def __init__(self, host="192.168.123.164", color_port=55555, depth_port=56001, K=K_640x480, timeout=5.0):
        import zmq
        ctx = zmq.Context.instance()
        self.color, self.depth = _Latest(ctx, host, color_port), _Latest(ctx, host, depth_port)
        self.K, self.timeout = np.asarray(K, float), timeout
        self._color_n = self._depth_n = 0
        self.skew = 0.0   # Thor arrival time of color minus depth for the last read [s]

    def read(self):
        deadline = time.monotonic() + self.timeout
        self.color.wait_newer(self._color_n, self.timeout)
        dpk, td, depth_n = self.depth.wait_newer(self._depth_n, max(0, deadline - time.monotonic()))
        # Color may have advanced again while we were waiting for depth.
        jpg, t, color_n = self.color.wait_newer(self._color_n, 0)
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        depth = _decode_depth(dpk)
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"depth {depth.shape} does not match RGB {rgb.shape[:2]}")
        self._color_n, self._depth_n = color_n, depth_n
        self.skew = t - td
        return rgb, depth, self.K, t


class ServerCamera:
    """code/real/camera_server.py on PC2 (TCP 5555): color and depth as one frame, with K."""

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
    ap.add_argument("--server", action="store_true", help="read camera_server.py (TCP 5555) instead of teleimager")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--save", help="save the last frame as npz (rgb, depth, K)")
    a = ap.parse_args()
    if a.n < 1:
        ap.error("--n must be positive")
    cam = ServerCamera(a.host) if a.server else Camera(a.host)
    cam.read()
    t0 = time.monotonic()
    for _ in range(a.n):
        rgb, depth, K, _ = cam.read()
    dt = (time.monotonic() - t0) / a.n
    v = depth[np.isfinite(depth) & (depth > 0)]
    if not v.size:
        raise SystemExit("no valid depth in the last frame; capture not saved")
    print(f"{rgb.shape[1]}x{rgb.shape[0]}, {1 / dt:.1f} frames/s, depth valid {v.size / depth.size:.0%}, "
          f"{v.min():.2f}-{v.max():.2f} m, median {np.median(v):.3f} m"
          + ("" if a.server else f", color-depth arrival skew {cam.skew * 1000:+.0f} ms"))
    if a.save:
        np.savez_compressed(a.save, rgb=rgb, depth=depth, K=K)


if __name__ == "__main__":
    main()
