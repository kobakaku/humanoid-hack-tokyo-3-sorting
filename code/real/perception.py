"""Perception base: head camera + joints + left Dex1-1 as time-stamped snapshots. Read-only: sends nothing to the robot.

Each color frame becomes a real.types.Snapshot: joints matched to the frame time, torso/pelvis/TCP transforms,
box markers in the torso frame (only while the markers.enabled parameter is on), depth points near the left TCP, the
newest raw Dex1-1 sample. Published on ZMQ PUB (topics "snap" without pixels, "frame" with them) and shown in a
browser with --http. The fixed camera -> torso transform and K come once from the control service ("static").

Parameters (get/set at runtime, like ROS2 parameters, over ZMQ REQ/REP on CONTROL_ADDR or the viewer):
  markers.enabled (bool, default from config), markers.rate_hz (float, 0 = every frame), tcp_cloud.enabled (bool)

  python code/real/perception.py --http 8082                    # live on Thor, open http://<Thor IP>:8082/
  python code/real/perception.py --http 8082 --record records/perception/run1
  python code/real/perception.py --replay records/perception/run1 --http 8082   # off the robot
  python code/real/perception.py --replay frame.npz --http 8082                 # one saved frame (rgb, depth, K[, q])

  from real.perception import Subscriber          # another process, any Python env with pyzmq + numpy
  sub = Subscriber(pixels=False); snap = sub.latest(); static = sub.static()
  python code/real/perception.py --param markers.enabled=true    # set; --param markers.enabled gets, --param list
"""
import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.kinematics import LEFT_ARM, WAIST, Kinematics, gap_mm, inv  # noqa: E402
from real.types import HandState, MarkerPose, PerceptionStatic, Snapshot  # noqa: E402

CONFIG = Path(__file__).resolve().parent / "config" / "perception.yaml"
PUB_ADDR = "tcp://127.0.0.1:5591"
CONTROL_ADDR = "tcp://127.0.0.1:5593"


def load_config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text())


class Buffer:
    """Ring buffer of (Thor time, values) samples pushed in time order; at(t) interpolates."""

    def __init__(self, width, size=1000):
        self.t = np.full(size, -np.inf)
        self.v = np.zeros((size, width))
        self.i, self.n, self.lock = 0, 0, threading.Lock()

    def push(self, t, values):
        with self.lock:
            self.t[self.i], self.v[self.i] = t, values
            self.i = (self.i + 1) % len(self.t)
            self.n = min(self.n + 1, len(self.t))

    def _ordered(self):
        with self.lock:
            if self.n < len(self.t):
                return self.t[:self.n].copy(), self.v[:self.n].copy()
            return np.roll(self.t, -self.i), np.roll(self.v, -self.i, axis=0)

    def before(self, t):
        """Newest sample at or before t and its time, or (None, None)."""
        ts, vs = self._ordered()
        k = int(np.searchsorted(ts, t, side="right")) - 1
        return (None, None) if k < 0 else (vs[k].copy(), float(ts[k]))

    def at(self, t, interpolate=True):
        """Values at t and the time of the nearest sample, or (None, None) when empty."""
        ts, vs = self._ordered()
        if not len(ts):
            return None, None
        k = int(np.searchsorted(ts, t))
        if k == 0 or k == len(ts):
            j = min(k, len(ts) - 1)
            return vs[j].copy(), float(ts[j])
        t0, t1 = ts[k - 1], ts[k]
        near = float(t0 if t - t0 <= t1 - t else t1)
        if not interpolate or t1 <= t0:
            return vs[k - 1 if near == t0 else k].copy(), near
        a = (t - t0) / (t1 - t0)
        return (1 - a) * vs[k - 1] + a * vs[k], near


class Params:
    """Runtime parameters with types and checks, read by the builder every frame. Thread-safe."""

    def __init__(self, cfg):
        m = cfg.get("markers", {})
        self._spec = {   # name: (type, check, description)
            "markers.enabled": (bool, None, "run box-marker detection"),
            "markers.rate_hz": (float, lambda v: v >= 0, "marker detections per second, 0 = every frame"),
            "tcp_cloud.enabled": (bool, None, "collect depth points near the left TCP"),
        }
        self._v = {"markers.enabled": bool(m.get("enabled", False)), "markers.rate_hz": float(m.get("rate_hz", 0.0)),
                   "tcp_cloud.enabled": bool(cfg.get("tcp_cloud", {}).get("enabled", True))}
        self.lock = threading.Lock()

    def __getitem__(self, name):
        with self.lock:
            return self._v[name]

    def describe(self):
        with self.lock:
            return {n: {"type": t.__name__, "value": self._v[n], "description": d} for n, (t, _, d) in self._spec.items()}

    def get(self, names=None):
        with self.lock:
            return {n: self._v[n] for n in (names or self._v)}

    def set(self, values):
        """Set all or nothing; raises ValueError on an unknown name, wrong type or failed check."""
        new = {}
        for n, v in values.items():
            if n not in self._spec:
                raise ValueError(f"unknown parameter {n}; known: {sorted(self._spec)}")
            typ, check, _ = self._spec[n]
            if isinstance(v, str):
                v = v.strip().lower() in ("1", "true", "on", "yes") if typ is bool else typ(v)
            if typ is bool and not isinstance(v, bool):
                raise ValueError(f"{n} takes true or false")
            v = typ(v)
            if check and not check(v):
                raise ValueError(f"{n}={v} fails its check")
            new[n] = v
        with self.lock:
            self._v.update(new)
        return self.get(list(new))


class Frame:
    def __init__(self, rgb, depth, K, t_arrival, skew=0.0):
        self.rgb, self.depth, self.K, self.t_arrival, self.skew = rgb, depth, np.asarray(K, float), t_arrival, skew


def _box(cfg, key):
    return np.array([cfg[key]["x"], cfg[key]["y"], cfg[key]["z"]])   # 3x2 min/max


class Builder:
    """Turns one camera frame and the state buffers into a Snapshot. Pure apart from the marker detector's warnings."""

    def __init__(self, cfg, kin, poser=None, params=None):
        self.cfg, self.kin, self.poser = cfg, kin, poser
        self.params = params or Params(cfg)
        self.K = None
        self._last_markers = -np.inf
        self.cloud_box = _box(cfg, "tcp_cloud")
        c = self.cloud_box
        self.cloud_corners = np.array([[x, y, z] for x in c[0] for y in c[1] for z in c[2]])

    def static(self, urdf=""):
        """K is None until the first frame arrived."""
        return PerceptionStatic(K=self.K, T_torso_cam=self.kin.T_torso_cam,
                                tcp_offset=self.kin.tcp_offset, camera_latency_s=self.cfg["camera_latency_s"],
                                urdf=str(urdf))

    def build(self, seq, frame, joints=None, hand=None, now=None):
        t0 = time.perf_counter()
        cfg, flags = self.cfg, []
        now = time.time() if now is None else now
        t = frame.t_arrival - cfg["camera_latency_s"]
        if now - frame.t_arrival > cfg["camera_stale_s"]:
            flags.append("stale_camera")
        if abs(frame.skew) > cfg["max_skew_s"]:
            flags.append("skew")

        jv, tj = joints.at(t) if joints is not None else (None, None)
        if jv is None:
            q, dq = np.zeros(29), np.zeros(29)
            flags.append("no_joints")
        else:
            q, dq = jv[:29], jv[29:58]
            if abs(tj - t) > cfg["stale_s"]:
                flags.append("stale_joints")
            m = cfg["moving"]
            if np.abs(dq[LEFT_ARM]).max() > m["arm_rad_s"] or np.abs(dq[WAIST]).max() > m["waist_rad_s"]:
                flags.append("moving")

        self.K = frame.K
        hs = self._hand(t, hand, flags)
        p = self.kin.poses(q)
        T_torso_cam = self.kin.T_torso_cam

        markers, mstate = [], "disabled"
        if self.poser is not None and self.params["markers.enabled"]:
            rate = self.params["markers.rate_hz"]
            if rate <= 0 or frame.t_arrival - self._last_markers >= 1.0 / rate:
                markers, mstate = self.poser.detect(frame.rgb, frame.K, frame.depth), "detected"
                self._last_markers = frame.t_arrival
            else:
                mstate = "skipped"
        T_torso_markers = {mk.id: T_torso_cam @ mk.T for mk in markers}

        T_cam_tcp = inv(T_torso_cam) @ p["T_torso_tcp"]
        tcp_px, roi = self._project_tcp(T_cam_tcp, frame.K, frame.rgb.shape[:2])
        if self.params["tcp_cloud.enabled"]:
            cloud, between, valid = self._tcp_cloud(frame, roi, inv(T_cam_tcp), hs)
        else:
            cloud, between, valid = np.zeros((0, 3), np.float32), -1, 0.0

        return Snapshot(
            seq=seq, t=t, t_arrival=frame.t_arrival, skew_s=float(frame.skew), q=q, dq=dq, t_joints=tj,
            T_pelvis_torso=p["T_pelvis_torso"], T_torso_tcp=p["T_torso_tcp"],
            T_pelvis_tcp=p["T_pelvis_tcp"], T_pelvis_lfoot=p["T_pelvis_lfoot"], T_pelvis_rfoot=p["T_pelvis_rfoot"],
            markers_state=mstate, markers=markers, T_torso_markers=T_torso_markers,
            tcp_px=tcp_px, tcp_roi=roi, tcp_cloud=cloud,
            between_fingers=between, roi_depth_valid=valid, hand=hs, flags=flags,
            build_ms=(time.perf_counter() - t0) * 1000, rgb=frame.rgb, depth=frame.depth)

    def _hand(self, t, hand, flags):
        # Raw sample, not interpolated: the newest one at or before the frame time
        hv, th = hand.before(t) if hand is not None else (None, None)
        if hv is None:
            flags.append("no_hand")
            return None
        if t - th > self.cfg["stale_s"]:
            flags.append("stale_hand")
        if int(hv[4]) != 0:
            flags.append("hand_error")
        return HandState(q=float(hv[0]), dq=float(hv[1]), tau_est=float(hv[2]), temperature=float(hv[3]),
                         reserve=[int(v) for v in hv[4:]], t=th)

    def _project_tcp(self, T_cam_tcp, K, hw):
        o = T_cam_tcp[:3, 3]
        if o[2] < 0.05:
            return None, None
        tcp_px = (K @ o)[:2] / o[2]
        pts = (T_cam_tcp[:3, :3] @ self.cloud_corners.T).T + o
        if (pts[:, 2] < 0.05).any():
            return tcp_px, None
        uv = (K @ pts.T).T
        uv = uv[:, :2] / uv[:, 2:]
        H, W = hw
        x0, y0 = np.floor(uv.min(0)).astype(int)
        x1, y1 = np.ceil(uv.max(0)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return tcp_px, None
        return tcp_px, (int(x0), int(y0), int(x1), int(y1))

    def _tcp_cloud(self, frame, roi, T_tcp_cam, hs):
        empty = np.zeros((0, 3), np.float32)
        if roi is None or frame.depth is None:
            return empty, -1, 0.0
        x0, y0, x1, y1 = roi
        z = frame.depth[y0:y1, x0:x1]
        valid = float((z > 0).mean())
        v, u = np.nonzero(z > 0)
        if not len(u):
            return empty, (0 if hs is not None else -1), valid
        z = z[v, u]
        K = frame.K
        P = np.stack([(u + x0 - K[0, 2]) / K[0, 0] * z, (v + y0 - K[1, 2]) / K[1, 1] * z, z], 1)
        P = P @ T_tcp_cam[:3, :3].T + T_tcp_cam[:3, 3]
        b = self.cloud_box
        P = P[np.all((P >= b[:, 0]) & (P <= b[:, 1]), axis=1)]
        between = -1
        if hs is not None:
            bf = self.cfg["between_fingers"]
            half_gap = gap_mm(hs.q) / 2000 - bf["margin_m"]
            between = int(np.count_nonzero((P[:, 0] >= bf["x"][0]) & (P[:, 0] <= bf["x"][1]) &
                                           (np.abs(P[:, 1]) < half_gap) & (np.abs(P[:, 2]) < bf["half_height_m"])))
        n = self.cfg["tcp_cloud"]["max_points"]
        if len(P) > n:
            P = P[np.linspace(0, len(P) - 1, n).astype(int)]
        return P.astype(np.float32), between, valid


# ---- wire format: [topic, json header, cloud float32, (rgb uint8, depth uint16 mm)] ----

def _marker_dict(m):
    return {"id": m.id, "box": m.box, "size": m.size, "R": m.R.tolist(), "t": m.t.tolist(),
            "corners": m.corners.tolist(), "reproj_err": m.reproj_err, "ambiguity": m.ambiguity,
            "depth_ratio": m.depth_ratio, "depth_ok": m.depth_ok}


MATS = ("T_pelvis_torso", "T_torso_tcp", "T_pelvis_tcp", "T_pelvis_lfoot", "T_pelvis_rfoot")


def encode(s, pixels):
    h = {k: getattr(s, k) for k in ("seq", "t", "t_arrival", "skew_s", "t_joints", "between_fingers",
                                     "roi_depth_valid", "flags", "build_ms", "markers_state")}
    h.update({k: getattr(s, k).tolist() for k in MATS})
    h["q"], h["dq"] = s.q.tolist(), s.dq.tolist()
    h["markers"] = [_marker_dict(m) for m in s.markers]
    h["T_torso_markers"] = {str(k): v.tolist() for k, v in s.T_torso_markers.items()}
    h["tcp_px"] = None if s.tcp_px is None else s.tcp_px.tolist()
    h["tcp_roi"] = s.tcp_roi
    h["hand"] = None if s.hand is None else vars(s.hand)
    parts = [b"frame" if pixels else b"snap", None, np.ascontiguousarray(s.tcp_cloud, np.float32).tobytes()]
    if pixels:
        h["shape"] = list(s.depth.shape)
        parts += [np.ascontiguousarray(s.rgb).tobytes(),
                  np.round(np.clip(s.depth, 0, 65.535) * 1000).astype(np.uint16).tobytes()]
    parts[1] = json.dumps(h).encode()
    return parts


def decode(parts):
    h = json.loads(parts[1])
    rgb = depth = None
    if parts[0] == b"frame":
        H, W = h["shape"]
        rgb = np.frombuffer(parts[3], np.uint8).reshape(H, W, 3)
        depth = np.frombuffer(parts[4], np.uint16).reshape(H, W).astype(np.float32) / 1000
    markers = []
    for m in h["markers"]:
        m = dict(m)
        m["R"], m["t"], m["corners"] = np.array(m["R"]), np.array(m["t"]), np.array(m["corners"])
        markers.append(MarkerPose(**m))
    return Snapshot(
        seq=h["seq"], t=h["t"], t_arrival=h["t_arrival"], skew_s=h["skew_s"], t_joints=h["t_joints"],
        q=np.array(h["q"]), dq=np.array(h["dq"]), **{k: np.array(h[k]) for k in MATS},
        markers_state=h["markers_state"], markers=markers, T_torso_markers={int(k): np.array(v) for k, v in h["T_torso_markers"].items()},
        tcp_px=None if h["tcp_px"] is None else np.array(h["tcp_px"]),
        tcp_roi=None if h["tcp_roi"] is None else tuple(h["tcp_roi"]),
        tcp_cloud=np.frombuffer(parts[2], np.float32).reshape(-1, 3),
        between_fingers=h["between_fingers"], roi_depth_valid=h["roi_depth_valid"],
        hand=None if h["hand"] is None else HandState(**h["hand"]),
        flags=h["flags"], build_ms=h["build_ms"], rgb=rgb, depth=depth)


class Publisher:
    def __init__(self, addr=PUB_ADDR):
        import zmq
        self.sock = zmq.Context.instance().socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, 4)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(addr)

    def send(self, s):
        self.sock.send_multipart(encode(s, pixels=False))
        if s.rgb is not None:
            self.sock.send_multipart(encode(s, pixels=True))


class Subscriber:
    """Newest snapshot from perception.py. pixels=True subscribes to the "frame" topic (with rgb and depth)."""

    def __init__(self, addr=PUB_ADDR, pixels=False):
        import zmq
        self.zmq = zmq
        self.sock = zmq.Context.instance().socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, 4)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(addr)
        self.sock.setsockopt(zmq.SUBSCRIBE, b"frame" if pixels else b"snap")

    def latest(self, timeout=2.0):
        """Block until a snapshot arrives, then drop all but the newest queued one."""
        if not self.sock.poll(int(timeout * 1000)):
            raise TimeoutError("no snapshot. Is code/real/perception.py running?")
        parts = self.sock.recv_multipart()
        while self.sock.poll(0):
            parts = self.sock.recv_multipart()
        return decode(parts)

    def static(self, addr=CONTROL_ADDR):
        s = Control(addr).call({"op": "static"})["static"]
        return PerceptionStatic(K=None if s["K"] is None else np.array(s["K"]), T_torso_cam=np.array(s["T_torso_cam"]), tcp_offset=s["tcp_offset"],
                                camera_latency_s=s["camera_latency_s"], urdf=s["urdf"])


# ---- control service: parameters and static data ----

class ControlServer(threading.Thread):
    """REP socket: {"op": "list"|"get"|"set"|"static", "names": [...], "params": {...}} -> {"ok": bool, ...}."""

    def __init__(self, params, static_fn, addr=CONTROL_ADDR):
        super().__init__(daemon=True)
        import zmq
        self.sock = zmq.Context.instance().socket(zmq.REP)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(addr)
        self.params, self.static_fn = params, static_fn
        self.start()

    def handle(self, req):
        op = req.get("op")
        try:
            if op == "list":
                return {"ok": True, "params": self.params.describe()}
            if op == "get":
                return {"ok": True, "values": self.params.get(req.get("names"))}
            if op == "set":
                return {"ok": True, "values": self.params.set(req.get("params", {}))}
            if op == "static":
                s = self.static_fn()
                return {"ok": True, "static": {"K": None if s.K is None else s.K.tolist(), "T_torso_cam": s.T_torso_cam.tolist(),
                                               "tcp_offset": s.tcp_offset, "camera_latency_s": s.camera_latency_s,
                                               "urdf": s.urdf}}
            return {"ok": False, "error": f"unknown op {op}"}
        except (ValueError, KeyError, TypeError) as e:
            return {"ok": False, "error": str(e)}

    def run(self):
        while True:
            try:
                req = json.loads(self.sock.recv())
            except ValueError:
                req = {}
            self.sock.send(json.dumps(self.handle(req)).encode())


class Control:
    def __init__(self, addr=CONTROL_ADDR, timeout=2.0):
        self.addr, self.timeout = addr, timeout

    def call(self, req):
        import zmq
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.addr)
        try:
            sock.send(json.dumps(req).encode())
            if not sock.poll(int(self.timeout * 1000)):
                raise TimeoutError(f"no answer on {self.addr}. Is code/real/perception.py running?")
            rep = json.loads(sock.recv())
        finally:
            sock.close()
        if not rep.get("ok"):
            raise ValueError(rep.get("error"))
        return rep

    def get(self, *names):
        return self.call({"op": "get", "names": list(names) or None})["values"]

    def set(self, **params):
        """Keyword names use _ for ".": set(markers_enabled=True)."""
        return self.call({"op": "set", "params": {k.replace("_", ".", 1): v for k, v in params.items()}})["values"]


# ---- robot state over DDS ----

class RobotState:
    """Subscribe rt/lowstate and rt/dex1/left/state; push Thor-stamped samples into buffers."""

    def __init__(self, iface, joints, hand, recorder=None):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
        ChannelFactoryInitialize(0, iface)
        self.joints, self.hand, self.rec = joints, hand, recorder
        self.subs = []
        for topic, typ, cb in [("rt/lowstate", LowState_, self._low), ("rt/dex1/left/state", MotorStates_, self._hand)]:
            s = ChannelSubscriber(topic, typ)
            s.Init(cb, 10)
            self.subs.append(s)

    def _low(self, m):
        t = time.time()
        v = np.array([ms.q for ms in m.motor_state[:29]] + [ms.dq for ms in m.motor_state[:29]])
        self.joints.push(t, v)
        if self.rec:
            self.rec.add("joints", t, v)

    def _hand(self, m):
        t = time.time()
        s = m.states[0]
        v = np.array([s.q, s.dq, s.tau_est, s.temperature, s.reserve[0], s.reserve[1]], float)
        self.hand.push(t, v)
        if self.rec:
            self.rec.add("hand", t, v)


# ---- recording and replay ----

class Recorder:
    """records/perception/<name>/: color JPEG and 16-bit depth PNG per frame, state.npz with all samples."""

    def __init__(self, path):
        self.dir = Path(path)
        (self.dir / "frames").mkdir(parents=True, exist_ok=False)
        self.lock = threading.Lock()
        self.data = {"joints": ([], []), "hand": ([], [])}
        self.frames = []   # seq, t_arrival, skew
        self.K = None
        self.q = queue.Queue(maxsize=60)
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def add(self, key, t, v):
        with self.lock:
            self.data[key][0].append(t)
            self.data[key][1].append(v)

    def frame(self, seq, frame):
        self.K = frame.K
        try:
            self.q.put_nowait((seq, frame.rgb, frame.depth))
        except queue.Full:
            print("recorder: disk too slow, frame dropped")
            return
        self.frames.append((seq, frame.t_arrival, frame.skew))

    def _write(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            seq, rgb, depth = item
            cv2.imwrite(str(self.dir / "frames" / f"{seq:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            mm = np.round(np.clip(depth, 0, 65.535) * 1000).astype(np.uint16)
            cv2.imwrite(str(self.dir / "frames" / f"{seq:06d}.png"), mm)

    def close(self):
        self.q.put(None)
        self.writer.join()
        out = {"frames": np.array(self.frames).reshape(-1, 3), "K": self.K if self.K is not None else np.eye(3)}
        with self.lock:
            for k, (ts, vs) in self.data.items():
                out[f"{k}_t"] = np.array(ts)
                out[f"{k}_v"] = np.array(vs).reshape(len(ts), {"joints": 58, "hand": 6}[k])
        np.savez_compressed(self.dir / "state.npz", **out)
        print(f"saved {len(self.frames)} frames to {self.dir}")


def _full_buffer(ts, vs):
    b = Buffer(vs.shape[1] if vs.ndim == 2 and len(vs) else 1, size=max(len(ts), 1))
    for t, v in zip(ts, vs):
        b.push(t, v)
    return b


def load_recording(path):
    """((joints, hand) buffers, [(seq, Frame loader)])."""
    d = Path(path)
    st = np.load(d / "state.npz")
    bufs = [_full_buffer(st[f"{k}_t"], st[f"{k}_v"]) if len(st[f"{k}_t"]) else None for k in ("joints", "hand")]
    K = st["K"]

    def loader(seq, t, skew):
        def load():
            rgb = cv2.cvtColor(cv2.imread(str(d / "frames" / f"{seq:06d}.jpg")), cv2.COLOR_BGR2RGB)
            depth = cv2.imread(str(d / "frames" / f"{seq:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
            return Frame(rgb, depth, K, t, skew)
        return load
    frames = [(int(s), loader(int(s), t, k)) for s, t, k in st["frames"]]
    return bufs, frames


def _npz_source(path):
    o = np.load(path)
    q = o["q"] if "q" in o.files else None
    return o["rgb"], (o["depth"] if "depth" in o.files else None), o["K"], q


def _param_cli(arg, addr):
    try:
        _param_call(arg, Control(addr))
    except (ValueError, TimeoutError) as e:
        sys.exit(f"error: {e}")


def _param_call(arg, c):
    if arg == "list":
        rep = c.call({"op": "list"})["params"]
    elif "=" in arg:
        name, value = arg.split("=", 1)
        rep = c.call({"op": "set", "params": {name: value}})["values"]
    else:
        rep = c.get(arg)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.123.164", help="PC2 (teleimager or camera_server.py)")
    ap.add_argument("--server", action="store_true", help="read camera_server.py (TCP 5555) instead of teleimager")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--no-robot", action="store_true", help="camera only, no DDS")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--urdf", default=None, help="G1 + Dex1-1 URDF (default: external/unitree_ros)")
    ap.add_argument("--markers", default=None, help="markers.yaml (default: code/real/config/markers.yaml)")
    ap.add_argument("--markers-on", action="store_true", help="start with markers.enabled true")
    ap.add_argument("--pub", default=PUB_ADDR)
    ap.add_argument("--control", default=CONTROL_ADDR)
    ap.add_argument("--http", type=int, help="serve the viewer on this port (0.0.0.0)")
    ap.add_argument("--record", help="save frames and state to this new directory")
    ap.add_argument("--replay", help="a recording directory or a saved frame .npz, instead of the robot")
    ap.add_argument("--loop", action="store_true", help="with --replay: start over at the end")
    ap.add_argument("--print", dest="print_every", type=float, default=2.0, help="print a summary every N s; 0 = off")
    ap.add_argument("--param", help="talk to a running perception.py: NAME (get), NAME=VALUE (set) or list")
    a = ap.parse_args()
    if a.param:
        return _param_cli(a.param, a.control)

    from real.perception_view import Viewer, summary
    from real.s2b_find_boxes.marker_pose import CONFIG as MARKERS, MarkerPoser
    from real.kinematics import DEFAULT_URDF
    cfg = load_config(a.config)
    urdf = a.urdf or DEFAULT_URDF
    kin = Kinematics(urdf, tcp_offset=cfg["tcp_offset_m"], T_cam_correction=cfg["T_cam_correction"])
    params = Params(cfg)
    if a.markers_on:
        params.set({"markers.enabled": True})
    builder = Builder(cfg, kin, MarkerPoser(a.markers or MARKERS), params)
    pub = Publisher(a.pub)
    ControlServer(params, lambda: builder.static(urdf), a.control)
    viewer = Viewer(a.http, builder) if a.http else None
    last_print = 0.0

    def emit(snap, now):
        nonlocal last_print
        pub.send(snap)
        if viewer:
            viewer.update(snap, now)
        if a.print_every and now - last_print >= a.print_every:
            last_print = now
            print(json.dumps(summary(snap, now, brief=True)))

    if a.replay:
        src = Path(a.replay)
        if src.suffix == ".npz":
            rgb, depth, K, q = _npz_source(src)
            seq = 0
            while True:
                now = time.time()
                joints = None
                if q is not None:
                    joints = Buffer(58, 4)
                    t = now - cfg["camera_latency_s"]
                    joints.push(t, np.r_[q, np.zeros(29)])
                    joints.push(t + 1e-3, np.r_[q, np.zeros(29)])
                emit(builder.build(seq, Frame(rgb, depth, K, now), joints, now=now), now)
                seq += 1
                time.sleep(0.2)
        (joints, hand), frames = load_recording(src)
        while True:
            t_prev = None
            for seq, load in frames:
                f = load()
                if t_prev is not None:
                    time.sleep(max(0.0, min(1.0, f.t_arrival - t_prev)))
                t_prev = f.t_arrival
                emit(builder.build(seq, f, joints, hand, now=f.t_arrival), f.t_arrival)
            if not a.loop:
                print("replay done" + (", viewer still serving; Ctrl-C to stop" if viewer else ""))
                while viewer:
                    time.sleep(1)
                return

    from real.camera import Camera, ServerCamera
    cam = ServerCamera(a.host) if a.server else Camera(a.host)
    joints, hand = Buffer(58), Buffer(6)
    rec = Recorder(a.record) if a.record else None
    if not a.no_robot:
        RobotState(a.iface, joints, hand, rec)
    seq = 0
    try:
        while True:
            try:
                rgb, depth, K, t = cam.read()
                if a.server:
                    t = time.time()   # camera_server.py stamps with the PC2 clock
            except (TimeoutError, ConnectionError) as e:
                print("camera:", e)
                time.sleep(1)
                continue
            f = Frame(rgb, depth, K, t, getattr(cam, "skew", 0.0))
            if rec:
                rec.frame(seq, f)
            emit(builder.build(seq, f, joints, hand), time.time())
            seq += 1
    except KeyboardInterrupt:
        pass
    finally:
        if rec:
            rec.close()


if __name__ == "__main__":
    main()
