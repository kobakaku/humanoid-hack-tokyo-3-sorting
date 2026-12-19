"""SAM3 on request, for snapshots from perception.py: masks and their depth points in the torso frame.

Loads SAM3 once, keeps the last 30 frames from perception.py's "frame" topic and answers on ZMQ REQ/REP:
  box:  one object inside a pixel box (SAM 1 style, no text), e.g. the left TCP finger box for a grasp check
  text: every instance of each text prompt, optionally inside a pixel region (cropped before SAM3)

  python code/real/segment_server.py                         # Thor, .venv, with perception.py running
  python code/real/segment_server.py --bench --frame f.npz   # time the calls on a saved frame (rgb, depth, K)

  from real.segment_server import Segmenter                  # client, any env with pyzmq + numpy + cv2
  seg = Segmenter()
  masks = seg.box("latest", (x0, y0, x1, y1))                # [real.types.ObjectMask]
  masks = seg.text("latest", ["can", "bag of chips"], roi=None)
  masks = seg.tcp()                                          # box = the newest snapshot's tcp_roi
"""
import argparse
import collections
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.perception import CONTROL_ADDR, PUB_ADDR, Subscriber  # noqa: E402
from real.types import ObjectMask  # noqa: E402

SEG_ADDR = "tcp://127.0.0.1:5592"


class Sam3Backend:
    """SAM3 image model with text grounding and the SAM 1 box predictor (enable_inst_interactivity)."""

    def __init__(self):
        import torch
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from PIL import Image
        self.torch, self.Image = torch, Image
        self.model = build_sam3_image_model(enable_inst_interactivity=True)
        self.proc = Sam3Processor(self.model)

    def encode(self, rgb):
        with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            return self.proc.set_image(self.Image.fromarray(rgb))

    def text(self, state, prompt):
        with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            out = self.proc.set_text_prompt(state=state, prompt=prompt)
        masks = [m.squeeze().float().cpu().numpy() > 0.5 for m in out["masks"]]
        scores = [float(s) for s in out["scores"]]
        if "geometric_prompt" in state:
            del state["geometric_prompt"]   # next prompt starts clean on the same image encoding
        return list(zip(masks, scores))

    def box(self, state, xyxy):
        with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            masks, scores, _ = self.model.predict_inst(state, box=np.asarray(xyxy, np.float32), multimask_output=False)
        return [(np.asarray(masks[0]) > 0.5, float(np.ravel(scores)[0]))]

    def sync(self):
        self.torch.cuda.synchronize()


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 0, 0)


def cloud_torso(mask, depth, K, T_torso_cam, max_points=20000):
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    P = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    P = P @ T_torso_cam[:3, :3].T + T_torso_cam[:3, 3]
    if len(P) > max_points:
        P = P[np.linspace(0, len(P) - 1, max_points).astype(int)]
    return P.astype(np.float32)


class SegmentServer:
    def __init__(self, backend, static, sub=None, keep=30):
        self.backend, self.static = backend, static
        self.frames = collections.OrderedDict()   # seq -> Snapshot with pixels
        self.keep, self.lock = keep, threading.Lock()
        if sub is not None:
            threading.Thread(target=self._collect, args=(sub,), daemon=True).start()

    def add(self, snap):
        with self.lock:
            self.frames[snap.seq] = snap
            while len(self.frames) > self.keep:
                self.frames.popitem(last=False)

    def _collect(self, sub):
        while True:
            try:
                self.add(sub.latest(timeout=5.0))
            except TimeoutError:
                pass

    def _frame(self, seq):
        with self.lock:
            if not self.frames:
                raise ValueError("no frames yet from perception.py")
            if seq == "latest":
                return next(reversed(self.frames.values()))
            if seq not in self.frames:
                raise ValueError(f"seq {seq} not kept (have {min(self.frames)}-{max(self.frames)})")
            return self.frames[seq]

    def handle(self, req):
        """req: {"seq", "box": [x0, y0, x1, y1]} | {"seq", "text": [...], "roi": [...] | null, "min_score"} | {"tcp": true}"""
        t0 = time.perf_counter()
        s = self._frame(req.get("seq", "latest"))
        H, W = s.depth.shape
        if req.get("tcp"):
            if s.tcp_roi is None:
                raise ValueError(f"seq {s.seq}: the left TCP is not in view")
            req = dict(req, box=list(s.tcp_roi))
        results = []
        if "box" in req:
            state = self.backend.encode(s.rgb)
            results = [("box", m, sc) for m, sc in self.backend.box(state, req["box"])]
        elif "text" in req:
            x0, y0, x1, y1 = req.get("roi") or (0, 0, W, H)
            x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
            state = self.backend.encode(np.ascontiguousarray(s.rgb[y0:y1, x0:x1]))
            for prompt in req["text"]:
                for m, sc in self.backend.text(state, prompt):
                    if sc < req.get("min_score", 0.0):
                        continue
                    full = np.zeros((H, W), bool)
                    full[y0:y1, x0:x1] = m
                    results.append((prompt, full, sc))
        else:
            raise ValueError("request needs box, text or tcp")
        out = [ObjectMask(seq=s.seq, prompt=p, score=sc, mask=m, bbox=_bbox(m),
                          cloud_torso=cloud_torso(m, s.depth, self.static.K, self.static.T_torso_cam))
               for p, m, sc in results]
        return out, time.perf_counter() - t0, s


def encode_reply(masks, latency, snap):
    head = {"ok": True, "seq": snap.seq, "latency_s": latency, "T_pelvis_torso": snap.T_pelvis_torso.tolist(),
            "masks": [{"prompt": m.prompt, "score": m.score, "bbox": m.bbox, "points": len(m.cloud_torso)} for m in masks]}
    parts = [json.dumps(head).encode()]
    for m in masks:
        parts += [cv2.imencode(".png", m.mask.astype(np.uint8) * 255)[1].tobytes(), m.cloud_torso.tobytes()]
    return parts


def decode_reply(parts):
    head = json.loads(parts[0])
    if not head.get("ok"):
        raise ValueError(head.get("error"))
    out = []
    for i, m in enumerate(head["masks"]):
        png, cloud = parts[1 + 2 * i], parts[2 + 2 * i]
        mask = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE) > 0
        out.append(ObjectMask(seq=head["seq"], prompt=m["prompt"], score=m["score"], mask=mask, bbox=tuple(m["bbox"]),
                              cloud_torso=np.frombuffer(cloud, np.float32).reshape(-1, 3)))
    return out, head


def serve(server, addr):
    import zmq
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(addr)
    print(f"segment server on {addr}")
    while True:
        try:
            req = json.loads(sock.recv())
            masks, latency, snap = server.handle(req)
            sock.send_multipart(encode_reply(masks, latency, snap))
        except Exception as e:   # answer every request, also a failed one, so the client never hangs
            sock.send_multipart([json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}).encode()])


class Segmenter:
    """Client for segment_server.py."""

    def __init__(self, addr=SEG_ADDR, timeout=10.0):
        self.addr, self.timeout = addr, timeout
        self.last = None   # reply header of the last call: seq, latency_s, T_pelvis_torso

    def call(self, req):
        import zmq
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.addr)
        try:
            sock.send(json.dumps(req).encode())
            if not sock.poll(int(self.timeout * 1000)):
                raise TimeoutError(f"no answer from {self.addr}. Is code/real/segment_server.py running?")
            masks, self.last = decode_reply(sock.recv_multipart())
        finally:
            sock.close()
        return masks

    def box(self, seq, xyxy):
        return self.call({"seq": seq, "box": [int(v) for v in xyxy]})

    def text(self, seq, prompts, roi=None, min_score=0.0):
        return self.call({"seq": seq, "text": list(prompts), "roi": roi, "min_score": min_score})

    def tcp(self, seq="latest"):
        return self.call({"seq": seq, "tcp": True})


def bench(frame, prompts, n=5):
    o = np.load(frame)
    rgb = o["rgb"]
    t = time.perf_counter()
    be = Sam3Backend()
    print(f"load {time.perf_counter() - t:.1f} s")

    def timed(fn):
        fn()   # warm-up
        be.sync()
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            r = fn()
            be.sync()
            ts.append(time.perf_counter() - t)
        return np.median(ts), r
    te, state = timed(lambda: be.encode(rgb))
    print(f"encode {te * 1000:.0f} ms")
    for p in prompts:
        tp, r = timed(lambda: be.text(state, p))
        print(f"text '{p}': {tp * 1000:.0f} ms, {len(r)} masks")
    H, W = rgb.shape[:2]
    tb, _ = timed(lambda: be.box(state, (W // 3, H // 3, 2 * W // 3, 2 * H // 3)))
    print(f"box: {tb * 1000:.0f} ms")
    print(f"grasp check (encode + box): about {(te + tb) * 1000:.0f} ms. Text: encode once, then each prompt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default=SEG_ADDR)
    ap.add_argument("--pub", default=PUB_ADDR)
    ap.add_argument("--control", default=CONTROL_ADDR)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--frame", help="with --bench: saved frame npz (rgb, depth, K)")
    ap.add_argument("--prompts", nargs="+", default=["can", "bag of chips", "small box"])
    a = ap.parse_args()
    if a.bench:
        if not a.frame:
            ap.error("--bench needs --frame")
        return bench(a.frame, a.prompts)
    sub = Subscriber(a.pub, pixels=True)
    static = None
    while static is None or static.K is None:
        try:
            static = sub.static(a.control)
        except TimeoutError as e:
            print(e)
        if static is None or static.K is None:
            time.sleep(1)
    t = time.perf_counter()
    be = Sam3Backend()
    print(f"SAM3 loaded in {time.perf_counter() - t:.1f} s")
    serve(SegmentServer(be, static, sub), a.addr)


if __name__ == "__main__":
    main()
