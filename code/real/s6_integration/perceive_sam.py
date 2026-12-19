"""Outlines of the items from SAM3, for perceive_geometry.find_items(frame, basket, hints=...).

Asks the segment server that runs on Thor beside perception.py (segment_server.py of the perception base, ZMQ
REQ/REP) for every instance of each product in the newest head-camera picture, and gives the masks back as hints:

  hints = locate(roi=(u0, v0, u1, v1))      # [(kind, mask [H, W] bool), ...]; [] when the server does not answer

The server segments its own newest picture, not the frame the caller holds: ask while nothing in view moves, and
with the same camera. Only the outline comes from here; where an item is and how high comes from the depth of the
caller's frame. Needs pyzmq, numpy and cv2, nothing from the server's code.

  python code/real/s6_integration/perceive_sam.py     # ask once and print what came back
"""
import json
import time

import cv2
import numpy as np

ADDR = "tcp://127.0.0.1:5592"
PROMPTS = {"snack bag": "bag", "cylindrical can": "can", "small box": "caramel"}   # what SAM3 is asked for -> product
MIN_SCORE = 0.5
SAME = 0.7                       # two masks that overlap this much (IoU) are one item found twice
TIMEOUT = 20.0                   # one answer takes 3 to 14 s

last = {}                        # header of the last answer (seq, latency_s), or {"error": ...}


def ask(prompts, roi=None, min_score=MIN_SCORE, addr=ADDR, timeout=TIMEOUT):
    """[(prompt, score, mask)] for the newest picture of the server. Raises if there is no usable answer."""
    import zmq
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(addr)
    try:
        sock.send(json.dumps({"seq": "latest", "text": list(prompts), "min_score": min_score,
                              "roi": None if roi is None else [int(v) for v in roi]}).encode())
        if not sock.poll(int(timeout * 1000)):
            raise TimeoutError(f"no answer from the segment server at {addr}")
        parts = sock.recv_multipart()
    finally:
        sock.close()
    head = json.loads(parts[0])
    if not head.get("ok"):
        raise RuntimeError(head.get("error"))
    last.clear()
    last.update({k: head[k] for k in ("seq", "latency_s") if k in head})
    # each mask is followed by its point cloud, which is not used here
    return [(m["prompt"], float(m["score"]), cv2.imdecode(np.frombuffer(parts[1 + 2 * i], np.uint8), cv2.IMREAD_GRAYSCALE) > 0)
            for i, m in enumerate(head["masks"])]


def locate(roi=None, prompts=PROMPTS, addr=ADDR, timeout=TIMEOUT):
    """Hints for find_items: one (kind, mask) per item the server found, the surest first. `roi` is a pixel box
    (the container) the server looks inside, which helps with small items. [] if the server does not answer;
    the reason is then in `last["error"]`."""
    try:
        found = sorted(ask(prompts, roi, addr=addr, timeout=timeout), key=lambda f: -f[1])
    except Exception as e:
        last.clear()
        last["error"] = f"{type(e).__name__}: {e}"
        return []
    hints = []
    for prompt, _, mask in found:
        area = mask.sum()
        if area and all((mask & m).sum() / (mask | m).sum() < SAME for _, m in hints):
            hints.append((prompts[prompt] if isinstance(prompts, dict) else None, mask))
    return hints


def roi_of(frame, basket, margin=0.08):
    """Pixel box around a container in a frame, to pass as `roi`: its opening at rim height, widened by `margin` [m]."""
    c, s = np.cos(basket.yaw), np.sin(basket.yaw)
    half = np.asarray(basket.size, float) / 2 + margin
    px = [frame.pixel([basket.center[0] + a * c * half[0] - b * s * half[1],
                       basket.center[1] + a * s * half[0] + b * c * half[1], z])
          for a in (-1, 1) for b in (-1, 1) for z in (basket.rim_z, basket.floor_z)]
    px = np.array([p for p in px if p is not None])
    if len(px) < 4:
        return None
    h, w = frame.depth.shape
    return (max(0, int(px[:, 0].min())), max(0, int(px[:, 1].min())), min(w, int(px[:, 0].max()) + 1), min(h, int(px[:, 1].max()) + 1))


if __name__ == "__main__":
    t = time.time()
    hints = locate()
    print(f"{len(hints)} items in {time.time() - t:.1f} s", last)
    for kind, mask in hints:
        v, u = np.nonzero(mask)
        print(f"  {kind}: {mask.sum()} pixels around ({int(u.mean())}, {int(v.mean())})")
