"""Checks segment_server.py with a stand-in for SAM3: request handling, region crop, torso points, ZMQ round trip.

  G1_URDF=<path to g1_29dof_mode_15_with_dex1_1.urdf> python -m pytest code/real/test_segment_server.py
"""
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.kinematics import DEFAULT_URDF, Kinematics  # noqa: E402
from real.perception import Builder, Frame, load_config  # noqa: E402
from real.segment_server import Segmenter, SegmentServer, serve  # noqa: E402
from real.test_perception import T0, _visible_tcp_q, hand_buf, joints_buf  # noqa: E402
from real.s2b_find_boxes.test_marker_pose import K  # noqa: E402

URDF = Path(os.environ.get("G1_URDF", DEFAULT_URDF))
pytestmark = pytest.mark.skipif(not URDF.exists(), reason=f"no URDF at {URDF}; set G1_URDF")


class FakeBackend:
    """Red pixels are the object, for any prompt; a box prompt keeps the red pixels inside the box."""

    def __init__(self):
        self.encoded = []

    def encode(self, rgb):
        self.encoded.append(rgb.shape)
        return {"rgb": rgb}

    def _red(self, rgb):
        return (rgb[..., 0] > 200) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)

    def text(self, state, prompt):
        m = self._red(state["rgb"])
        return [(m, 0.9)] if m.any() else []

    def box(self, state, xyxy):
        m = np.zeros(state["rgb"].shape[:2], bool)
        x0, y0, x1, y1 = xyxy
        m[y0:y1, x0:x1] = True
        return [(m & self._red(state["rgb"]), 0.8)]


@pytest.fixture(scope="module")
def scene():
    cfg = load_config()
    kin = Kinematics(URDF, cfg["tcp_offset_m"])
    q, T = _visible_tcp_q(kin)
    u, v = (K @ T[:3, 3])[:2] / T[2, 3]
    rgb = np.full((480, 640, 3), 255, np.uint8)
    cv2.circle(rgb, (int(u), int(v)), 15, (255, 0, 0), -1)   # the held item, at the TCP
    cv2.circle(rgb, (60, 60), 10, (255, 0, 0), -1)           # another item, outside the TCP box
    depth = np.full((480, 640), T[2, 3], np.float32)
    b = Builder(cfg, kin)
    snap = b.build(5, Frame(rgb, depth, K, T0), joints_buf(lambda t: q), hand_buf(), now=T0)
    return snap, b.static()


def test_box_text_and_tcp(scene):
    snap, static = scene
    srv = SegmentServer(FakeBackend(), static)
    srv.add(snap)
    masks, _, _ = srv.handle({"seq": 5, "tcp": True})
    assert len(masks) == 1 and masks[0].prompt == "box"
    x0, y0, x1, y1 = masks[0].bbox
    assert snap.tcp_roi[0] <= x0 and x1 <= snap.tcp_roi[2]   # the far item is left out
    # torso points of the held item sit near the TCP
    assert np.linalg.norm(masks[0].cloud_torso.mean(0) - snap.T_torso_tcp[:3, 3]) < 0.03
    masks, _, _ = srv.handle({"seq": "latest", "text": ["can"]})
    assert masks[0].mask.sum() > masks[0].mask[y0:y1, x0:x1].sum()   # whole image: both items
    be = FakeBackend()
    srv2 = SegmentServer(be, static)
    srv2.add(snap)
    masks, _, _ = srv2.handle({"text": ["can"], "roi": [0, 0, 120, 120]})
    assert be.encoded == [(120, 120, 3)] and masks[0].bbox[2] <= 120   # cropped, mapped back to the full image
    with pytest.raises(ValueError):
        srv.handle({"seq": 99, "box": [0, 0, 1, 1]})


def test_zmq_round_trip(scene):
    snap, static = scene
    srv = SegmentServer(FakeBackend(), static)
    srv.add(snap)
    addr = "tcp://127.0.0.1:%d" % (56000 + os.getpid() % 90)
    threading.Thread(target=serve, args=(srv, addr), daemon=True).start()
    seg = Segmenter(addr)
    masks = seg.tcp()
    assert len(masks) == 1 and masks[0].mask.shape == (480, 640) and len(masks[0].cloud_torso) > 0
    assert seg.last["seq"] == 5
    with pytest.raises(ValueError):
        seg.box(1234, (0, 0, 10, 10))
