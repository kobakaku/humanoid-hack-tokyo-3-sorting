"""Checks perception.py on synthetic frames and state streams: time matching, flags, markers, TCP depth points,
parameters, wire format, recording and replay. No robot, camera or GPU.

  G1_URDF=<path to g1_29dof_mode_15_with_dex1_1.urdf> python -m pytest code/real/test_perception.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.kinematics import DEFAULT_URDF, LEFT_ARM, Kinematics, inv  # noqa: E402
from real.perception import (Buffer, Builder, ControlServer, Control, Frame, Params, Recorder, decode,  # noqa: E402
                             encode, load_config, load_recording)
from real.s2b_find_boxes.marker_pose import MarkerPoser  # noqa: E402
from real.s2b_find_boxes.test_marker_pose import K, render, rot  # noqa: E402

URDF = Path(os.environ.get("G1_URDF", DEFAULT_URDF))
pytestmark = pytest.mark.skipif(not URDF.exists(), reason=f"no URDF at {URDF}; set G1_URDF")
T0 = 1000.0


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def kin(cfg):
    return Kinematics(URDF, cfg["tcp_offset_m"])


@pytest.fixture
def poser(tmp_path):
    p = tmp_path / "markers.yaml"
    p.write_text("family: tag36h11\nboxes:\n  3: {box: 3, size: 0.08}\ncalibration: {}\ndepth_tolerance: 0.10\n")
    return MarkerPoser(p)


def joints_buf(q_of_t, t0=T0 - 1, t1=T0 + 1, rate=500):
    b = Buffer(58, size=int((t1 - t0) * rate) + 2)
    for t in np.arange(t0, t1, 1 / rate):
        q = q_of_t(t)
        b.push(t, np.r_[q, np.zeros(29)])
    return b


def hand_buf(q=3.0, t0=T0 - 1, t1=T0 + 1, rate=500, error=0):
    b = Buffer(6, size=int((t1 - t0) * rate) + 2)
    for t in np.arange(t0, t1, 1 / rate):
        b.push(t, [q, 0.0, 0.1, 35.0, error, 0])
    return b


def blank_frame(t=T0, depth=None):
    rgb = np.full((480, 640, 3), 255, np.uint8)
    return Frame(rgb, np.zeros((480, 640), np.float32) if depth is None else depth, K, t)


def test_buffer_interpolates_and_finds_before():
    b = Buffer(1, size=10)
    for t in range(5):
        b.push(float(t), [10.0 * t])
    v, near = b.at(1.25)
    assert v[0] == pytest.approx(12.5) and near == 1.0
    v, near = b.before(2.9)
    assert v[0] == 20.0 and near == 2.0
    assert b.before(-1) == (None, None)
    for t in range(5, 15):   # wraps around
        b.push(float(t), [10.0 * t])
    assert b.at(12.5)[0][0] == pytest.approx(125.0)


def test_joints_taken_at_frame_time_minus_latency(cfg, kin):
    q_of_t = lambda t: np.full(29, 0.01 * (t - T0))   # noqa: E731
    s = Builder(cfg, kin).build(0, blank_frame(), joints_buf(q_of_t), hand_buf(), now=T0)
    L = cfg["camera_latency_s"]
    assert s.t == pytest.approx(T0 - L)
    assert np.allclose(s.q, 0.01 * -L, atol=1e-6)
    assert "stale_joints" not in s.flags and "no_hand" not in s.flags


def test_flags(cfg, kin):
    b = Builder(cfg, kin)
    s = b.build(0, blank_frame(), None, None, now=T0 + 1)
    assert {"no_joints", "no_hand", "stale_camera"} <= set(s.flags)
    old = joints_buf(lambda t: np.zeros(29), T0 - 2, T0 - 0.5)
    s = b.build(0, blank_frame(), old, hand_buf(error=3), now=T0)
    assert "stale_joints" in s.flags and "hand_error" in s.flags and s.hand.reserve == [3, 0]
    moving = Buffer(58, 4)
    dq = np.zeros(29)
    dq[LEFT_ARM] = 0.5
    moving.push(T0 - 0.051, np.r_[np.zeros(29), dq])
    moving.push(T0 - 0.049, np.r_[np.zeros(29), dq])
    assert "moving" in b.build(0, blank_frame(), moving, None, now=T0).flags


def test_hand_is_raw_newest_before_frame(cfg, kin):
    h = Buffer(6, 4)
    t = T0 - cfg["camera_latency_s"]
    h.push(t - 0.004, [1.0, 0.5, 0.2, 30, 0, 0])
    h.push(t + 0.001, [2.0, 0.6, 0.3, 31, 0, 0])   # after the frame time: not used
    s = Builder(cfg, kin).build(0, blank_frame(), None, h, now=T0)
    assert (s.hand.q, s.hand.dq, s.hand.tau_est, s.hand.temperature) == (1.0, 0.5, 0.2, 30)
    assert s.hand.t == pytest.approx(t - 0.004)


def test_markers_parameter_and_torso_pose(cfg, kin, poser):
    R, t = rot(10, -20, 0), np.array([0.05, 0.02, 0.8])
    rgb, depth = render([(3, 0.08, R, t)])
    params = Params(cfg)
    b = Builder(cfg, kin, poser, params)
    f = lambda ts: Frame(rgb, depth, K, ts)   # noqa: E731
    assert b.build(0, f(T0), now=T0).markers_state == "disabled"
    params.set({"markers.enabled": True, "markers.rate_hz": 2.0})
    s = b.build(1, f(T0), now=T0)
    assert s.markers_state == "detected" and [m.id for m in s.markers] == [3]
    T_cam_marker = np.eye(4)
    T_cam_marker[:3, :3], T_cam_marker[:3, 3] = R, t
    assert np.allclose(s.T_torso_markers[3][:3, 3], (kin.T_torso_cam @ T_cam_marker)[:3, 3], atol=0.01)
    assert b.build(2, f(T0 + 0.2), now=T0 + 0.2).markers_state == "skipped"
    assert b.build(3, f(T0 + 0.6), now=T0 + 0.6).markers_state == "detected"
    empty = b.build(4, Frame(np.full_like(rgb, 255), depth, K, T0 + 1.2), now=T0 + 1.2)
    assert empty.markers_state == "detected" and empty.markers == []


def test_params_reject_bad_values(cfg):
    p = Params(cfg)
    with pytest.raises(ValueError):
        p.set({"markers.rate_hz": -1})
    with pytest.raises(ValueError):
        p.set({"nope": 1})
    with pytest.raises(ValueError):
        p.set({"markers.enabled": 3})
    assert p.set({"markers.enabled": "on"}) == {"markers.enabled": True}


def _visible_tcp_q(kin):
    """A left-arm pose with the TCP well inside the head camera view, 0.25-0.6 m away."""
    rng = np.random.default_rng(3)
    for _ in range(20000):
        q = np.zeros(29)
        q[LEFT_ARM] = rng.uniform([-2.5, -0.5, -1.5, -1.0, -1.5, -1.0, -1.0], [1.0, 1.5, 1.5, 2.0, 1.5, 1.0, 1.0])
        T = inv(kin.T_torso_cam) @ kin.poses(q)["T_torso_tcp"]
        z = T[2, 3]
        u, v = (K @ T[:3, 3])[:2] / z
        if 0.25 < z < 0.6 and 150 < u < 490 and 120 < v < 360:
            return q, T
    raise AssertionError("no visible TCP pose found")


def test_points_between_fingers(cfg, kin):
    q, T_cam_tcp = _visible_tcp_q(kin)
    joints = joints_buf(lambda t: q)
    b = Builder(cfg, kin)
    # A plane through the TCP, facing the camera: points between the fingers when the hand is open
    zc = T_cam_tcp[2, 3]
    plane = np.full((480, 640), zc, np.float32)
    s = b.build(0, blank_frame(depth=plane), joints, hand_buf(q=5.0), now=T0)
    assert s.tcp_roi is not None and len(s.tcp_cloud) > 0
    assert s.between_fingers > 0
    assert b.build(0, blank_frame(), joints, hand_buf(q=5.0), now=T0).between_fingers == 0   # no depth
    assert b.build(0, blank_frame(depth=plane), joints, hand_buf(q=0.0), now=T0).between_fingers == 0   # closed
    assert b.build(0, blank_frame(depth=plane), joints, None, now=T0).between_fingers == -1   # no hand
    far = np.full((480, 640), zc + 0.5, np.float32)
    assert b.build(0, blank_frame(depth=far), joints, hand_buf(q=5.0), now=T0).between_fingers == 0


def test_wire_round_trip(cfg, kin, poser):
    rgb, depth = render([(3, 0.08, rot(0, 0, 0), np.array([0.0, 0.0, 0.7]))])
    params = Params(cfg)
    params.set({"markers.enabled": True})
    s = Builder(cfg, kin, poser, params).build(7, Frame(rgb, depth, K, T0), joints_buf(lambda t: np.zeros(29)),
                                               hand_buf(), now=T0)
    for pixels in (False, True):
        d = decode(encode(s, pixels))
        assert d.seq == 7 and d.markers_state == "detected" and d.markers[0].id == 3
        assert np.allclose(d.T_torso_markers[3], s.T_torso_markers[3]) and np.allclose(d.T_torso_tcp, s.T_torso_tcp)
        assert d.hand == s.hand and d.flags == s.flags
        assert (d.rgb is None) == (not pixels)
        if pixels:
            assert np.array_equal(d.rgb, rgb) and np.allclose(d.depth, depth, atol=6e-4)


def test_control_service(cfg, kin):
    import zmq
    addr = "tcp://127.0.0.1:%d" % (55900 + os.getpid() % 90)
    params = Params(cfg)
    b = Builder(cfg, kin, None, params)
    ControlServer(params, b.static, addr)
    c = Control(addr)
    assert c.set(markers_enabled=True) == {"markers.enabled": True}
    assert params["markers.enabled"] is True
    with pytest.raises(ValueError):
        c.call({"op": "set", "params": {"markers.rate_hz": -2}})
    st = c.call({"op": "static"})["static"]
    assert st["K"] is None and np.allclose(st["T_torso_cam"], kin.T_torso_cam)
    assert zmq   # pyzmq present


def test_record_and_replay(tmp_path, cfg, kin):
    rec = Recorder(tmp_path / "run")
    depth = np.full((480, 640), 0.8, np.float32)
    for i, t in enumerate(np.arange(T0 - 0.2, T0 + 0.2, 0.002)):
        rec.add("joints", t, np.r_[np.full(29, i * 1e-3), np.zeros(29)])
        rec.add("hand", t, [2.0, 0, 0, 30, 0, 0])
    for seq, t in enumerate([T0 - 0.1, T0, T0 + 0.1]):
        rec.frame(seq, Frame(np.full((480, 640, 3), 100, np.uint8), depth, K, t, 0.003))
    rec.close()
    (joints, hand), frames = load_recording(tmp_path / "run")
    assert [s for s, _ in frames] == [0, 1, 2]
    f = frames[1][1]()
    assert f.t_arrival == T0 and f.skew == pytest.approx(0.003) and np.allclose(f.depth, 0.8)
    s = Builder(cfg, kin).build(1, f, joints, hand, now=T0)
    assert "stale_joints" not in s.flags and s.hand.q == 2.0
