"""Checks calibrate_camera.py on recordings rendered with a known camera offset and latency.

  G1_URDF=<path to g1_29dof_mode_15_with_dex1_1.urdf> python -m pytest code/real/s0c_calibration/
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.kinematics import DEFAULT_URDF, LEFT_ARM, Kinematics, inv, translate  # noqa: E402
from real.perception import Frame, Recorder, load_config  # noqa: E402
from real.s0c_calibration.calibrate_camera import fit_correction, fk_tag, pose_error, samples, tag_in_base  # noqa: E402
from real.s2b_find_boxes.test_marker_pose import K, render  # noqa: E402
from real.test_perception import _visible_tcp_q  # noqa: E402

URDF = Path(os.environ.get("G1_URDF", DEFAULT_URDF))
pytestmark = pytest.mark.skipif(not URDF.exists(), reason=f"no URDF at {URDF}; set G1_URDF")
TAG = {"id": 20, "xyz": [0.06, 0.0, 0.035], "rpy": [0.0, -1.2, 0.0]}


def _x_true():
    X = translate(0.006, -0.004, 0.003)
    a = np.radians(1.0)
    X[:3, :3] = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return X


def _record(tmp_path, kin, q_of_t, frame_times, latency, X):
    """Tag rendered where the joints at (frame time - latency) put it, seen by a camera offset by X."""
    rec = Recorder(tmp_path / "rec")
    for t in np.arange(frame_times[0] - 0.5, frame_times[-1] + 0.2, 0.002):
        q = q_of_t(t)
        dq = (q_of_t(t + 1e-3) - q_of_t(t - 1e-3)) / 2e-3
        rec.add("joints", t, np.r_[q, dq])
    T_base_tag = tag_in_base(TAG)
    for seq, t in enumerate(frame_times):
        F = kin.poses(q_of_t(t - latency))["T_torso_tcp"] @ translate(-kin.tcp_offset) @ T_base_tag
        M = inv(kin.T_torso_cam @ X) @ F
        rgb, depth = render([(TAG["id"], 0.05, M[:3, :3], M[:3, 3])])
        rec.frame(seq, Frame(rgb, depth, K, t))
    rec.close()
    p = tmp_path / "markers.yaml"
    p.write_text("family: tag36h11\nboxes: {}\ncalibration:\n  20: {size: 0.05}\ndepth_tolerance: 0.10\n")
    return tmp_path / "rec", p


def test_fit_recovers_camera_offset(tmp_path):
    cfg = load_config()
    kin = Kinematics(URDF, cfg["tcp_offset_m"])
    q0, _ = _visible_tcp_q(kin)
    # Poses spread over the view: a narrow spread leaves the correction's rotation and translation trading off
    rng = np.random.default_rng(5)
    poses = []
    while len(poses) < 12:
        q = q0 + np.r_[np.zeros(15), rng.uniform(-0.4, 0.4, 7), np.zeros(7)]
        T = inv(kin.T_torso_cam) @ kin.poses(q)["T_torso_tcp"]
        u, v = (K @ T[:3, 3])[:2] / T[2, 3]
        if 0.25 < T[2, 3] < 0.7 and 80 < u < 560 and 80 < v < 400:
            poses.append(q)
    T0 = 100.0
    times = [T0 + i for i in range(12)]
    q_of_t = lambda t: poses[min(11, max(0, int(round(t - T0))))]   # noqa: E731  still around each frame
    X = _x_true()
    rec, markers = _record(tmp_path, kin, q_of_t, times, cfg["camera_latency_s"], X)
    obs, joints = samples(rec, kin, cfg, markers, 20)
    assert len(obs) >= 10
    Ms, Fs = zip(*[(M, fk_tag(kin, joints, t - cfg["camera_latency_s"], tag_in_base(TAG))[0]) for t, M in obs])
    before = np.mean([pose_error(kin.T_torso_cam @ M, F)[0] for M, F in zip(Ms, Fs)])
    Xf = fit_correction(kin.T_torso_cam, Ms, Fs)
    after = np.mean([pose_error(kin.T_torso_cam @ Xf @ M, F)[0] for M, F in zip(Ms, Fs)])
    assert before > 0.005 and after < 0.002
    assert pose_error(Xf, X)[0] < 0.003 and pose_error(Xf, X)[1] < 0.3


def test_latency_sweep_finds_latency(tmp_path):
    cfg = load_config()
    kin = Kinematics(URDF, cfg["tcp_offset_m"])
    q0, _ = _visible_tcp_q(kin)
    T0 = 100.0

    def q_of_t(t):
        q = q0.copy()
        q[LEFT_ARM.start] += 0.12 * np.sin(2.0 * (t - T0))   # up to 0.24 rad/s on the shoulder
        return q
    times = list(np.arange(T0, T0 + 3, 1 / 15))
    rec, markers = _record(tmp_path, kin, q_of_t, times, 0.08, np.eye(4))
    obs, joints = samples(rec, kin, cfg, markers, 20)
    T_base_tag = tag_in_base(TAG)
    err = {L: np.median([pose_error(kin.T_torso_cam @ M, fk_tag(kin, joints, t - L, T_base_tag)[0])[0] for t, M in obs])
           for L in np.round(np.arange(0.0, 0.161, 0.02), 2)}
    assert min(err, key=err.get) == 0.08
