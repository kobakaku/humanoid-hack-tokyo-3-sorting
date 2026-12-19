"""Checks marker_pose.py on markers rendered at known poses into a 640x480 frame.

  python -m pytest code/real/s2b_find_boxes/test_marker_pose.py
"""
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.s2b_find_boxes.marker_pose import MarkerPoser, load_config  # noqa: E402

K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1]])
W, H = 640, 480


def rot(rx, ry, rz):
    """Marker facing the camera upright, then turned by rx, ry, rz degrees about camera axes."""
    R = cv2.Rodrigues(np.radians([rx, 0, 0]))[0] @ cv2.Rodrigues(np.radians([0, ry, 0]))[0] @ \
        cv2.Rodrigues(np.radians([0, 0, rz]))[0]
    return R @ np.diag([1.0, -1.0, -1.0])


def render(markers, dict_name="DICT_APRILTAG_36h11"):
    """markers: [(id, size, R, t)] with R, t marker -> camera. Returns rgb and depth of the marker planes."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    img = np.full((H, W), 255, np.uint8)
    depth = np.zeros((H, W), np.float32)
    for mid, size, R, t in markers:
        px = 400
        tag = cv2.aruco.generateImageMarker(d, mid, px)
        h = size / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
        quiet = obj * 1.25    # white border around the black square
        dst = cv2.projectPoints(quiet, cv2.Rodrigues(R)[0], t, K, None)[0].reshape(4, 2)
        cv2.fillConvexPoly(img, dst.astype(np.int32), 255)
        dst = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, None)[0].reshape(4, 2).astype(np.float32)
        src = np.float32([[0, 0], [px, 0], [px, px], [0, px]]) - 0.5   # pixel edges, not centers
        warped = cv2.warpPerspective(tag, cv2.getPerspectiveTransform(src, dst), (W, H), flags=cv2.INTER_LINEAR,
                                     borderValue=255)
        mask = cv2.warpPerspective(np.ones_like(tag), cv2.getPerspectiveTransform(src, dst), (W, H)) > 0
        img[mask] = warped[mask]
        # depth of the marker plane n.(X - t) = 0 along each pixel ray
        n = R[:, 2]
        uv = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 2)
        rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
        z = (n @ t) / (rays @ n)
        m = cv2.warpPerspective(np.ones_like(tag), cv2.getPerspectiveTransform(src, dst * 1.0), (W, H)) > 0
        depth[m] = z.reshape(H, W)[m]
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), depth


def write_config(tmp_path, text):
    p = tmp_path / "markers.yaml"
    p.write_text(text)
    return p


def angle_deg(Ra, Rb):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(Ra.T @ Rb)[0]))


SCENE = [(1, 0.08, rot(20, -30, 10), np.array([-0.15, 0.05, 0.9])),
         (4, 0.08, rot(-15, 25, -5), np.array([0.12, -0.04, 1.1])),
         (7, 0.05, rot(0, 0, 0), np.array([0.0, 0.12, 0.7]))]
CONFIG = """
family: {family}
boxes:
  1: {{box: 1, size: 0.08}}
  4: {{box: 2, size: 0.08}}
  7: {{box: 2, size: 0.05}}
calibration: {{}}
depth_tolerance: 0.10
"""


@pytest.mark.parametrize("family, dict_name", [("tag36h11", "DICT_APRILTAG_36h11"),
                                               ("DICT_APRILTAG_36h11", "DICT_APRILTAG_36h11"),
                                               ("DICT_4X4_50", "DICT_4X4_50")])
def test_pose_matches_render(tmp_path, family, dict_name):
    poser = MarkerPoser(write_config(tmp_path, CONFIG.format(family=family)))
    rgb, depth = render(SCENE, dict_name)
    poses = poser.detect(rgb, K, depth)
    assert [p.id for p in poses] == [1, 4, 7]
    assert [p.box for p in poses] == [1, 2, 2]
    for p, (_, _, R, t) in zip(poses, SCENE):
        assert np.linalg.norm(p.t - t) < 0.02 * t[2], (p.id, p.t, t)
        assert p.reproj_err < 1.0
        assert p.depth_ok, (p.id, p.depth_ratio)
        if p.id != 7:
            assert angle_deg(p.R, R) < 3, (p.id, angle_deg(p.R, R))
            assert p.ambiguity < 0.5, (p.id, p.ambiguity)
    # a small marker facing the camera has a poorly fixed tilt; it must say so
    assert poses[2].ambiguity > 0.5, poses[2].ambiguity


def test_wrong_size_flagged_by_depth(tmp_path):
    cfg = CONFIG.format(family="tag36h11").replace("7: {box: 2, size: 0.05}", "7: {box: 2, size: 0.08}")
    poser = MarkerPoser(write_config(tmp_path, cfg))
    rgb, depth = render(SCENE)
    with pytest.warns(UserWarning, match="marker 7"):
        poses = {p.id: p for p in poser.detect(rgb, K, depth)}
    assert poses[7].depth_ok is False and poses[1].depth_ok


def test_unknown_id_warns_once(tmp_path):
    cfg = CONFIG.format(family="tag36h11").replace("  7: {box: 2, size: 0.05}\n", "")
    poser = MarkerPoser(write_config(tmp_path, cfg))
    rgb, _ = render(SCENE)
    with pytest.warns(UserWarning, match="marker 7"):
        assert [p.id for p in poser.detect(rgb, K)] == [1, 4]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        poser.detect(rgb, K)


def test_config_rejects_duplicate_id(tmp_path):
    cfg = "family: tag36h11\nboxes:\n  1: {box: 1, size: 0.08}\n  1: {box: 1, size: 0.05}\n"
    with pytest.raises(ValueError, match="more than once"):
        load_config(write_config(tmp_path, cfg))


def test_config_rejects_box_calibration_overlap(tmp_path):
    cfg = "family: tag36h11\nboxes:\n  1: {box: 1, size: 0.08}\ncalibration:\n  1: {size: 0.1}\n"
    with pytest.raises(ValueError, match="both"):
        load_config(write_config(tmp_path, cfg))


def test_repo_config_loads():
    family, markers, _ = load_config()
    assert family == "DICT_4X4_50" and markers[1] == (1, 0.075)
