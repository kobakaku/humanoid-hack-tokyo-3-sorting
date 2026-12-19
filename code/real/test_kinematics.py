"""Checks kinematics.py against MuJoCo loading the same URDF.

  G1_URDF=<path to g1_29dof_mode_15_with_dex1_1.urdf> python -m pytest code/real/test_kinematics.py
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real.kinematics import DEFAULT_URDF, JOINTS_29, Kinematics, inv  # noqa: E402

URDF = Path(os.environ.get("G1_URDF", DEFAULT_URDF))
pytestmark = pytest.mark.skipif(not URDF.exists(), reason=f"no URDF at {URDF}; set G1_URDF")


@pytest.fixture(scope="module")
def kin():
    return Kinematics(URDF)


def test_joint_order_matches_urdf(kin):
    moving = [j.name for j in kin.joints.values() if j.type == "revolute" and "dex1" not in j.name]
    assert moving == JOINTS_29


def test_camera_is_fixed_on_torso(kin):
    # d435_joint: xyz (0.0576235, 0.01753, 0.42987), pitch 0.8308 rad; optical z = d435_link x
    T = kin.T_torso_cam
    assert np.allclose(T[:3, 3], [0.0576235, 0.01753, 0.42987], atol=1e-6)
    z = T[:3, 2]
    assert np.allclose(z, [np.cos(0.8307767239493009), 0, -np.sin(0.8307767239493009)], atol=1e-9)
    assert np.allclose(T[:3, 0], [0, -1, 0], atol=1e-9)   # image x points to the robot's right


def test_tcp_offset(kin):
    q = np.random.default_rng(0).uniform(-0.5, 0.5, 29)
    base = kin.link_pose("left_dex1_base_link", q)
    tcp = kin.poses(q)["T_pelvis_tcp"]
    assert np.allclose(inv(base) @ tcp, [[1, 0, 0, 0.110], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], atol=1e-12)


def test_matches_mujoco(kin):
    mujoco = pytest.importorskip("mujoco")
    xml = URDF.read_text()
    xml = re.sub(r"<visual>.*?</visual>|<collision>.*?</collision>", "", xml, flags=re.S)
    compiler = '<compiler discardvisual="false" fusestatic="false"/>'
    xml, n = re.subn(r"<compiler[^>]*/>", compiler, xml, count=1)
    if n == 0:
        xml = re.sub(r"(<robot[^>]*>)", r"\1<mujoco>%s</mujoco>" % compiler, xml, count=1)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in JOINTS_29]
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = np.array([rng.uniform(*m.jnt_range[m.joint(n).id]) for n in JOINTS_29])
        d.qpos[:] = 0
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        for link in ("torso_link", "d435_link", "left_dex1_base_link", "left_ankle_roll_link", "right_ankle_roll_link"):
            b = m.body(link).id
            T = kin.link_pose(link, q)
            assert np.allclose(T[:3, 3], d.xpos[b], atol=1e-6), link
            R_err = T[:3, :3].T @ d.xmat[b].reshape(3, 3)
            assert np.degrees(np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1))) < 0.01, link


def test_matches_saved_head_pose(kin):
    """obs.npz from a saved real frame: T_base_cam (camera -> pelvis) computed by another script from the same URDF."""
    f = os.environ.get("G1_OBS")
    if not f:
        pytest.skip("set G1_OBS to an obs.npz with q and T_base_cam")
    o = np.load(f)
    assert np.allclose(kin.poses(o["q"])["T_pelvis_cam"], o["T_base_cam"], atol=1e-9)
