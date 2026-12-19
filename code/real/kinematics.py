"""Forward kinematics of the G1 + Dex1-1 from the unitree_ros URDF, in numpy. All poses are 4x4, in the pelvis frame.

  from real.kinematics import Kinematics   # with code/ on sys.path
  kin = Kinematics()                       # default URDF under external/unitree_ros
  p = kin.poses(q29)                       # dict of transforms, q29 in rt/lowstate order
  kin.T_torso_cam                          # head camera optical frame (x right, y down, z forward) -> torso_link
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_URDF = REPO / "external" / "unitree_ros" / "robots" / "g1_description" / "g1_29dof_mode_15_with_dex1_1.urdf"

# rt/lowstate motor order
JOINTS_29 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
WAIST = slice(12, 15)
LEFT_ARM = slice(15, 22)

# Optical frame in d435_link (x forward, z up)
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

# Dex1-1 fingertip gap: 5.8 mm closed, 90 mm at 5.4 rad (same linear map as the web teleop scene)
GRIPPER_MAX_RAD = 5.4


def gap_mm(q):
    return 5.8 + (90.0 - 5.8) * float(np.clip(q, 0.0, GRIPPER_MAX_RAD)) / GRIPPER_MAX_RAD


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, a):
    x, y, z = axis
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def translate(x, y=0.0, z=0.0):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


class _Joint:
    def __init__(self, el):
        self.name, self.type = el.get("name"), el.get("type")
        self.parent, self.child = el.find("parent").get("link"), el.find("child").get("link")
        o = el.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        self.origin = np.eye(4)
        self.origin[:3, :3], self.origin[:3, 3] = _rpy(*rpy), xyz
        ax = el.find("axis")
        a = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0])
        self.axis = a / np.linalg.norm(a)

    def T(self, q):
        if self.type in ("revolute", "continuous"):
            M = np.eye(4)
            M[:3, :3] = _axis_angle(self.axis, q)
            return self.origin @ M
        if self.type == "prismatic":
            return self.origin @ translate(*(self.axis * q))
        return self.origin


class Kinematics:
    def __init__(self, urdf=DEFAULT_URDF, tcp_offset=0.110, T_cam_correction=None):
        """tcp_offset: left TCP along x of left_dex1_base_link [m]. T_cam_correction: 4x4 applied in the optical frame."""
        root = ET.parse(str(urdf)).getroot()
        self.joints = {}
        self._by_child = {}
        for el in root.findall("joint"):
            j = _Joint(el)
            self.joints[j.name] = j
            self._by_child[j.child] = j
        missing = [n for n in JOINTS_29 if n not in self.joints]
        if missing:
            raise ValueError(f"URDF {urdf} lacks joints {missing}")
        self._index = {n: i for i, n in enumerate(JOINTS_29)}
        self._chains = {}
        self.tcp_offset = float(tcp_offset)
        corr = np.eye(4) if T_cam_correction is None else np.asarray(T_cam_correction, float)
        cam = np.eye(4)
        cam[:3, :3] = R_LINK_OPTICAL
        zero = np.zeros(29)
        # d435_link hangs on torso_link by fixed joints only, so this is constant
        self._fixed_check("d435_link", "torso_link")
        self.T_torso_cam = inv(self.link_pose("torso_link", zero)) @ self.link_pose("d435_link", zero) @ cam @ corr

    def _chain(self, link):
        if link not in self._chains:
            chain, cur = [], link
            while cur in self._by_child:
                j = self._by_child[cur]
                chain.append(j)
                cur = j.parent
            if cur != "pelvis":
                raise ValueError(f"chain of {link} ends at {cur}, not pelvis")
            self._chains[link] = chain[::-1]
        return self._chains[link]

    def _fixed_check(self, link, ancestor):
        while link != ancestor:
            j = self._by_child[link]
            if j.type != "fixed":
                raise ValueError(f"{j.name} between {ancestor} and the camera moves; the camera pose is not constant")
            link = j.parent

    def link_pose(self, link, q29):
        T = np.eye(4)
        for j in self._chain(link):
            i = self._index.get(j.name)
            T = T @ j.T(q29[i] if i is not None else 0.0)
        return T

    def poses(self, q29):
        q29 = np.asarray(q29, float)
        T_pt = self.link_pose("torso_link", q29)
        T_ptcp = self.link_pose("left_dex1_base_link", q29) @ translate(self.tcp_offset)
        return {
            "T_pelvis_torso": T_pt,
            "T_pelvis_tcp": T_ptcp,
            "T_torso_tcp": inv(T_pt) @ T_ptcp,
            "T_pelvis_cam": T_pt @ self.T_torso_cam,
            "T_pelvis_lfoot": self.link_pose("left_ankle_roll_link", q29),
            "T_pelvis_rfoot": self.link_pose("right_ankle_roll_link", q29),
        }
