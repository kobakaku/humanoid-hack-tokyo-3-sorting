"""Forward and inverse kinematics of the G1 upper body from the URDF, with numpy only.

Base frame: pelvis (x forward, y left, z up). Joint angles are the 29 motor angles of rt/lowstate.
The tool frame of the left Dex1-1 is the point between the finger pads: x = approach (out of the hand),
y = finger closing direction.

  from kinematics import Arm
  arm = Arm()                                  # finds the URDF (see URDF_PLACES) or takes a path
  T = arm.tcp(q29)                             # 4x4 base <- tool
  q7, ok, err = arm.ik(T_goal, q29)            # left arm only; the waist stays as in q29
  T_cam = arm.T_base_cam(q29)                  # head camera optical frame
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

MOTORS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
WAIST = slice(12, 15)
LEFT_ARM = slice(15, 22)
RIGHT_ARM = slice(22, 29)
TCP_IN_DEX1_BASE = np.array([0.111, 0.0, 0.0])   # point between the finger pads, in left_dex1_base_link
# camera optical frame (z forward, x right, y down) in d435_link (x forward, y left, z up)
R_LINK_OPTICAL = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
LIMIT_MARGIN = 0.05                               # stay this far inside the URDF joint limits [rad]

_HERE = Path(__file__).resolve()
URDF_NAME = "g1_29dof_mode_15_with_dex1_1.urdf"
URDF_PLACES = [
    os.environ.get("G1_URDF", ""),
    str(Path.home() / "humanoid-hack-tokyo-3-sorting/external/unitree_ros/robots/g1_description" / URDF_NAME),
    str(_HERE.parents[3] / "external/unitree_ros/robots/g1_description" / URDF_NAME),
    str(_HERE.parents[3] / "external/g1/g1.urdf"),
]


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, a):
    x, y, z = axis / np.linalg.norm(axis)
    c, s, C = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rotvec(R):
    """Rotation vector of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - a < 1e-6:                      # near 180 deg: take the axis from the symmetric part
        d = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))
        k = int(np.argmax(d))
        v = (R[:, k] + np.eye(3)[k]) / (2 * d[k])
        return a * v * (np.sign(w @ v) or 1.0)
    return a * w / (2 * np.sin(a))


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class Arm:
    def __init__(self, urdf=None):
        path = next((p for p in ([urdf] if urdf else URDF_PLACES) if p and Path(p).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"G1 URDF not found. Set G1_URDF or pass a path. Looked in: {URDF_PLACES}")
        self.urdf = path
        self.joint = {}                        # child link -> (parent link, T_parent_joint, axis or None, name, kind)
        self.limit = {}
        for j in ET.parse(path).getroot().findall("joint"):
            o = j.find("origin")
            xyz = np.array(o.get("xyz", "0 0 0").split(), float) if o is not None else np.zeros(3)
            ang = np.array(o.get("rpy", "0 0 0").split(), float) if o is not None else np.zeros(3)
            ax = j.find("axis")
            axis = np.array(ax.get("xyz").split(), float) if ax is not None and j.get("type") != "fixed" else None
            self.joint[j.find("child").get("link")] = (j.find("parent").get("link"), pose(rpy(*ang), xyz), axis, j.get("name"), j.get("type"))
            lim = j.find("limit")
            if lim is not None and lim.get("lower") is not None:
                self.limit[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
        self.index = {n: i for i, n in enumerate(MOTORS)}
        self.arm_lo = np.array([self.limit[n][0] for n in MOTORS[LEFT_ARM]]) + LIMIT_MARGIN
        self.arm_hi = np.array([self.limit[n][1] for n in MOTORS[LEFT_ARM]]) - LIMIT_MARGIN
        self._chain_cache = {}

    def fk(self, q, link):
        """4x4 base <- link."""
        T = np.eye(4)
        for T0, axis, name, kind in self._chain(link):
            T = T @ T0
            i = self.index.get(name)
            if axis is not None and i is not None:
                if kind == "prismatic":
                    T = T @ pose(np.eye(3), axis * q[i])
                else:
                    T = T @ pose(axis_angle(axis, q[i]), np.zeros(3))
        return T

    def _chain(self, link):
        c = self._chain_cache.get(link)
        if c is None:
            c, cur = [], link
            while cur != "pelvis":
                parent, T, axis, name, kind = self.joint[cur]
                c.append((T, axis, name, kind))
                cur = parent
            c.reverse()
            self._chain_cache[link] = c
        return c

    def tcp(self, q):
        """4x4 base <- tool of the left Dex1-1."""
        return self.fk(q, "left_dex1_base_link") @ pose(np.eye(3), TCP_IN_DEX1_BASE)

    def T_base_cam(self, q):
        """4x4 base <- head camera optical frame."""
        return self.fk(q, "d435_link") @ R_LINK_OPTICAL

    def _arm_chain(self, q):
        """Constant part of the left-arm chain for the waist angles in q: (T_base_shoulder0, [(T_fixed, axis)] * 7, T_last_tcp)."""
        chain = self._chain("left_dex1_base_link")
        arm = set(MOTORS[LEFT_ARM])
        T_pre, steps, T_fix = np.eye(4), [], np.eye(4)
        for T0, axis, name, kind in chain:
            if name in arm:
                steps.append((T_fix @ T0 if steps else T0, axis))
                if len(steps) == 1:
                    steps[0] = (T_pre @ T0, axis)
                T_fix = np.eye(4)
            elif not steps:                       # waist joints before the arm
                T_pre = T_pre @ T0
                i = self.index.get(name)
                if axis is not None and i is not None:
                    T_pre = T_pre @ pose(axis_angle(axis, q[i]), np.zeros(3))
            else:                                 # fixed joints after the last arm joint
                T_fix = T_fix @ T0
        return steps, T_fix @ pose(np.eye(3), TCP_IN_DEX1_BASE)

    @staticmethod
    def _fk_jac(steps, T_end, x):
        """Tool pose and 6x7 Jacobian for arm angles x, from _arm_chain()."""
        T = np.eye(4)
        origins, axes = [], []
        for (T0, axis), a in zip(steps, x):
            T = T @ T0
            origins.append(T[:3, 3].copy())
            axes.append(T[:3, :3] @ axis)
            T = T @ pose(axis_angle(axis, a), np.zeros(3))
        T = T @ T_end
        J = np.zeros((6, 7))
        for k in range(7):
            J[:3, k] = np.cross(axes[k], T[:3, 3] - origins[k])
            J[3:, k] = axes[k]
        return T, J

    @staticmethod
    def _error(T, T_goal, free_roll):
        dp = T_goal[:3, 3] - T[:3, 3]
        if free_roll:   # only the approach axis must match: rotation that takes the current x axis onto the goal x axis
            a, b = T[:3, 0], T_goal[:3, 0]
            dr = np.cross(a, b)
            n = np.linalg.norm(dr)
            dr = dr / n * np.arctan2(n, a @ b) if n > 1e-9 else np.zeros(3)
        else:
            dr = rotvec(T_goal[:3, :3] @ T[:3, :3].T)
        return np.concatenate([dp, dr])

    def jacobian(self, q):
        """6x7 geometric Jacobian of the tool for the left arm joints, in the base frame."""
        steps, T_end = self._arm_chain(q)
        return self._fk_jac(steps, T_end, np.asarray(q, float)[LEFT_ARM])[1]

    def ik(self, T_goal, q, free_roll=False, iters=120, pos_tol=0.003, rot_tol=0.03, seeds=None, rest=None):
        """Left-arm joint angles that put the tool at T_goal, starting from q (29 angles) and staying close to it.

        free_roll: only the tool position and approach axis are fixed (rotation about the approach is free).
        seeds: extra 7-vectors to start from if the first start fails. rest: 7-vector the solution is pulled towards.
        Returns (q7, ok, [position error m, rotation error rad]). The waist and the other joints are taken from q.
        Damped least squares; a joint at its limit is left out of the step so the others take over.
        """
        q = np.asarray(q, float)
        steps, T_end = self._arm_chain(q)
        W = np.array([1, 1, 1, 0.2, 0.2, 0.2])              # rotation error counted as 0.2 m per rad
        best = None
        for s in [q[LEFT_ARM]] + [np.asarray(v, float) for v in (seeds or [])]:
            x = np.clip(s, self.arm_lo, self.arm_hi)
            lam = 0.02
            T, J = self._fk_jac(steps, T_end, x)
            e = self._error(T, T_goal, free_roll)
            cost = float((W * e) @ e)
            for _ in range(iters):
                if np.linalg.norm(e[:3]) < pos_tol and np.linalg.norm(e[3:]) < rot_tol:
                    break
                g = J.T @ (W * e)
                if rest is not None:                        # weak pull towards a comfortable posture
                    g = g + 1e-4 * (np.asarray(rest) - x)
                free = ~(((x <= self.arm_lo + 1e-9) & (g < 0)) | ((x >= self.arm_hi - 1e-9) & (g > 0)))
                Jf = J[:, free]
                dx = np.zeros(7)
                dx[free] = np.linalg.solve(Jf.T @ (W[:, None] * Jf) + lam * np.eye(int(free.sum())), g[free])
                n = np.abs(dx).max()
                if n > 0.25:
                    dx *= 0.25 / n
                x2 = np.clip(x + dx, self.arm_lo, self.arm_hi)
                T2, J2 = self._fk_jac(steps, T_end, x2)
                e2 = self._error(T2, T_goal, free_roll)
                cost2 = float((W * e2) @ e2)
                if cost2 < cost:                            # accept and trust the model more
                    x, T, J, e, cost, lam = x2, T2, J2, e2, cost2, max(lam * 0.5, 1e-5)
                else:                                       # reject and damp more
                    lam *= 4
                    if lam > 1e3:
                        break
            err = [float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))]
            ok = err[0] < pos_tol * 1.5 and err[1] < rot_tol * 1.5
            score = err[0] + 0.1 * err[1] + (0 if ok else 1)
            if best is None or score < best[3]:
                best = (x.copy(), ok, err, score)
            if ok:
                break
        return best[0], best[1], best[2]


def tool_pose(position, approach, closing=None):
    """4x4 tool pose from a position, an approach direction and (optionally) the finger closing direction."""
    x = np.asarray(approach, float) / np.linalg.norm(approach)
    y = np.asarray(closing, float) if closing is not None else np.cross([0, 0, 1.0], x)
    if np.linalg.norm(y - (y @ x) * x) < 1e-6:
        y = np.array([0, 1.0, 0])
    y = y - (y @ x) * x
    y /= np.linalg.norm(y)
    return pose(np.stack([x, y, np.cross(x, y)], 1), np.asarray(position, float))
