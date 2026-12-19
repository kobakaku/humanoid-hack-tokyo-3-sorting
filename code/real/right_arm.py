"""Kinematics of the G1 right arm in the torso frame (x forward, y left, z up), with numpy only.

Joint origins and limits are from Unitree's g1_body29_hand14.urdf. The camera and the arm both hang on the torso, so
the waist does not appear here.
"""
import numpy as np

JOINTS = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
MOTORS = list(range(22, 29))   # index in rt/lowstate and rt/arm_sdk
_XYZ = [(0.0039563, -0.10021, 0.24778), (0, -0.038, -0.013831), (0, -0.00624, -0.1032), (0.015783, 0, -0.080518),
        (0.100, -0.00188791, -0.010), (0.038, 0, 0), (0.046, 0, 0)]
_RPY = [(-0.27931, 5.4949e-05, 0.00019159), (0.27925, 0, 0)] + [(0, 0, 0)] * 5
_AXIS = np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], float)
LOWER = np.array([-3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.61443, -1.61443])
UPPER = np.array([2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443])


def rot(v):
    """Rotation matrix of a rotation vector."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def rotvec(R):
    """Rotation vector of a rotation matrix (angle below pi)."""
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.linalg.norm(w), (np.trace(R) - 1) / 2
    return w if s < 1e-9 else w / s * np.arctan2(s, c)


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


_ORIGIN = [pose(rot((0, 0, y)) @ rot((0, p, 0)) @ rot((r, 0, 0)), xyz) for xyz, (r, p, y) in zip(_XYZ, _RPY)]


def forward(q):
    """Pose of the last wrist link (right_wrist_yaw_link) in the torso frame, and its 6x7 Jacobian."""
    T, at, axis = np.eye(4), [], []
    for k in range(7):
        T = T @ _ORIGIN[k]
        at.append(T[:3, 3])
        axis.append(T[:3, :3] @ _AXIS[k])
        T = T @ pose(rot(_AXIS[k] * q[k]), (0, 0, 0))
    J = np.array([np.r_[np.cross(w, T[:3, 3] - p), w] for p, w in zip(at, axis)]).T
    return T, J


def inverse(q, target, steps=100):
    """Joint angles near `q` that put the wrist at `target`, or None if it cannot get there within the limits."""
    q = np.array(q, float)
    for _ in range(steps):
        T, J = forward(q)
        e = np.r_[target[:3, 3] - T[:3, 3], rotvec(target[:3, :3] @ T[:3, :3].T)]
        if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 5e-3:
            return q
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), LOWER + 0.05, UPPER - 0.05)
    return None
