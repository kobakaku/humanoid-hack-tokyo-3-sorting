"""Two-finger gripper geometry (values in config/gripper/*.yaml).

Frames:
- GraspGenX grasp pose ("root"): z is the approach direction, x is the closing direction.
- The arm planner works with the wrist (right_wrist_yaw_link).
"""
import numpy as np

from core import config

G = config("gripper/dex1_1.yaml")
FINGERS = G["fingers"]

# root axes in right_dex1_base_link: root z = base x, root x = base y, root y = base z
_R_BASE_ROOT = np.eye(4)
_R_BASE_ROOT[:3, :3] = np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
_T_WRIST_BASE = np.eye(4)
_T_WRIST_BASE[:3, 3] = G["wrist_to_base"]
T_ROOT_WRIST = np.linalg.inv(_T_WRIST_BASE @ _R_BASE_ROOT)
T_WRIST_TCP = _T_WRIST_BASE.copy()
T_WRIST_TCP[:3, 3] += G["tcp_in_base"]


def to_wrist(T_grasp, back=0.0):
    """Grasp pose -> wrist target. back > 0 moves it back along the approach direction (pre-grasp)."""
    T = T_grasp.copy()
    T[:3, 3] -= back * T_grasp[:3, 2]
    return T @ T_ROOT_WRIST


def open_to(gap):
    """Finger joint targets for a pad distance gap [m] (linear in the joint value)."""
    q = G["q_closed"] + (gap - G["gap_closed"]) * (G["q_open"] - G["q_closed"]) / (G["gap_open"] - G["gap_closed"])
    return {j: q for j in FINGERS}


def closed():
    return {j: G["q_closed"] for j in FINGERS}


def gap_of(q):
    """Finger joint value -> pad distance [m]."""
    return G["gap_closed"] + (q - G["q_closed"]) * (G["gap_open"] - G["gap_closed"]) / (G["q_open"] - G["q_closed"])


def grasp_gap(T_grasp, pc):
    """Opening for a grasp: width of the object points between the pads, plus a margin."""
    L = (pc - T_grasp[:3, 3]) @ T_grasp[:3, :3]
    z0, z1 = G["pad_z"]
    k = (np.abs(L[:, 1]) < G["pad_half_y"] + 0.01) & (L[:, 2] > z0) & (L[:, 2] < z1)
    if not k.any():
        return G["gap_max"]
    return float(np.clip(2 * np.abs(L[k, 0]).max() + G["gap_margin"], G["gap_min"], G["gap_max"]))
