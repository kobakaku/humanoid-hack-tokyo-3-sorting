"""Arm targets -> 14 arm joints with xr_teleoperate's G1_29_ArmIK, then joint and speed limits.

Joint order is xr_teleoperate's G1_29 order: left shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw,
then the same for the right arm (rt/arm_sdk motor_cmd 15-28).
Poses are 4x4 matrices in the pelvis frame, the frame G1_29_ArmIK solves in (waist joints at 0).
"""
import os
import sys
import time
from contextlib import contextmanager

import numpy as np
import pinocchio as pin


@contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class ArmTeleop:
    def __init__(self, xr_teleoperate_dir, max_speed=1.0):
        xr_dir = os.path.abspath(os.path.expanduser(xr_teleoperate_dir))
        if xr_dir not in sys.path:
            sys.path.insert(0, xr_dir)
        from teleop.robot_control.robot_arm_ik import G1_29_ArmIK

        # G1_29_ArmIK reads its URDF and model cache relative to teleop/, as teleop_hand_and_arm.py runs it.
        with _cwd(os.path.join(xr_dir, "teleop")):
            self.ik = G1_29_ArmIK()
        self.model = self.ik.reduced_robot.model
        self.data = self.model.createData()
        self.joint_names = [self.model.names[i] for i in range(1, self.model.njoints)]
        self.lower = np.array(self.model.lowerPositionLimit, dtype=float)
        self.upper = np.array(self.model.upperPositionLimit, dtype=float)
        self.l_frame = self.model.getFrameId("L_ee")
        self.r_frame = self.model.getFrameId("R_ee")
        self.max_speed = float(max_speed)
        self.q = np.zeros(14)
        self.last_ik_ms = 0.0
        self.last_ik_q = self.q.copy()
        self.ik_failures = 0
        # The first solve builds the solver (about 11 ms); do it here so control-loop calls are not slowed by it.
        L, R = self.fk(self.q)
        self.ik.solve_ik(L, R, self.q.copy())
        self.reset(self.q)

    def fk(self, q):
        """Wrist poses (L_ee, R_ee frames of G1_29_ArmIK) for 14 arm joints."""
        pin.framesForwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
        return (self.data.oMf[self.l_frame].homogeneous.copy(),
                self.data.oMf[self.r_frame].homogeneous.copy())

    def reset(self, q):
        """Set the commanded joints (e.g. to the measured arm) and warm-start the IK there."""
        self.q = np.clip(np.asarray(q, dtype=float), self.lower, self.upper)
        self.ik.init_data = self.q.copy()
        self.ik.smooth_filter._data_queue = []
        self.last_ik_q = self.q.copy()

    def limit(self, q_goal, dt):
        """Clip to joint limits, then scale the step so no joint moves faster than max_speed."""
        q_goal = np.clip(q_goal, self.lower, self.upper)
        delta = q_goal - self.q
        scale = max(1.0, float(np.max(np.abs(delta))) / (self.max_speed * dt))
        return np.clip(self.q + delta / scale, self.lower, self.upper)

    def step(self, left_pose, right_pose, dt):
        """One control step. Returns the new commanded joints (also kept in self.q)."""
        left_pose = np.asarray(left_pose, dtype=float)
        right_pose = np.asarray(right_pose, dtype=float)
        if not (np.all(np.isfinite(left_pose)) and np.all(np.isfinite(right_pose))):
            return self.q.copy()
        t0 = time.perf_counter()
        # No current joints are passed: G1_29_ArmIK then warm-starts from its own last solution. If a solve
        # stops at the iteration cap it returns the joints it was given (None here) but keeps its progress
        # as the next warm start, so the next calls continue from there instead of retrying the same start.
        q_ik, _ = self.ik.solve_ik(left_pose, right_pose)
        self.last_ik_ms = (time.perf_counter() - t0) * 1000.0
        self.ik_failures += int(q_ik is None)
        q_ik = self.q.copy() if q_ik is None else np.asarray(q_ik, dtype=float)
        if q_ik.shape != (14,) or not np.all(np.isfinite(q_ik)):
            q_ik = self.q.copy()
        self.last_ik_q = q_ik
        self.q = self.limit(q_ik, dt)
        return self.q.copy()


def pose_matrix(position, wxyz):
    T = np.eye(4)
    T[:3, :3] = pin.Quaternion(float(wxyz[0]), float(wxyz[1]), float(wxyz[2]), float(wxyz[3])).normalized().matrix()
    T[:3, 3] = position
    return T


def pose_wxyz(T):
    q = pin.Quaternion(np.asarray(T[:3, :3]))
    return np.array([q.w, q.x, q.y, q.z]), np.asarray(T[:3, 3]).copy()


def pose_error(T, T_target):
    """Position error (m) and rotation error (deg) between two 4x4 poses."""
    dp = float(np.linalg.norm(T[:3, 3] - T_target[:3, 3]))
    dr = float(np.degrees(np.linalg.norm(pin.log3(T[:3, :3] @ T_target[:3, :3].T))))
    return dp, dr
