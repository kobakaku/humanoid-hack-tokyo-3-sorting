"""G1 with Dex1-1 as a MuJoCo model, used to show the arm command and to render the head camera.

The model is unitree_ros g1_29dof_mode_15_with_dex1_1.urdf with the pelvis fixed at the origin,
so the MuJoCo world frame is the pelvis frame that G1_29_ArmIK solves in. Only kinematics is used
(mj_forward); there is no physics step.
"""
import os
import re

import mujoco
import numpy as np

ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]

# Dex1-1 command: 0 rad is closed, 5.4 rad is open. In this model the finger joints run from -0.02 m
# (fingertip gap 5.8 mm) to 0.0245 m (gap 94.8 mm); the gap is 5.8 mm + 2 * (joint + 0.02).
# A linear map puts 5.4 rad at a 90 mm gap.
GRIPPER_MAX_RAD = 5.4
GRIPPER_OPEN_GAP_M = 0.09
_FINGER_CLOSED_M = -0.02
_FINGER_CLOSED_GAP_M = 0.0058

# RealSense D435i on the head (d435_link in the URDF: x forward, pitched down).
HEAD_CAMERA_FOVY_DEG = 42.0
HEAD_IMAGE_SIZE = (640, 480)

# (geom type, size, position above the floor, rgba). A table top 0.74 m high, 0.35-0.95 m ahead of the pelvis.
SURROUNDINGS = [
    (mujoco.mjtGeom.mjGEOM_PLANE, [3.0, 3.0, 0.05], [0.0, 0.0, 0.0], [0.55, 0.55, 0.5, 1.0]),
    (mujoco.mjtGeom.mjGEOM_BOX, [0.3, 0.5, 0.02], [0.65, 0.0, 0.72], [0.6, 0.45, 0.3, 1.0]),
    (mujoco.mjtGeom.mjGEOM_BOX, [0.03, 0.03, 0.04], [0.5, -0.15, 0.78], [0.8, 0.15, 0.15, 1.0]),
    (mujoco.mjtGeom.mjGEOM_BOX, [0.04, 0.03, 0.03], [0.55, 0.15, 0.77], [0.15, 0.4, 0.8, 1.0]),
]


def gripper_to_finger(rad):
    rad = float(np.clip(rad, 0.0, GRIPPER_MAX_RAD))
    gap = _FINGER_CLOSED_GAP_M + (GRIPPER_OPEN_GAP_M - _FINGER_CLOSED_GAP_M) * rad / GRIPPER_MAX_RAD
    return _FINGER_CLOSED_M + (gap - _FINGER_CLOSED_GAP_M) / 2.0


def _load_spec(urdf_path):
    urdf_path = os.path.abspath(os.path.expanduser(urdf_path))
    with open(urdf_path) as f:
        xml = f.read()
    # Mesh paths in the URDF are relative to its folder; keep empty links (d435_link) as bodies.
    compiler = '<compiler meshdir="%s" discardvisual="false" fusestatic="false"/>' % os.path.dirname(urdf_path)
    xml, n = re.subn(r"<compiler[^>]*/>", compiler, xml, count=1)
    if n == 0:
        xml = re.sub(r"(<robot[^>]*>)", r"\1<mujoco>%s</mujoco>" % compiler, xml, count=1)
    return mujoco.MjSpec.from_string(xml)


class G1Scene:
    def __init__(self, urdf_path):
        spec = _load_spec(urdf_path)
        cam_body = spec.body("d435_link")
        # MuJoCo cameras look along -z with +y up; d435_link looks along +x with +z up.
        cam_rot = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, cam_rot.flatten())
        cam_body.add_camera(name="head", quat=quat, fovy=HEAD_CAMERA_FOVY_DEG)
        spec.worldbody.add_light(pos=[1.0, 0.0, 2.5], dir=[-0.3, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._init_indices()
        mujoco.mj_forward(self.model, self.data)
        self.floor_z = self._lowest_point()
        # Floor and a table in front of the robot, visual only, so the head image shows the hands' surroundings.
        for kind, size, pos, rgba in SURROUNDINGS:
            spec.worldbody.add_geom(type=kind, size=size, pos=[pos[0], pos[1], pos[2] + self.floor_z], rgba=rgba,
                                    contype=0, conaffinity=0, group=2)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._init_indices()
        self.forward()
        self._renderer = None

    def _init_indices(self):
        m = self.model
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS])
        self.waist_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in WAIST_JOINTS])
        self.right_finger_qadr = [m.jnt_qposadr[m.joint(n).id] for n in
                                  ("right_dex1_finger_joint_1", "right_dex1_finger_joint_2")]
        self.left_finger_qadr = [m.jnt_qposadr[m.joint(n).id] for n in
                                 ("left_dex1_finger_joint_1", "left_dex1_finger_joint_2")]
        self.data.qpos[:] = 0.0
        self.set_gripper(0.0, 0.0)

    def set_arm(self, q14):
        self.data.qpos[self.arm_qadr] = q14

    def set_waist(self, q3):
        self.data.qpos[self.waist_qadr] = q3

    def set_gripper(self, right_rad, left_rad=0.0):
        self.data.qpos[self.right_finger_qadr] = gripper_to_finger(right_rad)
        self.data.qpos[self.left_finger_qadr] = gripper_to_finger(left_rad)

    def forward(self):
        mujoco.mj_forward(self.model, self.data)

    def arm_q(self):
        return self.data.qpos[self.arm_qadr].copy()

    def wrist_pose(self, side):
        """Pose of the IK's end frame (wrist_yaw_link + 0.05 m along x) from MuJoCo, as a 4x4."""
        b = self.model.body(f"{side}_wrist_yaw_link").id
        T = np.eye(4)
        R = self.data.xmat[b].reshape(3, 3)
        T[:3, :3] = R
        T[:3, 3] = self.data.xpos[b] + R @ np.array([0.05, 0.0, 0.0])
        return T

    def visual_meshes(self):
        """(body name, vertices, faces, rgb 0-255, geom pos, geom wxyz) for each visual mesh."""
        m = self.model
        out = []
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0:
                continue
            mid = m.geom_dataid[g]
            v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            rgba = m.geom_rgba[g] if m.geom_matid[g] < 0 else m.mat_rgba[m.geom_matid[g]]
            out.append((m.body(m.geom_bodyid[g]).name, m.mesh_vert[v0:v0 + nv].copy(), m.mesh_face[f0:f0 + nf].copy(),
                        tuple(int(255 * c) for c in rgba[:3]), m.geom_pos[g].copy(), m.geom_quat[g].copy()))
        return out

    def body_poses(self, names):
        """World position and wxyz of the named bodies."""
        ids = [self.model.body(n).id for n in names]
        return self.data.xpos[ids].copy(), self.data.xquat[ids].copy()

    def render_head(self):
        """640x480 RGB image from the head camera. Call from one thread only (the GL context lives there)."""
        if self._renderer is None:
            w, h = HEAD_IMAGE_SIZE
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        self._renderer.update_scene(self.data, camera="head")
        return self._renderer.render()

    def _lowest_point(self):
        z = 0.0
        for g in range(self.model.ngeom):
            if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.model.geom_dataid[g]
                v = self.model.mesh_vert[self.model.mesh_vertadr[mid]:self.model.mesh_vertadr[mid] + self.model.mesh_vertnum[mid]]
                R = self.data.geom_xmat[g].reshape(3, 3)
                z = min(z, float((v @ R.T + self.data.geom_xpos[g])[:, 2].min()))
        return z
