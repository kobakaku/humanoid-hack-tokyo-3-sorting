"""Where the LEFT Dex1-1 is in the head camera's image, from the joints alone (URDF FK). Shared by the grasp check
(s4_check/hand_check.py, which then counts depth points) and the planner (s3a, which moves the lift check pose into view).
Reading only: sends nothing."""
import xml.etree.ElementTree as ET

import numpy as np
import trimesh.transformations as tra

from real.g1_head import URDF, R_LINK_OPT, joint_T

LEFT_CHAIN = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
              "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]   # motors 15-21
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]                      # motors 12-14
TCP_X, TIP_X = 0.111, 0.143      # in left_dex1_base_link: point between the pads / end of the pads (config/gripper/dex1_1.yaml)
HALF_W = 0.06                    # column half width [m] (both horizontal directions)
BELOW = 0.15                     # column length under the fingertips [m]
TOP_GAP = 0.01                   # the column starts this far under the fingertips
MIN_COLUMN = 0.06                # with less column than this above min_z, "nothing seen" is not "empty": held = null
MIN_CAM_Z = 0.17                 # D435 at 640x480: closer than this the depth is not reliable
# boxes in left_dex1_base_link (x approach, y closing, z across): lo, hi
PAD_BOX = ((0.115, -0.075, -0.095), (0.190, 0.075, 0.095))        # volume B: around the outer half of the pads and 4.7 cm past the
#                                                                   fingertips (nearer the body, x 0.09-0.11, an empty real gripper gave 250-490 points)

_J = {}


def _joint(name, q=0.0):
    """Same math as g1_head.joint_T, with the URDF parsed once."""
    if not _J:
        for j in ET.parse(URDF).getroot().findall("joint"):
            o, ax = j.find("origin"), j.find("axis")
            T = tra.euler_matrix(*map(float, o.get("rpy", "0 0 0").split()), "sxyz") if o is not None else np.eye(4)
            if o is not None:
                T[:3, 3] = list(map(float, o.get("xyz", "0 0 0").split()))
            _J[j.get("name")] = (T, None if ax is None else list(map(float, ax.get("xyz").split())))
    T, ax = _J[name]
    return T @ tra.rotation_matrix(q, ax) if (ax is not None and q) else T.copy()


def torso(qw):
    return _joint(WAIST[0], qw[0]) @ _joint(WAIST[1], qw[1]) @ _joint(WAIST[2], qw[2])


def gripper_base(q29=None, q_left=None, qw=None, joints=False):
    """left_dex1_base_link in the pelvis frame. Give all 29 joints, or the 7 left-arm joints and the 3 waist joints.
    joints=True: also the origins of the 7 arm joints and of the gripper base [8,3] (the arm's skeleton)."""
    if q29 is not None:
        qw, q_left = q29[12:15], q29[15:22]
    T = torso(qw)
    pts = []
    for n, q in zip(LEFT_CHAIN, q_left):
        T = T @ _joint(n, float(q))
        pts.append(T[:3, 3].copy())
    T = T @ _joint("left_base_joint")
    return (T, np.array(pts + [T[:3, 3].copy()])) if joints else T


def cam_pose(qw):
    return torso(qw) @ joint_T("d435_joint") @ R_LINK_OPT



def view(q_left, qw, K, min_z=None, below=BELOW, half_w=HALF_W, shape=(480, 640), min_column=MIN_COLUMN):
    """Can the head camera judge the gripper at this pose? -> (out, g)
    out: "in_view" when the column (or, with no column above min_z, the pad volume) is far enough from the camera and at
    least 60 % inside the image; "visible" when also enough column is above min_z to call an empty hand empty; "why" if not.
    g: the geometry, for hand_check.check()."""
    q_left, qw = np.asarray(q_left, float), np.asarray(qw, float)
    T_base_cam = cam_pose(qw)
    T_cam_base = np.linalg.inv(T_base_cam)
    T_g, skel = gripper_base(q_left=q_left, qw=qw, joints=True)
    tcp = T_g[:3, 3] + TCP_X * T_g[:3, 0]
    tip = T_g[:3, 3] + TIP_X * T_g[:3, 0]
    z1 = tip[2] - TOP_GAP
    z0 = tip[2] - TOP_GAP - below
    if min_z is not None:
        z0 = max(z0, float(min_z))
    lo, hi = np.array([tip[0] - half_w, tip[1] - half_w, z0]), np.array([tip[0] + half_w, tip[1] + half_w, z1])
    H, W = shape
    proj = lambda P: (K @ (T_cam_base[:3, :3] @ np.atleast_2d(P).T + T_cam_base[:3, 3:4])).T   # [N,3] (u*z, v*z, z)
    c = proj(tcp)[0]
    tcp_px, tcp_cam_z = (c[:2] / c[2]).round(1).tolist() if c[2] > 0 else [None, None], float(c[2])
    out = {"visible": False, "tcp_px": tcp_px, "tcp_cam_z": round(tcp_cam_z, 3),
           "tip_xyz": tip.round(3).tolist(), "column_z": [round(float(z0), 3), round(float(z1), 3)], "half_w": half_w}
    col = z1 - z0 >= 0.03   # column A is used only when at least 3 cm of it is above min_z
    out["column"] = bool(col)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    plo, phi = np.array(PAD_BOX[0]), np.array(PAD_BOX[1])
    pad_c = np.array([[x, y, z] for x in (plo[0], phi[0]) for y in (plo[1], phi[1]) for z in (plo[2], phi[2])]) @ T_g[:3, :3].T + T_g[:3, 3]
    pad_up = pad_c[pad_c[:, 2] > (min_z if min_z is not None else -9)]
    g = {"T_base_cam": T_base_cam, "T_g": T_g, "skel": skel, "tcp": tcp, "tip": tip, "z0": z0, "z1": z1, "lo": lo, "hi": hi,
         "corners": corners, "pad_c": pad_c, "col": col, "proj": proj, "bbox": None}
    if not col and len(pad_up) == 0:
        out["why"] = "the gripper is under min_z: nothing to look at"
        return out, g
    main = corners if col else pad_c          # the part that must be in view: the column when there is one, else the pads
    pm = proj(main)
    if (pm[:, 2] < MIN_CAM_Z).any() or tcp_cam_z < MIN_CAM_Z:
        out["why"] = f"gripper {min(pm[:, 2].min(), tcp_cam_z):.2f} m from the camera (needs {MIN_CAM_Z})"
        return out, g

    def bbox(pp):
        uv = pp[:, :2] / pp[:, 2:3]
        return uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    u0, v0, u1, v1 = bbox(pm)
    inside = (min(u1, W - 1) - max(u0, 0)) * (min(v1, H - 1) - max(v0, 0)) / max((u1 - u0) * (v1 - v0), 1e-9) if (u1 > 0 and v1 > 0 and u0 < W and v0 < H) else 0.0
    out["in_image"] = round(float(inside), 2)
    g["bbox"] = bbox
    if inside < 0.6:
        out["why"] = f"only {inside:.0%} of the {'column' if col else 'pad volume'} is inside the image"
        return out, g
    out["in_view"] = True
    out["visible"] = bool(z1 - z0 >= min_column)   # enough column above min_z to also tell an empty hand
    return out, g
