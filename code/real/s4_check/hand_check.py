"""Is something in the LEFT Dex1-1 gripper? Head-camera depth only. Read-only: sends nothing to the robot.

  python hand_check.py --min-z <basket rim + 0.04> [--frame <npz>] [--q <29 joints, comma separated>] [--save <png>]
Use it with the fingertips at least 10 cm above min_z (a 24-28 cm lift out of the basket); lower, a held bag is hidden
behind the hand and the answer is held: null.

Without --frame a fresh head frame is read (as grab.py); without --q the joints come from the frame, else rt/lowstate.
One JSON line on stdout, exit 0:
  {"held": true|false|null, "n": points, "thr": threshold, "visible": true|false, "tcp_px": [u, v], "tcp_cam_z": m, "s": seconds, ...}

How: FK (URDF) gives the gripper from the joints. The depth points are put in the pelvis frame; kept are those in
  A. a column that hangs from the fingertips straight down (gravity): +-half_w across, from 1 cm under the fingertips
     down `below` m (a bag or box hanging from the pads), or
  B. the space around the pads that is not finger: beside the 3 cm wide fingers and just past the fingertips (a can or
     box held across the pads sticks out there),
never under --min-z (the items still lying in the basket and its rim: pass rim + 4 cm; with rim + 2 cm the rim itself
leaked in on real frames). Points on the gripper / forearm
itself are dropped with boxes around them. held = more than `thr` points left. "visible": false (held: null) when the column is outside the
image, closer than the depth camera reads, or has too few depth readings to say anything; then the caller decides.
"""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

T0 = time.time()
import numpy as np
import trimesh.transformations as tra

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # code/: real.*
from real.g1_head import URDF, R_LINK_OPT, joint_T  # noqa: E402  (camera pose as pick_target.py: waist chain @ d435_joint @ R_LINK_OPT)

LEFT_CHAIN = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
              "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]   # motors 15-21
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]                      # motors 12-14
TCP_X, TIP_X = 0.111, 0.143      # in left_dex1_base_link: point between the pads / end of the pads (config/gripper/dex1_1.yaml)
HALF_W = 0.06                    # column half width [m] (both horizontal directions)
BELOW = 0.15                     # column length under the fingertips [m]
TOP_GAP = 0.01                   # the column starts this far under the fingertips
THR = 120                        # points. Real frames, empty gripper in view at init: 0 in 9 of 9 (volume B), 0-39 with a short column.
#                                  Synthetic, hand drawn in as an occluder: bag 7800 at 24 cm lift / 16700 at 28 cm, can across the pads 226 / 641
MIN_COLUMN = 0.06                # with less column than this above min_z, "nothing seen" is not "empty": held = null
MIN_CAM_Z = 0.17                 # D435 at 640x480: closer than this the depth is not reliable
MIN_VALID = 0.35                 # share of the column's pixels that must have a depth reading
# boxes in left_dex1_base_link (x approach, y closing, z across): lo, hi
PAD_BOX = ((0.115, -0.075, -0.095), (0.190, 0.075, 0.095))        # volume B: around the outer half of the pads and 4.7 cm past the
#                                                                   fingertips (nearer the body, x 0.09-0.11, an empty real gripper gave 250-490 points)
ARM_R = 0.075                    # points this close to the left arm's own links (shoulder .. wrist, as capsules) are the robot
PAD_EXTRA_Z = 0.02   # volume B starts this much higher than min_z: it is 24 cm wide and reached the basket rim on real frames
SELF_BOXES = [((-0.30, -0.080, -0.060), (0.075, 0.080, 0.060)),   # forearm end + wrist + gripper body
              ((0.050, -0.080, -0.032), (0.158, 0.080, 0.032))]   # the two fingers, anywhere in their travel (pads are 2.9 cm wide)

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


def near_segments(P, pts, r):
    """Which points P [N,3] are within r of the polyline pts [M,3]."""
    out = np.zeros(len(P), bool)
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((P - a) @ d) / L2, 0, 1) if L2 > 1e-9 else np.zeros(len(P))
        out |= np.linalg.norm(P - (a + t[:, None] * d), axis=1) < r
    return out


def cam_pose(qw):
    return torso(qw) @ joint_T("d435_joint") @ R_LINK_OPT


def check(depth, K, q29, below=BELOW, min_z=None, half_w=HALF_W, thr=THR, rgb=None, save=None, min_column=MIN_COLUMN):
    """-> result dict (see the module docstring)."""
    q29 = np.asarray(q29, float)
    T_base_cam = cam_pose(q29[12:15])
    T_cam_base = np.linalg.inv(T_base_cam)
    T_g, skel = gripper_base(q29, joints=True)
    tcp = T_g[:3, 3] + TCP_X * T_g[:3, 0]
    tip = T_g[:3, 3] + TIP_X * T_g[:3, 0]
    z1 = tip[2] - TOP_GAP
    z0 = tip[2] - TOP_GAP - below
    if min_z is not None:
        z0 = max(z0, float(min_z))
    lo, hi = np.array([tip[0] - half_w, tip[1] - half_w, z0]), np.array([tip[0] + half_w, tip[1] + half_w, z1])
    H, W = depth.shape
    proj = lambda P: (K @ (T_cam_base[:3, :3] @ np.atleast_2d(P).T + T_cam_base[:3, 3:4])).T   # [N,3] (u*z, v*z, z)
    c = proj(tcp)[0]
    tcp_px, tcp_cam_z = (c[:2] / c[2]).round(1).tolist() if c[2] > 0 else [None, None], float(c[2])
    out = {"held": None, "n": 0, "thr": thr, "visible": False, "tcp_px": tcp_px, "tcp_cam_z": round(tcp_cam_z, 3),
           "tip_xyz": tip.round(3).tolist(), "column_z": [round(float(z0), 3), round(float(z1), 3)], "half_w": half_w}
    col = z1 - z0 >= 0.03   # column A is used only when at least 3 cm of it is above min_z
    out["column"] = bool(col)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    plo, phi = np.array(PAD_BOX[0]), np.array(PAD_BOX[1])
    pad_c = np.array([[x, y, z] for x in (plo[0], phi[0]) for y in (plo[1], phi[1]) for z in (plo[2], phi[2])]) @ T_g[:3, :3].T + T_g[:3, 3]
    pad_up = pad_c[pad_c[:, 2] > (min_z if min_z is not None else -9)]
    if not col and len(pad_up) == 0:
        out["why"] = "the gripper is under min_z: nothing to look at"
        return out
    main = corners if col else pad_c          # the part that must be in view: the column when there is one, else the pads
    pm = proj(main)
    if (pm[:, 2] < MIN_CAM_Z).any() or tcp_cam_z < MIN_CAM_Z:
        out["why"] = f"gripper {min(pm[:, 2].min(), tcp_cam_z):.2f} m from the camera (needs {MIN_CAM_Z})"
        return out

    def bbox(pp):
        uv = pp[:, :2] / pp[:, 2:3]
        return uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()
    u0, v0, u1, v1 = bbox(pm)
    inside = (min(u1, W - 1) - max(u0, 0)) * (min(v1, H - 1) - max(v0, 0)) / max((u1 - u0) * (v1 - v0), 1e-9) if (u1 > 0 and v1 > 0 and u0 < W and v0 < H) else 0.0
    out["in_image"] = round(float(inside), 2)
    if inside < 0.6:
        out["why"] = f"only {inside:.0%} of the {'column' if col else 'pad volume'} is inside the image"
        return out
    u0, v0, u1, v1 = bbox(proj(np.r_[corners, pad_c] if col else pad_c))   # pixels to read: both volumes
    out["roi_px"] = [round(float(x), 1) for x in (u0, v0, u1, v1)]
    a, b, c_, d = int(max(u0, 0)), int(max(v0, 0)), int(min(u1, W - 1)) + 1, int(min(v1, H - 1)) + 1
    roi = depth[b:d, a:c_]
    vs, us = np.nonzero(roi > 0)
    out["valid"] = round(len(us) / max(roi.size, 1), 2)
    z = roi[vs, us].astype(float)
    Pc = np.stack([(us + a - K[0, 2]) * z / K[0, 0], (vs + b - K[1, 2]) * z / K[1, 1], z], 1)
    Pb = Pc @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    Pg = (Pb - T_g[:3, 3]) @ T_g[:3, :3]                       # in the gripper base frame
    zmin = -9.0 if min_z is None else float(min_z)
    k = (((Pb > lo) & (Pb < hi)).all(1) & col) | (((Pg > plo) & (Pg < phi)).all(1) & (Pb[:, 2] > zmin + PAD_EXTRA_Z))
    own = near_segments(Pb, skel, ARM_R)
    for blo, bhi in SELF_BOXES:
        own |= ((Pg > np.array(blo)) & (Pg < np.array(bhi))).all(1)
    keep = k & ~own
    out["n"], out["n_own"] = int(keep.sum()), int((k & own).sum())
    if out["valid"] < MIN_VALID and out["n"] <= thr:
        out["why"] = f"only {out['valid']:.0%} of the column's pixels have depth"
    elif out["n"] <= thr and z1 - z0 < min_column:
        out["why"] = f"only {max(z1 - z0, 0) * 100:.0f} cm of column above min_z: too low to tell an empty hand (lift higher)"
    else:
        out["visible"], out["held"] = True, bool(out["n"] > thr)
    if save is not None and rgb is not None:
        import cv2
        im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        px = lambda P: tuple(int(round(x)) for x in (proj(P)[0][:2] / proj(P)[0][2]))
        for i, j in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(im, px(corners[i]), px(corners[j]), (0, 255, 255), 1)
            cv2.line(im, px(pad_c[i]), px(pad_c[j]), (255, 255, 0), 1)
        im[vs[keep] + b, us[keep] + a] = (0, 255, 0)
        im[vs[k & own] + b, us[k & own] + a] = (255, 0, 255)
        cv2.circle(im, px(tcp), 5, (0, 0, 255), 2)
        cv2.line(im, px(T_g[:3, 3]), px(tip), (255, 128, 0), 2)
        out["_im"] = im
    if "_im" in out:
        import cv2
        im = out.pop("_im")
        txt = f"held={out['held']} n={out['n']} thr={thr} visible={out['visible']} {out.get('why', '')[:60]}"
        cv2.rectangle(im, (0, 0), (im.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(im, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.imwrite(str(save), im)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", help="npz with depth, K (and rgb, q) as grab.py writes; default: a fresh head frame")
    ap.add_argument("--q", help="29 joints, comma separated; default: the frame's q, else rt/lowstate")
    ap.add_argument("--save", help="debug png: column A (yellow), pad volume B (cyan), kept points (green), own points (magenta), TCP (red)")
    ap.add_argument("--below", type=float, default=BELOW)
    ap.add_argument("--half-w", type=float, default=HALF_W)
    ap.add_argument("--min-z", type=float, default=None, help="pelvis-frame height under which points are ignored (items still in the basket)")
    ap.add_argument("--thr", type=int, default=THR)
    ap.add_argument("--min-column", type=float, default=MIN_COLUMN, help="column length above min_z needed to call the hand empty [m]")
    a = ap.parse_args()
    rgb = q = None
    try:
        if a.frame:
            f = np.load(a.frame)
            depth, K = f["depth"], f["K"]
            rgb = f["rgb"] if "rgb" in f.files else None
            q = f["q"] if "q" in f.files else None
        if a.q:
            q = np.array([float(x) for x in a.q.split(",")])
        if q is None:
            from real.g1_head import lowstate
            q = lowstate()
        if not a.frame:
            from real.camera import Camera
            rgb, depth, K, _ = Camera().read()
        r = check(depth, K, q, below=a.below, min_z=a.min_z, half_w=a.half_w, thr=a.thr, rgb=rgb, save=a.save, min_column=a.min_column)
    except Exception as e:   # the caller reads one JSON line and decides; never a traceback instead of it
        r = {"held": None, "n": 0, "thr": a.thr, "visible": False, "tcp_px": [None, None], "tcp_cam_z": None, "why": repr(e)[:200]}
    r["s"] = round(time.time() - T0, 2)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
