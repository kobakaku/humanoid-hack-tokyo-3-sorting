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
from pathlib import Path

T0 = time.time()
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # code/: real.*
from real.hand_view import (BELOW, HALF_W, MIN_COLUMN, PAD_BOX, TCP_X, TIP_X, cam_pose, gripper_base, torso,  # noqa: E402,F401
                            view)   # the gripper in the image: shared with the planner

THR = 1000                       # points, between the empty and the held real frames. Empty: 0 in 9 of 9 frames at init (volume B),
#                                  250-490 when the column reached near the body. Held after a real lift (chips bag): 3726, 6112, 14686.
#                                  Measured at the old check height; --thr to change it after measuring at the lift check height.
#                                  Synthetic, hand drawn in as an occluder: bag 7800 at 24 cm lift / 16700 at 28 cm, can across the pads 226 / 641
MIN_VALID = 0.35                 # share of the column's pixels that must have a depth reading
ARM_R = 0.075                    # points this close to the left arm's own links (shoulder .. wrist, as capsules) are the robot
PAD_EXTRA_Z = 0.02   # volume B starts this much higher than min_z: it is 24 cm wide and reached the basket rim on real frames
SELF_BOXES = [((-0.30, -0.080, -0.060), (0.075, 0.080, 0.060)),   # forearm end + wrist + gripper body
              ((0.050, -0.080, -0.032), (0.158, 0.080, 0.032))]   # the two fingers, anywhere in their travel (pads are 2.9 cm wide)

def near_segments(P, pts, r):
    """Which points P [N,3] are within r of the polyline pts [M,3]."""
    out = np.zeros(len(P), bool)
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((P - a) @ d) / L2, 0, 1) if L2 > 1e-9 else np.zeros(len(P))
        out |= np.linalg.norm(P - (a + t[:, None] * d), axis=1) < r
    return out


def check(depth, K, q29, below=BELOW, min_z=None, half_w=HALF_W, thr=THR, rgb=None, save=None, min_column=MIN_COLUMN):
    """-> result dict (see the module docstring)."""
    q29 = np.asarray(q29, float)
    H, W = depth.shape
    v, g = view(q29[15:22], q29[12:15], K, min_z=min_z, below=below, half_w=half_w, shape=(H, W), min_column=min_column)
    out = {"held": None, "n": 0, "thr": thr, "visible": False, **{k: x for k, x in v.items() if k not in ("visible", "in_view")}}
    if not v.get("in_view"):
        return out
    T_base_cam, T_g, skel, tcp, tip, z0, z1, lo, hi, corners, pad_c, col, proj, bbox = (g[k] for k in (
        "T_base_cam", "T_g", "skel", "tcp", "tip", "z0", "z1", "lo", "hi", "corners", "pad_c", "col", "proj", "bbox"))
    plo, phi = np.array(PAD_BOX[0]), np.array(PAD_BOX[1])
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
    ap.add_argument("--save-frame", help="npz: the frame this check used (rgb, depth, K, q), for the box check at the place")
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
        if a.save_frame:
            np.savez(a.save_frame, rgb=rgb if rgb is not None else np.zeros((0,)), depth=depth, K=K, q=np.asarray(q, float))
        r = check(depth, K, q, below=a.below, min_z=a.min_z, half_w=a.half_w, thr=a.thr, rgb=rgb, save=a.save, min_column=a.min_column)
    except Exception as e:   # the caller reads one JSON line and decides; never a traceback instead of it
        r = {"held": None, "n": 0, "thr": a.thr, "visible": False, "tcp_px": [None, None], "tcp_cam_z": None, "why": repr(e)[:200]}
    r["s"] = round(time.time() - T0, 2)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
