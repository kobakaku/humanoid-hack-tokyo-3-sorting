"""Which box markers the head camera sees now, where each box opening is in the pelvis frame, and which way to
side-step to bring the target box to where the left arm reaches it. Read-only: sends nothing to the robot, so it can
run while exec_pick holds the arm at "task: carried".

  python code/real/s2b_find_boxes/boxes_in_view.py --target 4               # live: head frame + rt/lowstate
  python code/real/s2b_find_boxes/boxes_in_view.py --target 4 --save carried   # also keep carried.npz / carried.jpg
  python code/real/s2b_find_boxes/boxes_in_view.py --target 4 --frame carried.npz   # a saved frame (grab.py / --save)

Prints one line per marker, the decision, and last one JSON line:
  {"target": 4, "boxes": {"3": {"xyz": [..], "marker": [..], "normal": [..], "err": px, "ok": true}, ...},
   "step": {"action": "none|left|right|look", "dy": m, "predicted": [x, y] or null, "reason": "..."}}

Positions: pelvis frame (x forward, y left, z up, m), from the URDF head camera pose at the measured waist joints
(the same chain as the conductor's box scan). The box opening is the marker centre moved by box_scan.yaml.

The decision (left / right / none / look):
  - The target's marker is seen: step so the box opening comes to y = GOAL_Y_PER_X * x (where the left arm reaches
    down best; 0.40 m ahead -> 0.15 m left), or "none" if it is within NEAR_ENOUGH of that.
  - The boxes stand in one row in number order, 1..6 from the robot's left to its right (NUMBERS_TO_THE_RIGHT).
    The held item may hide some markers, so the target is predicted from whichever markers are read:
    two or more: the row fitted through them (spacing measured; the order must agree with NUMBERS_TO_THE_RIGHT);
    if they do not fit one row in that order, or only one is read: from the read marker nearest in number to the
    target, PITCH per number, in the known direction.
  - Nothing read: "look".
Trusted: IPPE ambiguity <= AMBIGUOUS. The depth check alone does not untrust a marker (the held item in front of it
spoils the depth there); when the depth of most markers disagrees with their pose the marker size in markers.yaml is
wrong, and a warning line says so.
Each step is at most STEP_MAX; look again after it, the feet do not land exactly.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real.s2b_find_boxes.marker_pose import MarkerPoser, draw  # noqa: E402

SCAN_CFG = Path(__file__).resolve().parents[1] / "config" / "box_scan.yaml"   # per-box offset from marker to opening

BOX_COUNT = 6
NUMBERS_TO_THE_RIGHT = True   # with one marker seen: box numbers grow towards the robot's right
PITCH = 0.18                  # box centre to box centre along the row, when only one marker is seen [m]
PITCH_RANGE = (0.10, 0.35)    # a fitted spacing per number outside this is not one row in number order [m]
ROW_FIT_TOL = 0.05            # a marker may stand this far from the fitted row position of its number [m]
GOAL_Y_PER_X = np.tan(0.35)   # comfortable left-arm drop: the opening this far left per metre ahead
NEAR_ENOUGH = 0.03            # no step for less than this [m]
STEP_MAX = 0.30               # longest single side step [m]
AMBIGUOUS = 0.6               # IPPE ambiguity above this: the marker's tilt may be flipped, its offset not trusted


def cam_pose(q):
    """Head camera optical frame -> pelvis at the joints q (29, rt/lowstate order). Same chain as the conductor."""
    from real.g1_head import R_LINK_OPT, joint_T
    qw = np.asarray(q, float)[12:15]
    return (joint_T("waist_yaw_joint", qw[0]) @ joint_T("waist_roll_joint", qw[1]) @ joint_T("waist_pitch_joint", qw[2])
            @ joint_T("d435_joint") @ R_LINK_OPT)


def boxes_from(poses, q, offsets):
    """{box: entry} in the pelvis frame. A box seen by two markers keeps the sharper one."""
    Tc = cam_pose(q)
    out = {}
    for p in poses:
        if p.box is None:
            continue
        T = Tc @ p.T
        o = offsets.get(p.box, {})
        xyz = T[:3, 3] + T[:3, :3] @ np.asarray(o.get("offset", [0, 0, 0]), float)
        xyz[2] += float(o.get("rim_dz", 0.0))
        ok = p.ambiguity <= AMBIGUOUS
        e = {"xyz": [round(float(v), 4) for v in xyz], "marker": [round(float(v), 4) for v in T[:3, 3]],
             "normal": [round(float(v), 3) for v in T[:3, 2]], "err": round(float(p.reproj_err), 2),
             "ambiguity": round(float(p.ambiguity), 2), "depth_ratio": p.depth_ratio, "ok": bool(ok), "id": p.id}
        if p.box not in out or (ok, -e["err"]) > (out[p.box]["ok"], -out[p.box]["err"]):
            out[p.box] = e
    return out


def _from_nearest(good, target, why):
    n = min(good, key=lambda k: (abs(k - target), k))
    sign = -1.0 if NUMBERS_TO_THE_RIGHT else 1.0
    return good[n] + np.array([0.0, sign * PITCH * (target - n), 0.0]), f"{why}from box {n}, {PITCH * 100:.0f} cm per number"


def predict(boxes, target):
    """Where the target opening should be [x, y, z] from the trusted boxes read. -> (xyz or None, reason)."""
    good = {n: np.array(b["xyz"]) for n, b in boxes.items() if b["ok"]}
    if not good:
        return None, "no box marker read" if not boxes else "only untrusted markers read"
    nums = sorted(good)
    if len(nums) == 1:
        return _from_nearest(good, target, f"one box read ({nums[0]}): ")
    A = np.stack([np.ones(len(nums)), np.array(nums, float)], 1)
    C = np.stack([good[n] for n in nums])
    sol, *_ = np.linalg.lstsq(A, C, rcond=None)
    worst = float(np.max(np.linalg.norm(A @ sol - C, axis=1)))
    step = sol[1]
    pitch = float(np.linalg.norm(step[:2]))
    order_ok = (step[1] < 0) == NUMBERS_TO_THE_RIGHT
    if not order_ok or not PITCH_RANGE[0] < pitch < PITCH_RANGE[1] or worst > ROW_FIT_TOL:
        bad = ("not in number order" if not order_ok else f"{pitch * 100:.0f} cm apart per number"
               if not PITCH_RANGE[0] < pitch < PITCH_RANGE[1] else f"up to {worst * 100:.0f} cm off one row")
        return _from_nearest(good, target, f"boxes {nums} read but {bad}: ")
    return sol[0] + target * step, f"boxes {nums} read: row fitted, {pitch * 100:.0f} cm apart"


def size_warning(poses):
    """A line when the depth of most markers disagrees with their pose: the size in markers.yaml is then wrong."""
    r = [p.depth_ratio for p in poses if p.depth_ratio is not None]
    if len(r) and abs(np.median(r) - 1) > 0.10:
        return (f"WARNING: depth / pose distance is {np.median(r):.2f} over {len(r)} markers: the marker size in "
                f"markers.yaml is likely wrong (real side ~ {np.median(r):.2f} x the configured one)")
    return None


def decide(boxes, target):
    """-> dict(action, dy, dy_total, predicted, reason). dy: the side step to make now [m], + left, at most STEP_MAX;
    dy_total: the whole way to the comfortable place (only when it is longer than one step)."""
    if target in boxes and boxes[target]["ok"]:
        xyz, why = np.array(boxes[target]["xyz"]), f"box {target} seen"
    else:
        xyz, why = predict(boxes, target)
        if xyz is None:
            return {"action": "look", "dy": 0.0, "predicted": None, "reason": f"box {target} not seen; {why}"}
        why = f"box {target} not seen, expected at {np.round(xyz[:2], 2).tolist()}; {why}"
    dy = float(xyz[1] - GOAL_Y_PER_X * xyz[0])
    if abs(dy) < NEAR_ENOUGH:
        if target in boxes and boxes[target]["ok"]:
            return {"action": "none", "dy": 0.0, "predicted": [round(float(v), 3) for v in xyz[:2]], "reason": why + "; within reach"}
        return {"action": "look", "dy": 0.0, "predicted": [round(float(v), 3) for v in xyz[:2]], "reason": why + "; should be in view: look again"}
    total = dy
    dy = float(np.clip(dy, -STEP_MAX, STEP_MAX))
    if total != dy:
        why += f"; {abs(total):.2f} m in all, {STEP_MAX:.2f} m now, then look again"
    return {"action": "left" if dy > 0 else "right", "dy": round(dy, 3), "dy_total": round(total, 3),
            "predicted": [round(float(v), 3) for v in xyz[:2]], "reason": why}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, required=True, help="box number 1..6")
    ap.add_argument("--frame", help="saved npz with rgb, depth, K, q (grab.py, or --save of this script)")
    ap.add_argument("--save", help="keep the frame as <name>.npz and the drawn picture as <name>.jpg")
    a = ap.parse_args()
    if not 1 <= a.target <= BOX_COUNT:
        sys.exit(f"--target must be 1..{BOX_COUNT}")
    if a.frame:
        o = np.load(a.frame)
        rgb, depth, K, q = o["rgb"], o["depth"], o["K"], o["q"]
    else:
        from real.camera import Camera
        from real.g1_head import lowstate
        q = lowstate()
        rgb, depth, K, _ = Camera().read()
    cfg = yaml.safe_load(SCAN_CFG.read_text()) if SCAN_CFG.exists() else {}
    offsets = {int(k): v for k, v in (cfg.get("boxes") or {}).items()}
    poses = MarkerPoser().detect(rgb, K, depth)
    boxes = boxes_from(poses, q, offsets)
    print(f"waist yaw/roll/pitch {np.round(np.asarray(q)[12:15], 3).tolist()} rad; markers {[p.id for p in poses]}")
    warn = size_warning(poses)
    if warn:
        print(warn)
    for n in sorted(boxes):
        b = boxes[n]
        print(f"box {n}: opening {b['xyz']} (marker {b['marker']}), err {b['err']} px, ambiguity {b['ambiguity']}"
              + ("" if b["ok"] else "  NOT TRUSTED"))
    step = decide(boxes, a.target)
    print(f"target {a.target}: {step['action']} {step['dy']:+.2f} m  ({step['reason']})")
    if a.save:
        np.savez_compressed(a.save + ".npz", rgb=rgb, depth=depth, K=K, q=np.asarray(q))
        img = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), poses, np.asarray(K, np.float64))
        cv2.putText(img, f"target {a.target}: {step['action']} {step['dy']:+.2f} m", (8, 22), 0, 0.6, (255, 255, 255), 2)
        cv2.imwrite(a.save + ".jpg", img)
        print(f"saved {a.save}.npz, {a.save}.jpg")
    print(json.dumps({"target": a.target, "boxes": {str(k): v for k, v in boxes.items()}, "step": step}))


if __name__ == "__main__":
    main()
