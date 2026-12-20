"""IK-first pick of one named product (LEFT arm). Sends nothing to the robot.

  python ik_pick.py --item ポテトチップス [--frame f.npz] [--basket x,y,floor] [--stance]

Per item: SAM3 -> target masks -> GraspGenX -> batch IK on every grasp (pre-grasp 10 cm back + grasp)
-> joint lines start -> pre-grasp -> grasp -> lift, checked against basket/table boxes; cuRobo only as fallback.
Then the top of the lift -> the fixed grasp check pose (--check-pose; the plan's carry), and with --place the check pose ->
over the box -> down (the waist turn to the place yaw with the arm at the check pose checked clear of the basket).
--stance: also count IK-solvable grasps if the robot stepped dx/dy or leaned the waist (0, 0.2, 0.35, 0.5).
Output: out/ik_<item>.json, out/ikplan_<item>.npz, out/stance_<item>.jsonl
"""
import argparse, json, os, sys, time
from pathlib import Path
# numpy (OpenBLAS) starts a thread per core for each small matrix product; core/shape_grasp.py makes thousands of them, and
# on a loaded Thor those threads wait on each other (a 1.5 s candidate search took 15-54 s). Must be set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import numpy as np
import trimesh.transformations as tra

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pick_target as PT  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))   # code/: real.*
from real.g1_head import joint_T, lowstate, R_LINK_OPT  # noqa: E402


def known_basket(s):
    """--basket x,y,floor (pelvis frame) -> the same dict basket_from_cloud gives, with scene.yaml's basket size."""
    from core import boxes as B
    x, y, f = map(float, s.split(","))
    ix, iy = B.S["basket"]["inner"]
    w = B.S["basket"]["wall"]
    return {"center": [x, y], "size": [ix + 2 * w, iy + 2 * w], "deg": 0.0, "rim": f + PT.BASKET_H, "floor": f}


def known_box(s):
    """--box cx,cy,lx,ly,rim,floor (pelvis frame, inner opening lx along x, ly along y) -> basket dict for any open box."""
    cx, cy, lx, ly, rim, floor = map(float, s.split(","))
    w = PT.BASKET_WALL
    return {"center": [cx, cy], "size": [lx + 2 * w, ly + 2 * w], "deg": 0.0, "rim": rim, "floor": floor}


def new_attempt(root, key, rgb, depth, K, T_base_cam, q, qw):
    """Open the g1replay attempt folder at the start of an item, so the web viewer (:8070) shows the run live."""
    from real.attempt_log import Attempt
    A = Attempt(root, tag=f"ik-{key}")
    print(json.dumps({"attempt_dir": str(A.dir)}), flush=True)
    A.event("camera")
    qq = np.asarray(q, float).copy()
    qq[12:15] = qw
    A.obs(rgb, depth, K, T_base_cam, qq)
    return A


YAW_MEM = {}   # the reach yaw of this process's last successful plan
ALT_STEP, ALT_MAX = 0.02, 0.085   # place_alts: the grid of box offsets [m] (pelvis frame) planned ahead, for exec_pick's box check
ALT_ENTER = 0.03   # place_alts: the TCP is this close to the moved point while the item goes into the box [m]
PLACE_YAWS = tuple(float(v) for v in range(-90, 31, 15))   # waist yaws tried for the place [deg, relative to now]; clockwise first: the boxes stand to the right.
# At most 90 deg: exec_pick keeps waist turns within 90 deg of init (the rules of s0a_connect/turn_waist.py)


CHECK_ITEM_H = 0.15   # the held item hangs this far under the TCP when its own length is not known (PT.hang_below) [m]


def check_pose_ik(B, s):
    """--check-pose "x,y,z,tilt,yaw": the TCP in the torso frame [m] (the frame of the IK: the torso turned to the reach yaw),
    the approach tilted tilt [deg] from straight down and leaning toward yaw [deg] (0 = ahead, negative = right), the
    closing axis level. -> {"G": gripper base pose (z approach, x closing), "tcp": [3], "q": [K,7] IK solutions}"""
    from core import ikpick
    grip = ikpick.grip
    x, y, z, tilt, yaw = (float(v) for v in s.split(","))
    t, w = np.radians(tilt), np.radians(yaw)
    ax = np.array([np.sin(t) * np.cos(w), np.sin(t) * np.sin(w), -np.cos(t)])
    cl = np.array([-np.sin(w), np.cos(w), 0.0])
    G = np.eye(4)
    G[:3, :3] = np.column_stack([cl, np.cross(ax, cl), ax])
    G[:3, 3] = np.array([x, y, z]) - float(grip.G["tcp_in_base"][0]) * ax
    B.set_world({})
    ok, q = B.solve_all([grip.to_wrist(G)])
    return {"G": G, "tcp": np.array([x, y, z]), "q": q[0][ok[0]]}


def hanging(tcp, item_h=CHECK_ITEM_H):
    """Spheres [N*k,4] of an item hanging item_h under each TCP point [N,3] (as ikpick.pick's turn payload)."""
    tcp = np.atleast_2d(tcp)
    return np.concatenate([np.c_[tcp[:, :2], tcp[:, 2] - d, np.full(len(tcp), 0.04)] for d in np.arange(0.0, item_h + 1e-6, 0.04)])


def plan_check(B, q_top, chk, world, item_h=CHECK_ITEM_H):
    """The held item from the top of the lift to the check pose: a joint line to the check pose's IK solution nearest q_top
    whose arm and item (hanging item_h under the TCP) stay clear of the world (basket walls, the block under it).
    -> (path [N,7], None) or (None, why)"""
    from core import ikpick
    if not len(chk["q"]):
        return None, "no IK at the check pose"
    why = None
    for q in sorted(chk["q"], key=lambda q: np.abs(q - q_top).max()):
        jump = float(np.abs(q - q_top).max())
        if jump > 2.5:
            why = why or f"joint jump {jump:.2f} rad from the top of the lift"
            break
        path = ikpick._line(np.asarray(q_top, float), q)
        if ikpick._hits(B.spheres(path), world):
            why = "the arm touches the basket on the way"
            continue
        if ikpick._hits(hanging(B.tcp(path), item_h)[None], world, clear=0.0):
            why = "the item touches the basket on the way"
            continue
        return path, None
    return None, why


def plan_place(B, q_lift, R_root, p, yaw_r, basket, ups, clear=0.20, qw=(0.0, 0.0, 0.0), turn_bad=None):
    """The held item from the check pose to above p [3] (pelvis frame, waist as now) -> dict or None.
    The waist turns to a place yaw first (arm held at the check pose), then the arm moves: level to above the point, then
    down to it. The gripper keeps the check pose's orientation (in the torso frame). One IK batch for all yaws.
    turn_bad(yaw_deg): why the waist turn to that place yaw is not clear (None: clear); such yaws are not used.
    Returned path [N,7] is valid with the waist at yaw_deg; it is checked against the basket turned for that yaw."""
    from core import ikpick
    grip = ikpick.grip
    L = float(grip.G["tcp_in_base"][0])
    z_lift = float(B.tcp(np.asarray(q_lift, float)[None])[0][2])
    poses, meta = [], []
    for y in PLACE_YAWS:
        pt = tra.rotation_matrix(-np.radians(y), [0, 0, 1])[:3, :3] @ np.asarray(p, float)
        base = max(pt[2] + clear, pt[2] + max(ups))
        # above the point at the lifted height, or (a high lift for the grasp check can put that out of reach) lower, at base
        for kind, z in [("via", max(z_lift, base)), ("via_low", base)] + [(u, pt[2] + u) for u in ups]:
            G = np.eye(4); G[:3, :3] = R_root
            G[:3, 3] = np.array([pt[0], pt[1], z]) - L * R_root[:, 2]
            poses.append(grip.to_wrist(G)); meta.append((y, kind))
    B.set_world({})
    ok, q = B.solve_all(poses)
    best, tried = None, {}
    for y in PLACE_YAWS:
        bad = turn_bad(y) if turn_bad is not None else None
        if bad:
            tried[y] = bad
            continue
        idx = {k: i for i, (yy, k) in enumerate(meta) if yy == y}
        iv = idx["via"] if ok[idx["via"]].any() else idx["via_low"]
        if not ok[iv].any():
            tried[y] = "no IK above the point"
            continue
        jv = np.where(ok[iv], np.abs(q[iv] - q_lift).max(1), np.inf)
        q_via = q[iv][jv.argmin()]
        up = next((u for u in ups if ok[idx[u]].any()), None)
        if up is None:
            tried[y] = "no IK at the point"
            continue
        jd = np.where(ok[idx[up]], np.abs(q[idx[up]] - q_via).max(1), np.inf)
        q_drop = q[idx[up]][jd.argmin()]
        jump = float(max(jv.min(), jd.min()))
        if jump > 2.5:
            tried[y] = f"joint jump {jump:.2f}"
            continue
        path = np.concatenate([ikpick._line(q_lift, q_via), ikpick._line(q_via, q_drop)[1:]])
        i_via = len(ikpick._line(q_lift, q_via)) - 1   # above the point, before going down: exec_pick's box check is made here
        if basket:
            b = {**basket, "center": (tra.rotation_matrix(-np.radians(y), [0, 0, 1])[:2, :2] @ np.array(basket["center"])).tolist(), "deg": basket["deg"] - y}
            walls, table = PT.basket_world(b)
            if ikpick._hits(B.spheres(path), {**walls, "under": table}):
                tried[y] = "touches the basket"
                continue
        score = jump + 0.3 * abs(np.radians(y - yaw_r))
        tried[y] = round(score, 2)
        if best is None or score < best["score"]:
            best = {"score": score, "path": path, "i_via": i_via, "yaw_deg": y, "up": float(up), "jump": round(jump, 2),
                    "q_via": q_via, "q_drop": q_drop,
                    "tcp_xyz": [float(p[0]), float(p[1]), float(p[2] + up)]}
    if best is not None:
        best["tried"] = {str(k): v for k, v in tried.items()}
        best.update(place_alts(B, best, p, basket, np.asarray(qw, float)))
        return best
    return {"path": None, "tried": {str(k): v for k, v in tried.items()}}


def _arm_fk(q7, qw):
    """left_dex1_base_link pose (pelvis frame, waist qw) and the Jacobian [6,7] of its origin and rotation (real.hand_view FK)."""
    from real import hand_view as hv
    T = hv.torso(qw)
    hv._joint(hv.LEFT_CHAIN[0])   # parses the URDF once
    J = np.zeros((6, 7)); org, axs = [], []
    for n, qi in zip(hv.LEFT_CHAIN, q7):
        T0 = T @ hv._joint(n)
        ax = T0[:3, :3] @ np.asarray(hv._J[n][1], float)
        org.append(T0[:3, 3]); axs.append(ax)
        T = T0 @ tra.rotation_matrix(float(qi), hv._J[n][1])
    T = T @ hv._joint("left_base_joint")
    for i in range(7):
        J[:3, i], J[3:, i] = np.cross(axs[i], T[:3, 3] - org[i]), axs[i]
    return T, J


_ARM_LIM = None


def _arm_limits():
    global _ARM_LIM
    if _ARM_LIM is None:
        import xml.etree.ElementTree as ET
        from real import hand_view as hv
        lim = {j.get("name"): j.find("limit") for j in ET.parse(hv.URDF).getroot().findall("joint")}
        _ARM_LIM = np.array([[float(lim[n].get("lower")), float(lim[n].get("upper"))] for n in hv.LEFT_CHAIN])
    return _ARM_LIM


def _follow(q0, qw, d, sub=4, iters=3):
    """The gripper moved by d [3] (pelvis frame) with its orientation kept: damped least squares from q0 in `sub` steps,
    so it stays on q0's arm branch. -> q [7] or None (did not converge, or out of the joint limits)"""
    T0, _ = _arm_fk(q0, qw)
    q = np.array(q0, float)
    for k in range(1, sub + 1):
        p_t = T0[:3, 3] + np.asarray(d, float) * k / sub
        for _ in range(iters):
            T, J = _arm_fk(q, qw)
            e = np.concatenate([p_t - T[:3, 3], 0.5 * sum(np.cross(T[:3, i], T0[:3, i]) for i in range(3))])
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
    T, _ = _arm_fk(q, qw)
    err_p = float(np.linalg.norm(T[:3, 3] - T0[:3, 3] - d))
    err_r = float(np.linalg.norm(0.5 * sum(np.cross(T[:3, i], T0[:3, i]) for i in range(3))))
    lim = _arm_limits()
    if err_p > 0.002 or err_r > 0.02 or ((q < lim[:, 0]) | (q > lim[:, 1])).any():
        return None
    return q


def place_alts(B, best, p, basket, qw, hang=0.15):
    """The place moved by a grid of box offsets (ALT_STEP, up to ALT_MAX, pelvis frame), for exec_pick's box check.
    The pose above the box stays (there the arm is near stretched: a level move needs large joint changes); the release
    point moves: each grid point is followed from its solved neighbour (damped least squares, gripper orientation kept), so
    all stay on the planned arm branch, and the way down goes from the pose above the box to the moved point, as the planned
    one does. Kept if the way down is clear of the basket and the TCP is within ALT_ENTER of the moved point once an item
    hanging `hang` under it is below the rim. The IK's waist is locked at qw and the place yaw is modelled by turning the
    world (plan_place), so an offset d moves the gripper by Rz d.
    -> {"alt_off" [K,2], "alt_via" [K,7], "alt_drop" [K,7]} (the planned place itself is offset 0 0)"""
    from core import ikpick
    y = best["yaw_deg"]
    Rz = tra.rotation_matrix(-np.radians(y), [0, 0, 1])[:3, :3]
    n = int(round(ALT_MAX / ALT_STEP))
    inside = lambda ij: 0 < np.hypot(*ij) * ALT_STEP <= ALT_MAX + 1e-9
    sol = {(0, 0): best["q_drop"]}
    why = {"no solution": 0, "branch": 0, "basket": 0, "enters off": 0}
    off_branch = set()
    frontier = [(0, 0)]
    while frontier:   # breadth first from the planned place: each point from a solved neighbour 2 cm away
        nxt = []
        for ij in frontier:
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                kl = (ij[0] + di, ij[1] + dj)
                if kl in sol or not inside(kl):
                    continue
                qd = _follow(sol[ij], qw, Rz @ np.array([di * ALT_STEP, dj * ALT_STEP, 0.0]))
                if qd is None:
                    continue
                if np.abs(qd - sol[ij]).max() > 0.35:
                    off_branch.add(kl)
                    continue
                sol[kl] = qd
                nxt.append(kl)
        frontier = nxt
    walls = {}
    if basket:
        b = {**basket, "center": (Rz[:2, :2] @ np.array(basket["center"])).tolist(), "deg": basket["deg"] - y}
        w, table = PT.basket_world(b)
        walls = {**w, "under": table}
    keep_off, keep_drop, worst = [[0.0, 0.0]], [best["q_drop"]], 0.0
    cand = [(ij, qd) for ij, qd in sol.items() if ij != (0, 0)]
    paths = [ikpick._line(best["q_via"], qd) for _, qd in cand]
    cut = np.cumsum([0] + [len(x) for x in paths])
    allq = np.concatenate(paths) if paths else np.zeros((0, 7))
    sph = B.spheres(allq) if walls and len(allq) else None   # one batch for all the ways down
    tcps = B.tcp(allq) if len(allq) else None
    for k, ((i, j), qd) in enumerate(cand):
        if sph is not None and ikpick._hits(sph[cut[k]:cut[k + 1]], walls):
            why["basket"] += 1
            continue
        tcp = tcps[cut[k]:cut[k + 1]]
        low = tcp[:, 2] < p[2] + hang   # the item is below the rim from here on
        off = float(np.linalg.norm(tcp[low, :2] - tcp[-1, :2], axis=1).max()) if low.any() else 0.0
        if off > ALT_ENTER:
            why["enters off"] += 1
            continue
        worst = max(worst, off)
        keep_off.append([i * ALT_STEP, j * ALT_STEP]); keep_drop.append(qd)
    n_grid = sum(inside((i, j)) for i in range(-n, n + 1) for j in range(-n, n + 1))
    why["branch"] = len(off_branch - set(sol))
    why["no solution"] = int(n_grid - (len(sol) - 1) - why["branch"])
    from real import hand_view as hv   # the FK used here against cuRobo's, at the planned place (TCP of both)
    T, _ = _arm_fk(best["q_drop"], qw)
    fk_gap = float(np.linalg.norm(T[:3, 3] + hv.TCP_X * T[:3, 0] - B.tcp(np.asarray(best["q_drop"])[None])[0]))
    return {"alt_off": np.array(keep_off), "alt_via": np.repeat(np.asarray(best["q_via"])[None], len(keep_off), 0),
            "alt_drop": np.array(keep_drop), "n_alts": len(keep_off) - 1, "n_alt_tried": int(n_grid), "alt_dropped": why,
            "alt_enter_max_m": round(worst, 3), "alt_fk_gap_m": round(fk_gap, 4)}


def write_grasps(A, g, gaps):
    n = len(g)
    A.arrays("grasps", T=g, conf=np.zeros(n), gap=gaps, status=np.array(["ok"] * n), clear_dist=np.zeros(n), order=np.arange(n))


def write_ik(A, g, q0):
    """ik.npz from ikpick.LAST (same grasp order as g); returns how many grasps passed."""
    from core import ikpick
    n = len(g)
    L = ikpick.LAST if ikpick.LAST.get("grasps") is not None and len(ikpick.LAST["grasps"]) and n \
        and len(ikpick.LAST["grasps"]) == n else {}
    m = len(L.get("ok_pre", []))
    chk = np.zeros(n, bool); chk[:m] = True
    pad = lambda v, fill: np.concatenate([np.asarray(v), np.full((n - m,) + np.asarray(v).shape[1:], fill)]) if m < n else np.asarray(v)
    reason = np.array(["ok" if (i < m and L["ok"][i]) else ("pre: no IK" if i < m and not L["ok_pre"][i] else ("grasp: no IK" if i < m and not L["ok_at"][i] else ("jump" if i < m else "not checked"))) for i in range(n)])
    A.arrays("ik", checked=chk, pre_ok=pad(L.get("ok_pre", np.zeros(0, bool)), False), grasp_ok=pad(L.get("ok_at", np.zeros(0, bool)), False),
             pre_q=pad(L.get("q_pre", np.zeros((0, 7))), 0.0), grasp_q=pad(L.get("q_at", np.zeros((0, 7))), 0.0), q0=q0, reason=reason)
    return int(np.sum(L.get("ok", [])))


def write_plan(A, pick, q0):
    A.arrays("plan", **{k: pick[k][0] for k in ("approach", "reach", "lift")}, **{f"dt_{k}": pick[k][1] for k in ("approach", "reach", "lift")},
             grasp=pick["grasp"], q0=q0)


def record(A, key, res, found, it, pc, rest, g, gaps, pick, q0, basket):
    """Finish the attempt folder with the last tried instance (the arrays were already written stage by stage; this makes them match it)."""
    ti = next(i for i, x in enumerate(found) if x["mask"] is it["mask"])
    A.masks([x["mask"] for x in found], [x["score"] for x in found], [x["prompt"] for x in found], ti, key)
    A.arrays("scene", item_pc=pc, rest_pc=rest)
    write_grasps(A, g, gaps)
    ik_ok = write_ik(A, g, q0)
    n = len(g)
    A.set(table_z=basket["floor"] if basket else None, start="init" if res["time"].get("start_pose") else "ready", target_name=key, planner="ik-first (ikpick.py)")
    A.count(grasps_raw=n, ik_ok=ik_ok)
    if pick is not None:
        write_plan(A, pick, q0)
        A.count(chosen=int(pick["grasp"]))
        A.done(f"{pick['mode']} plan, grasp #{pick['grasp']}")
    else:
        A.fail("plan" if ik_ok else "ik", f"{ik_ok} of {n} grasps solve IK, but none has a clear path" if ik_ok else f"no grasp solves IK (0 of {n})")
    res["attempt_dir"] = str(A.dir)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", nargs="+", required=True)
    ap.add_argument("--frame")
    ap.add_argument("--basket", help="x,y,floor in the pelvis frame; default: from a SAM3 basket mask")
    ap.add_argument("--box", help="cx,cy,lx,ly,rim,floor: an open box measured from the frame (overrides --basket and the SAM3 basket)")
    ap.add_argument("--clear-ths", default="0.02,0.01,0.005", help="hand-to-neighbour clearances [m] tried in turn; 0 = no check")
    ap.add_argument("--max-toward", type=float, default=0.3, help="drop grasps whose approach x component is below minus this (pointing back at the robot); 1.1 = keep all")
    ap.add_argument("--dump", action="store_true", help="save each target's grasps, item points and world to <out>/dump_<item>_<i>.npz (for IK diagnosis)")
    ap.add_argument("--chips", choices=["direct", "graspgenx"], default="direct", help="chips bags: direct = press the open gripper into the bag "
                    "from the directions the arm can reach (no GraspGenX); graspgenx = as the other items")
    ap.add_argument("--soft", action="store_true", help="grasp collision check ignores other chips bags (only the box and rigid items)")
    ap.add_argument("--grasps", choices=["auto", "shape", "direct", "graspgenx"], default="auto",
                    help="where the grasp candidates come from. shape = core/shape_grasp.py for every item (mask + depth: pinch where the item is narrower "
                    "than the opening, press-in for soft bags; no GraspGenX). auto = chips press-in (--chips), other items GraspGenX")
    ap.add_argument("--reach-yaws", default="auto", help="--grasps shape: waist yaws [deg, relative to now, negative = clockwise] the pick may be planned at; "
                    "the plan's reach_yaw tells exec_pick to turn the waist there before the approach. auto = 0,-15,-30,-45 when --waist-deg is set, else 0")
    ap.add_argument("--place", default="", help="\"x,y,z\" [m, pelvis frame, waist as now]: the centre of the target box's opening at rim height "
                    "The plan gets a place path (lifted pose -> over the box -> down to the release height) and a place yaw; "
                    "an item whose pick cannot be placed is not planned")
    ap.add_argument("--check-pose", default="0.40,0.05,0.32,40,-30", help="x,y,z,tilt,yaw: the grasp check pose. After the lift the arm goes "
                    "there and holds it until the place; the waist turns with it, and the head camera with the torso, so the hand stays at "
                    "the same place in the image. TCP x,y,z [m] in the torso frame; the approach tilted tilt [deg] from straight down, "
                    "leaning toward yaw [deg] (0 = ahead, negative = right), the closing axis level. The default is about 25 cm over the "
                    "basket rim seen so far (0.07 m): a chips bag hangs about 18 cm under the TCP, and the turn to the box needs its bottom "
                    "PT.PLACE_OVER over the box rim (--place z). x 0.40, not the basket centre (0.43-0.45): at this height the arm has no IK "
                    "there with the waist pitched as measured. s4_check/sweep_check_pose.py predicts the hand in view here")
    ap.add_argument("--place-up", default="0.12,0.06", help="release height: the fingertips stop this far above --place [m]; the first that solves is used")
    ap.add_argument("--place-clear", type=float, default=0.20, help="the move over to the box is made with the fingertips at least this high above "
                    "--place [m], so the item hanging below them clears the rim; then straight down to the release height")
    ap.add_argument("--yaw-first", type=float, default=None, help="try this reach yaw [deg] first for every item (the last plan's plan.reach_yaw_deg). "
                    "Without it the last successful reach yaw of this process is used (the resident plan server keeps it)")
    ap.add_argument("--plan-budget", type=float, default=45.0, help="stop trying (item, waist yaw) pairs after this many seconds")
    ap.add_argument("--max-targets", type=int, default=3)
    ap.add_argument("--check-above", type=float, default=0.04, help="the grasp check ignores points lower than this above the rim "
                    "(as exec_pick --check-above): for the predicted view at the check pose [m]")
    ap.add_argument("--waist-deg", type=float, default=0.0, help="after the lift the waist will turn by this (negative = clockwise seen from above): "
                    "the plan checks the held arm against the basket over that turn and saves the result (turn_ok) for exec_pick")
    ap.add_argument("--avoid", default="", help='"x,y,z;x,y,z": fingertip points (pelvis frame) of grasps that failed just now. Grasps within 3 cm of one '
                    "are dropped; an item with two or more of them on it is tried last")
    ap.add_argument("--start", choices=["ready", "now"], default="ready")
    ap.add_argument("--start-pose", help="json from s0b_teleop/poses/save_pose.py: plan from its left arm (left_arm_q_15_21)")
    ap.add_argument("--record", help="also write a g1replay attempt folder per item under this root (render_attempt.py renders it)")
    ap.add_argument("--stance", action="store_true")
    ap.add_argument("--dxs", default="0,0.05,0.10,0.15,0.20", help="stance search: robot steps forward [m]")
    ap.add_argument("--dys", default="0.05,0,-0.05,-0.10,-0.15", help="stance search: robot steps left [m] (negative = right)")
    ap.add_argument("--pitches", default="0,0.35")
    ap.add_argument("--fallback", action="store_true", help="load cuRobo's planner for the fallback (+10-40 s load)")
    ap.add_argument("--out", default=str(HERE / "out"))
    return ap


CACHE = {}          # models kept between run() calls in one process (plan_server.py): GraspGenX, the batch IK
WAIST_TOL = 0.015   # rad: reuse the batch IK (waist locked at its build) while the measured waist stays this close


def main():
    run(build_parser().parse_args())


def run(a, cache=CACHE):
    """Plan every item in a.item; returns the list of result dicts (the same that are printed as json lines)."""
    t_run = time.time()
    results = []
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.frame:
        f = np.load(a.frame)
        rgb, depth, K, q = f["rgb"], f["depth"], f["K"], f["q"]
        T_frame = f["T_base_cam"] if "T_base_cam" in f.files else None
    else:
        q = lowstate()
        from real.camera import Camera
        rgb, depth, K, _ = Camera().read()
        T_frame = None
    qw = q[12:15]
    T_base_cam = T_frame if T_frame is not None else \
        joint_T("waist_yaw_joint", qw[0]) @ joint_T("waist_roll_joint", qw[1]) @ joint_T("waist_pitch_joint", qw[2]) @ joint_T("d435_joint") @ R_LINK_OPT
    obs = {"rgb": rgb, "depth": depth, "K": K, "T_base_cam": T_base_cam}
    from core import segment, ikpick, plan
    from core.grasp import GraspGenerator
    tm = {}
    t = time.time()
    basket = known_box(a.box) if a.box else known_basket(a.basket) if a.basket else PT.basket_from_cloud(rgb, obs, segment)
    tm["basket_s"] = time.time() - t
    world = {}
    if basket:
        walls, table = PT.basket_world(basket)
        world = {**walls, "under": table}
    def get_gen():   # GraspGenX loads only when an item needs it (chips in direct mode do not)
        if "gen" not in cache:
            t = time.time(); cache["gen"] = GraspGenerator(); tm["graspgenx_load_s"] = time.time() - t
        return cache["gen"]
    right = PT.RIGHT_TUCK
    if a.start_pose:   # the robot will stand in that pose: lock the right arm there too
        rq = json.load(open(a.start_pose))["right_arm_q_22_28"]
        right = {f"right_{n}_joint": float(v) for n, v in zip(PT.ARM_NAMES, rq)}
    joints = {"waist_yaw_joint": qw[0], "waist_roll_joint": qw[1], "waist_pitch_joint": qw[2], **right}
    key_ik = (bool(a.start_pose), tuple(sorted((k, round(v, 4)) for k, v in right.items())))
    c = cache.get("bik")
    if c and c["key"] == key_ik and np.abs(c["waist"] - qw).max() < WAIST_TOL:
        Bik = c["bik"]
        joints = c["joints"]                    # the IK's locked waist (within WAIST_TOL of the measured one)
    else:
        t = time.time()
        Bik = ikpick.BatchIK(joints, ignore_right=bool(a.start_pose))
        Bik.solve_all([np.eye(4)])              # first call builds the CUDA graph: pay for it here, not in the first item
        cache["bik"] = {"key": key_ik, "waist": np.array(qw, float), "bik": Bik, "joints": joints}
        tm["ik_load_s"] = time.time() - t
    planner = None
    if a.fallback:
        t = time.time(); planner = plan.ArmPlanner(basket["floor"] if basket else -0.3, joints); planner.table = world.get("under", planner.table); planner.set_world({k: v for k, v in world.items() if k != "under"}); tm["curobo_load_s"] = time.time() - t
    q0 = PT.READY if a.start == "ready" else q[15:22]
    if a.start_pose:
        q0 = np.array(json.load(open(a.start_pose))["left_arm_q_15_21"])
        tm["start_pose"] = a.start_pose
    tcp0 = Bik.tcp(np.array([q0]))[0]
    Bik.set_world(world)
    print(json.dumps({"start_q": np.round(q0, 3).tolist(), "start_tcp": np.round(tcp0, 3).tolist(),
                      "start_hits_basket": ikpick._hits(Bik.spheres(np.array([q0])), world)}), flush=True)
    kern = np.ones((7, 7), np.uint8)
    for name in a.item:
        key = PT.product_key(name)
        prod = PT.PRODUCTS[key]
        res = {"item": key, "waist": np.round(qw, 3).tolist(), "basket": basket, "time": dict(tm)}
        A = new_attempt(a.record, key, rgb, depth, K, T_base_cam, q, qw) if a.record else None
        ev = (lambda st, **kw: A.event(st, **kw)) if A else (lambda st, **kw: None)
        ikpick.EVENT = ev
        ev("sam3")
        t = time.time()
        found = []
        for k, v in PT.PRODUCTS.items():
            for pr in v["prompts"]:
                for m, s in zip(*segment.masks(rgb, pr)):
                    if m.sum() > 0.25 * m.size:
                        continue
                    dup = [x for x in found if (m & x["mask"]).sum() > 0.5 * (m | x["mask"]).sum()]
                    if dup:
                        if s > dup[0]["score"]:
                            dup[0].update(mask=m, score=float(s), item=k, prompt=pr)
                        continue
                    found.append({"mask": m, "score": float(s), "item": k, "prompt": pr})
        res["look_renamed"] = PT.name_by_look(rgb, obs, found, segment.points)
        res["time"]["sam3_s"] = round(time.time() - t, 2)
        targets = []
        for x in found:
            if x["item"] != key:
                continue
            p = segment.points(cv2.erode(x["mask"].astype(np.uint8), kern) > 0, obs)
            if basket:
                p = p[p[:, 2] > basket["floor"] + 0.005]
            if len(p) >= 150:
                targets.append({**x, "pc": p, "top": float(np.percentile(p[:, 2], 90))})
        # the left arm's side first (items right of y = -0.08 m gave 0 IK on the real basket), then the highest
        avoid = np.array([[float(v) for v in p.split(",")] for p in a.avoid.split(";") if p.strip()], float).reshape(-1, 3)

        def n_failed(x):   # failed grasps that were on this item (within 6 cm of its points, seen from above)
            return int(sum(np.linalg.norm(x["pc"][:, :2] - p[:2], axis=1).min() < 0.06 for p in avoid))
        targets.sort(key=lambda x: (n_failed(x) >= 2, float(np.median(x["pc"][:, 1])) < -0.08, -PT.reach_score(x["pc"])))
        if A:
            ti0 = next((i for i, x in enumerate(found) if targets and x["mask"] is targets[0]["mask"]), None)
            A.masks([x["mask"] for x in found], [x["score"] for x in found], [x["prompt"] for x in found], ti0, key)
        res["n_targets"] = len(targets)
        res["tries"] = []
        pick = None
        best = None
        rng = np.random.default_rng(0)
        yaws = [0.0]
        if a.grasps == "shape":
            yaws = [0.0, -15.0, -30.0, -45.0] if a.reach_yaws == "auto" and abs(a.waist_deg) > 1e-6 else [0.0] if a.reach_yaws == "auto" else [float(v) for v in a.reach_yaws.split(",")]
        turn_init = ikpick.turn_clear(Bik, q0, world, a.waist_deg)   # the arm at the start pose, waist 0 -> --waist-deg (fallback place for the release)
        pre_turn = {y: ikpick.turn_clear(Bik, q0, world, y) for y in yaws}   # the arm at the start pose while the waist turns there
        pairs = []
        for ti, it in enumerate(targets[:a.max_targets]):
            c = np.median(it["pc"][:, :2], 0)
            far = float(np.hypot(*c)) > 0.44   # on the real basket items 0.49-0.54 m out solved only with the waist near -30
            order = sorted(yaws, key=(lambda y: abs(y + 30.0)) if far else (lambda y: abs(y)))
            first = a.yaw_first if a.yaw_first is not None else YAW_MEM.get("yaw")
            if first is not None and len(order) > 1:   # what worked last time first (each try is an IK batch, 2.4 s on Thor)
                f0 = min(order, key=lambda y: abs(y - first))
                order = [f0] + [y for y in order if y != f0]
            pairs += [(k, ti, y) for k, y in enumerate(order) if pre_turn[y]["arm_ok"]]
        pairs.sort(key=lambda r: (r[0], r[1]))   # every item at its best yaw first, then the next yaw
        t_pairs = time.time()
        chk = check_pose_ik(Bik, a.check_pose)   # the same for every pick: the torso frame is the IK's frame
        Bik.set_world(world)
        from real.hand_view import view as hand_view
        chk_view = [hand_view(q, qw, K, min_z=(float(basket["rim"]) + a.check_above) if basket else None, shape=depth.shape)[0]
                    for q in chk["q"][:1]]
        res["check_pose"] = {"arg": a.check_pose, "n_ik": int(len(chk["q"])),
                             **({"in_image": chk_view[0].get("in_image"), "visible": bool(chk_view[0].get("visible")),
                                 "why": chk_view[0].get("why")} if chk_view else {})}

        for _, ti, yaw in pairs:
            if time.time() - t_pairs > a.plan_budget:
                res["budget_hit"] = True
                break
            it = targets[ti]
            Ry = tra.rotation_matrix(-np.radians(yaw), [0, 0, 1])   # pelvis frame -> the frame of the torso turned by yaw (still z up)
            turn = lambda P: (np.asarray(P, float) @ Ry[:3, :3].T).astype(np.float32)
            basket_t = {**basket, "center": (Ry[:2, :2] @ np.array(basket["center"])).tolist(), "deg": basket["deg"] - yaw} if basket and yaw else basket
            world_t = world
            if basket and yaw:
                walls_t, table_t = PT.basket_world(basket_t)
                world_t = {**walls_t, "under": table_t}
            rng = np.random.default_rng(0)
            pc = it["pc"] if len(it["pc"]) <= 4000 else it["pc"][rng.choice(len(it["pc"]), 4000, replace=False)]
            keep = ~(cv2.dilate(it["mask"].astype(np.uint8), kern) > 0)
            # In a full basket every grasp touches a neighbour, so the other items are not obstacles
            # for the hand; only the basket (and whatever else is not an item) is.
            for x in found:
                keep &= ~(cv2.dilate(x["mask"].astype(np.uint8), kern) > 0)
            rest = segment.points(keep, obs)
            if basket:   # above the rim there is no basket: those points are the robot's own arm in the image
                rest = rest[rest[:, 2] < basket["rim"] + 0.02]
            rest = rest[np.linalg.norm(rest[:, :2] - np.median(pc[:, :2], 0), axis=1) < 0.3]
            rest = rest[rng.choice(len(rest), min(8192, len(rest)), replace=False)].astype(np.float32)
            if A:
                ti_found = next(i for i, x in enumerate(found) if x["mask"] is it["mask"])
                A.masks([x["mask"] for x in found], [x["score"] for x in found], [x["prompt"] for x in found], ti_found, key)
                A.arrays("scene", item_pc=pc, rest_pc=rest)
            t = time.time()
            # same stage name for the viewer; mode says what really runs ("direct" = no GraspGenX, the gripper is pressed into the bag)
            ev("graspgenx", target=ti, mode="shape" if a.grasps == "shape" else "direct" if (a.grasps == "direct" or (a.grasps == "auto" and key == "chips" and a.chips == "direct")) else "graspgenx")
            direct = a.grasps == "direct" or (a.grasps == "auto" and key == "chips" and a.chips == "direct")
            shape = a.grasps == "shape"
            if shape:   # from the item's own shape: pinch candidates first, press-in after them for a soft bag
                from core import shape_grasp
                # the neighbours matter here (a finger needs room beside the item): all points near the item that are not the item itself
                nb = segment.points(~(cv2.dilate(it["mask"].astype(np.uint8), kern) > 0), obs)
                if basket:
                    nb = nb[nb[:, 2] < basket["rim"] + 0.02]
                nb = nb[np.linalg.norm(nb[:, :2] - np.median(pc[:, :2], 0), axis=1) < 0.3]
                nb = nb[rng.choice(len(nb), min(20000, len(nb)), replace=False)].astype(np.float32)
                g, gaps, sinfo = shape_grasp.shape_grasps(turn(pc), turn(nb), basket_t, n_max=96, hint={"chips": "bag"}.get(key))   # in the turned frame
                gstats = {"shape": int(len(g)), "kind": sinfo.get("kind"), "n_pinch": sinfo.get("n_pinch"), "why": sinfo.get("why")}
                direct = bool(sinfo.get("soft"))   # a bag: the item itself is not an obstacle for the hand
            elif direct:   # soft bag: press the open gripper into it and close; no GraspGenX
                g, gaps = ikpick.direct_grasps(pc)
                gstats = {"direct": int(len(g))}
            else:
                gen = get_gen()
                g, gaps = gen.grasps(pc.astype(np.float32), rest, min_down=prod["min_down"], prefer=prod["prefer"],
                                     ths_list=tuple(float(v) for v in a.clear_ths.split(",")))
                gstats = dict(gen.stats)
            n_raw = len(g)
            keep = (g[:, 0, 2] > -a.max_toward) | direct | shape if len(g) else np.zeros(0, bool)   # drop grasps whose approach points back at the robot
            g, gaps = g[keep], gaps[keep]
            if len(avoid) and len(g):   # not the same grasp again
                tcp = g[:, :3, 3] + ikpick.grip.G["tcp_in_base"][0] * g[:, :3, 2]
                far = np.linalg.norm(tcp[:, None] - turn(avoid)[None], axis=2).min(1) > 0.03
                g, gaps = g[far], gaps[far]
            g_p = np.einsum("ij,njk->nik", Ry.T, g) if len(g) else g   # the same grasps in the pelvis frame (records, viewer)
            pc_t = turn(pc)
            log = {"target": ti, "yaw": yaw, "gen": gstats, "n_raw": n_raw, "n_toward_robot_dropped": int(n_raw - len(g)),"center": np.median(pc, 0).round(3).tolist(), "graspgenx_s": round(time.time() - t, 2)}
            if A:
                write_grasps(A, g_p, gaps)
                ikpick.ON_IK = lambda: write_ik(A, g, q0)
            if a.dump:
                np.savez(out / f"dump_{key}_{ti}.npz", g=g, gaps=gaps, pc=pc_t, world=json.dumps(world_t), yaw=yaw, q0=q0, joints=json.dumps({k: float(v) for k, v in joints.items()}))
            if len(g):
                ev("ik", target=ti, grasps=int(len(g)), yaw=yaw)
                pick = ikpick.pick(Bik, q0, g, pc_t, world_t, planner=planner, log=log, soft=direct, turn_deg=a.waist_deg - yaw, ranked=shape)
            else:
                log["n_grasps"] = 0
            place = carry = None
            place_clear, item_h = a.place_clear, CHECK_ITEM_H
            if pick is not None:   # how far this item reaches below the fingertips at this grasp: checked with that, and placed that much higher
                hang = PT.hang_below(pc_t, np.array(g[pick["grasp"]], float), key)
                place_clear = PT.clearances(hang)[1]
                item_h = hang + PT.TIP_X - PT.TCP_X   # below the TCP
                log["hang"] = {"m": round(hang, 3), "place_clear": round(place_clear, 3)}
            if pick is not None:   # the top of the lift -> the check pose
                carry, why = plan_check(Bik, pick["lift"][0][-1], chk, world_t, item_h)
                log["check_pose"] = {"ok": carry is not None, **({"why": why} if why else
                                     {"steps": len(carry), "jump": round(float(np.abs(carry[-1] - carry[0]).max()), 2)})}
                if carry is None:   # the grasp cannot be checked: try the next item / yaw
                    pick = None
            if pick is not None and a.place.strip():
                t_pl = time.time()
                p_xyz = [float(v) for v in a.place.split(",")]
                q_chk = carry[-1]
                pay = hanging(Bik.tcp(q_chk[None]), item_h)

                def turn_bad(y):   # the waist from the reach yaw to the place yaw y with the arm at the check pose
                    if float(pay[:, 2].min()) - 0.04 < p_xyz[2] + PT.PLACE_OVER:
                        return f"turn: the item hangs less than {PT.PLACE_OVER:g} m over the box rim"
                    tc = ikpick.turn_clear(Bik, q_chk, world_t, y - yaw, pay)
                    return (None if tc["arm_ok"] and tc["item_ok"] else
                            f"turn: the {'arm' if not tc['arm_ok'] else 'item'} touches the basket at "
                            f"{tc['arm_stop_deg'] if not tc['arm_ok'] else tc['item_stop_deg']:+.0f} deg")
                qw_now = [joints[k] for k in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")]
                place = plan_place(Bik, q_chk, chk["G"][:3, :3], p_xyz, yaw, basket, [float(v) for v in a.place_up.split(",")], place_clear,
                                   qw=qw_now, turn_bad=turn_bad)
                if place["path"] is None and place_clear > a.place_clear:   # the arm does not reach that high over the box: as high as before
                    place = plan_place(Bik, q_chk, chk["G"][:3, :3], p_xyz, yaw, basket, [float(v) for v in a.place_up.split(",")], a.place_clear,
                                       qw=qw_now, turn_bad=turn_bad)
                Bik.set_world(world_t)
                log["place"] = {k: v for k, v in place.items() if k not in ("path", "q_via", "q_drop", "alt_off", "alt_via", "alt_drop")} | \
                    {"s": round(time.time() - t_pl, 2), "ok": place["path"] is not None}
                if place["path"] is None:   # a pick that cannot be put in the box is no use: try the next item / yaw
                    pick = None
            res["tries"].append(log)
            if best is None or log.get("ik_both", 0) > best["n"]:   # what the attempt folder shows if nothing plans: the instance with most IK-solvable grasps
                best = {"n": log.get("ik_both", 0), "it": it, "pc": pc, "rest": rest, "g": g_p, "gaps": gaps, "last": dict(ikpick.LAST)}
            if a.stance and len(g):
                def make_ik(p):
                    return ikpick.BatchIK({**joints, "waist_pitch_joint": p}, ignore_right=bool(a.start_pose))
                rows = ikpick.stance_search(make_ik, [float(v) for v in a.pitches.split(",")], g, pc, world,
                                            dxs=[float(v) for v in a.dxs.split(",")], dys=[float(v) for v in a.dys.split(",")])
                with open(out / f"stance_{key}_{ti}.jsonl", "w") as fo:
                    for r in rows:
                        fo.write(json.dumps(r) + "\n")
                best = max(rows, key=lambda r: r["ik_both"])
                res["stance_best"] = best
                res["stance_here"] = [r for r in rows if r["dx"] == 0 and r["dy"] == 0]
            if pick is not None:
                if A:
                    write_plan(A, pick, q0)
                G = g_p[pick["grasp"]]
                res["plan"] = {"mode": pick["mode"], "reach_yaw_deg": yaw, "target": ti, "grasp_xyz": G[:3, 3].round(3).tolist(), "approach_down": round(float(-G[2, 2]), 2),
                               "closing_vertical": round(float(abs(G[2, 0])), 2), "gap_m": round(float(gaps[pick["grasp"]]), 3),
                               **{k: {"steps": len(pick[k][0]), "sec": round(len(pick[k][0]) * pick[k][1], 2)} for k in ("approach", "reach", "lift")}}
                np.savez(out / f"ikplan_{key}.npz", **{k: pick[k][0] for k in ("approach", "reach", "lift", "retreat") if k in pick}, dt=pick["approach"][1],
                         grasp=G, gap=gaps[pick["grasp"]], start=q0, waist=np.asarray(qw, float),
                         lift_marks=pick.get("lift_marks", np.zeros((0, 2))), turn=json.dumps(pick.get("turn")),
                         reach_yaw=np.radians(yaw), pre_turn=json.dumps(pre_turn[yaw]), turn_init=json.dumps(turn_init),
                         carry=carry, check_q=carry[-1],   # the top of the lift -> the check pose; the check pose
                         place=place["path"] if place else np.zeros((0, 7)), place_yaw=np.radians(place["yaw_deg"]) if place else 0.0,
                         place_via=int(place["i_via"]) if place else -1,
                         place_alt_off=place["alt_off"] if place else np.zeros((0, 2)), place_alt_via=place["alt_via"] if place else np.zeros((0, 7)),
                         place_alt_drop=place["alt_drop"] if place else np.zeros((0, 7)),   # the place for a moved box (exec_pick's box check)
                         place_xyz=np.array([float(v) for v in a.place.split(",")]) if place else np.zeros(0), item=key,
                         rim=float(basket["rim"]) if basket else np.nan,
                         item_box=np.r_[(np.percentile(it["pc"], 95, 0) + np.percentile(it["pc"], 5, 0)) / 2,
                                        np.percentile(it["pc"], 95, 0) - np.percentile(it["pc"], 5, 0)],   # centre, size [m]: drawn by sim.py
                         world=json.dumps(world))   # basket walls and the block under it, waist as at the frame: drawn by sim.py
                Gt = G[:3, 3] + ikpick.grip.G["tcp_in_base"][0] * G[:3, 2]
                res["plan"].update(tcp_xyz=Gt.round(3).tolist(), lift_m=log.get("lift_m"), turn=pick.get("turn"), turn_init=turn_init,
                                   check_pose=log.get("check_pose"),
                                   place=({k: v for k, v in place.items() if k not in ("path", "tried", "q_via", "q_drop", "alt_off", "alt_via", "alt_drop")} |
                                          {"steps": len(place["path"])}) if place else None,
                                   )
                g = g_p
                YAW_MEM["yaw"] = yaw
                break
        res["result"] = "planned" if pick is not None else ("item not seen" if not targets else "no plan")
        if A and not targets:
            A.fail("sam3", f"{key} not seen")
            res["attempt_dir"] = str(A.dir)
        if A and targets:
            if pick is None and best is not None:
                it, pc, rest, g, gaps = (best[k] for k in ("it", "pc", "rest", "g", "gaps"))
                ikpick.LAST.clear(); ikpick.LAST.update(best["last"])
            res["shown_target"] = next(i for i, x in enumerate(targets) if x["mask"] is it["mask"])
            record(A, key, res, found, it, pc, rest, g, gaps, pick, q0, basket)
        res["time"]["total_s"] = round(time.time() - t_run, 2)
        (out / f"ik_{key}.json").write_text(json.dumps(res, indent=1, default=float))
        results.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "time"}, default=float), flush=True)
    return results


if __name__ == "__main__":
    main()
