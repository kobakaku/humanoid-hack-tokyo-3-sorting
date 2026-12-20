"""IK-first pick of one named product (LEFT arm). Sends nothing to the robot.

  python ik_pick.py --item ポテトチップス [--frame f.npz] [--basket x,y,floor] [--stance]

Per item: SAM3 -> target masks -> GraspGenX -> batch IK on every grasp (pre-grasp 10 cm back + grasp)
-> joint lines start -> pre-grasp -> grasp -> lift, checked against basket/table boxes; cuRobo only as fallback.
--stance: also count IK-solvable grasps if the robot stepped dx/dy or leaned the waist (0, 0.2, 0.35, 0.5).
Output: out/ik_<item>.json, out/ikplan_<item>.npz, out/stance_<item>.jsonl
"""
import argparse, json, sys, time
from pathlib import Path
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
PLACE_YAWS = tuple(float(v) for v in range(-135, 31, 15))   # waist yaws tried for the place [deg, relative to now]; clockwise first: the boxes stand to the right


CARRY_XY = (0.30, 0.15)   # torso frame: in front of the left shoulder, where the arm reaches highest


def plan_carry(B, q_lift, R_root, rim, need, world):
    """Raise the held item before the waist turns: from the lifted pose to a pose with the fingertips `need` above the
    basket rim, pulled toward the body if needed. The gripper may tilt toward straight down on the way. -> dict
    {"path" [N,7] (starts at q_lift), "R" (root rotation at the end), "tcp_z", "added"}; path None if nothing solves."""
    from core import ikpick
    grip = ikpick.grip
    L = float(grip.G["tcp_in_base"][0])
    q_lift = np.asarray(q_lift, float)
    tcp0 = B.tcp(q_lift[None])[0]
    z_t = rim + need
    if tcp0[2] >= z_t - 1e-3:
        return {"path": q_lift[None], "R": R_root, "tcp_z": float(tcp0[2]), "added": 0.0}
    x_c = R_root[:, 0] - R_root[2, 0] * np.array([0, 0, 1.0])
    x_c = x_c / max(np.linalg.norm(x_c), 1e-6)
    Rs = [R_root]
    for tilt in (0.0, 20.0, 40.0):   # approach straight down, or leaning away from the body, closing axis kept horizontal
        t = np.radians(tilt)
        z = np.array([np.sin(t), 0.0, -np.cos(t)])
        x = x_c - (x_c @ z) * z
        x = x / max(np.linalg.norm(x), 1e-6)
        Rs.append(np.column_stack([x, np.cross(z, x), z]))
    poses, meta = [], []
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        xy = (1 - f) * tcp0[:2] + f * np.array(CARRY_XY)
        for dz in (0.0, 0.04):
            for k, R in enumerate(Rs):
                G = np.eye(4); G[:3, :3] = R; G[:3, 3] = np.array([xy[0], xy[1], z_t + dz]) - L * R[:, 2]
                poses.append(grip.to_wrist(G)); meta.append((f, dz, k, R))
    B.set_world({})
    ok, q = B.solve_all(poses)
    B.set_world(world)
    best = None
    for i, (f, dz, k, R) in enumerate(meta):
        for s in np.nonzero(ok[i])[0]:
            jump = float(np.abs(q[i, s] - q_lift).max())
            if jump > 2.0 or (best is not None and jump + 0.3 * f >= best[0]):
                continue
            path = ikpick._line(q_lift, q[i, s])
            if ikpick._hits(B.spheres(path), world):
                continue
            best = (jump + 0.3 * f, path, R, f)
    if best is None:
        return {"path": None, "tcp_z": float(tcp0[2]), "added": 0.0}
    z1 = float(B.tcp(best[1][-1:])[0][2])
    return {"path": best[1], "R": best[2], "tcp_z": z1, "added": round(z1 - float(tcp0[2]), 3), "pull": best[3], "jump": round(float(np.abs(best[1][-1] - q_lift).max()), 2)}


def plan_place(B, q_lift, R_root, p, yaw_r, basket, ups, clear=0.20):
    """The held item from the lifted pose to above p [3] (pelvis frame, waist as now) -> dict or None.
    The waist turns to a place yaw first (arm held at the lifted pose), then the arm moves: level to above the point, then
    down to it. The gripper keeps its orientation from the lift (in the torso frame). One IK batch for all yaws.
    Returned path [N,7] is valid with the waist at yaw_deg; it is checked against the basket turned for that yaw."""
    from core import ikpick
    grip = ikpick.grip
    L = float(grip.G["tcp_in_base"][0])
    z_lift = float(B.tcp(np.asarray(q_lift, float)[None])[0][2])
    poses, meta = [], []
    for y in PLACE_YAWS:
        pt = tra.rotation_matrix(-np.radians(y), [0, 0, 1])[:3, :3] @ np.asarray(p, float)
        for kind, z in [("via", max(z_lift, pt[2] + clear, pt[2] + max(ups)))] + [(u, pt[2] + u) for u in ups]:
            G = np.eye(4); G[:3, :3] = R_root
            G[:3, 3] = np.array([pt[0], pt[1], z]) - L * R_root[:, 2]
            poses.append(grip.to_wrist(G)); meta.append((y, kind))
    B.set_world({})
    ok, q = B.solve_all(poses)
    best, tried = None, {}
    for y in PLACE_YAWS:
        idx = {k: i for i, (yy, k) in enumerate(meta) if yy == y}
        iv = idx["via"]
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
        i_via = len(ikpick._line(q_lift, q_via)) - 1   # above the point, before going down: exec_pick checks the grasp here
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
                    "tcp_xyz": [float(p[0]), float(p[1]), float(p[2] + up)]}
    if best is not None:
        best["tried"] = {str(k): v for k, v in tried.items()}
        return best
    return {"path": None, "tried": {str(k): v for k, v in tried.items()}}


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
    ap.add_argument("--carry-clear", type=float, default=0.23, help="before the waist turns, the fingertips go at least this high above the basket rim [m] "
                    "(the item hangs about 0.15 m below them); 0 = keep the lift's end")
    ap.add_argument("--place-up", default="0.12,0.06", help="release height: the fingertips stop this far above --place [m]; the first that solves is used")
    ap.add_argument("--place-clear", type=float, default=0.20, help="the move over to the box is made with the fingertips at least this high above "
                    "--place [m], so the item hanging below them clears the rim; then straight down to the release height")
    ap.add_argument("--yaw-first", type=float, default=None, help="try this reach yaw [deg] first for every item (the last plan's plan.reach_yaw_deg). "
                    "Without it the last successful reach yaw of this process is used (the resident plan server keeps it)")
    ap.add_argument("--plan-budget", type=float, default=45.0, help="stop trying (item, waist yaw) pairs after this many seconds")
    ap.add_argument("--max-targets", type=int, default=3)
    ap.add_argument("--check-shift-items", default="chips", help="items (comma separated keys) whose lift check pose is moved "
                    "sideways into the head camera's view when it is out of it; the others are judged by the fingers")
    ap.add_argument("--check-at-m", type=float, default=0.15, help="the lift height of the grasp check (as exec_pick --check-at-m) [m]")
    ap.add_argument("--check-above", type=float, default=0.04, help="the grasp check ignores points lower than this above the rim "
                    "(as exec_pick --check-above) [m]")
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
        res["look_renamed"] = PT.name_by_look(rgb, obs, found, segment.points, basket)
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
        # the left arm's side first (items right of y = -0.08 m gave 0 IK on the real basket), then the ones the arm most likely reaches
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
                g, gaps, sinfo = shape_grasp.shape_grasps(turn(pc), turn(nb), basket_t, n_max=96, hint={"chips": "bag", "pringles": "cylinder", "caramel": "box"}.get(key))   # in the turned frame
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
                view = None
                if basket and key in [x.strip() for x in a.check_shift_items.split(",") if x.strip()]:
                    # the arm and the head camera both turn with the torso: in this (turned) frame the camera is where it is at the frame's waist
                    from real.hand_view import view as hand_view
                    view = lambda q7: hand_view(q7, qw, K, min_z=float(basket["rim"]) + a.check_above, shape=depth.shape)[0]
                pick = ikpick.pick(Bik, q0, g, pc_t, world_t, planner=planner, log=log, soft=direct, turn_deg=a.waist_deg - yaw, ranked=shape,
                                   view=view, check_m=a.check_at_m)
            else:
                log["n_grasps"] = 0
            place = carry = None
            carry_clear, place_clear = a.carry_clear, a.place_clear
            if pick is not None:   # how far this item reaches below the fingertips at this grasp: carry and place that much higher
                hang = PT.hang_below(pc_t, np.array(g[pick["grasp"]], float), key)
                carry_clear, place_clear = PT.clearances(hang)
                log["hang"] = {"m": round(hang, 3), "carry_clear": round(carry_clear, 3), "place_clear": round(place_clear, 3)}
            if pick is not None and basket and a.carry_clear > 0:
                carry = plan_carry(Bik, pick["lift"][0][-1], np.array(g[pick["grasp"]][:3, :3], float), float(basket["rim"]), carry_clear, world_t)
                log["carry"] = {k: v for k, v in carry.items() if k not in ("path", "R")} | {"ok": carry["path"] is not None,
                                                                                         "above_rim": round(carry["tcp_z"] - float(basket["rim"]), 3)}
                if carry["path"] is None:   # cannot raise it enough: keep the lift's end (the margin is in the log)
                    carry = None
            q_carry = carry["path"][-1] if carry else pick["lift"][0][-1] if pick is not None else None
            R_carry = carry["R"] if carry else np.array(g[pick["grasp"]][:3, :3], float) if pick is not None else None
            if pick is not None and a.place.strip():
                t_pl = time.time()
                place = plan_place(Bik, q_carry, R_carry, [float(v) for v in a.place.split(",")], yaw,
                                   basket, [float(v) for v in a.place_up.split(",")], place_clear)
                if place["path"] is None and place_clear > a.place_clear:   # the arm does not reach that high over the box: as high as before
                    place = plan_place(Bik, q_carry, R_carry, [float(v) for v in a.place.split(",")], yaw,
                                       basket, [float(v) for v in a.place_up.split(",")], a.place_clear)
                Bik.set_world(world_t)
                log["place"] = {k: v for k, v in place.items() if k != "path"} | {"s": round(time.time() - t_pl, 2), "ok": place["path"] is not None}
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
                         carry=carry["path"] if carry else np.zeros((0, 7)),
                         place=place["path"] if place else np.zeros((0, 7)), place_yaw=np.radians(place["yaw_deg"]) if place else 0.0,
                         place_via=int(place["i_via"]) if place else -1, check_shift=float(pick.get("check_shift_m", 0.0)),
                         check_i=int(pick.get("check_i", -1)),   # lift index of the grasp check pause (-1: exec_pick --check-at-m decides)
                         place_xyz=np.array([float(v) for v in a.place.split(",")]) if place else np.zeros(0), item=key,
                         rim=float(basket["rim"]) if basket else np.nan,
                         item_box=np.r_[(np.percentile(it["pc"], 95, 0) + np.percentile(it["pc"], 5, 0)) / 2,
                                        np.percentile(it["pc"], 95, 0) - np.percentile(it["pc"], 5, 0)],   # centre, size [m]: drawn by sim.py
                         world=json.dumps(world))   # basket walls and the block under it, waist as at the frame: drawn by sim.py
                Gt = G[:3, 3] + ikpick.grip.G["tcp_in_base"][0] * G[:3, 2]
                res["plan"].update(tcp_xyz=Gt.round(3).tolist(), lift_m=log.get("lift_m"), turn=pick.get("turn"), turn_init=turn_init,
                                   check_view=log.get("check_view"), check_shift_m=pick.get("check_shift_m", 0.0),
                                   place=({k: v for k, v in place.items() if k not in ("path", "tried")} | {"steps": len(place["path"])}) if place else None,
                                   carry=log.get("carry"))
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
