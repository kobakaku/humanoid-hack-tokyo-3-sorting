"""IK-first pick for the LEFT arm: every GraspGenX grasp is checked by batch IK (pre-grasp and grasp), and the arm moves
by joint interpolation: start -> pre-grasp, straight in along the approach, close, lift. cuRobo trajectory optimization
(plan.plan_pick_fast) is only the fallback when the interpolated move would hit the basket or the table.

Also stance_search(): how many grasps become IK-solvable if the robot steps (dx, dy) or leans the waist.
"""
import time

import numpy as np
import torch
import trimesh.transformations as tra

from core import gripper as grip
from core import plan

PRE_BACK = 0.10       # pre-grasp: this far back along the approach [m]
LIFT = plan.LIFT        # the lift must reach at least this [m], else the grasp is dropped
# lift straight up in steps, as high as the arm reaches without touching the basket (8 cm leaves a bag
# inside the 25 cm deep basket). Each step is an IK solution on the same arm branch, so the hand rises about vertically.
LIFT_STEPS = tuple(round(0.04 * k, 2) for k in range(1, 13))   # 0.04 ... 0.48 m
CARRY_XY = (0.30, 0.15)   # where the hand is pulled to when straight up runs out of reach: in front of the left shoulder (torso frame)
PULL_PER_STEP = 0.07      # horizontal move toward CARRY_XY per 4 cm of height in that second part of the lift
LIFT_STEP_JUMP = 0.7    # rad, largest joint change allowed over one 4 cm step
CHECK_TO_Y = 0.10         # the check pose is moved toward this TCP y (torso frame): the middle of the head camera's image
CHECK_IN_IMAGE = 0.7      # ... until this share of the checked volume is inside the image (hand_check needs 0.6)
CHECK_COLUMN = 0.07       # the check pauses at a lift mark with this much column above min_z (the rim + a margin): the fingertips
                          # about 0.12 above the rim (hand_check needs 0.06 to call an empty hand empty)
LIFT_WANT = 0.40        # a plan that lifts this high, with a check the head camera can judge, is taken at once; else up to 3
                        # candidates are compared
MAX_JUMP = 1.2        # pre-grasp -> grasp: no joint moves more than this [rad]. Measured on the real basket: with the arm
                      # stretched, the 10 cm pre-grasp move takes 0.93-1.0 rad on the closest IK branch (0.6-0.7 for 6 cm)
SPEED, DT = 0.6, 0.025  # interpolation: max joint speed [rad/s], step [s]
PICK_BUDGET = 12.0      # one item's grasps are tried for at most this long [s]; then the next item gets its turn
MAX_GRASPS = 128     # GraspGenX's best ones; one IK batch each for pre-grasp and grasp
CLEAR = 0.005         # sphere-to-box clearance for the interpolated moves [m]


class BatchIK:
    """cuRobo IK for up to `batch` wrist targets at once, left arm only, other joints locked at `joints`."""

    def __init__(self, joints: dict, batch=128, num_seeds=8, ignore_right=False):   # 128 poses x 8 seeds: 0.87 s on Spark; 16 seeds doubles it, same successes
        """ignore_right: drop the right arm's collision spheres. With the init pose's right arm (shoulder pitch 1.19, elbow -0.82)
        cuRobo's spheres overlap the body, so every left-arm IK fails; the right arm then hangs back, away from the basket."""
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        robot = plan.robot_cfg()
        kin = robot["kinematics"]
        if ignore_right:   # keep the links (the joints are locked there) but disable their spheres (negative radius)
            drop = lambda n: n.startswith(("right_shoulder", "right_elbow", "right_wrist", "right_dex1", "right_hand"))
            for k, v in kin["collision_spheres"].items():
                if drop(k) and isinstance(v, list):
                    kin["collision_spheres"][k] = [{"center": sp["center"], "radius": -1.0} for sp in v]
        # The legs and the pelvis never move here and the basket stands against them (thigh sphere 6 mm from the block under
        # the basket): with the world turned for a waist yaw they gave false hits, so their spheres are off.
        legs = lambda n: n == "pelvis" or n.startswith("pelvis_") or any(w in n for w in ("_hip_", "_knee_", "_ankle_"))
        for k, v in kin["collision_spheres"].items():
            if legs(k) and isinstance(v, list):
                kin["collision_spheres"][k] = [{"center": sp["center"], "radius": -1.0} for sp in v]
        names = kin["cspace"]["joint_names"]
        default = dict(zip(names, kin["cspace"]["default_joint_position"]))
        default.update({k: float(v) for k, v in joints.items() if k in default and "dex1" not in k})
        default.update({n: 0.0 for n in names if n.startswith("base_j_")})
        kin["lock_joints"] = {n: float(default[n]) for n in names if n not in plan.ARM}
        self.batch = batch
        self.world = {"floor": {"dims": [0.01, 0.01, 0.01], "pose": [5, 5, -5, 1, 0, 0, 0]}}
        cfg = InverseKinematicsCfg.create(robot=robot, scene_model={"cuboid": self.world}, collision_cache={"cuboid": 20},
                                          num_seeds=num_seeds, max_batch_size=batch)
        self.ik = InverseKinematics(cfg)
        assert list(self.ik.joint_names) == plan.ARM, self.ik.joint_names

    def set_world(self, cuboids: dict):
        from curobo._src.geom.types import SceneCfg
        self.world = dict(cuboids) or {"floor": {"dims": [0.01, 0.01, 0.01], "pose": [5, 5, -5, 1, 0, 0, 0]}}
        self.ik.update_world(SceneCfg.create({"cuboid": self.world}))

    def solve_all(self, T_wrists, seeds=6):
        """-> ok [N,seeds] bool, q [N,seeds,7]: cuRobo's best `seeds` solutions per target (different arm branches)."""
        from curobo._src.types.tool_pose import GoalToolPose
        N = len(T_wrists)
        ok, Q = np.zeros((N, seeds), bool), np.zeros((N, seeds, len(plan.ARM)))
        for s in range(0, N, self.batch):
            T = [W @ grip.T_WRIST_TCP for W in T_wrists[s:s + self.batch]]
            n = len(T)
            T = T + [T[0]] * (self.batch - n)
            pos = torch.tensor(np.stack([t[:3, 3] for t in T]), device="cuda", dtype=torch.float32).reshape(self.batch, 1, 1, 1, 3)
            quat = torch.tensor(np.stack([tra.quaternion_from_matrix(t) for t in T]), device="cuda", dtype=torch.float32).reshape(self.batch, 1, 1, 1, 4)
            r = self.ik.solve_pose(GoalToolPose(tool_frames=[plan.TOOL], position=pos, quaternion=quat), return_seeds=seeds)
            ok[s:s + n] = r.success.reshape(self.batch, seeds)[:n].cpu().numpy()
            Q[s:s + n] = r.solution.reshape(self.batch, seeds, len(plan.ARM))[:n].cpu().numpy()
        return ok, Q

    def solve(self, T_wrists):
        """-> ok [N] bool, q [N,7]."""
        from curobo._src.types.tool_pose import GoalToolPose
        N = len(T_wrists)
        ok, Q = np.zeros(N, bool), np.zeros((N, len(plan.ARM)))
        for s in range(0, N, self.batch):
            T = [W @ grip.T_WRIST_TCP for W in T_wrists[s:s + self.batch]]
            n = len(T)
            T = T + [T[0]] * (self.batch - n)        # fixed batch size: one CUDA graph
            pos = torch.tensor(np.stack([t[:3, 3] for t in T]), device="cuda", dtype=torch.float32).reshape(self.batch, 1, 1, 1, 3)
            quat = torch.tensor(np.stack([tra.quaternion_from_matrix(t) for t in T]), device="cuda", dtype=torch.float32).reshape(self.batch, 1, 1, 1, 4)
            r = self.ik.solve_pose(GoalToolPose(tool_frames=[plan.TOOL], position=pos, quaternion=quat), return_seeds=1)
            ok[s:s + n] = r.success.reshape(self.batch, -1)[:n, 0].cpu().numpy()
            Q[s:s + n] = r.solution.reshape(self.batch, -1, len(plan.ARM))[:n, 0].cpu().numpy()
        return ok, Q

    def spheres(self, Q):
        """Robot collision spheres [len(Q), S, 4] for left-arm configurations Q."""
        from curobo.types import JointState
        js = JointState.from_position(torch.tensor(np.asarray(Q, np.float32), device="cuda"), joint_names=plan.ARM)
        return self.ik.compute_kinematics(js).robot_spheres.reshape(len(Q), -1, 4).cpu().numpy()

    def tcp(self, Q):
        from curobo.types import JointState
        js = JointState.from_position(torch.tensor(np.asarray(Q, np.float32), device="cuda"), joint_names=plan.ARM)
        return self.ik.compute_kinematics(js).tool_poses.get_link_pose(plan.TOOL).position.reshape(len(Q), 3).cpu().numpy()


VIA_UP = (0.08, 0.15, 0.22)   # heights [m] above the pre-grasp tried as a via point when the direct line hits
LAST = {}
ON_IK = lambda: None   # set by ik_pick.py: write the IK results as soon as they exist
EVENT = lambda stage, **info: None   # set by ik_pick.py to the attempt's live event hook   # the last pick(): IK filter result per grasp (for attempt logs)


def _hits(spheres, cuboids, clear=CLEAR):
    """Number of (config, sphere) pairs that touch any cuboid. spheres [K,S,4]."""
    sp = spheres.reshape(-1, 4)
    sp = sp[sp[:, 3] > 0]
    n = 0
    for c in cuboids.values():
        x, y, z, qw, qx, qy, qz = c["pose"]
        R = tra.quaternion_matrix([qw, qx, qy, qz])[:3, :3]
        local = (sp[:, :3] - [x, y, z]) @ R
        d = np.maximum(np.abs(local) - np.array(c["dims"]) / 2, 0)
        n += int((np.linalg.norm(d, axis=1) < sp[:, 3] + clear).sum())
    return n


def turn_clear(B, q, world, deg, payload=None, step=5.0):
    """Waist yaw 0 -> deg (negative = clockwise seen from above) with the arm held in q [7]: does the arm stay clear of the
    world? The waist yaw axis is the pelvis z axis (URDF waist_yaw_joint: origin 0 0 0, axis 0 0 1), so the world is
    turned the other way instead. payload [P,4]: spheres (x, y, z, r) of the item hanging in the hand, checked separately.
    -> {"deg", "arm_ok", "arm_stop_deg", "item_ok", "item_stop_deg"}"""
    sp = B.spheres(np.asarray(q, float)[None])
    out = {"deg": float(deg), "arm_ok": True, "arm_stop_deg": None, "item_ok": True, "item_stop_deg": None}
    if abs(deg) < 1e-6:
        return out
    for d in np.sign(deg) * np.arange(step, abs(deg) + 1e-6, step):
        Rq = tra.quaternion_about_axis(-np.radians(d), [0, 0, 1])
        R = tra.quaternion_matrix(Rq)[:3, :3]
        w2 = {}
        for k, c in world.items():
            x, y, z, qw, qx, qy, qz = c["pose"]
            w2[k] = {"pose": [*(R @ np.array([x, y, z])), *tra.quaternion_multiply(Rq, [qw, qx, qy, qz])], "dims": c["dims"]}
        if out["arm_ok"] and _hits(sp, w2):
            out["arm_ok"], out["arm_stop_deg"] = False, float(d)
        if payload is not None and out["item_ok"] and _hits(np.asarray(payload, float)[None], w2, clear=0.0):
            out["item_ok"], out["item_stop_deg"] = False, float(d)
    return out


def _line(q0, q1):
    k = max(2, int(np.ceil(np.abs(q1 - q0).max() / SPEED / DT)))
    return q0 + (q1 - q0) * np.linspace(0, 1, k + 1)[:, None]


def ik_filter(B, grasps, item_box=None, world=None):
    """Per grasp: pre-grasp IK (with the item as an obstacle) and grasp IK (without), and a small joint step between them.
    -> dict with ok masks and joint solutions."""
    world = world or {}
    pre = [grip.to_wrist(g, back=PRE_BACK) for g in grasps]
    at = [grip.to_wrist(g) for g in grasps]
    B.set_world(world)
    oka, qa = B.solve_all(at)
    if not oka.any():   # nothing reaches the grasp itself: skip the pre-grasp solve (half the time)
        z = np.zeros(len(grasps), bool)
        return {"ok_pre": z, "ok_at": z, "ok": z, "q_pre": qa[:, 0], "q_at": qa[:, 0], "jump": np.full(len(grasps), np.inf)}
    B.set_world({**world, **({"item": item_box} if item_box else {})})
    okp, qp = B.solve_all(pre)
    B.set_world(world)
    # IK gives several arm branches per target; take the pre-grasp / grasp pair that is closest in joint space
    # (taking the best of each on its own often paired two different branches: a 1.4 rad jump over 10 cm)
    d = np.abs(qp[:, :, None, :] - qa[:, None, :, :]).max(-1)            # [N,S,S]
    d = np.where(okp[:, :, None] & oka[:, None, :], d, np.inf)
    k = d.reshape(len(d), -1).argmin(1)
    ip, ia = np.unravel_index(k, d.shape[1:])
    n = np.arange(len(d))
    ok_pre, ok_at = okp.any(1), oka.any(1)
    q_pre = np.where(ok_pre[:, None], qp[n, np.where(np.isfinite(d[n, ip, ia]), ip, okp.argmax(1))], qp[:, 0])
    q_at = np.where(ok_at[:, None], qa[n, np.where(np.isfinite(d[n, ip, ia]), ia, oka.argmax(1))], qa[:, 0])
    jump = np.abs(q_at - q_pre).max(1)
    return {"ok_pre": ok_pre, "ok_at": ok_at, "ok": ok_pre & ok_at & (jump < MAX_JUMP), "q_pre": q_pre, "q_at": q_at, "jump": jump}


def check_shift(B, grasp, q_c, up_c, world, view, item_h=0.15, to_y=CHECK_TO_Y, step=0.02):
    """The grasp check pose q_c (TCP lifted up_c above the grasp) is partly outside the head camera's image: a short sideways
    move at that height, TCP toward y = to_y (the image centre), in 2 cm steps on the same arm branch (as the lift), up to
    the first step that is in view (view(q)["visible"] and CHECK_IN_IMAGE inside the image), with the arm and the item
    hanging under it (item_h, as turn_clear) clear of the world.
    -> {"seg": joint path [N,7], "off": TCP xy shift [2]} or {"why": ...}"""
    root = np.array(grasp, float)
    tcp = root[:3, 3] + grip.G["tcp_in_base"][0] * root[:3, 2] + [0, 0, up_c]
    dy = to_y - tcp[1]
    if abs(dy) < step:
        return {"why": f"TCP y {tcp[1]:.2f} is already at the image centre"}
    dds = np.sign(dy) * np.arange(step, abs(dy) + 1e-6, step)
    Ts = []
    for dd in dds:
        T = grip.to_wrist(grasp); T[2, 3] += up_c; T[1, 3] += dd
        Ts.append(T)
    ok, qs = B.solve_all(Ts)
    q_prev, parts = np.asarray(q_c, float), [np.asarray(q_c, float)[None]]
    for k, dd in enumerate(dds):
        ju = np.where(ok[k], np.abs(qs[k] - q_prev).max(1), np.inf)
        if not np.isfinite(ju.min()) or ju.min() > LIFT_STEP_JUMP:
            return {"why": f"{'no IK' if not ok[k].any() else 'joint jump'} at {abs(dd):.2f} m (not in view before)"}
        seg = _line(q_prev, qs[k][ju.argmin()])
        if _hits(B.spheres(seg), world):
            return {"why": f"the arm touches the basket at {abs(dd):.2f} m (not in view before)"}
        P = B.tcp(seg)
        payload = np.array([[[p[0], p[1], p[2] - h, 0.04] for h in np.arange(0.0, item_h + 1e-6, 0.04)] for p in P])
        if _hits(payload, world, clear=0.0):
            return {"why": f"the item touches the basket at {abs(dd):.2f} m (not in view before)"}
        parts.append(seg[1:]); q_prev = seg[-1]
        v = view(q_prev)
        if v.get("visible") and (v.get("in_image") or 0) >= CHECK_IN_IMAGE:
            return {"seg": np.concatenate(parts), "off": np.array([0.0, dd]), "in_image": v.get("in_image")}
    return {"why": f"not in view after {abs(dds[-1]):.2f} m"}


def pick(B, q_start, grasps, item_pc, world, planner=None, log=None, soft=False, turn_deg=0.0, item_h=0.15, ranked=False,
         view=None, check_m=0.0):
    """IK-first pick. Returns {"grasp", "approach", "reach", "lift", "mode"} (paths are (traj [T,7], dt, 0)) or None.
    view(q) [7] -> hand_view.view() result (min_z: the basket rim + a margin): given, the grasp check pauses at the lowest
    lift mark (>= check_m above the grasp) the head camera can judge, or at one moved sideways into view (check_shift,
    "check_shift_m"); "check_ok" False: nowhere, the check is at the top of the lift, and a candidate with check_ok wins.
    mode "ik": approach is a joint line from q_start; "curobo": the line hit something, cuRobo planned the approach."""
    t0 = time.time()
    grasps = grasps[:MAX_GRASPS]
    item_box = plan.obstacle_around(item_pc)
    # soft (a bag the gripper is pressed into): the pre-grasp IK does not treat the item as an obstacle; the approach
    # line below still must not cut through it
    f = ik_filter(B, grasps, None if soft else item_box, world)
    LAST.clear(); LAST.update(f, grasps=grasps)
    ON_IK()
    EVENT("plan", ik_ok=int(np.sum(f["ok"])))
    st = {"n_grasps": len(grasps), "ik_pre": int(f["ok_pre"].sum()), "ik_grasp": int(f["ok_at"].sum()), "ik_both": int(f["ok"].sum()),
          "ik_s": round(time.time() - t0, 2)}
    cand = [i for i in range(len(grasps)) if f["ok"][i]]
    # cheapest motion first: least joint travel from the start to the pre-grasp
    cand.sort(key=lambda i: np.abs(f["q_pre"][i] - q_start).max())
    if ranked:   # the grasps come best first (shape_grasp scores): keep that order, the first one with a clear path wins
        cand.sort()
    # soft: only the basket is a no-go; the hand may brush the bag on the way to the pre-grasp
    world_item = dict(world) if soft else {**world, "item": item_box}
    n_via = 0
    tried = 0
    why = []   # per tried candidate: why its joint-line path was rejected
    st["why"] = why
    best = None   # ((check_ok, lift_m), out, st): a check the head camera can judge first, then the highest lift
    for i in cand[:20]:
        if time.time() - t0 > PICK_BUDGET:
            why.append({"stopped": f"{PICK_BUDGET:g} s spent on this item"})
            break
        tried += 1
        a = _line(q_start, f["q_pre"][i])
        h = {k: _hits(B.spheres(a), {k: v}) for k, v in world_item.items()}
        if sum(h.values()):
            # the straight joint line cuts through something: go over it instead (up first, then down onto the pre-grasp)
            a = None
            T_pre = grip.to_wrist(grasps[i], back=PRE_BACK)
            n_via += 1
            for up in (VIA_UP if n_via <= 4 else ()):   # each via costs an IK batch (2.5 s on Thor): only for the first few
                T_via = T_pre.copy(); T_via[2, 3] += up
                ok_v, q_v = B.solve([T_via])
                if not ok_v[0] or np.abs(q_v[0] - f["q_pre"][i]).max() > MAX_JUMP:
                    continue
                cand_a = np.concatenate([_line(q_start, q_v[0]), _line(q_v[0], f["q_pre"][i])[1:]])
                if not _hits(B.spheres(cand_a), world_item):
                    a = cand_a
                    st["via_up"] = up
                    break
            if a is None:
                why.append({"grasp": i, "approach hits": {k: v for k, v in h.items() if v}, "via": "none clear"})
                continue
        r = _line(f["q_pre"][i], f["q_at"][i])
        h = {k: _hits(B.spheres(r), {k: v}) for k, v in world.items()}
        if sum(h.values()):
            why.append({"grasp": i, "reach hits": {k: v for k, v in h.items() if v}})
            continue
        def rise(q_prev, parts, n_pts, marks, lift_m, ups, off):
            """Straight up through the heights ups (TCP xy shifted by off), then, if that runs out of reach, rising while
            pulled in toward CARRY_XY. Appends to parts and marks. -> (q_prev, n_pts, lift_m, stop, marks of the straight part)"""
            stop = "top"
            T_ups = []
            for up in ups:
                T_up = grip.to_wrist(grasps[i])
                T_up[2, 3] += up
                T_up[:2, 3] += off
                T_ups.append(T_up)
            oku, qu = B.solve_all(T_ups)   # all heights in one batch
            for k, up in enumerate(ups):
                ju = np.where(oku[k], np.abs(qu[k] - q_prev).max(1), np.inf)   # the solution on the same arm branch as the step below
                if not np.isfinite(ju.min()) or ju.min() > LIFT_STEP_JUMP:
                    stop = "no IK" if not oku[k].any() else "joint jump"
                    break
                seg = _line(q_prev, qu[k][ju.argmin()])
                if _hits(B.spheres(seg), world):
                    stop = "hits"
                    break
                parts.append(seg[1:]); q_prev, lift_m = qu[k][ju.argmin()], up
                n_pts += len(seg) - 1
                marks.append([up, n_pts - 1])   # the lift array's index where the hand is this high
            n_straight = len(marks)
            if LIFT - 1e-6 <= lift_m < LIFT_STEPS[-1] - 1e-6 and stop in ("no IK", "joint jump"):
                # straight up ran out of reach (far items): keep rising while pulling the hand in toward the body
                root = np.array(grasps[i], float)
                tcp_xy = root[:2, 3] + grip.G["tcp_in_base"][0] * root[:2, 2] + off
                d = np.array(CARRY_XY) - tcp_xy
                dist = float(np.linalg.norm(d))
                ups2 = [u for u in LIFT_STEPS if u > lift_m + 1e-6]
                T_in = []
                for j, up in enumerate(ups2, 1):
                    T = grip.to_wrist(grasps[i]); T[2, 3] += up
                    T[:2, 3] += off + d / max(dist, 1e-6) * min(dist, PULL_PER_STEP * j)
                    T_in.append(T)
                oki, qi = B.solve_all(T_in)
                for k, up in enumerate(ups2):
                    ju = np.where(oki[k], np.abs(qi[k] - q_prev).max(1), np.inf)
                    if not np.isfinite(ju.min()) or ju.min() > LIFT_STEP_JUMP:
                        stop = ("no IK" if not oki[k].any() else "joint jump") + " (pulled in)"
                        break
                    seg = _line(q_prev, qi[k][ju.argmin()])
                    if _hits(B.spheres(seg), world):
                        stop = "hits (pulled in)"
                        break
                    parts.append(seg[1:]); q_prev, lift_m = qi[k][ju.argmin()], up
                    n_pts += len(seg) - 1
                    marks.append([up, n_pts - 1])
                    stop = "top (pulled in)"
            return q_prev, n_pts, lift_m, stop, n_straight

        q_prev, parts, marks = f["q_at"][i], [f["q_at"][i][None]], []
        q_prev, n_pts, lift_m, stop, n_straight = rise(q_prev, parts, 1, marks, 0.0, LIFT_STEPS, np.zeros(2))
        off, check_i = np.zeros(2), -1
        st.pop("check_view", None); st.pop("check_shift_m", None)   # this candidate's own
        check_ok = view is None   # without a view nothing is judged here
        if view is not None and lift_m >= LIFT - 1e-6:
            # where the grasp check pauses, judged against the rim (view's min_z), not the grasp: the lowest lift mark (straight
            # or pulled in) with CHECK_COLUMN of column above min_z and CHECK_IN_IMAGE inside the image; else the lowest straight
            # one with the column, moved sideways into the image; else the top of the lift (check_ok False)
            l0 = np.concatenate(parts)
            col = lambda v: v["column_z"][1] - v["column_z"][0]
            vs = [view(l0[int(ix)]) for up, ix in marks]
            seen = lambda v: col(v) >= CHECK_COLUMN and (v.get("in_image") or 0) >= CHECK_IN_IMAGE and bool(v.get("visible"))
            kc = next((k for k, (up, ix) in enumerate(marks) if up >= check_m - 1e-6 and seen(vs[k])), None)
            if kc is not None:
                check_i, check_ok = int(marks[kc][1]), True
                st["check_view"] = {"up": float(marks[kc][0]), "visible": True, "in_image": vs[kc].get("in_image"), "column": round(col(vs[kc]), 3)}
            else:
                ks = next((k for k, (up, ix) in enumerate(marks[:n_straight]) if up >= check_m - 1e-6 and col(vs[k]) >= CHECK_COLUMN), None)
                if ks is not None:
                    up_c, ic = float(marks[ks][0]), int(marks[ks][1])
                    st["check_view"] = {"up": up_c, "visible": bool(vs[ks].get("visible")), "in_image": vs[ks].get("in_image"), "why": vs[ks].get("why")}
                    sh = check_shift(B, grasps[i], l0[ic], up_c, world, view, item_h)
                    st["check_view"]["shift"] = sh["why"] if sh.get("seg") is None else round(float(np.linalg.norm(sh["off"])), 3)
                    if sh.get("seg") is not None:
                        parts2, marks2 = [l0[:ic + 1], sh["seg"][1:]], [list(m) for m in marks[:ks]]
                        n2 = ic + len(sh["seg"])
                        marks2.append([up_c, n2 - 1])   # the check pause is at the shifted pose
                        r2 = rise(sh["seg"][-1], parts2, n2, marks2, up_c, tuple(u for u in LIFT_STEPS if u > up_c + 1e-6), sh["off"])
                        if r2[2] >= LIFT - 1e-6:
                            parts, marks, off, check_i, check_ok = parts2, marks2, sh["off"], n2 - 1, True
                            q_prev, n_pts, lift_m, stop, _ = r2
                            st["check_shift_m"] = round(float(np.linalg.norm(off)), 3)
                            st["check_view"]["visible"] = True
                if not check_ok:   # nowhere seen: the top of the lift (exec_pick reads an unknown there as empty)
                    check_i = int(marks[-1][1]) if marks else -1
                    best_col = max((col(v) for v in vs), default=0.0)
                    st["check_view"] = {**st.get("check_view", {}), "visible": False, "at": "top of the lift",
                                        "why": f"no lift mark with {CHECK_COLUMN} m of column above the rim and {CHECK_IN_IMAGE:.0%} in the image "
                                               f"(most column {best_col:.3f} m, most in the image {max((v.get('in_image') or 0) for v in vs):.2f})"}
        st["check_ok"] = check_ok
        if lift_m < LIFT - 1e-6:
            why.append({"grasp": i, "lift": f"{stop} at {lift_m:.2f} m"})
            continue
        q_up = [q_prev]
        l = np.concatenate(parts)
        st.update(mode="ik", tried=tried, lift_m=lift_m, lift_stop=stop, plan_s=round(time.time() - t0, 2))
        if log is not None:
            log.update(st)
        # way back with the item in the hand (exec_pick plays it on Release): from the lifted pose straight to the
        # pre-grasp, i.e. over the basket without going down again, then the approach backwards to the start. If that
        # short move would touch the basket, fall back to the executed legs backwards (known clear).
        back = _line(q_up[0], f["q_pre"][i])
        over = not _hits(B.spheres(back), world)
        ret = np.concatenate([back, a[::-1][1:]]) if over else np.concatenate([l[::-1], r[::-1][1:], a[::-1][1:]])
        st["retreat"] = "over" if over else "same way"
        if log is not None:
            log.update(st)
        out = {"grasp": i, "approach": (a, DT, 0), "reach": (r, DT, 0), "lift": (l, DT, 0), "retreat": (ret, DT, 0), "mode": "ik",
               "lift_marks": np.array(marks, float), "check_shift_m": st.get("check_shift_m", 0.0), "check_i": check_i, "check_ok": check_ok}
        if abs(turn_deg) > 1e-6:   # the waist turn after the lift (arm held at the lifted pose): clear of the basket?
            root = np.array(grasps[i], float)
            tcp = root[:3, 3] + grip.G["tcp_in_base"][0] * root[:3, 2] + [off[0], off[1], lift_m]
            payload = np.array([[tcp[0], tcp[1], tcp[2] - d, 0.04] for d in np.arange(0.0, item_h + 1e-6, 0.04)])   # the item hangs below the fingertips
            out["turn"] = turn_clear(B, q_up[0], world, turn_deg, payload)
            st["turn"] = out["turn"]
        if best is None or (check_ok, lift_m) > best[0]:   # a check the head camera can judge first, then the higher lift
            best = ((check_ok, lift_m), out, {k: v for k, v in st.items() if k != "why"})
        st["n_planned"] = st.get("n_planned", 0) + 1
        if (check_ok and lift_m >= LIFT_WANT - 1e-6) or st["n_planned"] >= 3:   # each further candidate costs an IK batch
            break
        why.append({"grasp": i, "lift": f"only {lift_m:.2f} m ({stop}); looking for a higher one" if check_ok else
                     f"{lift_m:.2f} m ({stop}), the check is not seen by the head camera; looking for another"})
    if best is not None:
        st.update(best[2]); st.update(tried=tried, plan_s=round(time.time() - t0, 2))
        if log is not None:
            log.update(st)
        return best[1]
    st.update(tried=tried)
    if planner is not None and cand:   # fallback: cuRobo plans the approach, only over the IK-solvable grasps
        pk = plan.plan_pick_fast(planner, q_start, grasps[cand], item_pc, world, log=st)
        if pk is not None:
            pk["grasp"] = cand[pk["grasp"]]
            pk["mode"] = "curobo"
            st.update(mode="curobo", plan_s=round(time.time() - t0, 2))
            if log is not None:
                log.update(st)
            return pk
    st.update(mode=None, plan_s=round(time.time() - t0, 2))
    if log is not None:
        log.update(st)
    return None


def direct_grasps(item_pc, push=0.02, tilts=(25, 35, 45, 55), azs=(0, -20, 20, -45, 45), yaws=(0, 45, 90, 135)):
    """Grasps without GraspGenX for a soft bag: press the open gripper into the bag and close (the
    grasp direction hardly matters). TCP `push` m below the bag's top at its centre; the approach leans away from the robot
    (toward +x, turned by az) by `tilt` from straight down -- measured on the real basket frame: the left arm reaches only
    those (tilt 25-65, az -45..0), never straight down. Returns grasps [N,4,4] (gripper root, z approach, x closing), gaps [N]."""
    c = np.median(item_pc, 0)
    c[2] = np.percentile(item_pc[:, 2], 90) - push
    G = []
    for tilt in tilts:
        for az in azs:
            for yw in yaws:
                t, a = np.radians(tilt), np.radians(az)
                z = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])
                x0 = np.array([np.cos(np.radians(yw)), np.sin(np.radians(yw)), 0.0])
                x = x0 - z * (x0 @ z)
                x /= np.linalg.norm(x)
                T = np.eye(4)
                T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(z, x), z
                T[:3, 3] = c - float(grip.G["tcp_in_base"][0]) * z
                G.append(T)
    return np.array(G), np.full(len(G), grip.G["gap_open"])


def shift_world(world, dx, dy):
    out = {}
    for k, c in world.items():
        p = list(c["pose"])
        p[0] -= dx
        p[1] -= dy
        out[k] = {"dims": c["dims"], "pose": p}
    return out


def stance_search(make_ik, pitches, grasps, item_pc, world, dxs=(-0.10, 0.0, 0.10), dys=(-0.08, 0.0, 0.08)):
    """IK-solvable grasps (pre-grasp and grasp) if the robot steps forward dx / left dy [m] and leans the waist to each pitch.
    make_ik(pitch) -> BatchIK. Returns rows {pitch, dx, dy, ik_both, ik_pre, ik_grasp}."""
    rows = []
    for p in pitches:
        B = make_ik(p)
        for dx in dxs:
            for dy in dys:
                g = grasps.copy()
                g[:, 0, 3] -= dx
                g[:, 1, 3] -= dy
                pc = item_pc - [dx, dy, 0]
                f = ik_filter(B, g, plan.obstacle_around(pc), shift_world(world, dx, dy))
                rows.append({"pitch": p, "dx": dx, "dy": dy, "ik_both": int(f["ok"].sum()), "ik_pre": int(f["ok_pre"].sum()),
                             "ik_grasp": int(f["ok_at"].sum()), "n": len(grasps)})
        del B
        torch.cuda.empty_cache()
    return rows
