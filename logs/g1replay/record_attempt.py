"""Record one read-only pick attempt on the real G1: head camera -> SAM3 -> GraspGenX -> per-grasp IK -> cuRobo plan.
Sends NOTHING to the robot (reads rt/lowstate and the teleimager head camera only).

Uses the pipeline code in --pipeline (default /tmp/g1grasp, owned by the grasp-plan session) without changing it:
core.segment, core.grasp, core.plan, core.gripper. The filters of GraspGenerator.grasps() are repeated here
so every raw grasp keeps its reason.

Run on Thor:
    cd /tmp/g1replay && nice -n 19 ~/humanoid-hack-tokyo-3-sorting/.venv/bin/python record_attempt.py --item can
    --frame x.npz    use a saved frame (rgb, depth, K[, q]) instead of the camera and lowstate (offline replay)
"""
import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import trimesh.transformations as tra

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attempt_log import Attempt  # noqa: E402

TEAM = Path.home() / "humanoid-hack-tokyo-3-sorting"
URDF = TEAM / "external/unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
R_LINK_OPT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])  # optical frame in d435_link
READY_LEFT = np.array([-1.9223, 2.2, -1.7693, -0.9379, 1.7453, -0.05, -0.05])  # try 018 ready pose mirrored to the left
NAMES = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
         "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
         "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
         "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


def joint_T(name, q=0.0):
    j = ET.parse(URDF).getroot().find(f"joint[@name='{name}']")
    o = j.find("origin")
    T = tra.euler_matrix(*map(float, o.get("rpy", "0 0 0").split()), "sxyz")
    T[:3, 3] = list(map(float, o.get("xyz").split()))
    ax = j.find("axis")
    if ax is not None:
        T = T @ tra.rotation_matrix(q, list(map(float, ax.get("xyz").split())))
    return T


def T_base_cam_of(q):
    T = joint_T("waist_yaw_joint", q[12]) @ joint_T("waist_roll_joint", q[13]) @ joint_T("waist_pitch_joint", q[14])
    return T @ joint_T("d435_joint") @ R_LINK_OPT


def lowstate(iface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, iface)
    got = []
    s = ChannelSubscriber("rt/lowstate", LowState_)
    s.Init(lambda m: got.append(m), 10)
    t0 = time.time()
    while not got and time.time() - t0 < 3:
        time.sleep(0.01)
    if not got:
        raise RuntimeError(f"no rt/lowstate on {iface} in 3 s")
    return np.array([got[-1].motor_state[i].q for i in range(29)])


def ik_each(planner, q0, wrist_targets, world):
    """cuRobo IK for each wrist target separately, from q0, with the given obstacles.
    Returns ok [N], pos_err [N] m, rot_err [N], q [N,7], reason [N] str."""
    import torch
    from curobo._src.types.tool_pose import GoalToolPose
    from core import gripper as grip
    from core.plan import TOOL
    planner.set_world(world)
    ik = planner.planner.ik_solver
    n = len(wrist_targets)
    ok, pe, re, qs, why = np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan), np.full((n, 7), np.nan), []
    for i, W in enumerate(wrist_targets):
        T = W @ grip.T_WRIST_TCP
        pos = torch.tensor(T[:3, 3], device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1, 3)
        quat = torch.tensor(tra.quaternion_from_matrix(T), device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1, 4)
        r = ik.solve_pose(GoalToolPose(tool_frames=[TOOL], position=pos, quaternion=quat), current_state=planner._state(q0), return_seeds=1)
        ok[i] = bool(r.success.flatten()[0])
        pe[i] = float(r.position_error.flatten()[0]) if r.position_error is not None else np.nan
        re[i] = float(r.rotation_error.flatten()[0]) if r.rotation_error is not None else np.nan
        qs[i] = r.solution.reshape(-1, 7)[0].cpu().numpy()
        ptol = r.position_tolerance or 0.005
        rtol = r.orientation_tolerance or 0.05
        if ok[i]:
            why.append("ok")
        elif pe[i] <= ptol and re[i] <= rtol:
            why.append("collision/limit")  # pose reached, but not feasible (scene or self collision, joint limit)
        else:
            why.append(f"unreachable {pe[i] * 100:.1f}cm")
    return ok, pe, re, qs, np.array(why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", default=None, help="target item prompt (e.g. can); default: the item the left hand reaches best")
    ap.add_argument("--prompt", nargs="+", default=["can", "chips bag", "small box"])
    ap.add_argument("--pipeline", default="/tmp/g1grasp")
    ap.add_argument("--out", default=str(HERE / "attempts"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--frame", default=None, help="saved frame .npz (rgb, depth, K, q) instead of camera + lowstate")
    ap.add_argument("--q-waist", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="waist yaw roll pitch when --frame has no q")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--table-z", type=float, default=None)
    ap.add_argument("--start", choices=["now", "ready"], default="ready")
    ap.add_argument("--max-ik", type=int, default=120, help="IK check for at most this many grasps (in pipeline order)")
    a = ap.parse_args()
    sys.path.insert(0, a.pipeline)
    sys.path.insert(0, str(TEAM / "code"))
    A = Attempt(a.out, a.tag)
    A.set(pipeline=a.pipeline, start=a.start, item=a.item, prompts=a.prompt, source=a.frame or "camera+lowstate")
    print("attempt", A.dir)

    # ---- observation
    try:
        with A.stage("observe"):
            if a.frame:
                z = np.load(a.frame)
                rgb, depth, K = z["rgb"], z["depth"], z["K"]
                if "q" in z.files:
                    q = z["q"]
                else:  # frame saved without lowstate: joints assumed (written to meta.json)
                    q = np.zeros(29)
                    q[12:15] = a.q_waist
                    q[15:22] = READY_LEFT
                    A.set(q_assumed=f"frame has no lowstate; waist {a.q_waist}, left arm = ready pose, rest 0")
            else:
                q = lowstate(a.iface)
                from real.camera import Camera
                rgb, depth, K, _ = Camera().read()
            T_base_cam = T_base_cam_of(q)
            A.obs(rgb, depth, K, T_base_cam, q)
    except Exception as e:
        return A.fail("observe", repr(e))
    obs = {"rgb": rgb, "depth": depth, "K": K, "T_base_cam": T_base_cam}

    from core import segment
    allp = segment.points(np.ones_like(depth, bool), obs)
    allp = allp[np.linalg.norm(allp[:, :2], axis=1) < 1.0]
    hist, edges = np.histogram(allp[:, 2], bins=np.arange(-0.6, 0.6, 0.01))
    table_z = float(edges[hist.argmax()] + 0.005) if a.table_z is None else a.table_z
    A.set(table_z=round(table_z, 3), depth_valid=round(float((depth > 0).mean()), 3))

    # ---- SAM3
    with A.stage("sam3"):
        found = []
        for pr in a.prompt:
            for m, s in zip(*segment.masks(rgb, pr)):
                if m.sum() > 0.25 * m.size or any((m & f["mask"]).sum() > 0.5 * (m | f["mask"]).sum() for f in found):
                    continue
                found.append({"mask": m, "score": float(s), "prompt": pr})
    kern = np.ones((7, 7), np.uint8)
    for f in found:
        p = segment.points(cv2.erode(f["mask"].astype(np.uint8), kern) > 0, obs)
        f["pc"] = p[p[:, 2] > table_z + 0.005]
    usable = [i for i, f in enumerate(found) if len(f["pc"]) >= 150]
    if a.item:
        cand = [i for i in usable if found[i]["prompt"] == a.item]
        best = max(cand, key=lambda i: found[i]["score"]) if cand else None
    else:
        best = min(usable, key=lambda i: np.linalg.norm(np.median(found[i]["pc"], 0)[:2] - [0.35, 0.2])) if usable else None
    A.masks([f["mask"] for f in found], [f["score"] for f in found], [f["prompt"] for f in found],
            target=best, target_name=None if best is None else found[best]["prompt"])
    A.set(items=[{"prompt": f["prompt"], "score": round(f["score"], 2), "n": len(f["pc"]),
                  "center": np.median(f["pc"], 0).round(3) if len(f["pc"]) else None} for f in found])
    if best is None:
        return A.fail("sam3", f"no '{a.item or 'item'}' mask with >=150 depth points above the table ({len(found)} masks)")

    it = found[best]
    rng = np.random.default_rng(0)
    pc = it["pc"] if len(it["pc"]) <= 4000 else it["pc"][rng.choice(len(it["pc"]), 4000, replace=False)]
    keep = ~(cv2.dilate(it["mask"].astype(np.uint8), kern) > 0)
    rest = segment.points(keep, obs)
    rest = rest[np.linalg.norm(rest[:, :2] - np.median(pc[:, :2], 0), axis=1) < 0.3]
    rest = rest[rng.choice(len(rest), min(8192, len(rest)), replace=False)].astype(np.float32)
    A.arrays("scene", item_pc=pc.astype(np.float32), rest_pc=rest)

    # ---- GraspGenX (same steps as core.grasp.GraspGenerator.grasps, every raw grasp kept with its reason)
    from core import grasp as G
    from core import gripper as grip
    with A.stage("graspgenx_load"):
        gen = G.GraspGenerator()
    with A.stage("graspgenx"):
        g, c = gen.sampler.run_inference(pc.astype(np.float32), gen.sampler, num_grasps=1000, topk_num_grasps=400, remove_outliers=False)
        g = g.cpu().numpy() if len(g) else np.zeros((0, 4, 4))
        c = c.cpu().numpy() if len(c) else np.zeros(0)
        if len(g):
            g[:, 3, :] = [0, 0, 0, 1]
            g[:, :3, 3] += (G.DEEPER_TALL if np.ptp(pc[:, 2]) > G.TALL else G.DEEPER) * g[:, :3, 2]
        status = np.array(["ok"] * len(g), dtype=object)
        down = g[:, 2, 2] < -G.MIN_DOWN if len(g) else np.zeros(0, bool)
        status[~down] = "not_down"
        gaps = np.array([grip.grasp_gap(T, pc) for T in g]) if len(g) else np.zeros(0)
        # clearance of the hand (opened to its gap) to the rest of the scene
        from scipy.spatial import cKDTree
        clear = np.full(len(g), np.inf)
        if len(rest) and len(g):
            tree, P = cKDTree(rest), gen.hand_points
            pad = P[:, 2] > grip.G["pad_z"][0]
            for i in range(len(g)):
                Q = P.copy()
                Q[pad, 0] -= np.sign(Q[pad, 0]) * (grip.G["gap_open"] - gaps[i]) / 2
                clear[i] = tree.query(Q @ g[i][:3, :3].T + g[i][:3, 3])[0].min()
        ths_used = None
        for ths in G.COLLISION_THS:
            if (down & (clear >= ths)).any():
                ths_used = ths
                break
        if ths_used is None:
            status[down] = "hits_scene"
        else:
            status[down & (clear < ths_used)] = "hits_scene"
        kept = np.nonzero(status == "ok")[0]
        kept = kept[np.lexsort((-c[kept], g[kept, 2, 2] > -0.7))]  # pipeline order
    order = np.full(len(g), -1)
    order[kept] = np.arange(len(kept))
    A.arrays("grasps", T=g, conf=c, gap=gaps, status=status.astype(str), clear_dist=clear, order=order,
             clear_ths=np.float32(ths_used or 0))
    A.count(grasps_raw=len(g), not_down=int((status == "not_down").sum()), hits_scene=int((status == "hits_scene").sum()), grasps=len(kept))
    if len(g) == 0:
        return A.fail("graspgenx", "GraspGenX returned no grasps")
    if len(kept) == 0:
        return A.fail("graspgenx", f"all {len(g)} grasps filtered: {int((~down).sum())} not pointing down, {int((status == 'hits_scene').sum())} hit the scene")

    # ---- cuRobo: per-grasp IK, then the pipeline's plan_pick
    from core import plan
    joints = dict(zip(["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + NAMES, q[12:29]))
    with A.stage("curobo_load"):
        P = plan.ArmPlanner(table_z, joints, table_box=((0.15, 0.75), (-0.4, 0.75)))
    q0 = q[15:22] if a.start == "now" else READY_LEFT
    sel = kept[: a.max_ik]
    with A.stage("ik"):
        pre = ik_each(P, q0, [grip.to_wrist(g[i], back=plan.PREGRASP_BACK) for i in sel], {"item": plan.obstacle_around(pc)})
        gra = ik_each(P, q0, [grip.to_wrist(g[i]) for i in sel], {})
    N = len(g)

    def full(x, fill):
        out = np.full((N,) + x.shape[1:], fill, dtype=x.dtype if x.dtype != object else object)
        out[sel] = x
        return out
    reason = np.array(status, dtype=object)
    for k, i in enumerate(sel):
        reason[i] = "ok" if pre[0][k] and gra[0][k] else ("pre: " + pre[4][k] if not pre[0][k] else "grasp: " + gra[4][k])
    A.arrays("ik", checked=full(np.ones(len(sel), bool), False),
             pre_ok=full(pre[0], False), pre_pos_err=full(pre[1], np.nan), pre_rot_err=full(pre[2], np.nan), pre_q=full(pre[3], np.nan),
             grasp_ok=full(gra[0], False), grasp_pos_err=full(gra[1], np.nan), grasp_rot_err=full(gra[2], np.nan), grasp_q=full(gra[3], np.nan),
             reason=reason.astype(str), q0=q0)
    n_ik = int((pre[0] & gra[0]).sum())
    A.count(ik_checked=len(sel), ik_pre_ok=int(pre[0].sum()), ik_grasp_ok=int(gra[0].sum()), ik_ok=n_ik)

    calls = []
    orig = P.plan

    def logged(qs, T_wrists):
        t = time.time()
        r = orig(qs, T_wrists)
        calls.append({"n_targets": len(T_wrists), "ok": r is not None, "s": round(time.time() - t, 2),
                      "path_s": None if r is None else round(len(r[0]) * r[1], 2)})
        return r
    P.plan = logged
    with A.stage("curobo_plan"):
        pk = plan.plan_pick(P, q0, g[kept], pc, {})
    (A.dir / "plan_calls.json").write_text(json.dumps(calls, indent=1))
    if pk is None:
        if n_ik == 0:
            why = {}
            for r in reason[sel]:
                why[str(r).split(" ")[0] + " " + str(r).split(" ")[1]] = why.get(str(r).split(" ")[0] + " " + str(r).split(" ")[1], 0) + 1
            return A.fail("ik", f"no grasp with IK at both pre-grasp and grasp ({len(sel)} checked: "
                          + ", ".join(f"{k} {v}" for k, v in why.items()) + "); plan_pick found none either")
        return A.fail("curobo", f"{n_ik} grasps had IK but plan_pick found no collision-free path (pre-grasp / reach / lift)")
    if n_ik == 0:
        A.set(note="plan_pick found a plan although the per-grasp IK from q0 found none (different seeds)")
    gi = int(kept[pk["grasp"]])
    A.arrays("plan", grasp=np.int64(gi), q0=q0, **{k: pk[k][0] for k in ("approach", "reach", "lift")},
             **{f"dt_{k}": np.float64(pk[k][1]) for k in ("approach", "reach", "lift")})
    A.count(chosen=gi)
    A.done(f"grasp #{gi} ({reason[gi]}), path {sum(len(pk[k][0]) * pk[k][1] for k in ('approach', 'reach', 'lift')):.1f} s")


if __name__ == "__main__":
    main()
    print("done")
