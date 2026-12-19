"""Right-arm motion planning with cuRobo for the G1 with a Dex1-1 gripper.

cuRobo ships a G1 config with Dex3 hands (unitree_g1.yml). robot_cfg() swaps the hands for Dex1-1:
the Dex1-1 links come from Unitree's URDF, their collision spheres are filled from the collision meshes,
and a tool frame is added between the finger pads. Only the 7 right-arm joints move; the rest is locked
at the current joint angles.
"""
import copy
import json
import xml.etree.ElementTree as ET

import numpy as np
import torch
import trimesh.transformations as tra
import yaml

from core import EXTERNAL, REPO
from core import gripper as grip

CONTENT = EXTERNAL / "GraspGenX" / "ext" / "curobo" / "curobo" / "content"
DEX1_URDF = EXTERNAL / "unitree_ros" / "robots" / "g1_description" / "g1_29dof_mode_15_with_dex1_1.urdf"
URDF_OUT = REPO / "build" / "g1_29dof_dex1_1_curobo.urdf"
TOOL = "left_dex1_tcp"
ARM = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
       "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
DEX1_LINKS = ["dex1_base_link", "dex1_finger_link_1", "dex1_finger_link_2"]
SPHERE_CELL = {"dex1_base_link": 0.02, "dex1_finger_link_1": 0.012, "dex1_finger_link_2": 0.012}
TABLE_DEPTH = 0.5      # the table is a solid block, so plans never pass under its top
PREGRASP_BACK = 0.08   # pre-grasp distance back along the approach [m]
LIFT = 0.08            # lift height after closing [m]
TRIES = 4              # cuRobo returns a different path each call; keep the shortest of this many


def ready_q():
    """Arm pose above the basket that every pick starts from (config/ready_pose.json)."""
    r = json.loads((REPO / "config" / "ready_pose.json").read_text())
    assert r["joints"] == ARM
    return np.array(r["q"])


def _urdf():
    a = ET.parse(CONTENT / "assets" / "robot" / "g1" / "g1_29dof_with_hand_rev_1_0.urdf").getroot()
    b = ET.parse(DEX1_URDF).getroot()
    for el in list(a):
        if el.tag in ("link", "joint") and "_hand_" in el.get("name"):
            a.remove(el)
    for el in a.findall("joint"):  # the Dex1-1 variant mounts the hand 5 mm further out
        if el.get("name") in ("left_wrist_yaw_joint", "right_wrist_yaw_joint"):
            el.find("origin").set("xyz", "0.051 0 0")
    for el in b:
        if el.tag in ("link", "joint") and ("dex1" in el.get("name") or el.get("name") in ("left_base_joint", "right_base_joint")):
            a.append(copy.deepcopy(el))
    a.append(ET.fromstring(f'<link name="{TOOL}"/>'))
    a.append(ET.fromstring(f'<joint name="{TOOL}_joint" type="fixed"><parent link="left_dex1_base_link"/><child link="{TOOL}"/>'
                           f'<origin xyz="{" ".join(map(str, grip.G["tcp_in_base"]))}" rpy="0 0 0"/></joint>'))
    URDF_OUT.parent.mkdir(exist_ok=True)
    ET.ElementTree(a).write(URDF_OUT)
    return URDF_OUT


def _dex1_spheres():
    """Fill the bounding box of each Dex1-1 collision mesh with spheres on a grid."""
    import trimesh
    root = ET.parse(DEX1_URDF).getroot()
    out = {}
    for side in ("left", "right"):
        for name in DEX1_LINKS:
            link = root.find(f"link[@name='{side}_{name}']")
            lo, hi = trimesh.load(DEX1_URDF.parent / link.find("collision/geometry/mesh").get("filename"), force="mesh").bounds
            n = np.maximum(1, np.ceil((hi - lo) / SPHERE_CELL[name])).astype(int)
            cell = (hi - lo) / n
            out[f"{side}_{name}"] = [{"center": (lo + cell * (np.array(i) + 0.5)).tolist(), "radius": float(np.linalg.norm(cell) / 2)}
                                     for i in np.ndindex(*n)]
    return out


def robot_cfg():
    robot = yaml.safe_load((CONTENT / "configs" / "robot" / "unitree_g1.yml").read_text())
    kin = robot["kinematics"]
    kin["urdf_path"] = str(_urdf())
    links = [n for n in kin["collision_link_names"] if "_hand_" not in n] + [f"{s}_{n}" for s in ("left", "right") for n in DEX1_LINKS]
    kin["collision_link_names"] = kin["mesh_link_names"] = links
    kin["collision_spheres"] = {k: v for k, v in kin["collision_spheres"].items() if "_hand_" not in k} | _dex1_spheres()
    kin["self_collision_buffer"] = {k: 0.0 for k in links}

    def swap(name):  # a Dex3 link -> the Dex1-1 links at the same place
        s = name.split("_")[0]
        return [f"{s}_dex1_base_link"] if "palm" in name else [f"{s}_dex1_finger_link_1", f"{s}_dex1_finger_link_2"]
    ign = {}
    for k, v in kin["self_collision_ignore"].items():
        for kk in (swap(k) if "_hand_" in k else [k]):
            vv = [x for n in v for x in (swap(n) if "_hand_" in n else [n])]
            ign[kk] = sorted(set(ign.get(kk, []) + vv) - {kk})
    for s in ("left", "right"):
        ign[f"{s}_dex1_base_link"] = sorted(set(ign.get(f"{s}_dex1_base_link", [])) | {f"{s}_dex1_finger_link_1", f"{s}_dex1_finger_link_2"})
        ign[f"{s}_dex1_finger_link_1"] = sorted(set(ign.get(f"{s}_dex1_finger_link_1", [])) | {f"{s}_dex1_finger_link_2"})
    kin["self_collision_ignore"] = ign
    cs = kin["cspace"]  # replace the 7 Dex3 joints per hand with the 2 Dex1-1 finger joints
    names = cs["joint_names"]
    keep = [i for i, n in enumerate(names) if "_hand_" not in n]
    add = [(names.index(f"{s}_hand_thumb_0_joint"), f"{s}_dex1_finger_joint_{k}") for s in ("left", "right") for k in (1, 2)]
    for key, val in cs.items():
        if isinstance(val, list) and len(val) == len(names):
            cs[key] = [val[i] for i in keep] + [val[i] for i, _ in add]
    cs["joint_names"] = [names[i] for i in keep] + [n for _, n in add]
    cs["default_joint_position"] = [grip.G["q_open"] if "dex1" in n else v for n, v in zip(cs["joint_names"], cs["default_joint_position"])]
    kin["tool_frames"] = [TOOL]
    return robot


class ArmPlanner:
    def __init__(self, table_z, joints: dict, table_box=((0.15, 0.65), (-0.75, 0.3))):
        """table_z: table top in the base frame. joints: current joint angles; everything but the right arm stays there."""
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        robot = robot_cfg()
        kin = robot["kinematics"]
        names = kin["cspace"]["joint_names"]
        default = dict(zip(names, kin["cspace"]["default_joint_position"]))
        default.update({k: v for k, v in joints.items() if k in default and "dex1" not in k})
        default.update({n: 0.0 for n in names if n.startswith("base_j_")})  # base frame = pelvis
        kin["lock_joints"] = {n: float(default[n]) for n in names if n not in ARM}
        (x0, x1), (y0, y1) = table_box
        self.table = {"dims": [x1 - x0, y1 - y0, TABLE_DEPTH], "pose": [(x0 + x1) / 2, (y0 + y1) / 2, table_z - TABLE_DEPTH / 2, 1, 0, 0, 0]}
        self.planner = MotionPlanner(MotionPlannerCfg.create(robot=robot, scene_model={"cuboid": {"table": self.table}},
                                                             collision_cache={"cuboid": 20}, max_goalset=64))
        self.planner.warmup(enable_graph=False, num_warmup_iterations=1)
        assert self.planner.joint_names == ARM

    def set_world(self, cuboids: dict):
        """Obstacles: the table plus cuboids {name: {"dims", "pose" [x y z qw qx qy qz]}}."""
        from curobo._src.geom.types import SceneCfg
        self.planner.update_world(SceneCfg.create({"cuboid": {"table": self.table, **cuboids}}))

    def _state(self, q):
        from curobo.types import JointState
        return JointState.from_position(torch.tensor(np.asarray(q, np.float32)[None], device="cuda"), joint_names=ARM)

    GOALSET = 64   # goal sets are padded to this size: cuRobo records a CUDA graph per goal-set size, so varying sizes re-record every call (~5 s)

    def _pad(self, T_wrists):
        if len(T_wrists) <= 1:
            return list(T_wrists)
        return list(T_wrists) + [T_wrists[0]] * (self.GOALSET - len(T_wrists))

    def reachable(self, q, T_wrists):
        """IK only (with collisions): index of one reachable wrist target, or None. ~20-200 ms."""
        from curobo._src.types.tool_pose import GoalToolPose
        n = len(T_wrists)
        T = [W @ grip.T_WRIST_TCP for W in self._pad(T_wrists)]
        pos = torch.tensor(np.stack([t[:3, 3] for t in T]), device="cuda", dtype=torch.float32).reshape(1, 1, 1, len(T), 3)
        quat = torch.tensor(np.stack([tra.quaternion_from_matrix(t) for t in T]), device="cuda", dtype=torch.float32).reshape(1, 1, 1, len(T), 4)
        r = self.planner.ik_solver.solve_pose(GoalToolPose(tool_frames=[TOOL], position=pos, quaternion=quat), current_state=self._state(q), return_seeds=1)
        if not bool(r.success.any()):
            return None
        gi = int(r.goalset_index.flatten()[0]) if r.goalset_index is not None else 0
        return gi if gi < n else 0

    def plan(self, q, T_wrists, max_attempts=5):
        """Path from joint angles q to any of the wrist targets. Returns (trajectory [T,7], dt, chosen index) or None."""
        from curobo._src.types.tool_pose import GoalToolPose
        n = len(T_wrists)
        T = [W @ grip.T_WRIST_TCP for W in self._pad(T_wrists)]
        pos = torch.tensor(np.stack([t[:3, 3] for t in T]), device="cuda", dtype=torch.float32).reshape(1, 1, 1, len(T), 3)
        quat = torch.tensor(np.stack([tra.quaternion_from_matrix(t) for t in T]), device="cuda", dtype=torch.float32).reshape(1, 1, 1, len(T), 4)
        res = self.planner.plan_pose(GoalToolPose(tool_frames=[TOOL], position=pos, quaternion=quat), self._state(q), max_attempts=max_attempts)
        if res is None or not bool(res.success.any()):
            return None
        tr = res.interpolated_trajectory
        n = int(res.interpolated_last_tstep.flatten()[0]) + 1
        idx = [tr.joint_names.index(j) for j in ARM]
        traj = tr.position.reshape(-1, tr.position.shape[-2], tr.position.shape[-1])[0, :n][:, idx].cpu().numpy()
        gi = int(res.goalset_index.flatten()[0]) if res.goalset_index is not None else 0
        return traj, float(tr.dt.flatten()[0]), gi if gi < n else 0

    def shortest(self, q, T_wrists, n=TRIES):
        """The path with the least joint motion out of n tries (avoids big detours)."""
        paths = [p for p in (self.plan(q, T_wrists) for _ in range(n)) if p is not None]
        return min(paths, key=lambda p: np.abs(np.diff(p[0], axis=0)).sum()) if paths else None

    def fk_wrist(self, q):
        p = self.planner.compute_kinematics(self._state(q)).tool_poses.get_link_pose(TOOL)
        T = tra.quaternion_matrix(p.quaternion.flatten().cpu().numpy())
        T[:3, 3] = p.position.flatten().cpu().numpy()
        return T @ np.linalg.inv(grip.T_WRIST_TCP)


def obstacle_around(pc, margin=0.01):
    """Box around a point cloud, rotated about z to the smallest footprint."""
    import cv2
    (cx, cy), (w, h), deg = cv2.minAreaRect(pc[:, :2].astype(np.float32))
    z0, z1 = pc[:, 2].min(), pc[:, 2].max()
    a = np.deg2rad(deg) / 2
    return {"dims": [w + 2 * margin, h + 2 * margin, z1 - z0 + 2 * margin], "pose": [cx, cy, (z0 + z1) / 2, np.cos(a), 0, 0, np.sin(a)]}


def plan_pick(planner, q0, grasps, item_pc, world, batch=32):
    """Pick the first grasp with a full plan: pre-grasp (avoiding the item) -> grasp -> lift.
    Returns {"grasp": index, "approach": path, "reach": path, "lift": path} or None."""
    left = list(range(len(grasps)))
    while left:
        cand = left[:batch]
        planner.set_world({**world, "item": obstacle_around(item_pc)})
        p1 = planner.shortest(q0, [grip.to_wrist(grasps[i], back=PREGRASP_BACK) for i in cand])
        planner.set_world(world)
        if p1 is None:
            left = left[batch:]
            continue
        g = cand[p1[2]]
        left.remove(g)
        p2 = planner.plan(p1[0][-1], [grip.to_wrist(grasps[g])])
        if p2 is None:
            continue
        T_up = planner.fk_wrist(p2[0][-1])
        T_up[2, 3] += LIFT
        p3 = planner.plan(p2[0][-1], [T_up])
        if p3 is not None:
            return {"grasp": g, "approach": p1, "reach": p2, "lift": p3}
    return None


def place_targets(T_wrist, item_pc, box_center, release_z):
    """Wrist targets that put the item's center above the box, its bottom at release_z.
    Orientations: the current one turned about z by up to +-90 degrees and tilted +-0.3 rad, and the hand tipped halfway
    and fully toward pointing down. The far box is only reachable with some of them."""
    from scipy.spatial.transform import Rotation
    c = item_pc.mean(0)
    in_wrist = (np.linalg.inv(T_wrist) @ np.append(c, 1))[:3]
    below = np.linalg.norm(item_pc - c, axis=1).max()
    ax = T_wrist[:3, 0]  # the hand points along the wrist x axis
    rv = np.cross(ax, [0, 0, -1.0])
    rv *= np.arctan2(np.linalg.norm(rv), ax @ [0, 0, -1.0]) / max(np.linalg.norm(rv), 1e-9)
    rots = [Rotation.from_euler("zy", [a, tilt]).as_matrix() for a in np.linspace(-np.pi / 2, np.pi / 2, 13) for tilt in (0.0, 0.3, -0.3)]
    rots += [Rotation.from_euler("z", a).as_matrix() @ Rotation.from_rotvec(tip * rv).as_matrix()
             for tip in (0.5, 1.0) for a in np.radians([0, 15, -15, 30, -30])]
    out = []
    for R in rots:
        T = np.eye(4)
        T[:3, :3] = R @ T_wrist[:3, :3]
        T[:3, 3] = np.array([box_center[0], box_center[1], release_z + below]) - T[:3, :3] @ in_wrist
        out.append(T)
    return out


def straight(planner, q, T_wrist, max_jump=0.6, speed=0.6, line_tol=0.02):
    """Short move (reach in / lift) without trajectory optimization: IK solutions (with collisions) -> the one
    nearest q -> joint-space line, accepted only if no joint moves more than max_jump [rad] and the tool stays within
    line_tol [m] of the straight line. ~0.1-0.2 s instead of ~1.9 s for a cuRobo plan."""
    from curobo._src.types.tool_pose import GoalToolPose
    T = T_wrist @ grip.T_WRIST_TCP
    pos = torch.tensor(T[:3, 3][None], device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1, 3)
    quat = torch.tensor(tra.quaternion_from_matrix(T)[None], device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1, 4)
    r = planner.planner.ik_solver.solve_pose(GoalToolPose(tool_frames=[TOOL], position=pos, quaternion=quat),
                                            current_state=planner._state(q), return_seeds=16)
    ok = r.success.reshape(-1).cpu().numpy()
    if not ok.any():
        return None
    sol = r.solution.reshape(-1, len(ARM)).cpu().numpy()[ok]
    q1 = sol[np.argmin(np.abs(sol - q).max(1))]
    jump = np.abs(q1 - q).max()
    if jump > max_jump:
        return None
    n = max(5, int(np.ceil(jump / speed / 0.025)))
    traj = q + (q1 - q) * np.linspace(0, 1, n + 1)[:, None]
    a, b = (planner.fk_wrist(q) @ grip.T_WRIST_TCP)[:3, 3], T[:3, 3]
    for qi in traj[1:-1:max(1, n // 4)]:
        p = (planner.fk_wrist(qi) @ grip.T_WRIST_TCP)[:3, 3]
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        if np.linalg.norm((p - a) - ((p - a) @ u) * u) > line_tol:
            return None
    return traj, 0.025, 0


def plan_pick_fast(planner, q0, grasps, item_pc, world, budget_s=10.0, batch=64, log=None):
    """Like plan_pick, but bounded in time: IK filters each batch first (cheap), one planning attempt per goal set,
    and the short reach / lift moves get 2 attempts without the graph planner. Returns the same dict or None."""
    import time
    t0 = time.time()
    left = list(range(len(grasps)))
    stats = {"ik_batches": 0, "approach_fail": 0, "reach_fail": 0, "lift_fail": 0, "t_ik": 0.0, "t_approach": 0.0, "t_reach": 0.0, "t_lift": 0.0}
    def tick(k, t):
        stats[k] = round(stats[k] + time.time() - t, 2)
    while left and time.time() - t0 < budget_s:
        cand = left[:batch]
        planner.set_world({**world, "item": obstacle_around(item_pc)})
        pre = [grip.to_wrist(grasps[i], back=PREGRASP_BACK) for i in cand]
        stats["ik_batches"] += 1
        t = time.time(); ok = planner.reachable(q0, pre); tick("t_ik", t)
        if ok is None:      # no pre-grasp of this batch is reachable: skip it without planning
            left = left[batch:]
            continue
        t = time.time(); p1 = planner.plan(q0, pre, max_attempts=2); tick("t_approach", t)
        planner.set_world(world)
        if p1 is None:
            stats["approach_fail"] += 1
            left = left[batch:]
            continue
        g = cand[p1[2]]
        left.remove(g)
        t = time.time(); p2 = straight(planner, p1[0][-1], grip.to_wrist(grasps[g])); tick("t_reach", t)
        if p2 is None:
            stats["reach_fail"] += 1
            continue
        T_up = planner.fk_wrist(p2[0][-1])
        T_up[2, 3] += LIFT
        t = time.time(); p3 = straight(planner, p2[0][-1], T_up); tick("t_lift", t)
        if p3 is None:
            stats["lift_fail"] += 1
            continue
        if log is not None:
            log.update(stats, plan_s=round(time.time() - t0, 2))
        return {"grasp": g, "approach": p1, "reach": p2, "lift": p3}
    if log is not None:
        log.update(stats, plan_s=round(time.time() - t0, 2), timed_out=time.time() - t0 >= budget_s)
    return None
