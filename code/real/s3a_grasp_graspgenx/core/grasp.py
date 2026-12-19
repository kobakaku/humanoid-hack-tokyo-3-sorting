"""Grasp candidates from an item's point cloud with GraspGenX."""
import os
import sys

import numpy as np

from core import EXTERNAL
from core import gripper as grip

GGX = EXTERNAL / "GraspGenX"
MIN_DOWN = 0.5        # keep grasps whose approach points down at least this much (the right arm reaches into the basket from above)
COLLISION_THS = (0.02, 0.01, 0.005)  # distance from the hand to other points; relaxed only if nothing passes
DEEPER, DEEPER_TALL, TALL = 0.005, 0.02, 0.07  # push grasps along the approach [m]; tall items (cans) slipped out of shallow grasps


class GraspGenerator:
    def __init__(self):
        sys.path.insert(0, str(GGX / "scripts"))
        import trimesh
        from demo_object_pc import _resolve_default_checkpoints
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.utils.checkpoint_io import load_model_cfg
        root = _resolve_default_checkpoints()
        cfg = load_model_cfg(os.path.join(root, "gen"), os.path.join(root, "dis"))
        self.sampler = GraspGenXSampler(cfg, grip.G["graspgenx_name"], assets_dir=str(GGX / "assets"))
        mesh = self.sampler.get_gripper_info().collision_mesh
        self.hand_points = np.asarray(trimesh.sample.sample_surface(mesh, 2000, seed=0)[0], np.float32)

    def _clear(self, grasps, gaps, scene_pc, ths):
        """True for grasps whose hand, opened only to its gap, stays ths away from scene_pc."""
        from scipy.spatial import cKDTree
        if len(scene_pc) == 0:
            return np.ones(len(grasps), bool)
        tree, P = cKDTree(scene_pc), self.hand_points
        pad = P[:, 2] > grip.G["pad_z"][0]
        keep = np.zeros(len(grasps), bool)
        for i, (T, gap) in enumerate(zip(grasps, gaps)):
            Q = P.copy()
            Q[pad, 0] -= np.sign(Q[pad, 0]) * (grip.G["gap_open"] - gap) / 2  # move the fingers in to the planned opening
            keep[i] = not np.any(tree.query(Q @ T[:3, :3].T + T[:3, 3], distance_upper_bound=ths)[0] < ths)
        return keep

    def grasps(self, pc, rest, num=1000, topk=400, min_down=MIN_DOWN, prefer="top", ths_list=COLLISION_THS):
        """Returns (grasp poses [N,4,4] in the base frame, openings [N]).
        prefer="top": approach within ~45 deg of straight down first. prefer="side": fingers closing up-down first
        (a flat bag pinched at its edge). Then by GraspGenX score."""
        g, c = self.sampler.run_inference(pc, self.sampler, num_grasps=num, topk_num_grasps=topk, remove_outliers=False)
        if len(g) == 0:
            return np.zeros((0, 4, 4)), np.zeros(0)
        g, c = g.cpu().numpy(), c.cpu().numpy()
        g[:, 3, :] = [0, 0, 0, 1]
        g[:, :3, 3] += (DEEPER_TALL if np.ptp(pc[:, 2]) > TALL else DEEPER) * g[:, :3, 2]
        self.stats = {"raw": int(len(g))}
        k = g[:, 2, 2] < -min_down
        g, c = g[k], c[k]
        self.stats["min_down"] = int(len(g))
        gaps = np.array([grip.grasp_gap(T, pc) for T in g])
        for ths in ths_list:
            keep = self._clear(g, gaps, rest, ths) if ths > 0 else np.ones(len(g), bool)   # ths 0: no clearance check
            if keep.any():
                break
        g, c, gaps = g[keep], c[keep], gaps[keep]
        self.stats.update(clear=int(len(g)), ths=float(ths))
        if prefer == "side":
            order = np.lexsort((-c, np.abs(g[:, 2, 0]) < 0.7))   # closing axis (x) mostly vertical first
        else:
            order = np.lexsort((-c, g[:, 2, 2] > -0.7))
        return g[order], gaps[order]
