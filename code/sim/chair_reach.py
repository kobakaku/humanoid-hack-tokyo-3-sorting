"""Rebuild and test empty-hand reaches to the six bins. Simulation only."""

import argparse
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from chair import destination
from g1 import ARM
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

CLEARANCE = 0.005
TOLERANCE = 0.01


def build(centered, seed=4, *, riser=False, table=False):
    with TemporaryDirectory() as tmp:
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("venue.py")),
            "--layout",
            "chair" if table else "chair-boxes",
            "--seed",
            str(seed),
            "--export-only",
            "--output",
            tmp,
        ]
        if centered:
            cmd.append("--centered")
        if riser:
            cmd.append("--riser")
        subprocess.run(cmd, check=True)
        (scene,) = Path(tmp).glob("chair*.xml")
        return mj.MjModel.from_xml_path(str(scene))


class Reach:
    def __init__(self, model):
        self.m = m = model
        self.riser = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "chair_riser") >= 0
        self.d = d = mj.MjData(m)
        self.reset()
        names = ["waist_yaw", *("left_" + key for key in ARM)]
        self.controls = [m.actuator(name).id for name in names]
        ids = m.actuator_trnid[self.controls, 0]
        self.q = m.jnt_qposadr[ids]
        self.arm = m.jnt_dofadr[ids[1:]]
        self.lo, self.hi = m.jnt_range[ids].T.copy()
        self.lo += np.radians(3)
        self.hi -= np.radians(3)
        self.lo[0], self.hi[0] = np.radians([-45, 72])
        self.start = d.qpos[self.q].copy()
        self.robot = (m.body_rootid[m.geom_bodyid] == m.body("pelvis").id) & (
            m.geom_contype != 0
        )
        geoms = np.flatnonzero(self.robot)
        links = [m.body(i).name for i in m.geom_bodyid]
        left = [i for i in geoms if links[i].startswith(("left_", "pad"))]
        # Skip the attached shoulder and adjacent links of the simplified arm.
        self.pairs = [
            (i, j)
            for k, i in enumerate(left)
            if k > 0
            for j in geoms
            if links[j].startswith(("torso_", "right_")) or j in left[: max(0, k - 2)]
        ]
        self.rng = np.random.default_rng(23)
        self.pelvis = d.body("pelvis").xpos.copy()
        self.tip = m.site("left_tcp").id
        self.targets = {}
        self.table = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "bin_0_floor") < 0
        if self.table:
            return
        for i in range(6):
            p = m.geom(f"bin_{i}_floor").pos.copy()
            wall = m.geom(f"bin_{i}_side1")
            p[2] = wall.pos[2] + wall.size[2] + 0.07
            # Bias toward the robot while retaining lateral clearance in the narrow opening.
            p[1] += 0.06 if i == 5 else 0.05
            p[0] += np.clip(self.pelvis[0] - p[0], -0.015, 0.015)
            self.targets[i + 1] = p

    def reset(self):
        mj.mj_resetDataKeyframe(self.m, self.d, self.m.key("inspect").id)
        mj.mj_step(self.m, self.d, nstep=2500)
        mj.mj_forward(self.m, self.d)

    def clear(self):
        return not self.robot[self.d.contact.geom].any() and all(
            mj.mj_geomDistance(self.m, self.d, i, j, 0.01, None) >= CLEARANCE
            for i, j in self.pairs
        )

    def valid(self, q):
        self.d.qpos[self.q] = q
        mj.mj_fwdPosition(self.m, self.d)
        return self.clear()

    def edge(self, a, b):
        steps = int(np.ceil(np.max(abs(b - a)) / 0.025))
        return all(self.valid(q) for q in np.linspace(a, b, steps + 1))

    def solve(self, home, pos, tilt):
        """Lock yaw, leave finger roll free, fit position and tool approach axis."""
        m, d = self.m, self.d
        r = pos - self.pelvis
        r[2] = 0
        r /= np.linalg.norm(r)
        angle = np.radians(tilt)
        axis = r * np.sin(angle) - [0, 0, np.cos(angle)]
        q = home.copy()
        J = np.zeros((6, m.nv))

        def fk(x):
            q[1:] = x
            d.qpos[self.q] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_camlight(m, d)
            return d.site_xpos[self.tip], d.site_xmat[self.tip].reshape(3, 3)[:, 2]

        def error(x):
            p, u = fk(x)
            return np.r_[p - pos, 0.16 * (u - axis)]

        def jac(x):
            _, u = fk(x)
            mj.mj_jacSite(m, d, J[:3], J[3:], self.tip)
            return np.vstack((J[:3, self.arm], 0.16 * np.cross(J[3:, self.arm].T, u).T))

        seeds = self.rng.uniform(self.lo, self.hi, (10, 8))[:, 1:]
        seeds[:3] = [
            [-1, 0.25, 0, 1, 0, 1, 0],
            [-1.2, 0.4, -0.7, 1.3, 0.3, 1.2, 0],
            [-1.1, 0.25, 1, -0.6, -1, 1.35, -0.5],
        ]
        for seed in seeds:
            fit = least_squares(
                error,
                seed,
                jac=jac,
                bounds=(self.lo[1:], self.hi[1:]),
                gtol=1e-6,
                max_nfev=42,
            )
            residual = error(fit.x)
            if (
                np.linalg.norm(residual[:3]) <= TOLERANCE
                and np.linalg.norm(residual[3:]) < 0.16 * 0.05235
                and self.valid(q)
            ):
                return q.copy()
        return None

    def routes(self, home, goals):
        """Share a fixed-yaw roadmap across bins; validate edges on demand."""
        points = [home, *goals.values()]
        for q in self.rng.uniform(self.lo, self.hi, (1300, 8)):
            q[0] = home[0]
            if self.valid(q):
                points.append(q)
        points = np.asarray(points)
        tree = cKDTree(points)
        edges = {}
        for i, q in enumerate(points):
            for dist, j in zip(*tree.query(q, k=min(len(points), 20))):
                if i != j:
                    edges[min(i, j), max(i, j)] = float(dist)
        for j in range(1, len(goals) + 1):
            edges[0, j] = np.linalg.norm(points[0] - points[j])
        checked = set()
        for j, box in enumerate(goals, 1):
            for _ in range(220):
                if not edges:
                    return
                graph = csr_matrix(
                    (list(edges.values()), tuple(zip(*edges))), shape=(len(points),) * 2
                )
                cost, prev = dijkstra(
                    graph, directed=False, indices=0, return_predecessors=True
                )
                if not np.isfinite(cost[j]):
                    break
                route = [j]
                while route[-1] != 0:
                    route.append(prev[route[-1]])
                route.reverse()
                for a, b in pairwise(route):
                    key = min(a, b), max(a, b)
                    if key not in checked and not self.edge(points[a], points[b]):
                        del edges[key]
                        break
                    checked.add(key)
                else:
                    yield box, points[route]
                    break

    def plan(self):
        paths = {}
        margins = self.m.geom_margin.copy()
        try:
            self.m.geom_margin[self.robot] = CLEARANCE
            for yaw in (0, -20, -35, -45, 20, 35):
                home = self.start.copy()
                home[0] = np.radians(yaw)
                if not self.edge(self.start, home):
                    continue
                goals = {}
                for box, target in self.targets.items():
                    if box in paths:
                        continue
                    for tilt in (0, 30, 50, 60):
                        goal = self.solve(home, target, tilt)
                        if goal is not None:
                            goals[box] = goal
                            break
                if goals:
                    paths.update(self.routes(home, goals))
                if len(paths) == len(self.targets):
                    break
        finally:
            self.m.geom_margin[:] = margins
        return paths

    def simulate(self, box, path):
        """Track the targets with MuJoCo actuators, not kinematic playback."""
        self.reset()
        m, d = self.m, self.d
        frames = [d.qpos.copy()]
        for stage, (a, b) in enumerate(pairwise([self.start, *path])):
            duration = max(1, 1.875 * max(abs(b - a)) / 1.45)
            n = int(np.ceil(duration / m.opt.timestep))
            pause = 250 if stage in (0, len(path) - 1) else 45
            for t in range(n + pause):
                u = min(1, (t + 1) / n)
                d.ctrl[self.controls] = a + (b - a) * (u**3 * (10 + u * (-15 + 6 * u)))
                mj.mj_step(m, d)
                if self.robot[d.contact.geom].any() or d.warning.number.any():
                    return None, "contact or simulation warning"
                if t % 10 == 0:
                    if not self.clear():
                        return None, "self-clearance"
                    frames.append(d.qpos.copy())
        mj.mj_forward(m, d)
        err = np.linalg.norm(d.site_xpos[self.tip] - self.targets[box])
        if not np.isfinite(err) or err > TOLERANCE:
            return None, "missed target"
        frames.append(d.qpos.copy())
        return np.asarray(
            frames
        ), f"yaw {np.degrees(path[0, 0]):.0f} deg, error {err * 1000:.2f} mm"


def replay(m, frames, phases=None, policy="Empty hand", timeline=None):
    from mujoco import viewer

    keys = SimpleQueue()
    boxes = sorted(frames)
    box, t, paused = boxes[0], 0, False
    d = mj.MjData(m)
    colors = m.geom_rgba.copy()
    with viewer.launch_passive(
        m, d, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as window:
        window.cam.lookat[:] = [0.075, 0.24, 0.84]
        window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.9, 127, -42
        window.opt.geomgroup[3] = 1
        last = time.monotonic()
        last_card = None
        while window.is_running():
            now = time.monotonic()
            if not paused:
                t += min(0.06, now - last) * 2
            last = now
            while not keys.empty():
                key = keys.get()
                if not timeline and key - ord("0") in frames:
                    box, t, paused = key - ord("0"), 0, False
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("R"):
                    t, paused = 0, False
                elif key == ord("E"):
                    t, paused = len(frames[box]) / 50, True
            if t > len(frames[box]) / 50 + 3:
                box, t = boxes[(boxes.index(box) + 1) % len(boxes)], 0
            index = min(len(frames[box]) - 1, round(t * 50))
            phase = f"\n{phases[box][index]}" if phases else ""
            slot, controls = box, "1-6 slot   E endpoint"
            if timeline:
                slot, card = timeline[index]
                controls = "E endpoint"
                if card is not last_card:
                    h, w = card.shape[:2]
                    window.set_images((mj.MjrRect(12, 12, w, h), card))
                    last_card = card
            with window.lock():
                d.qpos[:] = frames[box][index]
                mj.mj_forward(m, d)
                m.geom_rgba[:] = colors
                if slot is not None:
                    for tail in ("floor", "side1", "side-1", "end1", "end-1"):
                        m.geom(f"bin_{slot - 1}_{tail}").rgba[:] = [
                            0.065,
                            0.64,
                            0.39,
                            1,
                        ]
                for name in ("pad1", "pad2", "left_dex1_base_link"):
                    m.geom_rgba[m.geom_bodyid == m.body(name).id] = [0.14, 0.42, 1, 1]
            window.set_texts(
                (
                    int(mj.mjtFont.mjFONT_SHADOW),
                    None,
                    f"{policy} | {destination(slot) if slot else 'Table'} | 2x replay{phase}\n{controls}   R restart   Space pause",
                    None,
                )
            )
            window.sync()
            time.sleep(0.012)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true")
    parser.add_argument(
        "--offset", action="store_true", help="Use the original off-center case"
    )
    parser.add_argument(
        "--riser", action="store_true", help="Raise the basket on the white support box"
    )
    args = parser.parse_args()
    reach = Reach(build(not args.offset, riser=args.riser))
    paths = reach.plan()
    frames = {}
    for box in reach.targets:
        if box not in paths:
            print(f"{destination(box)}: no path found")
            continue
        history, status = reach.simulate(box, paths[box])
        if history is not None:
            frames[box] = history
        print(f"{destination(box)}: {status}", flush=True)
    print(f"Empty-hand reaches: {len(frames)}/6", flush=True)
    if args.view and frames:
        replay(reach.m, frames)


if __name__ == "__main__":
    main()
