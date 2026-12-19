"""Full basket to numbered bin, simulated left hand only. No hardware transport."""

import argparse
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import mkdtemp

import mujoco as mj
import numpy as np
from g1 import ROOT, add_robot, vec
from PIL import Image
from scipy.spatial.transform import Rotation

PRODUCTS = {
    "can": "green Pringles can",
    "caramel": "small caramel box",
    "chips": "yellow chips bag",
    "any": "item",
}


def number_bins(scene):
    # Seven-segment cards face the robot. IDs follow the configured centers, not a measured venue order.
    for i, digit in enumerate(("bc", "abged", "abgcd", "fgbc", "afgcd", "afgecd")):
        wall = scene.find(f".//geom[@name='bin_{i}_end1']")
        pos = np.fromstring(wall.get("pos"), sep=" ")
        pos[1] += 0.002
        floor = scene.find(f".//geom[@name='bin_{i}_floor']")
        bottom = np.fromstring(floor.get("pos"), sep=" ") + [0, 0, 0.0024]

        def ink(dx, dz, u, v, color, layer, pos=pos, bottom=bottom):
            for center, size in (
                (pos + [dx, layer, dz], [u, 0.00015, v]),
                (bottom + [dx, -dz, layer], [u, v, 0.00015]),
            ):
                ET.SubElement(
                    scene.find("worldbody"),
                    "geom",
                    type="box",
                    pos=vec(center),
                    size=vec(size),
                    rgba=color + " 1",
                    contype="0",
                    conaffinity="0",
                )

        ink(0, 0, 0.044, 0.065, "1 1 1", 0)
        for key, dx, dz in zip(
            "abcdefg", [0, -1, -1, 0, 1, 1, 0], [2, 1, -1, -2, -1, 1, 0]
        ):
            if key in digit:
                ink(
                    dx * 0.022,
                    dz * 0.023,
                    0.005 if dx else 0.025,
                    0.025 if dx else 0.005,
                    ".03 .03 .03",
                    0.0005,
                )


def make_scene(args, folder):
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("venue.py")),
            "--layout",
            args.layout,
            "--seed",
            str(args.seed),
            "--output",
            str(folder),
            "--export-only",
        ],
        check=True,
    )
    scene = ET.parse(folder / f"{args.layout}-upright.xml").getroot()
    cfg = json.loads((ROOT / "code/sim/config/layout-estimate.json").read_text())
    width, depth = cfg["table"]["measured_width_depth"]
    number_bins(scene)
    ET.SubElement(
        scene.find("worldbody"),
        "camera",
        name="wide",
        pos="0 .5 2.6",
        xyaxes="-1 0 0 0 -.96 .28",
        fovy="44",
    )
    add_robot(
        scene,
        [
            (args.center - width / 2) / 100,
            (depth / 2 + args.gap) / 100,
            args.height / 100,
        ],
        args.pitch,
    )
    path = folder / "episode.xml"
    ET.ElementTree(scene).write(path)
    return mj.MjModel.from_xml_path(str(path))


def orientation(rot6):
    a, b = np.asarray(rot6).reshape(2, 3)
    if np.linalg.norm(a) < 1e-7 or np.linalg.norm(np.cross(a, b)) < 1e-7:
        raise ValueError("Degenerate Dream rotation")
    x = a / np.linalg.norm(a)
    z = np.cross(x, b)
    z /= np.linalg.norm(z)
    return np.column_stack((x, np.cross(z, x), z))


class Episode:
    def __init__(self, m):
        self.m = m
        self.d = d = mj.MjData(m)
        ids = m.actuator_trnid[:, 0]
        self.q = m.jnt_qposadr[ids]
        self.v = m.jnt_dofadr[ids[:7]]
        self.limits = m.jnt_range[ids]
        self.tcp = m.site("left_tcp").id
        self.products = {
            i: m.body(i).name
            for i in range(1, m.nbody)
            if m.body(i).name.split("_")[0] in PRODUCTS
        }
        assert len(self.products) == 20
        self.pads = {m.body("pad1").id, m.body("pad2").id}
        self.robot = set(range(1, m.nbody)) - set(self.products)
        d.ctrl[:] = [
            -0.612,
            0.707,
            0.896,
            -0.599,
            -0.671,
            1.456,
            -0.441,
            0.0245,
            0.0245,
        ]
        d.qpos[self.q] = d.ctrl
        mj.mj_forward(m, d)
        self.collisions = set()
        self.grasped = set()
        self.lifted = set()
        self.held = set()
        self.basket = m.geom("basket_floor")
        self.rim = self.top("basket_side1")
        self.bins = [m.geom(f"bin_{i}_floor") for i in range(6)]
        self.bin_rim = self.top("bin_0_side1")
        self.advance(2500, record=False)
        if self.collisions:
            raise RuntimeError(
                f"Initial arm collides with {self.collisions}; adjust assumed pose"
            )
        if any(not self.over(i, self.basket) for i in self.products):
            raise RuntimeError("Invalid starting basket")
        self.initial = d.xpos.copy()
        self.history = [d.qpos.copy()]
        self.origin = d.body("pelvis").xpos.copy()
        self.base = d.body("pelvis").xmat.reshape(3, 3).copy()

    def top(self, name):
        g = self.m.geom(name)
        return g.pos[2] + g.size[2]

    def over(self, i, floor):
        p = self.d.xpos[i]
        return bool(
            np.all(abs(p[:2] - floor.pos[:2]) < floor.size[:2]) and p[2] > floor.pos[2]
        )

    def advance(self, n, record=True):
        m, d = self.m, self.d
        for _ in range(n):
            mj.mj_step(m, d)
            touches = {}
            for c in d.contact:
                a, b = m.geom_bodyid[c.geom]
                if a not in self.robot and b not in self.robot:
                    continue
                if b in self.robot:
                    a, b = b, a
                if b == 0:
                    g = c.geom[0] if m.geom_bodyid[c.geom[0]] == 0 else c.geom[1]
                    self.collisions.add(m.geom(g).name)
                if b in self.products and a in self.pads:
                    touches.setdefault(b, set()).add(a)
            self.held = set(touches)
            if record:
                if round(d.time / m.opt.timestep) % 25 == 0:
                    self.history.append(d.qpos.copy())
                for i, pads in touches.items():
                    if len(pads) == 2:
                        self.grasped.add(i)
                        if d.xpos[i, 2] > self.initial[i, 2] + 0.03:
                            self.lifted.add(i)
        mj.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or np.any(d.warning.number):
            raise RuntimeError("Unstable simulation")

    def pose(self, side="left"):
        s = self.d.site(side + "_tcp")
        return self.base.T @ (s.xpos - self.origin), self.base.T @ s.xmat.reshape(3, 3)

    def move6(self, xyz, rot6, grip):
        self.move(xyz, orientation(rot6), grip)

    def move(self, xyz, rotation, grip):
        """One 20 Hz tick of damped differential IK, tracking only the simulated left TCP."""
        m, d = self.m, self.d
        p, r = self.pose()
        J = np.zeros((6, m.nv))
        mj.mj_jacSite(m, d, J[:3], J[3:], self.tcp)
        error = np.r_[
            self.base @ (xyz - p),
            self.base @ Rotation.from_matrix(rotation @ r.T).as_rotvec(),
        ]
        J = J[:, self.v]
        J[3:] *= 0.09
        error[3:] *= 0.09
        dq = J.T @ np.linalg.solve(J @ J.T + 0.025**2 * np.eye(6), error)
        target = d.qpos[self.q[:7]] + np.clip(dq, -0.12, 0.12)
        d.ctrl[:7] = np.clip(target, *self.limits[:7].T)
        d.ctrl[7:] = -0.02 + 0.0445 * np.clip(grip, 0, 1)
        self.advance(25)

    def result(self, item, box):
        d = self.d
        placements = {}
        for i in self.products:
            for j, floor in enumerate(self.bins, 1):
                if self.over(i, floor) and d.xpos[i, 2] < self.bin_rim:
                    placements[i] = j
        moved = {i for i in self.products if not self.over(i, self.basket)}
        success = False
        if len(placements) == 1:
            i, j = next(iter(placements.items()))
            v0 = self.m.body(i).dofadr[0]
            velocity = d.qvel[v0 : v0 + 6]
            success = bool(
                j == box
                and (item == "any" or self.products[i].startswith(item + "_"))
                and moved == {i}
                and i in self.lifted
                and not self.held
                and not self.collisions
                and np.linalg.norm(velocity[:3]) < 0.03
            )
        return {
            "success": success,
            "grasped": sorted(self.products[i] for i in self.grasped),
            "lifted": sorted(self.products[i] for i in self.lifted),
            "placements": {self.products[i]: j for i, j in placements.items()},
            "contacts": sorted(self.collisions),
        }


def scripted(ep, item, box):
    """Privileged geometry diagnostic, not a perception or policy score."""
    i = max(
        (
            i
            for i, name in ep.products.items()
            if item == "any" or name.startswith(item + "_")
        ),
        key=lambda i: ep.initial[i, 2],
    )
    src = ep.initial[i].copy()
    dst = ep.bins[box - 1].pos.copy()
    above = src.copy()
    above[2] = max(ep.rim + 0.07, src[2] + 0.08)
    dst[2] = ep.bin_rim + 0.08
    down = np.diag([1.0, -1.0, -1.0])
    for goal, grip, steps in [
        (above, 1, 40),
        (src, 1, 20),
        (src, 0, 12),
        (above, 0, 25),
        (dst, 0, 40),
        (dst, 1, 10),
    ]:
        for _ in range(steps):
            ep.move(ep.base.T @ (goal - ep.origin), down, grip)
            if ep.collisions:
                return "obstacle_contact"
        if np.linalg.norm(ep.d.site("left_tcp").xpos - goal) > 0.03:
            return "unreachable_waypoint"
        if grip == 0 and i not in ep.grasped:
            return "miss"
    return "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--layout", choices=["arc", "venue", "line", "practice"], default="arc"
    )
    parser.add_argument(
        "--suite",
        choices=["any", "products"],
        help="Run six any-item or eighteen product-specific trials, offline only",
    )
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--box", type=int, choices=range(1, 7))
    parser.add_argument("--item", choices=list(PRODUCTS), default="any")
    parser.add_argument(
        "--policy", choices=["preview", "scripted", "dream"], default="preview"
    )
    parser.add_argument("--calls", type=int, choices=range(1, 41), default=1)
    parser.add_argument(
        "--camera",
        choices=["head", "wide"],
        default="head",
        help="wide is a separate synthetic observer, not the D435i",
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="Replay this simulated episode in MuJoCo after scoring",
    )
    parser.add_argument("--center", type=float, default=89)
    parser.add_argument("--height", type=float, default=80)
    parser.add_argument("--gap", type=float, default=15)
    parser.add_argument("--pitch", type=float, default=15)
    args = parser.parse_args()
    if not 0 <= args.pitch <= 28 or args.gap < 0:
        parser.error("invalid simulated base pose")
    output = ROOT / "results/benchmark"
    output.mkdir(exist_ok=True, parents=True)
    if args.suite:
        if args.policy == "dream" or args.box or args.item != "any" or args.view:
            parser.error(
                "Suites determine their own box and product and run offline without a viewer"
            )
        cases = [
            (1 + i % 6, box, product)
            for i, box in enumerate([1, 4, 2, 5, 3, 6])
            for product in (
                ["any"] if args.suite == "any" else ["can", "chips", "caramel"]
            )
        ]
        results = []
        for seed, box, product in cases:
            results.append(
                trial(
                    argparse.Namespace(
                        **{**vars(args), "seed": seed, "box": box, "item": product}
                    ),
                    output,
                )
            )
        out = output / f"{args.suite}-{time.time_ns()}.json"
        out.write_text(json.dumps(results, indent=2))
        print(out)
        if args.policy != "preview":
            print("Success:", sum(r["success"] for r in results), "/", len(results))
        return
    if not args.box:
        parser.error("Specify --box 1..6 or --suite")
    trial(args, output)


def trial(args, output):
    folder = Path(
        mkdtemp(prefix=f"{args.layout}-{args.seed}-{args.item}-{args.box}-", dir=output)
    )
    prompt = f"Use only your left hand to pick one {PRODUCTS[args.item]} from the basket and place it in box {args.box}."
    print(folder, prompt, flush=True)
    ep = Episode(make_scene(args, folder))
    m, d = ep.m, ep.d
    with mj.Renderer(m, 480, 640) as renderer:

        def frame(cam="head"):
            renderer.update_scene(d, camera=cam)
            return renderer.render().copy()

        for camera in ("head", "top", "overview", "wide"):
            Image.fromarray(frame(camera)).save(folder / (camera + ".png"))
        rgb = frame()
        renderer.enable_depth_rendering()
        depth = frame()
        renderer.disable_depth_rendering()
        f = 240 / np.tan(np.radians(m.cam("head").fovy[0] / 2))
        np.savez_compressed(
            folder / "head.npz",
            rgb=rgb,
            depth=depth,
            K=[[f, 0, 320], [0, f, 240], [0, 0, 1]],
        )
        renderer.enable_segmentation_rendering()
        seg = frame()
        renderer.disable_segmentation_rendering()
        pixels = np.full(seg.shape[:2], -1, dtype=int)
        visible = (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM) & (seg[:, :, 0] >= 0)
        pixels[visible] = m.geom_bodyid[seg[:, :, 0][visible]]
        np.savez_compressed(
            folder / "head-gt.npz",
            **{
                name: pixels == i
                for i, name in ep.products.items()
                if (pixels == i).any()
            },
        )
        start = time.monotonic()
        info = {}
        if args.policy == "scripted":
            info["stop"] = scripted(ep, args.item, args.box)
        elif args.policy == "dream":
            from dream_sim import run

            info = run(ep, lambda: frame(args.camera), prompt, args.calls, folder)
        if args.policy != "preview":
            ep.advance(500)
        Image.fromarray(frame("top")).save(folder / "final.png")
        result = (
            ep.result(args.item, args.box)
            if args.policy != "preview"
            else {"status": "preview"}
        )
        result.update(
            info, settings=vars(args), prompt=prompt, seconds=time.monotonic() - start
        )
        result["directory"] = folder.name
        print(json.dumps(result))
        (folder / "result.json").write_text(json.dumps(result, indent=2))
    if args.view:
        from mujoco import viewer

        with viewer.launch_passive(m, d) as window:
            window.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = m.camera("wide").id
            while window.is_running():
                for qpos in ep.history:
                    if not window.is_running():
                        break
                    with window.lock():
                        d.qpos[:] = qpos
                        mj.mj_forward(m, d)
                    window.sync()
                    time.sleep(0.05)
    return result


if __name__ == "__main__":
    main()
