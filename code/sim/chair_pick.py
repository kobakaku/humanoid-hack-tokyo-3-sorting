"""Offline chair pick, verified lift, fixed home, waist turn and stationary box release."""

import argparse
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
from chair import HOME, LABELS, destination
from chair_reach import CLEARANCE, TOLERANCE, Reach, build, replay
from g1 import ROOT
from pick_policy import Rejected, select
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Keep the release IK branch independent of the carrying posture.
PLACE_SEED = np.array([-2.07, 0.27, -0.4, 1.2, 0.4, 1.42, -0.8])
MIN_TURN_GAP = 0.10
PICK_SEED = np.array([-0.8, 0.42, -0.7, 0.74, 0.52, 0.62, -1.12])
# One deterministic program per payload, ordered by physical slot, not paper ID.
# Each row is (yaw degrees, tilt degrees, TCP offset left and toward G1 in mm).
# Cans hang farther below the pinch and need room to tip without clipping the rim.
RELEASE = {
    "caramel": [
        (0, 20, 0, -30),
        (-10, 20, 0, -30),
        (-35, 20, 0, 30),
        (-20, 50, -15, 50),
        (-30, 50, 0, 50),
        (-45, 60, 15, 60),
    ],
    "can": [
        (0, 10, 0, 0),
        (-10, 10, 0, 0),
        (-35, 10, 10, 30),
        (-20, 50, -15, 50),
        (-45, 45, 12, 55),
        (-45, 48, 17, 63),
    ],
}
OPEN, CLOSED = 0.0245, -0.0102


def stage_cartons(m):
    """Stage exposed cartons for a repeatable handoff test, retaining 20 free products."""
    key = m.key("inspect")
    groups = {
        kind: [i for i in range(m.nbody) if m.body(i).name.startswith(kind + "_")]
        for kind in ("caramel", "can", "chips")
    }
    floor = m.geom("basket_floor")
    base = floor.pos + [0, 0, floor.size[2]]

    def place(kind, index, offset, angles=(0, 0, 0)):
        body = m.body(groups[kind][index])
        start = m.jnt_qposadr[body.jntadr[0]]
        key.qpos[start : start + 3] = base + offset
        key.qpos[start + 3 : start + 7] = Rotation.from_euler(
            "xyz", angles, degrees=True
        ).as_quat(scalar_first=True)

    for i in range(3):
        x, y = -0.089, (i - 1) * 0.147
        place("caramel", i, [x, y, 0.0111], (0, 0, 90))
        place("can", i, [x, y, 0.0807])
        place("can", i + 3, [x, y, 0.1978])
        place("caramel", i + 3, [x, y, 0.279], (90, 0, 90))
    for i in range(8):
        place(
            "chips",
            i,
            [0.063, 0.11 if i % 2 else -0.11, 0.0202 + 0.0403 * (i // 2)],
            (0, 0, 90),
        )


def practice_scene(mixed=False, seed=4, *, riser=False, table=False):
    m = build(centered=True, seed=seed, riser=riser, table=table)
    if not mixed:
        stage_cartons(m)
    # These contact assumptions are local to the loaded trial, not hardware values.
    for i in range(m.ngeom):
        if m.geom(i).name.startswith("bin_"):
            # The thin cardboard floor must arrest the drop before the underlying case.
            m.geom_solref[i] = [0.004, 1]
            m.geom_priority[i] = 1
    for pad in ("pad1", "pad2"):
        i = m.body(pad).geomadr[0]
        m.geom_solref[i] = [0.005, 1]
        m.geom_priority[i] = 1
        m.geom_condim[i] = 4
        m.geom_friction[i] = [1.1, 0.005, 0.0001]
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("inspect").id)
    mj.mj_forward(m, d)
    if any(c.dist < -1e-6 for c in d.contact):
        raise Rejected("Initial scene overlap")
    return m


class Transfer(Reach):
    def ik(self, seed, pos, axis, jaws=None):
        """Fit the whole gripper frame for pickup; allow free roll for placement."""
        m, d = self.m, self.d
        q = seed.copy()
        J = np.zeros((6, m.nv))
        base = m.body("left_dex1_base_link").id
        if jaws is not None:
            orient = np.column_stack((axis, jaws, np.cross(axis, jaws)))

        def fk(x):
            q[1:] = x
            d.qpos[self.q] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_camlight(m, d)
            return d.site_xpos[self.tip], d.xmat[base].reshape(3, 3)

        def error(x):
            p, rot = fk(x)
            if jaws is not None:
                return np.r_[
                    p - pos, 0.15 * Rotation.from_matrix(rot @ orient.T).as_rotvec()
                ]
            return np.r_[p - pos, 0.115 * (rot[:, 0] - axis), 0.005 * (x - seed[1:])]

        def jac(x):
            _, rot = fk(x)
            mj.mj_jacSite(m, d, J[:3], J[3:], self.tip)
            if jaws is not None:
                return np.vstack((J[:3, self.arm], 0.15 * J[3:, self.arm]))
            return np.vstack(
                (
                    J[:3, self.arm],
                    0.115 * np.cross(J[3:, self.arm].T, rot[:, 0]).T,
                    0.005 * np.eye(7),
                )
            )

        fit = least_squares(
            error,
            seed[1:],
            jac=jac,
            bounds=(self.lo[1:], self.hi[1:]),
            gtol=1e-7,
            max_nfev=45 if jaws is not None else 120,
        )
        residual = error(fit.x)
        angle = np.linalg.norm(residual[3:6]) / (0.15 if jaws is not None else 0.115)
        if np.linalg.norm(residual[:3]) > TOLERANCE or angle > 0.05235:
            raise Rejected("No matching gripper pose")
        return q

    def pickup_path(self, choice):
        if choice.kind == "caramel":
            return self.approach(choice.center, -choice.up, choice.jaws)
        # Rotate about the measured lid normal, then tip the palm around the
        # closing axis. The can is circular so the pinch azimuth is free.
        grasps = product((10, 20, 25), (0.0, 0.011), (-75, -90, -60, -130))
        if self.riser:
            # Prefer a high diagonal pinch to clear the bags around the raised can.
            grasps = [(25, 0.011, -140), (25, 0.011, -120), *grasps]
        for tilt, rise, azimuth in grasps:
            jaw = Rotation.from_rotvec(choice.up * np.deg2rad(azimuth)).apply(
                choice.jaws
            )
            axis = Rotation.from_rotvec(jaw * np.deg2rad(tilt)).apply(-choice.up)
            try:
                poses = self.approach(choice.center + rise * choice.up, axis, jaw)
            except Rejected:
                continue
            pick, lift, _, above = poses
            if self.edge(above, lift) and self.edge(lift, pick):
                return poses
        raise Rejected("No clear can approach")

    def approach(self, center, axis, jaws):
        seed = np.r_[self.start[0], PICK_SEED]
        poses = []
        for height in (0, 0.08, 0.18, 0.24):
            target = center + [0, 0, height]
            seed = self.ik(seed, target, axis, jaws)
            poses.append(seed)
        return poses

    def placement(self, box, kind):
        # This part is independent of the image, pickup pixel and VLM answer.
        if box is None:
            if not self.table:
                raise Rejected("Table route requires a bare table")
            surface = self.m.geom("table")
            height = {"can": 0.15, "caramel": 0.20}[kind]
            target = surface.pos + [0.15, 0.13, surface.size[2] + height]
            pose = self.ik(np.r_[0.0, PLACE_SEED], target, np.array([0.0, 0.0, -1.0]))
            return np.r_[0.0, HOME], pose, target
        yaw, tilt_deg, dx, dy = RELEASE[kind][box - 1]
        turned = np.r_[np.deg2rad(yaw), HOME]
        target = self.m.geom(f"bin_{box - 1}_floor").pos.copy()
        target[:2] += np.array([dx, dy]) / 1000
        # Clear the front divider with the tilted can on the far-center route.
        target[2] = self.targets[box][2] + 0.01
        if kind == "can" and box == 5:
            target[2] += 0.035
        direction = target - self.pelvis
        direction[2] = 0
        direction /= np.linalg.norm(direction)
        tilt = np.deg2rad(tilt_deg)
        axis = direction * np.sin(tilt) - [0, 0, np.cos(tilt)]
        seed = np.r_[turned[0], PLACE_SEED]
        return turned, self.ik(seed, target, axis), target


class EmptyClose(Rejected):
    """The fingers never established bilateral contact; retract before retrying."""


class Trial:
    """Use simulated contacts for verification. Neither arm nor product is teleported."""

    def __init__(self, planner):
        self.plan = planner
        self.m = m = planner.m
        self.d = d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key("inspect").id)
        mj.mj_step(m, d, nstep=2500)
        mj.mj_forward(m, d)
        self.pads = {m.body("pad1").id, m.body("pad2").id}
        self.products = set(m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE])
        self.dofs = m.jnt_dofadr[m.actuator_trnid[planner.controls, 0]]
        self.frames = []
        self.labels = []
        self.delivered = {}
        obstacles = [m.geom("basket_side1"), m.geom("table")]
        obstacles.extend(m.geom(f"bin_{i - 1}_side1") for i in planner.targets)
        self.rim = max(w.pos[2] + w.size[2] for w in obstacles)
        self.clear_grasp()

    def clear_grasp(self):
        self.obj = None
        self.holding = self.lifted = False
        self.stable = self.lost = self.drift = 0
        self.turn_gap = np.inf

    def relative(self):
        tcp = self.d.site("left_tcp")
        return tcp.xmat.reshape(3, 3).T @ (self.d.xpos[self.obj] - tcp.xpos)

    def monitor(self, gripping):
        m, d = self.m, self.d
        touches = {}
        pairs = d.contact.geom
        for a, b in m.geom_bodyid[pairs[self.plan.robot[pairs].any(axis=1)]]:
            if b in self.pads:
                a, b = b, a
            if not gripping or a not in self.pads or b not in self.products:
                raise Rejected("Unexpected arm or hand contact")
            touches.setdefault(b, set()).add(a)
        if len(touches) > 1 or (
            touches and self.obj is not None and self.obj not in touches
        ):
            raise Rejected("Multiple or changed products in fingers")
        both = bool(touches) and next(iter(touches.values())) == self.pads
        if both and self.obj is None:
            self.obj = next(iter(touches))
        self.stable = self.stable + m.opt.timestep if both else 0
        if self.holding:
            if self.lifted:
                bodies = m.geom_bodyid[pairs]
                for a, b in bodies[(bodies == self.obj).any(axis=1)]:
                    if (b if a == self.obj else a) not in self.pads:
                        raise Rejected("Payload hit an obstacle during transfer")
            self.lost = 0 if both else self.lost + m.opt.timestep
            self.drift = max(
                self.drift, np.linalg.norm(self.relative() - self.reference)
            )
            if self.lost >= 0.025 or self.drift > 0.01:
                raise Rejected("Grip lost or payload slipped")
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise Rejected("Unstable physics")

    def check_turn_gap(self):
        bottom = self.d.xpos[self.obj, 2] - self.extent(self.obj)[2]
        self.turn_gap = min(self.turn_gap, bottom - self.rim)
        if not np.isfinite(bottom) or self.turn_gap < MIN_TURN_GAP:
            raise Rejected("Payload less than 10 cm above the highest box rim")

    def move(self, phase, pose, gap, seconds, gripping=False, *, check_gap=False):
        m, d = self.m, self.d
        start = d.ctrl.copy()
        goal = start.copy()
        goal[self.plan.controls] = pose
        for i in (1, 2):
            goal[m.actuator(f"left_dex1_finger_joint_{i}").id] = gap
        n = round(seconds / m.opt.timestep)
        for k in range(n):
            t = (k + 1) / n
            d.ctrl[:] = start + (goal - start) * t**3 * (10 + t * (-15 + 6 * t))
            mj.mj_step(m, d)
            self.monitor(gripping)
            if check_gap:
                self.check_turn_gap()
            if k % 10 == 0:
                if any(
                    mj.mj_geomDistance(m, d, a, b, 0.01, None) < CLEARANCE
                    for a, b in self.plan.pairs
                ):
                    raise Rejected("Arm self-clearance failed")
                self.frames.append(d.qpos.copy())
                self.labels.append(phase)
        mj.mj_forward(m, d)

    def verify_close(self, choice):
        if self.obj is None:
            raise EmptyClose("No stable two-finger grasp")
        if self.stable < 0.1:
            raise Rejected("Unstable two-finger grasp")
        if not self.m.body(self.obj).name.startswith(choice.kind + "_"):
            raise Rejected("Unexpected product")
        self.reference = self.relative()
        self.holding = True
        self.initial_height = self.d.xpos[self.obj, 2]

    def verify_lift(self):
        if (
            not self.holding
            or self.stable < 0.1
            or self.d.xpos[self.obj, 2] < self.initial_height + 0.03
        ):
            raise Rejected("Lift did not confirm the grasp")
        self.lifted = True

    def verify_pose(self, target):
        self.verify_lift()
        self.check_joints(target)

    def check_joints(self, target):
        if (
            np.max(abs(self.d.qpos[self.plan.q] - target)) > 0.01
            or np.max(abs(self.d.qvel[self.dofs])) > 0.01
        ):
            raise Rejected("Arm or waist did not settle at the handoff pose")

    def extent(self, obj):
        rotation = self.d.xmat[obj].reshape(3, 3)
        geom = self.m.body(obj).geomadr[0]
        size = self.m.geom_size[geom]
        if self.m.geom_type[geom] == mj.mjtGeom.mjGEOM_CYLINDER:
            axis = abs(rotation[:, 2])
            return axis * size[1] + np.sqrt(np.maximum(0, 1 - axis**2)) * size[0]
        return abs(rotation) @ size

    def inside_opening(self, box, obj):
        if box is None:
            floor = self.m.geom("table")
            inside = floor.size[:2]
        else:
            floor = self.m.geom(f"bin_{box - 1}_floor")
            wall = self.m.geom(f"bin_{box - 1}_side1")
            inside = floor.size[:2] - 2 * wall.size[0]
        return np.all(
            abs(self.d.xpos[obj, :2] - floor.pos[:2]) + self.extent(obj)[:2]
            < inside - 0.005
        )

    def release_ready(self, box, target):
        d = self.d
        self.verify_lift()
        if box is None:
            table = self.m.geom("table")
            bottom = d.xpos[self.obj, 2] - self.extent(self.obj)[2]
            if not self.plan.table or bottom <= table.pos[2] + table.size[2]:
                raise Rejected("Payload not clear of bare table")
            self.release_gap = bottom - table.pos[2] - table.size[2]
        v = self.m.body(self.obj).dofadr[0]
        if not (
            self.stable >= 0.2
            and self.inside_opening(box, self.obj)
            and np.linalg.norm(d.site_xpos[self.plan.tip] - target) < TOLERANCE
            and np.linalg.norm(d.qvel[v : v + 3]) < 0.01
            and np.linalg.norm(d.qvel[v + 3 : v + 6]) < 0.2
            and np.max(abs(d.qvel[self.dofs])) < 0.01
        ):
            raise Rejected("Not stationary, held and clear over the requested box")

    def verify_result(self, box):
        m, d = self.m, self.d
        expected = {**self.delivered, self.obj: box}
        for obj, slot in expected.items():
            z, half = d.xpos[obj, 2], self.extent(obj)[2]
            if slot is None:
                floor = m.geom("table")
                if not any(
                    floor.id in pair and obj in m.geom_bodyid[pair]
                    for pair in d.contact.geom
                ):
                    raise Rejected("No direct tabletop support")
            else:
                floor = m.geom(f"bin_{slot - 1}_floor")
                wall = m.geom(f"bin_{slot - 1}_side1")
                if not z + half < wall.pos[2] + wall.size[2]:
                    raise Rejected("Payload above box rim")
            v = m.body(obj).dofadr[0]
            if not (
                self.inside_opening(slot, obj)
                and z - half >= floor.pos[2] + floor.size[2] - 0.001
                and np.linalg.norm(d.qvel[v : v + 3]) < 0.03
                and np.linalg.norm(d.qvel[v + 3 : v + 6]) < 0.5
            ):
                raise Rejected("Placement or settling check failed")
        basket = m.geom("basket_floor")
        others = d.xpos[list(self.products - expected.keys())]
        if not (
            np.all(abs(others[:, :2] - basket.pos[:2]) < basket.size[:2])
            and np.all(others[:, 2] > basket.pos[2])
        ):
            raise Rejected("Another product left the basket")

    def run(self, box, choice):
        p = self.plan
        poses = p.pickup_path(choice)
        self.move(f"Face chair / select {choice.kind}", p.start, OPEN, 0.3)
        self.approach(poses[3])
        self.move("Settle above target", poses[3], OPEN, 0.3)
        self.grasp(choice, poses)
        self.deliver(box, poses, p.placement(box, choice.kind))

    def approach(self, above):
        self.move("Approach", above, OPEN, 1.7)

    def grasp(self, choice, poses):
        pick, lift, _, _ = poses
        self.move("Lower", lift, OPEN, 1.0)
        self.move("Align", pick, OPEN, 0.8)
        self.move("Align", pick, OPEN, 0.3)
        closed = 0.015 if choice.kind == "can" else CLOSED
        self.move("Close", pick, closed, 0.5, True)
        self.move("Verify two-pad contact", pick, closed, 0.3, True)
        self.verify_close(choice)
        self.move("Test lift", lift, closed, 0.85, True)
        self.verify_lift()

    def deliver(self, box, poses, route):
        self.verify_lift()
        closed = self.d.actuator("left_dex1_finger_joint_1").ctrl[0]
        home = np.r_[self.plan.start[0], HOME]
        self.move("Grasp verified / clear basket", poses[2], closed, 0.8, True)
        self.move("Return to home", home, closed, 1.8, True)
        self.move("Home", home, closed, 0.3, True)
        self.verify_pose(home)
        turned, end, target = route
        self.check_turn_gap()
        goal = "table" if box is None else "boxes"
        self.move(f"Turn to {goal}", turned, closed, 2.2, True, check_gap=True)
        self.move("Settle yaw", turned, closed, 0.3, True, check_gap=True)
        self.verify_pose(turned)
        self.check_turn_gap()
        self.move(
            "Move over table" if box is None else "Move over box",
            end,
            closed,
            1.6,
            True,
        )
        self.move("Stop and check clearance", end, closed, 0.4, True)
        self.release_ready(box, target)
        self.holding = False
        self.move("Release", end, OPEN, 0.4, True)
        # Cylinders can rock well after the first floor impact.
        self.move(
            "Settle",
            end,
            OPEN,
            4.4 if self.m.body(self.obj).name.startswith("can_") else 1.4,
        )
        self.verify_result(box)
        self.labels[-1] = "Placement verified"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    dest = ap.add_mutually_exclusive_group()
    dest.add_argument(
        "--box",
        type=int,
        choices=sorted(n for n in LABELS if n),
        default=5,
        help="Confirmed paper number (default: 5)",
    )
    dest.add_argument(
        "--slot",
        type=int,
        choices=range(1, 7),
        help="Physical slot, near row first, left to right",
    )
    dest.add_argument("--suite", action="store_true")
    ap.add_argument("--view", action="store_true")
    ap.add_argument(
        "--staged",
        dest="mixed",
        action="store_false",
        help="Run the staged carton regression instead of the mixed chair pile",
    )
    ap.add_argument("--seed", type=int, default=4, help="Mixed pile seed")
    ap.add_argument(
        "--riser", action="store_true", help="Raise the basket on the white support box"
    )
    ap.add_argument(
        "--vlm",
        type=Path,
        help="Local MLX model. Otherwise use RGB-D ranking, except for the original staged replay.",
    )
    args = ap.parse_args()
    m = practice_scene(args.mixed, args.seed, riser=args.riser)
    planner = Transfer(m)
    folder = ROOT / "results/chair-pick"
    if args.riser:
        folder /= "riser"
    if args.mixed:
        folder /= f"mixed-{args.seed}"
    policy = (
        "Local VLM"
        if args.vlm
        else ("RGB-D geometry" if args.mixed or args.riser else "Recorded VLM choice")
    )
    try:
        name, choice = select(
            m, planner.d, folder, args.vlm, mixed=args.mixed, riser=args.riser
        )
    except Rejected as exc:
        raise SystemExit(f"Stopped before pickup: {exc}") from exc
    print(
        f"{policy}: {name} {choice.kind} at {choice.pixel} | {folder / 'choices.png'}",
        flush=True,
    )
    histories, labels = {}, {}
    slots = range(1, 7) if args.suite else [args.slot or LABELS.index(args.box) + 1]
    for slot in slots:
        trial = Trial(planner)
        try:
            trial.run(slot, choice)
        except Rejected as exc:
            phase = trial.labels[-1] if trial.labels else "plan pickup"
            print(f"{destination(slot)}: STOP ({phase}): {exc}", flush=True)
            continue
        print(
            f"{destination(slot)}: placed | drift {trial.drift * 1000:.2f} mm | min turn gap {trial.turn_gap * 100:.1f} cm | {trial.d.time - 5:.2f} s",
            flush=True,
        )
        histories[slot], labels[slot] = trial.frames, trial.labels
    print(f"Verified placements: {len(histories)}/{len(slots)}", flush=True)
    if args.view and histories:
        replay(m, histories, labels, policy)
    if len(histories) != len(slots):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
