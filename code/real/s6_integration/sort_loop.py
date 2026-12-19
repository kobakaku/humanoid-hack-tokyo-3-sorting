"""Take the named product out of the basket and put it in the numbered box, again and again, without a person steering.

Every pick starts from a new head-camera frame: the basket, the pile and the boxes are measured again, so the robot
knows where it stands relative to them each time. Every motion is planned against that scene (motion.py) and is
only sent if all of it keeps clear of the basket, the boxes and the robot's own body.

  sort_loop.py --orders bag:3,can:2            # plan only: prints what it would do, sends nothing
  sort_loop.py --orders bag:3,can:2 --go       # really move (gantry on, a person at the remote)
  sort_loop.py --orders can:3 --replay frames/ # no robot: recorded frames, to check the logic
  sort_loop.py --stage carry --go              # first check on the robot: arm to the carry posture and back

--orders: product:box pairs, product one of can, bag, caramel. Without --orders the display is read (perceive_vlm).
Ctrl-C stops the motion where it is; the arms are given back to Unitree's controller when the program ends.
"""
import argparse
import sys
import time

import numpy as np

import grasp as grasping
import motion
import perceive_geometry as geometry
import perceive_vlm as vlm
from kinematics import LEFT_ARM, Arm
from robot_io import Robot, Stopped
from scene_types import KINDS, PELVIS_Z, Scene

BOX_MERGE = 0.08          # two sightings of a box closer than this are the same box [m]
EMPTY_GAP = 0.004         # fingers closed tighter than this hold nothing [m]
PILE_DROP = 0.012         # ... unless the pile under the grasp went down by this much [m]
TRIES = 4                 # grasps tried for one order
SURE = 0.8                # an item's kind is trusted from this score on
MAX_TILT = 5.0            # the floor may look this tilted before the camera pose is distrusted [deg] (on the gantry the pelvis hangs 2 to 3 deg off level)
HAND_MISMATCH = 0.04      # the arm may be seen this far from where the joint angles put it [m]
BASKET_DIST = 0.42        # the robot stands with the basket centre this far ahead of the waist [m] (the chair under it must stay clear of the legs)
BOX_DIST = 0.46           # ... and a box centre this far [m]
NEAR_ENOUGH = 0.04        # no walking for less than this [m]
WAIST_COVERS = 1.3        # the feet turn only for what is further to the side than this [rad]
STEP_MAX, TURN_MAX = 0.40, 1.6   # longest single walk [m] and turn [rad]
PER_ROW = 3               # boxes in one row on the table
CARAMEL_GAP = (0.012, 0.055)   # a caramel box holds the fingers this far apart (22 mm thick, 45 mm wide), with slack [m]
START_POSE = np.array([-1.35, 0.57, -0.55, 1.0, 0.57, 0.19, -1.51])   # arm forward and up (the replay starts here)


class Sorter:
    def __init__(self, robot, arm, basket_yaw=0.0, box_yaws=(-0.5, -1.0, -1.5), log=print):
        self.robot, self.arm, self.log = robot, arm, log
        self.basket_yaw, self.box_yaws = basket_yaw, box_yaws
        self.scene = Scene()
        q = robot.q()
        self.q7, self.waist, self.hand = q[LEFT_ARM].copy(), np.array([q[12], q[14]]), motion.HAND_OPEN
        self.planner = motion.Planner(arm, motion.world_of(self.scene), q)

    def _replan(self):
        self.planner = motion.Planner(self.arm, motion.world_of(self.scene), self.robot.q())

    def _play(self, segments, go):
        if go:
            self.robot.follow(segments, self.log)
        else:
            for s in segments:
                self.log(f"  (plan) {s.name}: {len(s.q7)} points, hand {s.hand:.2f}")
        self.q7, self.waist, self.hand = segments[-1].q7[-1].copy(), segments[-1].waist[-1].copy(), segments[-1].hand

    def to_carry(self, go):
        """From wherever the arm is to the carry posture (motion.Planner.route finds a clear way).

        The arm may start touching the model of the robot's own legs (it hangs beside the thigh when Unitree holds it):
        whatever it touches at the start is left out of the check for the first move only.
        """
        P = self.planner
        if np.abs(self.q7 - P.carry).max() < 1e-3:
            return
        touching = self._touching()
        segs = P.route(self.q7, P.carry, self.waist, motion.HAND_OPEN, skip_first=tuple(touching), name="to carry")
        self._play(segs, go)

    def walk(self, dx, dy, dyaw, go, payload=None):
        """Step the feet by (dx, dy) and turn by dyaw, arm in the carry posture, trunk upright. What is known of the scene
        moves the other way in the base frame; it is measured again before anything is planned on it."""
        if not self.robot.can_walk:
            raise motion.Rejected("out of reach, and this robot does not walk")
        n = np.hypot(dx, dy)
        if n > STEP_MAX:
            dx, dy = dx * STEP_MAX / n, dy * STEP_MAX / n
        dyaw = float(np.clip(dyaw, -TURN_MAX, TURN_MAX))
        hand = motion.HAND_CLOSED if payload else motion.HAND_OPEN
        if abs(self.waist[1]) > 1e-3:                               # stand upright before stepping
            self._play([self.planner.turn(self.q7, self.waist, np.array([self.waist[0], 0.0]), hand, payload, name="upright")], go)
        self.log(f"walk: {dx:+.2f} m ahead, {dy:+.2f} m left, turn {np.degrees(dyaw):+.0f} deg")
        if go:
            self.robot.walk(dx, dy, dyaw, self.q7, self.waist, hand)
        c, s = np.cos(-dyaw), np.sin(-dyaw)
        def moved(p):
            v = np.asarray(p, float) - [dx, dy]
            return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
        if self.scene.basket is not None:
            self.scene.basket.center, self.scene.basket.yaw = moved(self.scene.basket.center), self.scene.basket.yaw - dyaw
        for b in self.scene.boxes:
            b.center, b.yaw = moved(b.center), b.yaw - dyaw
        self._replan()

    def stand_for(self, xy, want, go, payload=None):
        """Walk so that the point xy (base frame) is `want` metres from the waist and within what the waist can turn to.
        Returns True if the feet moved."""
        d, az = float(np.hypot(*xy)), float(np.arctan2(xy[1], xy[0]))
        turn = az - float(np.clip(az, -WAIST_COVERS, WAIST_COVERS))
        ahead = d - want
        if abs(ahead) < NEAR_ENOUGH:
            ahead = 0.0
        if ahead == 0.0 and abs(turn) < 0.05:
            return False
        self.walk(ahead * np.cos(az), ahead * np.sin(az), turn, go, payload)
        return True

    def _touching(self):
        """Names of the scene cuboids the arm is next to right now."""
        P = self.planner
        q = P._full(self.q7, self.waist)
        pts, radii = motion.spheres(self.arm, q, motion.HAND_OPEN)
        T = self.arm.fk(q, "torso_link")
        touching = tuple(c.name for c in P.world if motion.clearance(pts, radii, [c], T)[0] < P.margin)
        if touching:
            self.log(f"  the arm starts next to: {', '.join(touching)}")
        return touching

    def face(self, yaw, go, hand=motion.HAND_OPEN, payload=None, name="turn"):
        target = np.array([yaw, 0.0])
        if np.abs(target - self.waist).max() > 1e-3:
            self._play([self.planner.turn(self.q7, self.waist, target, hand, payload, name=name)], go)
            if go:
                self.robot.hold(0.4, self.q7, self.waist, hand)      # let the camera settle

    def survey(self, go):
        """Look at the boxes from the box yaws and remember where each numbered box is."""
        for yaw in self.box_yaws:
            self.face(yaw, go, name="look at the boxes")
            frame = self.robot.frame()
            boxes = geometry.find_boxes(frame)
            for box, number in zip(boxes, vlm.read_box_numbers(frame, boxes)):
                box.number = number
                old = next((b for b in self.scene.boxes if np.linalg.norm(b.center - box.center) < BOX_MERGE), None)
                if old is None:
                    self.scene.boxes.append(box)
                elif old.number is None and number is not None:
                    self.scene.boxes[self.scene.boxes.index(old)] = box
            self.log(f"  yaw {np.degrees(yaw):.0f} deg: boxes {[b.number for b in boxes]}")
        filled = geometry.number_in_row(self.scene.boxes)    # boxes whose label was hidden take their number from the row
        if filled:
            self.log(f"  {filled} box numbers taken from the order of the row")
        self._replan()
        for b in self.scene.boxes:
            self.log(f"box {b.number}: centre {b.center.round(3)}, {np.hypot(*b.center):.2f} m from the waist, top {b.rim_z + PELVIS_Z:.2f} m above the floor")

    def look(self, go, locate=False):
        """Face the basket and measure it and the pile. Returns (frame, items)."""
        if self.scene.basket is not None:                           # it may have moved in the base frame: the feet stepped
            self.basket_yaw = float(np.clip(np.arctan2(*self.scene.basket.center[::-1]), -WAIST_COVERS, WAIST_COVERS))
        self.face(self.basket_yaw, go, name="turn to basket")
        frame = self.robot.frame()
        self._stance(frame)
        basket = geometry.find_basket(frame, previous=self.scene.basket)
        if basket is None:
            raise motion.Rejected("the basket is not in view")
        self.scene.basket = basket
        locate_items = getattr(vlm, "locate_items", None)        # boxes around each product from the VLM, when one is set up
        hints = locate_items(frame.rgb) if locate and locate_items else []
        items = geometry.find_items(frame, basket, hints=hints or None)
        for it, (kind, score) in zip(items, vlm.classify_items(frame.rgb, items)):
            if kind is not None:
                it.kind, it.score = kind, score
        self.scene.items = items
        self._replan()
        self.log(f"basket: centre {basket.center.round(3)} ({np.hypot(*basket.center):.2f} m from the waist), rim {basket.rim_z + PELVIS_Z:.2f} m above the floor; "
                 f"items seen: {', '.join(f'{k} {sum(i.kind == k for i in items)}' for k in KINDS)}")
        return frame, items

    def pick(self, kind, go):
        """Take one item of this kind. Returns its payload size, or None if nothing of the kind could be taken."""
        for attempt in range(TRIES):
            frame, items = self.look(go, locate=True)
            if self.robot.can_walk and np.abs(self.q7 - self.planner.carry).max() < 1e-3 and \
                    self.stand_for(self.scene.basket.center, BASKET_DIST, go):
                frame, items = self.look(go)                        # measured again from the new place
            basket = self.scene.basket
            grasps = grasping.find_grasps(frame, basket, items, kind)
            grasps.sort(key=lambda g: g.item is None or g.item.score < SURE)   # items whose kind is doubtful come last
            if kind == "caramel" and not any(g.item is not None and g.item.score >= SURE for g in grasps):
                # no sure caramel in view: among those read as caramel, the shortest and highest is the best guess
                size = lambda it: float(np.ptp(it.points[:, :2], axis=0).max())
                grasps.sort(key=lambda g: (size(g.item) if g.item is not None else 9.0, -(g.item.top_z if g.item is not None else 0.0)))
            payload = grasping.PAYLOAD[kind]
            top = max(basket.clear_z or basket.rim_z, max((i.top_z for i in items), default=basket.rim_z))
            plan, why = None, "no place to grip"
            for g in grasps:
                try:
                    plan, _ = self.planner.pick(g, self.q7, self.waist, top, payload)
                    chosen = g
                    break
                except motion.Rejected as e:
                    why = str(e).split(" | ")[0]
            if plan is None:
                self.log(f"pick {kind}: no grasp that can be reached ({len(grasps)} found; {why})")
                return None
            tip = chosen.T_base_tcp[:3, 3]
            self.log(f"pick {kind}: grasp at {tip.round(3)}, opening {chosen.width * 1000:.0f} mm, try {attempt + 1}")
            k = next(i for i, s in enumerate(plan) if s.name == "approach") + 1
            self._play(plan[:k], go)                      # the hand is now over the basket, in the camera's view
            if go and getattr(self.robot, "sees_arm", True):
                self._check_hand()
            self._play(plan[k:], go)
            if not go or self._holding(frame, tip):
                gap = self.robot.hand_gap() if go else None
                if kind == "caramel" and gap is not None and not CARAMEL_GAP[0] <= gap <= CARAMEL_GAP[1]:
                    # a bag fragment was read as a caramel box: put it back and look again
                    self.log(f"  the fingers are {gap * 1000:.0f} mm apart: not a caramel box. Putting it back")
                    self._play([motion.Segment("open", self.q7[None], self.waist[None], motion.HAND_OPEN, pause=0.6)], go)
                    continue
                return payload
            self.log("  nothing in the hand: opening and trying again")
            self._play([motion.Segment("open", self.q7[None], self.waist[None], motion.HAND_OPEN, pause=0.4)], go)
        return None

    def _check_hand(self):
        """Compare where the arm is seen with where the joint angles say it is, before the hand goes down between things.

        The centres of the model's forearm, wrist and gripper spheres are projected into the picture. What the depth
        camera measures at those pixels must lie on the model of the arm (on any of its spheres: the forearm may hide
        the hand). If most of them do not, the camera pose or the arm model is off and the reach would miss.
        """
        self.robot.hold(0.3, self.q7, self.waist, self.hand)
        frame = self.robot.frame()
        centres, radii = motion.spheres(self.arm, frame.q, self.hand)
        h, w = frame.depth.shape
        off = []
        for c in centres:
            px = frame.pixel(c)
            if px is None or not (4 <= px[0] < w - 4 and 4 <= px[1] < h - 4):
                continue
            u, v = int(px[0]), int(px[1])
            patch = frame.depth[v - 2:v + 3, u - 2:u + 3]
            patch = patch[patch > 0.1]
            if len(patch) < 6:
                continue
            z = float(np.median(patch))
            cam = np.array([(u - frame.K[0, 2]) / frame.K[0, 0] * z, (v - frame.K[1, 2]) / frame.K[1, 1] * z, z, 1.0])
            seen = (frame.T_base_cam @ cam)[:3]
            off.append(float(np.min(np.linalg.norm(centres - seen, axis=1) - radii)))    # distance from the model's surface
        if len(off) < 3:
            self.log("  hand check: the arm is not in view (nothing compared)")
            return
        off = np.array(off)
        on_arm = np.abs(off) < HAND_MISMATCH
        self.log(f"  hand check: {int(on_arm.sum())} of {len(off)} points of the arm are seen where the joint angles put them (median {np.median(np.abs(off)) * 1000:.0f} mm off)")
        if on_arm.mean() < 0.5:
            raise Stopped(f"the arm is not seen where the joint angles put it (median {np.median(np.abs(off)) * 1000:.0f} mm off)")

    def _holding(self, before, tip):
        gap = self.robot.hand_gap()
        if gap is not None and gap > EMPTY_GAP:
            return True
        # thin things (the sealed end of a bag) close the fingers almost fully: see whether the pile went down there
        after = self.robot.frame()
        def height(frame):
            pts, _ = frame.points()
            near = np.hypot(pts[:, 0] - tip[0], pts[:, 1] - tip[1]) < 0.03
            return np.percentile(pts[near, 2], 90) if near.sum() > 30 else None
        h0, h1 = height(before), height(after)
        return h0 is not None and h1 is not None and h0 - h1 > PILE_DROP

    def _stance(self, frame):
        """Where the robot stands, from the floor seen in this frame: pelvis height and how level the camera model is."""
        floor = geometry.find_floor(frame)
        if floor.count:
            self.log(f"  floor: pelvis {-floor.z:.3f} m above it, tilt {np.degrees(floor.tilt):.1f} deg")
            if np.degrees(floor.tilt) > MAX_TILT:
                raise motion.Rejected(f"the floor looks tilted by {np.degrees(floor.tilt):.1f} deg: the camera pose is not what the joint angles say")
        return floor

    def _measure_box(self, number, payload, go):
        """Turn to the box and measure it again from there, so the place is planned on what is seen now."""
        box = next((b for b in self.scene.boxes if b.number == number), None)
        if box is None:
            # not seen yet: work out from the row where it should stand, and look there
            box = geometry.expect_box(self.scene.boxes, number, per_row=PER_ROW)
            if box is None:
                raise motion.Rejected(f"box {number} has not been seen and cannot be placed from the boxes that were")
            box.number = number
            self.scene.boxes.append(box)
            self._replan()
            self.log(f"  box {number} not seen yet: expected at {np.round(box.center, 3)} from the order of the row")
        aim = np.array([self.planner.aim(box.center), 0.0])
        if np.abs(aim - self.waist).max() > 1e-3:
            self._play([self.planner.turn(self.q7, self.waist, aim, motion.HAND_CLOSED, payload, name="turn to box")], go)
        if not go:
            return box
        self.robot.hold(0.4, self.q7, self.waist, motion.HAND_CLOSED)
        frame = self.robot.frame()
        seen = geometry.find_boxes(frame)
        for b, n in zip(seen, vlm.read_box_numbers(frame, seen)):
            b.number = n
        new = next((b for b in seen if b.number == number), None) or next((b for b in seen if np.linalg.norm(b.center - box.center) < BOX_MERGE), None)
        if new is None:
            self.log(f"  box {number} is not seen from here: using where it was")
            return box
        new.number = number
        self.log(f"  box {number} measured again: moved {np.linalg.norm(new.center - box.center) * 1000:.0f} mm, top {new.rim_z + PELVIS_Z:.3f} m above the floor")
        self.scene.boxes[self.scene.boxes.index(box)] = new
        self._replan()
        return new

    def place(self, number, payload, go, flat=False):
        box = self._measure_box(number, payload, go)
        try:
            segs, _ = self.planner.place(box, self.waist, payload, flat=flat)
        except motion.Rejected as e:
            if not self.robot.can_walk:
                raise
            self.log(f"  box {number} is out of reach from here ({str(e).split(' | ')[0]}): stepping closer")
            self.face(float(np.clip(self.waist[0], -WAIST_COVERS, WAIST_COVERS)), go, motion.HAND_CLOSED, payload)
            self.stand_for(box.center, BOX_DIST, go, payload)
            box = self._measure_box(number, payload, go)
            segs, _ = self.planner.place(box, self.waist, payload, flat=flat)
        if go:
            gap = self.robot.hand_gap()
            if gap is not None and gap < EMPTY_GAP / 2:
                raise motion.Rejected("the item was lost on the way")
        self.log(f"place in box {number} at {box.center.round(3)}")
        self._play(segs, go)

    def stage_carry(self, go, wait):
        """First check on the robot: measure the basket, raise the arm to the carry posture, wait, and take it back."""
        if abs(self.waist[0] - self.basket_yaw) < 0.05:
            self.look(go)
        P = self.planner
        q0 = self.q7.copy()
        touching = self._touching()
        up = P.route(q0, P.carry, self.waist, motion.HAND_OPEN, skip_first=touching, name="to carry")
        self._play(up, go)
        wait()
        back = [motion.Segment("back", s.q7[::-1], s.waist[::-1], s.hand) for s in up[::-1]]
        self._play(back, go)

    def run(self, orders, go):
        # The basket is measured before the arm moves at all: it stands right in front of the hand.
        if abs(self.waist[0] - self.basket_yaw) < 0.05:
            self.look(go)
        self.to_carry(go)
        self.survey(go)
        done = 0
        for kind, number in orders:
            t0 = time.time()
            try:
                payload = self.pick(kind, go)
                if payload is None:
                    continue
                self.place(number, payload, go, flat=kind == "bag")
                done += 1
                self.log(f"{kind} -> box {number}: done in {time.time() - t0:.0f} s")
            except motion.Rejected as e:
                self.log(f"{kind} -> box {number}: not possible: {e}")
                self.to_carry(go)
        self.face(self.basket_yaw, go)
        return done


class Replay(Robot):
    """No robot: joint commands are taken as reached at once, and the camera shows recorded frames.

    Frames are <dir>/<name>_rgb.png + <name>_depth.npz; the frame whose name ends in yaw<degrees> nearest to the
    current waist yaw is shown (a name without it counts as yaw 0).
    """
    sees_arm = False        # the recorded pictures do not show the arm where the replayed joints put it

    def __init__(self, arm, folder):
        import re
        from pathlib import Path
        import cv2
        self.arm = arm
        self._q = np.zeros(29)
        self._q[LEFT_ARM] = START_POSE
        self._hand = 1.0
        self.frames = []
        for f in sorted(Path(folder).glob("*_depth.npz")):
            name = f.name[:-10]
            m = re.search(r"yaw(-?\d+(?:\.\d+)?)", name)
            d = np.load(f)
            rgb = cv2.cvtColor(cv2.imread(str(f.with_name(name + "_rgb.png"))), cv2.COLOR_BGR2RGB)
            self.frames.append((np.radians(float(m.group(1))) if m else 0.0, rgb, d["depth"], d["K"]))

    def q(self):
        return self._q.copy()

    def command(self, q7, waist, hand):
        self._q[LEFT_ARM], self._q[12], self._q[14], self._hand = q7, waist[0], waist[1], hand

    def tick(self, dt):
        pass

    def hold(self, seconds, q7, waist, hand):
        self.command(q7, waist, hand)

    def frame(self):
        from scene_types import Frame
        yaw, rgb, depth, K = min(self.frames, key=lambda f: abs(f[0] - self._q[12]))
        q = self._q.copy()
        q[12], q[14] = yaw, 0.0
        return Frame(rgb=rgb, depth=depth, K=K, T_base_cam=self.arm.T_base_cam(q), q=q)

    def hand_gap(self):
        return 0.03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="", help="product:box pairs, e.g. bag:3,can:2")
    ap.add_argument("--go", action="store_true", help="really send the motions")
    ap.add_argument("--replay", default=None, help="folder of recorded frames instead of the robot")
    ap.add_argument("--basket-yaw", type=float, default=0.0, help="waist yaw that faces the basket, deg")
    ap.add_argument("--box-yaws", default="-30,-60,-90", help="waist yaws from which the boxes are looked at, deg")
    ap.add_argument("--stage", choices=["all", "carry"], default="all", help="carry: only raise the arm to the carry posture, wait for Enter, and take it back")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    orders = []
    for pair in filter(None, a.orders.split(",")):
        kind, number = pair.split(":")
        if kind not in KINDS:
            sys.exit(f"unknown product '{kind}': use one of {KINDS}")
        orders.append((kind, int(number)))
    arm = Arm()
    if a.replay:
        robot = Replay(arm, a.replay)
    else:
        from robot_io import RealG1
        robot = RealG1(arm, a.iface)
    box_yaws = [np.radians(float(v)) for v in a.box_yaws.split(",")]
    sorter = Sorter(robot, arm, np.radians(a.basket_yaw), box_yaws)
    go = a.go or bool(a.replay)
    if a.go and not a.replay:
        robot.engage()
    try:
        if a.stage == "carry":
            sorter.stage_carry(go, (lambda: input("in the carry posture. Enter takes the arm back. ")) if a.go and not a.replay else (lambda: None))
            print("carry stage done" + ("" if go else " (plan only: nothing was sent)"))
            return
        if not orders:
            kind, number = vlm.read_order(robot.frame().rgb)
            if kind is None or number is None:
                sys.exit("the display could not be read: give --orders")
            orders = [(kind, number)]
        done = sorter.run(orders, go)
        print(f"{done} of {len(orders)} orders done" + ("" if go else " (plan only: nothing was sent)"))
    except Stopped as e:
        print(f"stopped: {e}")
    except KeyboardInterrupt:
        print("stopped by Ctrl-C")
    finally:
        if a.go and not a.replay:
            robot.release()


if __name__ == "__main__":
    main()
