"""Plan the left-arm and waist motion of one pick and one place, and check it against the scene.

The robot is a set of spheres on the left forearm, wrist, gripper and fingers (plus spheres for what it holds).
The scene is a set of upright boxes: basket walls, destination box walls, the table under them, and the robot's
own trunk and legs. A motion is accepted only if every sampled posture keeps MARGIN between the two.

A plan is a list of Segment(name, q7 [N, 7], waist [N, 2], hand, pause): joint-space paths for the seven left-arm
joints and the waist (yaw, pitch), sampled finely enough to be sent point by point.
The arm is short: with the tool pointing down it reaches about 0.4 m from the waist axis. So the waist turns to
face each target and leans forward (pitch) as far as needed to reach into the basket.
"""
from dataclasses import dataclass

import numpy as np

from kinematics import LEFT_ARM, MOTORS, pose, tool_pose

MARGIN = 0.012            # required distance between the robot spheres and the scene [m]
BODY_MARGIN = 0.005       # required distance to the robot's own trunk and legs: their shape is known, unlike the scene [m]
PAYLOAD_MARGIN = -0.010   # what the hand holds may brush a wall this deep: a hanging bag gives way, the arm must not [m]
STEP = 0.03               # largest joint change between two samples of a path [rad]
LINE_STEP = 0.01          # sample spacing of straight tool moves [m]
MAX_JUMP = 0.35           # largest joint change between two samples of a straight move: more means another IK branch
SETTLE = 0.6              # wait before reaching down between things [s]
PRE_BACK = 0.10           # the tool stops this far before the grasp, along the approach [m]
OVER_RIM = 0.06           # the lowest point of the hand and of what it holds passes this far above rims [m]
AIM_AZIMUTH = 0.35        # the waist is turned so the target sits this far to the left of the torso's forward [rad]
YAW_RANGE = (-2.4, 2.4)   # waist yaw used [rad] (the joint allows 2.618)
LEANS = (0.0, 0.15, 0.3, 0.4)   # forward leans (waist pitch) tried in this order [rad]
HAND_OPEN, HAND_CLOSED = 1.0, 0.0
# Postures the arm can pass through when the straight way is blocked (zero is upper arm down, forearm forward):
# arm out to the side, out to the side with the forearm up, forearm up in front, arm forward and up.
VIA = ([0.2, 1.2, 0.0, 1.4, 0.0, 0.0, 0.0], [0.2, 1.2, 0.0, -0.9, 0.0, 0.0, 0.0], [0.2, 0.25, 0.0, -0.9, 0.0, 0.0, 0.0],
       [-1.35, 0.57, -0.55, 1.0, 0.57, 0.19, -1.51])
# Carry posture: the tool in the torso frame (waist at 0), high enough to pass over the box flaps.
CARRY_TCP = np.array([0.30, 0.21, 0.30])          # empty hand over the basket: low, so the body sways less
CARRY_HIGH_TCP = np.array([0.29, 0.21, 0.42])     # with an item: high enough to pass over the box flaps
CARRY_APPROACH = np.array([0.8, 0.0, -0.6])

# (link, point in the link frame, radius)
ARM_SPHERES = [
    ("left_elbow_link", (0.0, 0.0, 0.0), 0.045), ("left_elbow_link", (0.05, 0.0, -0.005), 0.042),
    ("left_wrist_roll_link", (0.0, 0.0, 0.0), 0.040), ("left_wrist_pitch_link", (0.0, 0.0, 0.0), 0.040),
    ("left_wrist_yaw_link", (0.0, 0.0, 0.0), 0.040),
    ("left_dex1_base_link", (0.0, 0.0, 0.0), 0.042), ("left_dex1_base_link", (0.045, 0.0, 0.0), 0.042),
]
# The right arm is held where it is, but it turns with the waist: it must clear the scene too (not the body it hangs beside).
RIGHT_SPHERES = [("right_elbow_link", (0.0, 0.0, 0.0), 0.045), ("right_elbow_link", (0.05, 0.0, -0.005), 0.042),
                 ("right_wrist_roll_link", (0.0, 0.0, 0.0), 0.040), ("right_wrist_yaw_link", (0.0, 0.0, 0.0), 0.040),
                 ("right_wrist_yaw_link", (0.06, 0.0, 0.0), 0.045), ("right_wrist_yaw_link", (0.12, 0.0, 0.0), 0.040)]
FINGER_X = (0.090, 0.115, 0.140)   # along the approach axis, in left_dex1_base_link
FINGER_R = 0.012
GAP_OPEN, GAP_CLOSED = 0.090, 0.006


@dataclass
class Cuboid:
    name: str
    center: np.ndarray    # [x, y, z]
    half: np.ndarray      # half sizes along its own axes
    yaw: float = 0.0      # rotation about z
    frame: str = "base"   # "base": fixed in the scene; "torso": moves with the waist (the robot's own trunk)


@dataclass
class Segment:
    name: str
    q7: np.ndarray        # [N, 7]
    waist: np.ndarray     # [N, 2] waist yaw and pitch
    hand: float           # 0 closed .. 1 open, set at the start of the segment
    pause: float = 0.0    # wait after the segment [s]


class Rejected(Exception):
    """No motion that keeps the required distances."""


def walls(name, center, size, yaw, z0, z1, thick=0.02):
    """Four wall cuboids of an open-top container with inner opening size [a, b] (a along yaw)."""
    c, s = np.cos(yaw), np.sin(yaw)
    ex, ey = np.array([c, s]), np.array([-s, c])
    a, b = size[0] / 2, size[1] / 2
    zc, hz = (z0 + z1) / 2, (z1 - z0) / 2
    out = []
    for k, (d, off, half) in enumerate([(ex, a + thick / 2, (thick / 2, b + thick)), (ex, -a - thick / 2, (thick / 2, b + thick)),
                                        (ey, b + thick / 2, (a + thick, thick / 2)), (ey, -b - thick / 2, (a + thick, thick / 2))]):
        p = np.asarray(center, float) + d * off
        out.append(Cuboid(f"{name}_wall{k}", np.array([p[0], p[1], zc]), np.array([half[0], half[1], hz]), yaw))
    return out


def world_of(scene, body=True):
    """Cuboids for everything the arm must not touch."""
    out = []
    if scene.basket is not None:
        b = scene.basket
        out += walls("basket", b.center, b.size, b.yaw, b.floor_z, b.rim_z, thick=0.03)   # the walls lean inwards below the rim
        out.append(Cuboid("basket_floor", np.array([*b.center, b.floor_z - 0.2]), np.array([b.size[0] / 2 + 0.03, b.size[1] / 2 + 0.03, 0.2]), b.yaw))
    for box in scene.boxes:
        label = f"box{box.number if box.number is not None else '?'}"
        out += walls(label, box.center, box.size, box.yaw, box.floor_z, box.rim_z, thick=0.01)
        out.append(Cuboid(f"{label}_table", np.array([*box.center, box.floor_z - 0.2]), np.array([box.size[0] / 2 + 0.05, box.size[1] / 2 + 0.05, 0.2]), box.yaw))
    if body:   # trunk and head (turn with the waist), pelvis and legs (fixed)
        out.append(Cuboid("trunk", np.array([0.0, 0.0, 0.20]), np.array([0.10, 0.12, 0.28]), 0.0, "torso"))   # in torso_link
        out.append(Cuboid("legs", np.array([0.0, 0.0, -0.45]), np.array([0.11, 0.15, 0.42]), 0.0))
    return out


def spheres(arm, q, hand=HAND_OPEN, payload=None):
    """Sphere centres [N, 3] and radii [N] of the left forearm, wrist and gripper at joint angles q (29).

    payload: (length, radius) of what hangs from the fingers, straight down from the tool point.
    """
    T = {}
    P, R = [], []
    for link, p, r in ARM_SPHERES:
        if link not in T:
            T[link] = arm.fk(q, link)
        P.append(T[link] @ np.append(p, 1.0))
        R.append(r)
    Tb = T["left_dex1_base_link"]
    half = (GAP_CLOSED + hand * (GAP_OPEN - GAP_CLOSED)) / 2 + FINGER_R
    for x in FINGER_X:
        for sy in (-1, 1):
            P.append(Tb @ np.array([x, sy * half, 0.0, 1.0]))
            R.append(FINGER_R)
    P = [p[:3] for p in P]
    if payload is not None:
        length, radius = payload
        tcp = arm.tcp(q)[:3, 3]
        n = max(1, int(np.ceil(length / max(radius, 0.02))))
        for k in range(n + 1):
            P.append(tcp + np.array([0, 0, -length * k / n]))
            R.append(radius)
    return np.array(P), np.array(R)


def clearance(P, R, world, T_base_torso=None, skip=()):
    """Smallest distance between any sphere and any cuboid (negative: inside), and the name of that cuboid.

    T_base_torso: pose of torso_link, for the cuboids that move with the waist.
    """
    best, who = np.inf, None
    P_torso = None
    for c in world:
        if any(c.name.startswith(s) for s in skip):
            continue
        if c.frame == "torso":
            if P_torso is None:
                Ti = np.linalg.inv(T_base_torso if T_base_torso is not None else np.eye(4))
                P_torso = P @ Ti[:3, :3].T + Ti[:3, 3]
            pts = P_torso
        else:
            pts = P
        cs, sn = np.cos(c.yaw), np.sin(c.yaw)
        d = pts - c.center
        local = np.stack([cs * d[:, 0] + sn * d[:, 1], -sn * d[:, 0] + cs * d[:, 1], d[:, 2]], 1)
        over = np.abs(local) - c.half
        outside = np.linalg.norm(np.maximum(over, 0), axis=1)
        inside = np.minimum(over.max(1), 0)
        dist = (outside + inside - R).min()
        if dist < best:
            best, who = float(dist), c.name
    return best, who


def joint_line(qa, qb, step=STEP):
    """Points from qa to qb (inclusive), no joint moving more than step between points."""
    qa, qb = np.asarray(qa, float), np.asarray(qb, float)
    n = max(1, int(np.ceil(np.abs(qb - qa).max() / step)))
    return qa + (qb - qa) * np.linspace(0, 1, n + 1)[:, None]


class Planner:
    def __init__(self, arm, world, q29, margin=MARGIN):
        """q29: the measured joint angles; the right arm, waist roll and pitch stay as they are in it."""
        self.arm, self.world, self.margin = arm, world, margin
        self.body_world = [c for c in world if c.name in ("trunk", "legs")]
        self.scene_world = [c for c in world if c.name not in ("trunk", "legs")]
        self.q = np.asarray(q29, float).copy()
        self.carry = self._carry_pose(CARRY_TCP)
        self.carry_high = self._carry_pose(CARRY_HIGH_TCP)

    def _full(self, q7, waist):
        q = self.q.copy()
        q[LEFT_ARM] = q7
        q[12], q[14] = waist[0], waist[1]
        return q

    def _carry_pose(self, tcp):
        """Arm angles of the carry posture (the same in the torso frame for every waist angle)."""
        q = self.q.copy()
        q[12:15] = 0.0
        seed = np.array([-1.35, 0.57, -0.55, 1.0, 0.57, 0.19, -1.51])
        q[LEFT_ARM] = seed
        q7, ok, err = self.arm.ik(tool_pose(tcp, CARRY_APPROACH), q, free_roll=True, rest=seed)
        if not ok:
            raise Rejected(f"carry posture not reachable (error {err})")
        return q7

    def check(self, q7, waist, hand, payload=None, skip=(), what=""):
        q = self._full(q7, waist)
        P, R = spheres(self.arm, q, hand, payload)
        n = len(P) - (0 if payload is None else self._payload_spheres(payload))
        T_torso = self.arm.fk(q, "torso_link")
        d, who = clearance(P[:n], R[:n], self.scene_world, T_torso, skip)
        if d < self.margin:
            raise Rejected(f"{what}: {d * 1000:.0f} mm from {who}")
        right = np.array([(self.arm.fk(q, link) @ np.append(p, 1.0))[:3] for link, p, _ in RIGHT_SPHERES])
        dr, who_r = clearance(right, np.array([r for _, _, r in RIGHT_SPHERES]), self.scene_world, T_torso, skip)
        if dr < self.margin:
            raise Rejected(f"{what}: right arm {dr * 1000:.0f} mm from {who_r}")
        db, who = clearance(P[:n], R[:n], self.body_world, T_torso, skip)
        if db < BODY_MARGIN:
            raise Rejected(f"{what}: {db * 1000:.0f} mm from {who}")
        d = min(d, db)
        if n < len(P):
            dp, who = clearance(P[n:], R[n:], self.world, T_torso, skip)
            if dp < PAYLOAD_MARGIN:
                raise Rejected(f"{what}: the held item is {dp * 1000:.0f} mm from {who}")
        return d

    @staticmethod
    def _payload_spheres(payload):
        length, radius = payload
        return max(1, int(np.ceil(length / max(radius, 0.02)))) + 1

    def check_path(self, q7s, waists, hand, payload=None, skip=(), what=""):
        worst = np.inf
        for q7, w in zip(q7s, waists):
            worst = min(worst, self.check(q7, w, hand, payload, skip, what))
        return worst

    def aim(self, xy):
        """Waist yaw that puts xy a little to the left of the torso's forward."""
        return float(np.clip(np.arctan2(xy[1], xy[0]) - AIM_AZIMUTH, *YAW_RANGE))

    def turn(self, q7, w0, w1, hand, payload=None, name="turn"):
        """Waist move from (yaw, pitch) w0 to w1 with the arm held in q7."""
        waists = joint_line(w0, w1, STEP)
        q7s = np.repeat(np.asarray(q7, float)[None], len(waists), 0)
        self.check_path(q7s, waists, hand, payload, what=name)
        return Segment(name, q7s, waists, hand)

    def joints(self, qa, qb, waist, hand, payload=None, skip=(), name="move"):
        q7s = joint_line(qa, qb)
        waists = np.repeat(np.asarray(waist, float)[None], len(q7s), 0)
        self.check_path(q7s, waists, hand, payload, skip, what=name)
        return Segment(name, q7s, waists, hand)

    def together(self, qa, wa, qb, wb, hand, payload=None, name="move"):
        """Arm and waist moving at the same time, from (qa, wa) to (qb, wb)."""
        path = joint_line(np.concatenate([qa, wa]), np.concatenate([qb, wb]))
        self.check_path(path[:, :7], path[:, 7:], hand, payload, what=name)
        return Segment(name, path[:, :7], path[:, 7:], hand)

    def route(self, qa, qb, waist, hand, payload=None, skip_first=(), name="move"):
        """Joint moves from qa to qb: straight if that is clear, else by way of the postures in VIA (fewest moves first).

        skip_first: cuboids left out of the check for the first move only (what the arm already touches at qa).
        """
        nodes = [np.asarray(qa, float)] + [np.asarray(v, float) for v in VIA] + [np.asarray(qb, float)]
        goal = len(nodes) - 1
        prev, frontier, edges = {0: None}, [0], {}
        while frontier and goal not in prev:
            nxt = []
            for i in frontier:
                for j in ([goal] + list(range(1, goal))):
                    if j in prev:
                        continue
                    try:
                        edges[(i, j)] = self.joints(nodes[i], nodes[j], waist, hand, payload, skip_first if i == 0 else (), name)
                    except Rejected:
                        continue
                    prev[j] = i
                    nxt.append(j)
                    if j == goal:
                        break
                if goal in prev:
                    break
            frontier = nxt
        if goal not in prev:
            raise Rejected(f"{name}: no clear way, also not by way of the standard postures")
        path, j = [], goal
        while prev[j] is not None:
            path.append(edges[(prev[j], j)])
            j = prev[j]
        return path[::-1]

    def line(self, q7, T0, T1, waist, hand, payload=None, skip=(), name="line", free_roll=False):
        """Straight tool move from pose T0 to T1 (same orientation), starting at arm angles q7."""
        dist = np.linalg.norm(T1[:3, 3] - T0[:3, 3])
        n = max(1, int(np.ceil(dist / LINE_STEP)))
        out, cur = [np.asarray(q7, float)], np.asarray(q7, float)
        for k in range(1, n + 1):
            T = T1.copy()
            T[:3, 3] = T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * k / n
            nxt, ok, err = self.arm.ik(T, self._full(cur, waist), free_roll=free_roll, rest=cur)
            if not ok:
                raise Rejected(f"{name}: no IK at {k}/{n} (error {err[0] * 1000:.0f} mm, {err[1]:.2f} rad)")
            if np.abs(nxt - cur).max() > MAX_JUMP:
                raise Rejected(f"{name}: joint jump {np.abs(nxt - cur).max():.2f} rad at {k}/{n}")
            out += list(joint_line(cur, nxt)[1:])
            cur = nxt
        q7s = np.array(out)
        waists = np.repeat(np.asarray(waist, float)[None], len(q7s), 0)
        self.check_path(q7s, waists, hand, payload, skip, what=name)
        return Segment(name, q7s, waists, hand)

    def solve(self, T, waist, seed, name, free_roll=False):
        q7, ok, err = self.arm.ik(T, self._full(seed, waist), free_roll=free_roll, rest=seed, seeds=[self.carry])
        if not ok:
            raise Rejected(f"{name}: no IK (error {err[0] * 1000:.0f} mm, {err[1]:.2f} rad)")
        return q7

    def pick(self, grasp, q7_now, waist_now, top_z, payload=None):
        """Segments from the current posture to holding the item in the carry posture, and the waist angles used.

        top_z: height everything must pass above when moving sideways (the basket rim or the pile, whichever is higher).
        payload: (length, radius) of the item once it hangs from the fingers.
        Tries the forward leans in LEANS and takes the first that works.
        """
        why = []
        flip = np.diag([1.0, -1.0, -1.0, 1.0])    # the same grasp with the two fingers swapped
        for lean in LEANS:
            for T in (grasp.T_base_tcp, grasp.T_base_tcp @ flip):
                try:
                    return self._pick(T, grasp.width, q7_now, np.asarray(waist_now, float), top_z, payload, lean)
                except Rejected as e:
                    why.append(f"lean {lean:.2f}: {e}")
        raise Rejected(" | ".join(why[::2]))

    def _pick(self, T, width, q7_now, waist_now, top_z, payload, lean):
        a = T[:3, 0]
        waist = np.array([self.aim(T[:3, 3]), lean])
        hand = float(np.clip((width - GAP_CLOSED) / (GAP_OPEN - GAP_CLOSED), 0.2, 1.0))
        back = PRE_BACK
        if a[2] < -0.2:   # coming from above: start high enough to be over the rim
            back = max(back, (top_z + OVER_RIM - T[2, 3]) / -a[2])
        T_pre = T.copy()
        T_pre[:3, 3] = T[:3, 3] - a * back
        segs = []
        if np.abs(np.asarray(q7_now) - self.carry).max() > 1e-3:
            segs.append(self.joints(q7_now, self.carry, waist_now, HAND_OPEN, name="to carry"))
        if np.abs(waist - waist_now).max() > 1e-3:
            segs.append(self.turn(self.carry, waist_now, waist, HAND_OPEN, name="turn to basket"))
        q_pre = self.solve(T_pre, waist, self.carry, "pre-grasp")
        approach = self.joints(self.carry, q_pre, waist, hand, name="approach")
        approach.pause = SETTLE                    # the body sways after the arm swings out: let it settle before going down
        segs.append(approach)
        down = self.line(q_pre, T_pre, T, waist, hand, name="reach", skip=("basket_floor",))
        segs.append(down)
        q_at = down.q7[-1]
        segs.append(Segment("close", q_at[None], waist[None], HAND_CLOSED, pause=0.8))
        # Straight up until the item hangs clear of the pile if the arm reaches that high there, else as high as it reaches;
        # the rest of the way up is the move to the carry posture, which stays over the basket.
        full = top_z + OVER_RIM + (payload[0] if payload else 0.0)
        last = None
        for z in sorted({max(T[2, 3] + 0.08, full), max(T[2, 3] + 0.08, top_z + 0.15), max(T[2, 3] + 0.08, top_z + 0.10), T[2, 3] + 0.08}, reverse=True):
            T_up = T.copy()
            T_up[2, 3] = z
            try:
                up = self.line(q_at, T, T_up, waist, HAND_CLOSED, name="lift")   # the item is not counted until it is clear of the pile
                back = self.joints(up.q7[-1], self.carry_high, waist, HAND_CLOSED, payload, name="to carry (loaded)")
                return segs + [up, back], waist
            except Rejected as e:
                last = e
        raise last

    def place(self, box, waist_now, payload=None, drop=0.03, flat=False):
        """Segments from the carry posture to releasing over the box and back to carry, and the waist angles used.

        flat: what is held is flat and wider than the box is across (a chips bag). It hangs with its face across the
        finger closing direction, so the fingers are turned to close along the label side of the box: the bag then
        goes in along the long side of the opening. If the arm cannot turn that far, the roll is left free.
        """
        why = []
        for lean in LEANS:
            try:
                return self._place(box, np.asarray(waist_now, float), payload, drop, lean, flat)
            except Rejected as e:
                why.append(f"lean {lean:.2f}: {e}")
        raise Rejected(" | ".join(why))

    def _place(self, box, waist_now, payload, drop, lean, flat=False):
        length = payload[0] if payload else 0.05
        waist = np.array([self.aim(box.center), lean])
        upright = np.array([waist[0], 0.0])               # turn upright: leaning, what hangs from the hand would sweep the near boxes
        segs = [self.turn(self.carry_high, waist_now, upright, HAND_CLOSED, payload, name="turn to box")]
        if payload:   # a bag is wider than the box and folds as it goes in: over the box it counts as no wider than the opening
            payload = (payload[0], min(payload[1], max(0.02, min(box.size) / 2 - 0.035)))
        heading = waist[0] + AIM_AZIMUTH
        towards = -np.asarray(box.center, float) / max(np.linalg.norm(box.center), 1e-6)   # from the box to the robot
        room = max(0.0, min(box.size) / 2 - 0.04)       # the release point may sit this far off the middle of the opening
        deep = np.array([-np.sin(box.yaw), np.cos(box.yaw)])       # along the longer side of the opening there is more room
        deep = deep * (np.sign(deep @ towards) or 1.0)
        long_room = 0.03 if flat else box.size[1] / 2 - 0.045
        offsets = [np.zeros(2), towards * min(0.03, room), towards * room] + ([deep * long_room / 2, deep * long_room] if long_room > room else [])
        found, last = None, None
        for off in offsets:
            xy = np.asarray(box.center, float) + off
            for tilt in (0.0, 0.3, 0.6, 0.9, 1.2):      # straight down first, then leaning forward more and more
                ax = np.array([np.sin(tilt) * np.cos(heading), np.sin(tilt) * np.sin(heading), -np.cos(tilt)])
                reach = length * np.cos(tilt)           # how far the held item hangs below the tool
                along = np.array([np.cos(box.yaw), np.sin(box.yaw), 0.0])
                for closing in ([along, -along, None] if flat else [None]):
                    T_over = tool_pose([xy[0], xy[1], box.rim_z + OVER_RIM + reach], ax, closing)
                    T_low = T_over.copy()
                    T_low[2, 3] = max(box.rim_z + drop + min(reach, 0.10), box.rim_z + 0.02)
                    free = closing is None
                    try:
                        q_over = self.solve(T_over, waist, self.carry_high, "over the box", free_roll=free)
                        move = self.together(self.carry_high, upright, q_over, waist, HAND_CLOSED, payload, name="over the box")
                        low = self.line(q_over, T_over, T_low, waist, HAND_CLOSED, payload, name="lower", free_roll=free)
                        found = (q_over, move, low)
                        break
                    except Rejected as e:
                        last = e
                if found:
                    break
            if found:
                break
        if not found:
            raise Rejected(f"place: {last}")
        q_over, move, low = found
        segs += [move, low, Segment("release", low.q7[-1][None], waist[None], HAND_OPEN, pause=0.6)]
        segs.append(self.joints(low.q7[-1], q_over, waist, HAND_OPEN, name="raise"))
        try:
            segs.append(self.together(q_over, waist, self.carry, upright, HAND_OPEN, name="to carry"))
        except Rejected:       # over the far row the low posture is too close to the near boxes: leave high, the arm is lowered at the basket
            segs.append(self.together(q_over, waist, self.carry_high, upright, HAND_OPEN, name="to carry (high)"))
        return segs, upright
