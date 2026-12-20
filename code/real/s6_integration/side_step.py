"""Before a place: from the box markers seen now, decide whether the robot must side-step to bring the target box
into view, and which way.

The carry ends with the arm at home, one step back and one step to the right. Then one head frame is taken and
perceive_geometry.find_boxes gives the boxes whose marker (ID = box number) is seen. This module only decides:

  decide(boxes, target)  -> Step(action, dy, reason, predicted)
      action "none"    the target box is seen: go straight to the place planning
             "left"    step left  (dy > 0, base frame y)
             "right"   step right (dy < 0)
             "look"    nothing to go by (no numbered box seen, or the numbers seen are not in one row in number
                       order): take another frame and decide again; do not step blind. The waist does not turn
                       in this phase, so a box outside the head camera's view is only found by stepping

  held = Held.now(robot, hand)           # at the start of the phase: the arm, waist and hand as the carry left them
                                         # (or Held.of(sorter): the targets last sent, if the sorter drove the carry)
  side_step(robot, held, step)           # sideways only, the arm, waist and hand kept at `held` the whole time
  then look again and call decide() again; `held` stays the same until the place planning starts.

  step = reach_step(step, scene, arm, q29, held, payload, flat)   # optional, before side_step: see below

The arm and waist stay as the carry left them (whatever pose that is) until the drop: no waist turn, no forward
lean, no straightening. place_fixed() plans the place (over the box, straight down, open, up, back to that pose)
from the arm's current pose held.q7 with the waist held at held.waist in every sample, so every lateral metre is
walked by the side step and only the arm reaches.

Reach (reach_step): stepping until the marker is only just in view can leave the box at the edge of what the arm
reaches. With the waist held at yaw w, the left arm reaches best with the box AIM_AZIMUTH to the left of the trunk's
forward (where motion.py aims it), so the comfortable side step puts the box at y = x * tan(w + AIM_AZIMUTH). Around
that step the place itself is planned on the URDF (place_fixed: IK and collision checks against the measured boxes,
nothing moves) with the scene shifted as it will be after the step; the first step in REACH_TRIES order whose place
can be planned wins. This needs no calibration beyond the URDF: the boxes come from the head camera through the
URDF's camera pose, and each step is checked again by looking.
Side step only: how far the boxes are ahead (x) is set by the carry's back step (see reach_band()).

The step goes through robot.walk (robot_io.RealG1: LocoClient velocity commands, Unitree's gait and balance), with
rt/arm_sdk sent at the held targets every tick, so nothing above the waist moves while the feet do. The robot must be
in Unitree's regular (walking) mode, not debug mode. Sorter.walk is not used here: it first straightens the trunk.

How the side is chosen:
  - Two or more numbered boxes seen: the row is fitted from them (where a box stands against its number). The fit
    gives both the order of the numbers along the row (1..6 to the right or to the left) and the spacing, so the
    target's place is predicted, not assumed. If the seen boxes do not fit one row in number order, "look".
  - One numbered box seen: the row direction comes from that box's label side and the order from NUMBERS_TO_THE_RIGHT;
    the spacing from the box's own width plus BOX_GAP.
  - The step brings the predicted target to straight ahead of the pelvis (y = 0), at most STEP_MAX per call; the
    caller looks again after each step, so a long way is walked in several steps, each one checked by the markers.

All positions in the base frame (scene_types): origin at the pelvis, x forward, y left, z up, metres.
One row of boxes is assumed. Boxes in a second row behind the first are not handled here.
"""
import copy
from dataclasses import dataclass, replace

import numpy as np

from scene_types import Box

NUMBERS_TO_THE_RIGHT = True   # with one box seen: box numbers grow towards the robot's right (Satwik: target 6 with 1-3 seen is to the right)
BOX_COUNT = 6                 # boxes numbered 1..BOX_COUNT
BOX_WALL = 0.005              # cardboard thickness on each side of the measured opening [m] (as perceive_geometry.BOX_WALL)
BOX_GAP = 0.015               # space between two neighbouring boxes when it cannot be measured [m]
PITCH_RANGE = (0.6, 1.8)      # a fitted spacing between numbers must be this many box widths, else the fit is wrong
ROW_FIT_TOL = 0.05            # a seen box may stand this far from the fitted row position of its number [m]
ALONG_MIN = 0.94              # the fitted row must run this close to the boxes' label side (cosine)
NEAR_ENOUGH = 0.04            # no step for less than this [m] (as sort_loop.NEAR_ENOUGH)
STEP_MAX = 0.40               # longest single side step [m] (as sort_loop.STEP_MAX)
AIM_AZIMUTH = 0.35            # the left arm reaches down best with the box this far left of the trunk's forward [rad] (as motion.AIM_AZIMUTH)
COMFORT_TOL = 0.02            # no step when the comfortable one is shorter than this [m]: the waist does not turn, so only the arm covers it
REACH_TRIES = (0.0, 0.05, -0.05, 0.10, -0.10)   # side steps tried around the comfortable one, in this order [m]


@dataclass
class Step:
    action: str                     # "none", "left", "right" or "look"
    dy: float                       # side step in the base frame [m], + left; 0 for "none" and "look"
    reason: str                     # one line for the log
    predicted: np.ndarray | None    # where the target box centre is expected [x, y], None if not predicted
    box: Box | None = None          # the target box: as seen, or as expected (predicted), None if neither


@dataclass
class Held:
    """Arm, waist and hand targets frozen for the whole side-step phase."""
    q7: np.ndarray                  # 7 left-arm joint targets [rad]
    waist: np.ndarray               # waist (yaw, pitch) [rad]
    hand: float                     # 0 closed .. 1 open

    @classmethod
    def now(cls, robot, hand):
        """The arm and waist as measured now (rt/lowstate): the drop starts from wherever the carry left them."""
        from kinematics import LEFT_ARM
        q = np.asarray(robot.q(), float)
        return cls(q[LEFT_ARM].copy(), np.array([q[12], q[14]]), float(hand))

    @classmethod
    def of(cls, sorter):
        """The targets the sorter last sent (what the carry left), copied so later changes do not reach them."""
        return cls(np.array(sorter.q7, float).copy(), np.array(sorter.waist, float).copy(), float(sorter.hand))


def comfortable_dy(box, waist_yaw=0.0):
    """The side step that puts the box where the left arm reaches down best, the waist held at waist_yaw."""
    return float(box.center[1] - box.center[0] * np.tan(waist_yaw + AIM_AZIMUTH))


def place_fixed(planner, box, held, payload=None, flat=False, drop=0.03):
    """The place into box from the pose the carry left: the arm from held.q7, the waist held at held.waist the whole
    time (no turn, no lean, no straightening). -> segments, the first starting at held.q7, the waist the same in
    every sample; raises motion.Rejected if it cannot be planned.

    Over the box -> straight down -> open -> straight up -> back to held.q7. The release spots, tool tilts and the
    finger turn for a flat bag follow motion.Planner._place; every move is joint interpolation or a straight tool
    line from the planner, checked against the scene. The move to above the box goes straight if that is clear,
    else by way of the planner's via postures (motion.Planner.route); its first move may leave what the start
    already overlaps."""
    import motion
    from kinematics import tool_pose
    waist, start = np.asarray(held.waist, float), np.asarray(held.q7, float)
    length = payload[0] if payload else 0.05
    if payload:   # a bag is wider than the box and folds as it goes in: over the box it counts as no wider than the opening
        payload = (payload[0], min(payload[1], max(0.02, min(box.size) / 2 - 0.035)))
    touching = _touching(planner, start, waist, payload)
    heading = waist[0] + AIM_AZIMUTH
    centre = np.asarray(box.center, float)
    towards = -centre / max(np.linalg.norm(centre), 1e-6)                 # from the box to the robot
    room = max(0.0, min(box.size) / 2 - 0.04)
    deep = np.array([-np.sin(box.yaw), np.cos(box.yaw)])
    deep = deep * (np.sign(deep @ towards) or 1.0)
    long_room = 0.03 if flat else box.size[1] / 2 - 0.045
    offsets = [np.zeros(2), towards * min(0.03, room), towards * room] + ([deep * long_room / 2, deep * long_room] if long_room > room else [])
    along = np.array([np.cos(box.yaw), np.sin(box.yaw), 0.0])
    last = None
    for off in offsets:
        xy = centre + off
        for tilt in (0.0, 0.3, 0.6, 0.9, 1.2):          # straight down first, then leaning the tool forward more and more
            ax = np.array([np.sin(tilt) * np.cos(heading), np.sin(tilt) * np.sin(heading), -np.cos(tilt)])
            reach = length * np.cos(tilt)               # how far the held item hangs below the tool
            for closing in ([along, -along, None] if flat else [None]):
                T_over = tool_pose([xy[0], xy[1], box.rim_z + motion.OVER_RIM + reach], ax, closing)
                T_low = T_over.copy()
                T_low[2, 3] = max(box.rim_z + drop + min(reach, 0.10), box.rim_z + 0.02)
                free = closing is None
                try:
                    q_over, there = _route_over(planner, T_over, start, waist, payload, touching, free)
                    low = planner.line(q_over, T_over, T_low, waist, motion.HAND_CLOSED, payload, name="lower", free_roll=free)
                    q_low = low.q7[-1]
                    up = planner.joints(q_low, q_over, waist, motion.HAND_OPEN, name="raise")
                    back = planner.route(q_over, start, waist, motion.HAND_OPEN, name="back to the start pose")
                except motion.Rejected as e:
                    last = e
                    continue
                release = motion.Segment("release", q_low[None], waist[None], motion.HAND_OPEN, pause=0.6)
                return there + [low, release, up] + back
    raise motion.Rejected(f"place with the waist held: {last}")


def _solve(planner, T, waist, start, free):
    """IK for the pose above the box, near the start pose first, else near the planner's carry poses."""
    import motion
    err = None
    for seed in (start, planner.carry_high, planner.carry):
        try:
            return planner.solve(T, waist, seed, "over the box", free_roll=free)
        except motion.Rejected as e:
            err = e
    raise err


def _route_over(planner, T_over, start, waist, payload, touching, free):
    """Start pose -> above the box with the item. -> (arm angles above the box, segments).
    First straight or by the via postures to an IK solution near the start pose; else up to the carry pose and on
    to a solution near that one (an arm hanging low has its nearest solution on another branch)."""
    import motion
    try:
        q_over = _solve(planner, T_over, waist, start, free)
        return q_over, planner.route(start, q_over, waist, motion.HAND_CLOSED, payload, skip_first=touching, name="over the box")
    except motion.Rejected:
        lift = planner.route(start, planner.carry_high, waist, motion.HAND_CLOSED, payload, skip_first=touching, name="to carry (high)")
        q_over = _solve(planner, T_over, waist, planner.carry_high, free)
        return q_over, lift + planner.route(planner.carry_high, q_over, waist, motion.HAND_CLOSED, payload, name="over the box")


def _touching(planner, q7, waist, payload):
    """Names of the scene cuboids the arm or what it holds is within the planner's margin of at q7: the first move
    away from the start may pass them (the arm is already there; the move is checked against everything else)."""
    import motion
    q = planner._full(q7, waist)
    pts, radii = motion.spheres(planner.arm, q, motion.HAND_CLOSED, payload)
    T = planner.arm.fk(q, "torso_link")
    return tuple(c.name for c in planner.scene_world if motion.clearance(pts, radii, [c], T)[0] < planner.margin)


def _shifted(scene, dy):
    """The scene as it will be seen after a side step of dy (everything moves by -dy in the base frame)."""
    sc = copy.deepcopy(scene)
    for thing in list(sc.boxes) + ([sc.basket] if sc.basket is not None else []):
        thing.center = np.asarray(thing.center, float) - [0.0, dy]
    return sc


def place_ok(scene, box, dy, arm, q29, held, payload=None, flat=False):
    """Plan the place into box after a side step of dy, waist held, on the URDF only (nothing moves).
    -> True if it can be planned from there."""
    import motion                                   # numpy-only planner; imported here so decide() needs no URDF
    sc = _shifted(scene, dy)
    target = replace(box, center=np.asarray(box.center, float) - [0.0, dy])
    if not any(b.number == box.number for b in sc.boxes):     # an expected box: plan against it as if it were seen
        sc.boxes.append(target)
    q = np.array(q29, float)
    q[12], q[14] = held.waist
    try:
        place_fixed(motion.Planner(arm, motion.world_of(sc), q), target, held, payload, flat)
    except motion.Rejected:
        return False
    return True


def reach_step(step, scene, arm, q29, held, payload=None, flat=False, log=print, ok_of=place_ok):
    """Change a Step so that after it the arm reaches the target box easily (see the module notes).
    A target that is still further away than one step is only walked towards; it is checked on the next look."""
    if step.box is None or step.action == "look":
        return step
    ideal = comfortable_dy(step.box, float(held.waist[0]))
    ideal = 0.0 if abs(ideal) < COMFORT_TOL else ideal
    if abs(ideal) > STEP_MAX + max(REACH_TRIES):
        dy = float(np.clip(ideal, -STEP_MAX, STEP_MAX))
        return replace(step, action="left" if dy > 0 else "right", dy=dy, reason=step.reason + f"; towards the comfortable place ({ideal:+.2f} m)")
    best = None
    for off in REACH_TRIES:
        dy = ideal + off
        dy = 0.0 if abs(dy) < COMFORT_TOL else float(np.clip(dy, -STEP_MAX, STEP_MAX))
        ok = ok_of(scene, step.box, dy, arm, q29, held, payload, flat)
        log(f"  side step {dy:+.2f} m: " + ("place planned" if ok else "no place plan"))
        if ok:
            best = dy
            break
    if best is None:
        dy, why = (0.0 if abs(ideal) < COMFORT_TOL else float(np.clip(ideal, -STEP_MAX, STEP_MAX))), "no place plan found near it, comfortable place taken"
    else:
        dy, why = best, "place planned with the waist held"
    action = "none" if dy == 0.0 else ("left" if dy > 0 else "right")
    return replace(step, action=action, dy=dy, reason=step.reason + f"; reach: {why}")


def reach_band(arm, q29, held, payload=None, flat=False, xs=np.arange(0.20, 0.71, 0.02), box=None):
    """How far ahead (x, base frame) a box may stand for the waist-held place to be planned, the box at the
    comfortable y. For the carry's back step: stop where the boxes are inside this band. -> list of x that plan."""
    import motion
    from scene_types import Scene
    box = box or row_of([1])[0]
    q = np.array(q29, float)
    q[12], q[14] = held.waist
    good = []
    for x in xs:
        b = replace(box, center=np.array([x, x * np.tan(float(held.waist[0]) + AIM_AZIMUTH)]))
        try:
            place_fixed(motion.Planner(arm, motion.world_of(Scene(boxes=[b])), q), b, held, payload, flat)
            good.append(round(float(x), 3))
        except motion.Rejected:
            pass
    return good


def side_step(robot, held, step, go=False, log=print):
    """Step sideways by step.dy, everything above the legs held at `held`. Dry run unless go.
    The scene (box positions) is not moved here: look again after the step."""
    if step.action not in ("left", "right"):
        return False
    if not robot.can_walk:
        raise RuntimeError("this robot does not walk")
    log(f"side step {step.action}: {step.dy:+.2f} m, arm and waist held ({step.reason})")
    if go:
        robot.walk(0.0, float(step.dy), 0.0, held.q7, held.waist, held.hand)
    return True


def _along(box):
    """Unit vector along the label side of a box, in the base frame (x, y)."""
    return np.array([np.cos(box.yaw), np.sin(box.yaw)])


def _fit_row(read):
    """Least-squares row through the numbered boxes: centre = origin + number * step.
    Returns (origin, step, worst residual [m]) or None when the numbers do not span at least two values."""
    n = np.array([b.number for b in read], float)
    if np.ptp(n) == 0:
        return None
    A = np.stack([np.ones_like(n), n], 1)
    C = np.array([b.center for b in read], float)
    sol, *_ = np.linalg.lstsq(A, C, rcond=None)
    origin, step = sol[0], sol[1]
    worst = float(np.max(np.linalg.norm(A @ sol - C, axis=1)))
    return origin, step, worst


def _like(b, number, xy):
    """A box like b (same size, direction and heights) standing at xy: where the target is expected, not a measurement."""
    return Box(number=number, center=np.asarray(xy, float), yaw=b.yaw, size=np.array(b.size, float), rim_z=b.rim_z, floor_z=b.floor_z)


def predict(boxes, target):
    """The target box as expected from the numbered boxes seen. -> (Box or None, reason)."""
    read = [b for b in boxes if b.number is not None]
    if not read:
        return None, "no numbered box seen"
    numbers = sorted({b.number for b in read})
    if len(numbers) == 1:
        b = read[0]
        along = _along(b)
        right = along if along[1] < 0 else -along     # the label side's direction towards the robot's right (y < 0)
        if abs(right[1]) < 1e-6:
            right = np.array([0.0, -1.0])
        pitch = b.size[0] + 2 * BOX_WALL + BOX_GAP
        per_number = right * pitch if NUMBERS_TO_THE_RIGHT else -right * pitch
        return _like(b, target, b.center + (target - b.number) * per_number), f"one box seen ({b.number}): numbers assumed to grow to the {'right' if NUMBERS_TO_THE_RIGHT else 'left'}"
    fit = _fit_row(read)
    origin, step, worst = fit
    pitch = float(np.linalg.norm(step))
    width = float(np.median([b.size[0] for b in read]))
    along = _along(read[0])
    if not PITCH_RANGE[0] * width < pitch < PITCH_RANGE[1] * width:
        return None, f"boxes {numbers} are {pitch * 100:.0f} cm apart per number: not one row in number order"
    if abs(step @ along) < ALONG_MIN * pitch:
        return None, f"boxes {numbers} do not stand along their label side: not one row"
    if worst > ROW_FIT_TOL:
        return None, f"boxes {numbers} are up to {worst * 100:.0f} cm off one row in number order"
    side = "right" if step[1] < 0 else "left"
    near = min(read, key=lambda b: abs(b.number - target))
    return _like(near, target, origin + target * step), f"boxes {numbers} seen: numbers grow to the {side}, {pitch * 100:.0f} cm apart"


def decide(boxes, target):
    """boxes: perceive_geometry.find_boxes of one frame (number None when the marker was not read). target: box number."""
    if not 1 <= target <= BOX_COUNT:
        raise ValueError(f"box {target} is not one of 1..{BOX_COUNT}")
    seen = next((b for b in boxes if b.number == target), None)
    if seen is not None:
        return Step("none", 0.0, f"box {target} is seen", np.asarray(seen.center, float), seen)
    box, why = predict(boxes, target)
    xy = None if box is None else box.center
    if box is None:
        return Step("look", 0.0, f"box {target} not seen; {why}", None)
    dy = float(xy[1])            # bring the target straight ahead of the pelvis (y = 0)
    if abs(dy) < NEAR_ENOUGH:
        return Step("look", 0.0, f"box {target} not seen but expected straight ahead at {np.round(xy, 2)}; {why}", xy, box)
    dy = float(np.clip(dy, -STEP_MAX, STEP_MAX))
    return Step("left" if dy > 0 else "right", dy, f"box {target} expected at {np.round(xy, 2)}; {why}", xy, box)


def row_of(numbers, first_xy=(0.45, 0.0), pitch=0.18, to_right=True, size=(0.156, 0.236), yaw=None):
    """Boxes standing in one row across the robot's view, for trying decide() without a camera.
    numbers: the box numbers to put in, at their place in the row; first_xy: where box 1 stands."""
    d = np.array([0.0, -1.0 if to_right else 1.0])
    yaw = np.arctan2(d[1], d[0]) if yaw is None else yaw
    return [Box(number=n, center=np.asarray(first_xy, float) + (n - 1) * pitch * d, yaw=yaw,
                size=np.asarray(size, float), rim_z=0.10, floor_z=-0.06) for n in numbers]


if __name__ == "__main__":
    for seen, target in (([1, 2, 3], 6), ([4, 5, 6], 1), ([2, 3, 4], 3), ([5], 2), ([], 4)):
        s = decide(row_of(seen, first_xy=(0.45, 0.25)), target)
        print(f"seen {seen}, target {target}: {s.action} {s.dy:+.2f} m  ({s.reason})")
