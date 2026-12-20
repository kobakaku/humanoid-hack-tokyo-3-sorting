"""Before a place: from the box markers seen now, decide whether the robot must side-step to bring the target box
into view, and which way.

The carry ends with the arm at home, one step back and one step to the right. Then one head frame is taken and
perceive_geometry.find_boxes gives the boxes whose marker (ID = box number) is seen. This module only decides:

  decide(boxes, target)  -> Step(action, dy, reason, predicted)
      action "none"    the target box is seen: go straight to the place planning
             "left"    step left  (dy > 0, base frame y)
             "right"   step right (dy < 0)
             "look"    nothing to go by (no numbered box seen, or the numbers seen are not in one row in number
                       order): turn the waist and look again, do not step blind

  held = Held.of(sorter)                 # at the start of the phase: the arm, waist and hand as the carry left them
  side_step(robot, held, step)           # sideways only, the arm, waist and hand kept at `held` the whole time
  then look again and call decide() again; `held` stays the same until the place planning starts.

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
from dataclasses import dataclass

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


@dataclass
class Step:
    action: str                     # "none", "left", "right" or "look"
    dy: float                       # side step in the base frame [m], + left; 0 for "none" and "look"
    reason: str                     # one line for the log
    predicted: np.ndarray | None    # where the target box centre is expected [x, y], None if not predicted


@dataclass
class Held:
    """Arm, waist and hand targets frozen for the whole side-step phase."""
    q7: np.ndarray                  # 7 left-arm joint targets [rad]
    waist: np.ndarray               # waist (yaw, pitch) [rad]
    hand: float                     # 0 closed .. 1 open

    @classmethod
    def of(cls, sorter):
        """The targets the sorter last sent (what the carry left), copied so later changes do not reach them."""
        return cls(np.array(sorter.q7, float).copy(), np.array(sorter.waist, float).copy(), float(sorter.hand))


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


def predict(boxes, target):
    """Where the target box centre should stand, from the numbered boxes seen. -> (xy or None, reason)."""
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
        return b.center + (target - b.number) * per_number, f"one box seen ({b.number}): numbers assumed to grow to the {'right' if NUMBERS_TO_THE_RIGHT else 'left'}"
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
    return origin + target * step, f"boxes {numbers} seen: numbers grow to the {side}, {pitch * 100:.0f} cm apart"


def decide(boxes, target):
    """boxes: perceive_geometry.find_boxes of one frame (number None when the marker was not read). target: box number."""
    if not 1 <= target <= BOX_COUNT:
        raise ValueError(f"box {target} is not one of 1..{BOX_COUNT}")
    seen = next((b for b in boxes if b.number == target), None)
    if seen is not None:
        return Step("none", 0.0, f"box {target} is seen", np.asarray(seen.center, float))
    xy, why = predict(boxes, target)
    if xy is None:
        return Step("look", 0.0, f"box {target} not seen; {why}", None)
    dy = float(xy[1])            # bring the target straight ahead of the pelvis (y = 0)
    if abs(dy) < NEAR_ENOUGH:
        return Step("look", 0.0, f"box {target} not seen but expected straight ahead at {np.round(xy, 2)}; {why}", xy)
    dy = float(np.clip(dy, -STEP_MAX, STEP_MAX))
    return Step("left" if dy > 0 else "right", dy, f"box {target} expected at {np.round(xy, 2)}; {why}", xy)


def row_of(numbers, first_xy=(0.45, 0.0), pitch=0.18, to_right=True, size=(0.156, 0.236), yaw=None):
    """Boxes standing in one row across the robot's view, for trying decide() without a camera.
    numbers: the box numbers to put in, at their place in the row; first_xy: where box 1 stands."""
    d = np.array([0.0, -1.0 if to_right else 1.0])
    yaw = np.arctan2(d[1], d[0]) if yaw is None else yaw
    return [Box(number=n, center=np.asarray(first_xy, float) + (n - 1) * pitch * d, yaw=yaw,
                size=np.asarray(size, float), rim_z=-0.10, floor_z=-0.26) for n in numbers]


if __name__ == "__main__":
    for seen, target in (([1, 2, 3], 6), ([4, 5, 6], 1), ([2, 3, 4], 3), ([5], 2), ([], 4)):
        s = decide(row_of(seen, first_xy=(0.45, 0.25)), target)
        print(f"seen {seen}, target {target}: {s.action} {s.dy:+.2f} m  ({s.reason})")
