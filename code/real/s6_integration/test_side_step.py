"""python -m pytest code/real/s6_integration/test_side_step.py (from the repo root), or run this file directly."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import side_step as s  # noqa: E402


def test_seen_target_needs_no_step():
    assert s.decide(s.row_of([2, 3, 4]), 3).action == "none"


def test_target_past_the_right_end():
    st = s.decide(s.row_of([1, 2, 3], first_xy=(0.45, 0.25)), 6)
    assert st.action == "right" and st.dy == -s.STEP_MAX


def test_target_past_the_left_end():
    st = s.decide(s.row_of([4, 5, 6], first_xy=(0.45, 0.25)), 1)
    assert st.action == "left" and st.dy > 0


def test_order_read_from_the_boxes_not_assumed():
    st = s.decide(s.row_of([4, 5, 6], first_xy=(0.45, 0.25), to_right=False), 1)   # numbers grow to the left
    assert st.action == "left" and np.allclose(st.predicted, [0.45, 0.25])


def test_boxes_not_in_number_order_give_look():
    boxes = s.row_of([1, 2, 3])
    boxes[1].number = 5
    assert s.decide(boxes, 4).action == "look"


def test_nothing_seen_gives_look():
    assert s.decide([], 2).action == "look"


def test_held_targets_are_sent_unchanged():
    class Robot:
        can_walk, calls = True, []

        def walk(self, *a):
            self.calls.append(a)

    class Sorter:
        q7, waist, hand = np.arange(7.0), np.array([0.3, 0.1]), 0.0

    held = s.Held.of(Sorter)
    Sorter.q7[0] = 9.0                       # later changes do not reach the frozen copy
    robot = Robot()
    s.side_step(robot, held, s.decide(s.row_of([1, 2, 3], first_xy=(0.45, 0.25)), 6), go=True, log=lambda *_: None)
    dx, dy, dyaw, q7, waist, hand = robot.calls[0]
    assert dx == 0 and dyaw == 0 and dy < 0 and q7[0] == 0.0 and np.allclose(waist, [0.3, 0.1])



def test_reach_prefers_the_comfortable_step_with_no_lean():
    box = s.row_of([2], first_xy=(0.45, 0.0))[0]           # seen straight ahead: the arm wants it further left
    st = s.decide([box], 2)
    ideal = s.comfortable_dy(box)
    tried = []

    def lean_of(scene, b, dy, *a):
        tried.append(dy)
        return 0.3 if abs(dy - ideal) < 1e-9 else 0.0     # the comfortable step itself needs a lean, the next one not
    held = s.Held(np.zeros(7), np.zeros(2), 0.0)
    r = s.reach_step(st, None, None, np.zeros(29), held, lean_of=lean_of, log=lambda *_: None)
    assert ideal < 0 and r.action == "right" and abs(r.dy - (ideal + s.REACH_TRIES[1])) < 1e-9 and len(tried) == 2


def test_reach_far_target_only_walks_towards_it():
    st = s.decide(s.row_of([1, 2, 3], first_xy=(0.45, 0.25)), 6)
    r = s.reach_step(st, None, None, np.zeros(29), s.Held(np.zeros(7), np.zeros(2), 0.0), lean_of=None, log=lambda *_: None)
    assert r.dy == -s.STEP_MAX


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
