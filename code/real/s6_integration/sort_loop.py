"""Take the named product out of the basket and put it in the numbered box, again and again, without a person steering.

Every pick starts from a new head-camera frame: the basket, the pile and the boxes are measured again, so the robot
knows where it stands relative to them each time. Every motion is planned against that scene (motion.py) and is
only sent if all of it keeps clear of the basket, the boxes and the robot's own body.

  sort_loop.py --orders bag:3,can:2            # plan only: prints what it would do, sends nothing
  sort_loop.py --orders bag:3,can:2 --go       # really move (gantry on, a person at the remote)
  sort_loop.py --orders can:3 --replay frames/ # no robot: recorded frames, to check the logic
  sort_loop.py --stage carry --go              # first check on the robot: arm to the carry posture and back

--orders: product:box pairs, product one of can, bag, caramel. Without --orders the display is read (perceive_display).
Ctrl-C stops the motion where it is; the arms are given back to Unitree's controller when the program ends.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

import grasp as grasping
import motion
import perceive_geometry as geometry
import perceive_display as display
import perceive_held
import perceive_sam as sam
import perceive_vlm as vlm
from kinematics import LEFT_ARM, Arm
from robot_io import Robot, Stopped
from scene_types import KINDS, PELVIS_Z, Box, Scene

BOX_MERGE = 0.08          # two sightings of a box closer than this are the same box [m]
EMPTY_GAP = 0.004         # fingers closed tighter than this hold nothing [m]
PILE_DROP = 0.012         # ... unless the pile under the grasp went down by this much [m]
TRIES = 4                 # grasps tried for one order
MOVES = 3                 # other items moved aside for one order
PLAN_FIRST = 16           # grasps tried by the planner for one look, best first (each takes seconds when none can be reached)
REACH_TOL = 0.020         # the hand may end this far from a can or caramel grip before closing; further off it is blocked [m]
SURE = 0.8                # an item's kind is trusted from this score on
MAX_TILT = 5.0            # the floor may look this tilted before the camera pose is distrusted [deg] (on the gantry the pelvis hangs 2 to 3 deg off level)
HAND_MISMATCH = 0.04      # the arm may be seen this far from where the joint angles put it [m]
BASKET_DIST = 0.40        # the robot stands with the basket centre this far ahead of the waist [m]: nearer, the near rim leaves the picture and
                          # the basket is measured too far away; further, the arm does not reach the far side of the basket
BOX_DIST = 0.46           # ... and a box centre this far [m]
NEAR_ENOUGH = 0.04        # no walking for less than this [m]
WAIST_COVERS = 1.3        # the feet turn only for what is further to the side than this [rad]
STEP_MAX, TURN_MAX = 0.40, 1.6   # longest single walk [m] and turn [rad]
TABLE_LIP = 0.11          # the table sticks out this far in front of the near row of boxes, if it cannot be measured [m]
TOES = 0.145              # the feet reach this far ahead of the pelvis [m]
FOOT_GAP = 0.03           # free space between the toes and the table [m]
WALK_ERROR = 0.15         # an open-loop walk may end this share of its length off: kept free in front of the toes as well
LIP_MIN = 0.035           # the table reaches at least this far in front of the boxes: seen from close, its front is partly below the picture [m]
LAST_STEP = 0.10          # the last walk to the table is at most this long: an open-loop walk ends off by a part of its length [m]
TURN_ROOM = 0.10          # step back this far from the basket before the feet turn on the spot: the chair is close to the legs [m]
STANCE_OK = 0.03          # close enough to the wanted place in front of a box [m]
LOOK_LEANS = (0.0, 0.2, 0.35)   # trunk leans tried to get the box labels into the picture [rad]
ORDER_TIME = 70.0         # no new order with less time than this left [s]
PLACE_TIME = 25.0         # no place into a box with less time than this left: the item goes back into the basket [s]
PER_ROW = 3               # boxes in one row on the table
BOXES = 6                 # boxes on the table, numbered from 1
BASKET_ROOM = 0.28        # the robot does not walk to a place closer than this to the middle of the basket [m]
BASKET_SIZE = None        # find_basket tries the event's basket at its known size first, then a carton, then the outline
MAX_OPENING = 0.55        # a basket opening longer than this is a wrong measurement [m]
LOOK_SETTLE = 0.8         # stand still this long before a picture of the basket [s]
STABLE_READS = 2          # the same order read this many times in a row is the order: a slide caught mid-change or a glare is not
DISPLAY_LEAN_MAX = 0.3    # the trunk leans back at most this far to look up at the display [rad]
READS_PER_LOOK = 4        # readings tried from one waist yaw before the next yaw is tried
REDO_AFTER = 30.0         # the judge moves the slide on only when the item is in the box: an order still shown this long after it was done is done again [s]
USE_SAM = False           # outlines from SAM3 (set by --sam): bags came out in many small pieces on the real pile
SAM_TIMEOUT = 5.0         # longest wait for the SAM3 server on Thor [s]
MARKER_SIZE = 0.075       # side of the printed ArUco markers on the boxes (DICT_4X4_50, id = box number) [m]
CARAMEL_GAP = (0.012, 0.055)   # a caramel box holds the fingers this far apart (22 mm thick, 45 mm wide), with slack [m]
RIGHT_HANGING = np.array([0.2, -0.19, -0.02, 1.16, 0.1, 0.0, -0.23])   # where Unitree's regular mode holds the right arm (measured)
START_POSE = np.array([-1.35, 0.57, -0.55, 1.0, 0.57, 0.19, -1.51])   # arm forward and up (the replay starts here)


class Sorter:
    def __init__(self, robot, arm, basket_yaw=0.0, box_yaws=(-0.5, -1.0, -1.5), log=print):
        self.robot, self.arm, self._print = robot, arm, log
        self.deadline = None        # end of the allowed time on the robot's clock, or None
        self.spent = {}             # seconds spent per kind of work
        self.basket_yaw, self.box_yaws = basket_yaw, box_yaws
        self.scene = Scene()
        self.guessed = set()             # box numbers not read yet: their box in the map is only a place to go and look
        self.sought = None               # where that place is: (number of the read box next to it, side of that box)
        self.empty = set()               # such places where the robot stood and read no number
        self.rest = None            # arm and waist where the program found them
        self.recorder = None        # record_episodes.Recorder: each grasp is kept as a demonstration
        self.walked = False         # the feet moved since the boxes were last measured
        self.lip = None             # how far the table sticks out in front of the near row of boxes, once measured [m]
        self.trip = []              # walks made towards the table since the robot left the basket: (dx, dy, dyaw)
        self.display_xy = None      # where the display was last read (base frame, moved with each walk) [m]
        self.display_pitch = 0.0    # waist pitch to look at the display: < 0 leans back, for a display above the basket [rad]
        q = robot.q()
        self.q7, self.waist, self.hand = q[LEFT_ARM].copy(), np.array([q[12], q[14]]), motion.HAND_OPEN
        self.planner = motion.Planner(arm, motion.world_of(self.scene), q)

    def now(self):
        clock = getattr(self.robot, "now", None)
        return clock() if clock else time.monotonic()

    def left(self):
        return np.inf if self.deadline is None else self.deadline - self.now()

    def log(self, text):
        if self.deadline is None:
            self._print(text)
        else:
            s = max(0, int(self.left()))
            self._print(f"[{s // 60}:{s % 60:02d} left] {text}")

    def timed(self, what, fn, *a, **k):
        t0 = self.now()
        try:
            return fn(*a, **k)
        finally:
            self.spent[what] = self.spent.get(what, 0.0) + self.now() - t0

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
            self.timed("walk", self.robot.walk, dx, dy, dyaw, self.q7, self.waist, hand)
            self.walked = True
        c, s = np.cos(-dyaw), np.sin(-dyaw)
        def moved(p):
            v = np.asarray(p, float) - [dx, dy]
            return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
        if self.scene.basket is not None:
            self.scene.basket.center, self.scene.basket.yaw = moved(self.scene.basket.center), self.scene.basket.yaw - dyaw
        for b in self.scene.boxes:
            b.center, b.yaw = moved(b.center), b.yaw - dyaw
        if self.display_xy is not None:
            self.display_xy = moved(self.display_xy)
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
        return self._touching_at(self.q7, self.waist)

    def _touching_at(self, q7, waist):
        P = self.planner
        q = P._full(q7, waist)
        pts, radii = motion.spheres(self.arm, q, motion.HAND_OPEN)
        T = self.arm.fk(q, "torso_link")
        touching = tuple(c.name for c in P.world if motion.clearance(pts, radii, [c], T)[0] < P.margin)
        if touching:
            self.log(f"  the arm starts next to: {', '.join(touching)}")
        return touching

    def face(self, yaw, go, hand=None, payload=None, name="turn", pitch=0.0):
        """Turn the waist to yaw and stand upright (or lean by pitch, forward > 0). The hand stays as it is unless given."""
        hand = self.hand if hand is None else hand
        target = np.array([yaw, pitch])
        if np.abs(target - self.waist).max() > 1e-3:
            self._play([self.planner.turn(self.q7, self.waist, target, hand, payload, name=name)], go)
            if go:
                self.robot.hold(0.4, self.q7, self.waist, hand)      # let the camera settle

    def survey(self, go):
        """Look at the boxes from the box yaws and remember where each numbered box is."""
        for yaw in self.box_yaws:
            self.face(yaw, go, name="look at the boxes")
            frame = self.robot.frame()
            boxes = geometry.find_boxes(frame, marker_size=MARKER_SIZE)
            for box, number in zip(boxes, vlm.read_box_numbers(frame, boxes)):
                number = box.number = box.number if box.number is not None else number    # a number read from a marker stays
                old = next((b for b in self.scene.boxes if np.linalg.norm(b.center - box.center) < BOX_MERGE), None)
                if old is None:
                    self.scene.boxes.append(box)
                elif old.number is None and number is not None:
                    self.scene.boxes = [box if b is old else b for b in self.scene.boxes]
            self.log(f"  yaw {np.degrees(yaw):.0f} deg: boxes {[b.number for b in boxes]}")
        filled = geometry.number_in_row(self.scene.boxes)    # boxes whose label was hidden take their number from the row
        if filled:
            self.log(f"  {filled} box numbers taken from the order of the row")
        self._replan()
        for b in self.scene.boxes:
            self.log(f"box {b.number}: centre {b.center.round(3)}, {np.hypot(*b.center):.2f} m from the waist, top {b.rim_z + PELVIS_Z:.2f} m above the floor")

    def look(self, go, locate=False):
        return self.timed("look", self._look, go, locate)

    def _look(self, go, locate=False):
        """Face the basket and measure it and the pile. Returns (frame, items)."""
        if self.scene.basket is not None:                           # it may have moved in the base frame: the feet stepped
            self.basket_yaw = float(np.clip(np.arctan2(*self.scene.basket.center[::-1]), -WAIST_COVERS, WAIST_COVERS))
        self.face(self.basket_yaw, go, name="turn to basket")
        if self.hand > 0.05 and np.abs(self.q7 - self.planner.carry_high).max() < 1e-3:
            self.to_carry(go)                                       # the arm left the boxes in the high posture
        if go:
            self.robot.hold(LOOK_SETTLE, self.q7, self.waist, self.hand)   # a picture taken while the body still sways is off
        frame = self.robot.frame()
        for _ in range(3):          # the body may still sway: wait and look again before giving up
            try:
                self._stance(frame)
                break
            except motion.Rejected as e:
                self.log(f"  {e}: waiting")
                if not go:
                    raise
                self.robot.hold(1.0, self.q7, self.waist, self.hand)
                frame = self.robot.frame()
        else:
            self._stance(frame)
        basket = geometry.find_basket(frame, previous=self.scene.basket, size=BASKET_SIZE)
        for _ in range(2):          # a person beside the basket can make it look wider: look again
            if basket is None or max(basket.size) <= MAX_OPENING:
                break
            self.log(f"  the basket looks {max(basket.size):.2f} m long: looking again")
            if not go:
                break
            self.robot.hold(1.0, self.q7, self.waist, self.hand)
            frame = self.robot.frame()
            basket = geometry.find_basket(frame, previous=self.scene.basket, size=BASKET_SIZE)
        for _ in range(2):          # not found: wait and look again before giving up
            if basket is not None or not go:
                break
            self.robot.hold(1.0, self.q7, self.waist, self.hand)
            frame = self.robot.frame()
            basket = geometry.find_basket(frame, previous=self.scene.basket, size=BASKET_SIZE)
        if basket is None:
            raise motion.Rejected("the basket is not in view")
        if max(basket.size) > MAX_OPENING:
            raise motion.Rejected(f"the basket looks {max(basket.size):.2f} m long: something beside it is taken for part of it")
        self.scene.basket = basket
        hints = []
        if locate:      # outlines from SAM3 on Thor first (fast, exact), else boxes from the VLM (slower), else shape alone
            hints = sam.locate(roi=sam.roi_of(frame, basket), timeout=SAM_TIMEOUT) if USE_SAM else []
            if not hints:
                locate_items = getattr(vlm, "locate_items", None)
                hints = locate_items(self._only_basket(frame, basket)) if locate_items else []
        items = geometry.find_items(frame, basket, hints=hints or None)
        for it, (kind, score) in zip(items, vlm.classify_items(frame.rgb, items)):
            if kind is not None:
                it.kind, it.score = kind, score
        items = grasping.take_out_caramels(frame, basket, items)    # caramel boxes by their shape, wherever they were counted
        self.scene.items = items
        self._replan()
        self.log(f"basket: centre {basket.center.round(3)} ({np.hypot(*basket.center):.2f} m from the waist), rim {basket.rim_z + PELVIS_Z:.2f} m above the floor; "
                 f"items seen: {', '.join(f'{k} {sum(i.kind == k for i in items)}' for k in KINDS)}")
        return frame, items

    @staticmethod
    def _only_basket(frame, basket):
        """The picture with everything outside the basket greyed out: the VLM runs outside, and people stand around."""
        pts, pix = frame.points()
        c, s = np.cos(basket.yaw), np.sin(basket.yaw)
        d = pts[:, :2] - basket.center
        keep = (np.abs(c * d[:, 0] + s * d[:, 1]) < basket.size[0] / 2 + 0.05) & (np.abs(-s * d[:, 0] + c * d[:, 1]) < basket.size[1] / 2 + 0.05) \
            & (pts[:, 2] > basket.floor_z - 0.05) & (pts[:, 2] < basket.rim_z + 0.2)
        v, u = pix[keep].T
        out = np.full_like(frame.rgb, 128)
        if len(v):
            win = (slice(v.min(), v.max() + 1), slice(u.min(), u.max() + 1))
            out[win] = frame.rgb[win]
            far = (frame.depth > 0.1)                       # inside that window, what lies further away than the basket
            far[pix[keep][:, 0], pix[keep][:, 1]] = False
            out[far] = 128
        return out

    def pick(self, kind, go):
        """Take one item of this kind. Returns its payload size, or None if nothing of the kind could be taken.

        If nothing of the kind can be gripped, what lies on top is moved to another part of the basket and the pile is
        looked at again.
        """
        moved, missed, deep_tried = 0, [], False
        for attempt in range(TRIES + MOVES):
            frame, items = self.look(go, locate=True)
            if self.robot.can_walk and np.abs(self.q7 - self.planner.carry).max() < 1e-3 and \
                    self.stand_for(self.scene.basket.center, BASKET_DIST, go):
                frame, items = self.look(go, locate=True)           # measured again from the new place
                missed = []
            grasps = [g for g in grasping.find_grasps(frame, self.scene.basket, items, kind)
                      if not any(np.linalg.norm(g.T_base_tcp[:3, 3] - T[:3, 3]) < 0.025 and abs(g.T_base_tcp[:3, 1] @ T[:3, 1]) > 0.9 for T in missed)]
            grasps.sort(key=lambda g: g.item.score < SURE)          # items whose kind is doubtful come last
            plan, chosen, why = self._plan_first(grasps[:PLAN_FIRST], kind)
            if plan is None and not deep_tried:                     # the ordered item must be taken: push between the bags around it (once)
                deep = [g for g in grasping.find_grasps(frame, self.scene.basket, items, kind, buried=True)
                        if not any(np.linalg.norm(g.T_base_tcp[:3, 3] - T[:3, 3]) < 0.025 and abs(g.T_base_tcp[:3, 1] @ T[:3, 1]) > 0.9 for T in missed)]
                deep.sort(key=lambda g: g.item.score < SURE)
                plan, chosen, why_deep = self._plan_first(deep[:PLAN_FIRST // 2], kind)
                if plan is not None:
                    deep_tried = True
                    self.log(f"  {kind}: taking it between the bags around it")
                else:
                    why = f"{why}; between the bags: {len(deep)} found, {why_deep}"
            if plan is None:
                self.log(f"pick {kind}: no grasp that can be reached ({len(grasps)} found; {why})")
                if moved >= MOVES or not self._move_aside(kind, frame, items, go):
                    return None
                moved += 1
                continue
            if self._take(plan, chosen, frame, kind, attempt + 1, go):
                return grasping.PAYLOAD[kind]
            missed.append(chosen.T_base_tcp)
            if len(missed) >= TRIES:
                return None
        return None

    def _plan_first(self, grasps, kind):
        """The motion for the first grasp that can be reached without touching anything: (segments, grasp, reason if none)."""
        basket, why = self.scene.basket, "no place to grip"
        top = max(basket.clear_z or basket.rim_z, max((i.top_z for i in self.scene.items), default=basket.rim_z))
        for g in grasps:
            try:
                return self.planner.pick(g, self.q7, self.waist, top, grasping.PAYLOAD[kind])[0], g, ""
            except motion.Rejected as e:
                why = str(e).split(" | ")[0]
        return None, None, why

    def _take(self, plan, grasp, frame, kind, n, go, any_kind=False):
        """Play a pick. True if the hand holds something of the right width in the carry posture; opens the hand otherwise."""
        if self.recorder is not None:
            self.recorder.start(kind, style=grasp.style, attempt=n)
        held, why = False, "nothing in the hand"
        try:
            held, why = self._take_once(plan, grasp, frame, kind, n, go, any_kind)
            return held
        except BaseException as e:
            why = f"{type(e).__name__}: {e}"
            raise
        finally:
            if self.recorder is not None:
                self.recorder.stop(held, why)

    def _take_once(self, plan, grasp, frame, kind, n, go, any_kind=False):
        tip = grasp.T_base_tcp[:3, 3]
        self.log(f"pick {kind} ({grasp.style}): grasp at {tip.round(3)}, try {n}")
        k = next(i for i, s in enumerate(plan) if s.name == "approach") + 1
        self._play(plan[:k], go)                                    # the hand is now over the basket, in the camera's view
        if go and getattr(self.robot, "sees_arm", True):
            self._check_hand()
        lift = next(i for i, s in enumerate(plan) if s.name == "lift") + 1
        close = next(i for i, s in enumerate(plan) if s.name == "close")
        self._play(plan[k:close], go)
        if go and kind in ("can", "caramel"):                       # a rigid item gripped off its middle slips out in the lift
            off = float(np.linalg.norm(self.arm.tcp(self.robot.q())[:3, 3] - tip))
            if off > REACH_TOL:
                self.log(f"  the hand stopped {off * 1000:.0f} mm from the grip (something is in the way): backing out without closing")
                reach = plan[close - 1]
                self._play([motion.Segment("back out", reach.q7[::-1], reach.waist[::-1], reach.hand)], go)
                self.to_carry(go)
                return False, f"hand stopped {off * 1000:.0f} mm off"
        self._play(plan[close:lift], go)
        if go:                                                      # what is in the hand, seen right after the lift
            seen = self._seen_in_hand()
            gap = self.robot.hand_gap()
            if seen is not None and seen.holding is False and (gap is None or gap < 0.012):
                self.log("  nothing in the hand (seen and felt): opening and trying again")
                self._play([motion.Segment("open", self.q7[None], self.waist[None], motion.HAND_OPEN, pause=0.6)], go)
                self.to_carry(go)
                return False, "nothing in the hand (seen)"
            if not any_kind and seen is not None and seen.holding and seen.kind not in (None, kind) and seen.score >= SURE:
                self.log(f"  a {seen.kind} is in the hand, not a {kind}: putting it back")
                self._play(plan[lift:], go)                         # to the carry posture: places start from there
                self.let_go(go, grasping.PAYLOAD[seen.kind])
                return False, f"held a {seen.kind}"
        self._play(plan[lift:], go)
        if not go:
            return True, "plan only"
        if self._holding(frame, tip):
            gap = self.robot.hand_gap()
            if kind != "caramel" or gap is None or CARAMEL_GAP[0] <= gap <= CARAMEL_GAP[1]:
                return True, "held"
            self.log(f"  the fingers are {gap * 1000:.0f} mm apart: not a caramel box. Putting it back")
            self.let_go(go)
            return False, f"held something {gap * 1000:.0f} mm wide, not a caramel box"
        self.log("  nothing in the hand: opening and trying again")
        self.let_go(go)
        return False, "nothing in the hand"

    def _release(self, segs, go):
        """Play a place; after the raise, if the camera still sees something in the open hand, work the fingers to shake it off."""
        k = next((i for i, s in enumerate(segs) if s.name == "raise"), len(segs) - 1) + 1
        self._play(segs[:k], go)
        if go and segs[k - 1].name == "raise":
            seen = self._seen_in_hand()
            for _ in range(2):
                if seen is None or not seen.holding:
                    break
                self.log("  something still hangs on the open hand: working the fingers")
                up = segs[k - 1]                                    # the raise, checked against the scene: down the same way
                self._play([motion.Segment("lower", up.q7[::-1], up.waist[::-1], motion.HAND_OPEN, pause=0.3),
                            motion.Segment("half", segs[k - 2].q7[-1][None], self.waist[None], 0.5, pause=0.4),
                            motion.Segment("release", segs[k - 2].q7[-1][None], self.waist[None], motion.HAND_OPEN, pause=0.6),
                            motion.Segment("raise", up.q7, up.waist, motion.HAND_OPEN)], go)
                seen = self._seen_in_hand()
        self._play(segs[k:], go)

    def _seen_in_hand(self):
        """perceive_held.look on a new frame, with the kind read again; None if it cannot tell."""
        try:
            frame = self.robot.frame()
            held = perceive_held.look(frame, self.arm.tcp(frame.q))
        except Exception as e:                                       # a check that fails must not stop the robot
            self.log(f"  hand view failed: {e}")
            return None
        if held.holding and held.item is not None:
            kind, score = vlm.classify_items(frame.rgb, [held.item])[0]
            if kind is not None:
                held.kind, held.score = kind, score
        self.log(f"  seen in the hand: {held.holding} {held.kind} ({held.score:.2f})" if held.holding is not None else "  the hand is not in view")
        return held if held.holding is not None else None

    def let_go(self, go, payload=(0.21, 0.06), spots=()):
        """Open the hand where whatever is in it falls into the basket. Raises Stopped, still holding, if there is no such place."""
        basket = self.scene.basket
        if basket is None:
            raise Stopped("something is in the hand and the basket has not been seen")
        if self.hand <= 0.05 and abs(self.waist[0] - self.planner.aim(basket.center)) > 0.3:
            self.face(self.planner.aim(basket.center), go, payload=payload, name="back to the basket")
        for p in list(spots) + [basket.center]:
            over = Box(number=None, center=np.asarray(p, float), yaw=basket.yaw, size=np.array([0.16, 0.16]), rim_z=basket.clear_z or basket.rim_z, floor_z=basket.floor_z)
            try:
                segs, _ = self.planner.place(over, self.waist, payload)
                self._release(segs, go)
                return
            except motion.Rejected:
                continue
        tip = self.arm.tcp(self.planner._full(self.q7, self.waist))[:2, 3] - basket.center
        c, s = np.cos(basket.yaw), np.sin(basket.yaw)
        if abs(c * tip[0] + s * tip[1]) < basket.size[0] / 2 - 0.05 and abs(-s * tip[0] + c * tip[1]) < basket.size[1] / 2 - 0.05:
            self._play([motion.Segment("open", self.q7[None], self.waist[None], motion.HAND_OPEN, pause=0.6)], go)
            return
        raise Stopped("something is in the hand and no place over the basket can be reached to let it go")

    def _move_aside(self, kind, frame, items, go):
        """Take something of another kind off the pile and let it go over another part of the basket. False if that is not possible."""
        basket = self.scene.basket
        wanted = [i.center[:2] for i in items if i.kind == kind]
        grasps = [g for g in grasping.find_grasps(frame, basket, [i for i in items], None) if g.item.kind not in (None, kind)]
        # what lies next to a wanted item first, then the best grip
        near = lambda g: min((np.linalg.norm(g.item.center[:2] - w) for w in wanted), default=1.0)
        grasps.sort(key=lambda g: (round(max(near(g), 0.10), 2), -g.score))
        plan, g = None, None
        # a bag lying flat over the pile can only be squeezed from above: that comes last, when nothing else can be taken
        for squeeze in (False, True):
            for other in ("can", "caramel", "bag"):
                if plan is None:
                    plan, g, _ = self._plan_first([q for q in grasps if q.item.kind == other and (q.style == "squeeze") == squeeze][:12], other)
        if plan is None:
            self.log("  nothing else can be moved aside")
            return False
        c, s = np.cos(basket.yaw), np.sin(basket.yaw)
        spots = [basket.center + np.array([c * u - s * v, s * u + c * v]) for u in (-0.14, -0.05, 0.05, 0.14) for v in (-0.04, 0.04)]
        away = lambda p: min([np.linalg.norm(p - g.item.center[:2])] + [np.linalg.norm(p - w) + 0.04 for w in wanted])
        spots = sorted((p for p in spots if away(p) > 0.10), key=lambda p: -away(p))
        self.log(f"  moving a {g.item.kind} aside")
        if not self._take(plan, g, frame, g.item.kind, 1, go, any_kind=True):     # whatever it is, it goes aside
            return True                                             # the pile has changed: look again
        self.let_go(go, grasping.PAYLOAD[g.item.kind], spots)
        return True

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
        """Where the robot stands, from the floor seen in this frame: pelvis height, and whether the camera model holds.

        The floor normal seen through the camera model is compared with "up" from the pelvis IMU, when the robot has one:
        the pelvis itself may lean a few degrees under balance control without anything being wrong. Without an IMU
        the floor normal is compared with the base z axis.
        """
        floor = geometry.find_floor(frame)
        if not floor.count:
            return floor
        rpy = self.robot.imu_rpy() if hasattr(self.robot, "imu_rpy") else None
        if rpy is not None:
            r, p = rpy[0], rpy[1]
            up = np.array([-np.sin(p), np.sin(r) * np.cos(p), np.cos(r) * np.cos(p)])     # gravity up, in the pelvis frame
            off = float(np.degrees(np.arccos(np.clip(floor.normal @ up, -1, 1))))
            lean = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
            self.log(f"  floor: pelvis {-floor.z:.3f} m above it, pelvis lean {lean:.1f} deg, camera model off by {off:.1f} deg")
        else:
            off = float(np.degrees(floor.tilt))
            self.log(f"  floor: pelvis {-floor.z:.3f} m above it, tilt {off:.1f} deg")
        if off > MAX_TILT:
            raise motion.Rejected(f"the floor looks tilted by {off:.1f} deg against the pelvis: the camera pose is not what the joint angles say")
        return floor

    def _known_box(self, number):
        """The box with this number from the map. If its number has not been read yet: a place to go and look for it
        (then only a guess, and nothing is let go over it)."""
        box = next((b for b in self.scene.boxes if b.number == number), None)
        if box is None:
            self.scene.boxes = [b for b in self.scene.boxes if b.number not in self.guessed]    # guesses of earlier orders
            self.guessed.clear()
            box = self._guess_box(number)
            self.scene.boxes.append(box)
            self.guessed.add(number)
            self._replan()
            self.log(f"  the number of box {number} has not been read yet: going to look for it near {np.round(box.center, 3)}")
        return box

    def _unread(self, read):
        """The boxes seen without a number that stand next to a read box at its height: only those are boxes on the
        table for sure (the basket and other things can look like a box)."""
        small, large = min(min(r.size) for r in read), max(max(r.size) for r in read)
        gap = lambda b: min(np.linalg.norm(b.center - r.center) for r in read)
        level = lambda b: min(abs(b.rim_z - r.rim_z) for r in read) < 0.05
        return [b for b in self.scene.boxes if b.number is None and level(b) and 0.7 * small < gap(b) < 1.3 * large]

    def _room(self, stance):
        """True if the robot can stand at this place without stepping into the basket."""
        basket = self.scene.basket
        return basket is None or np.linalg.norm(np.asarray(stance) - basket.center) > BASKET_ROOM

    def _guess_box(self, number):
        """Where to look for a box whose number has not been read. The boxes stand in no known order, so this says only
        where an unread box is, not which one: a box that was seen without its number, else the free place next to the
        read boxes that is nearest to their middle, the row behind them first. A row holds PER_ROW boxes; places where
        the robot stood and read nothing are left out."""
        read = [b for b in self.scene.boxes if b.number is not None and b.number not in self.guessed]
        if not read:
            raise motion.Rejected(f"box {number} cannot be looked for: no box number has been read")
        free = lambda p: all(np.linalg.norm(p - r.center) > 0.7 * min(r.size) for r in read)
        like = lambda b, p: Box(number=number, center=np.array(p, float), yaw=b.yaw, size=b.size.copy(), rim_z=b.rim_z, floor_z=b.floor_z)
        blank = self._unread(read)
        self.sought = None
        if blank:
            b = min(blank, key=lambda b: np.hypot(*b.center))
            return like(b, b.center)
        middle = np.mean([r.center for r in read], axis=0)
        spots = []
        for r in read:
            deep = np.array([-np.sin(r.yaw), np.cos(r.yaw)])
            deep = deep if r.center @ deep > 0 else -deep           # away from the robot
            along = np.array([deep[1], -deep[0]])
            wide, long = r.size + 2 * geometry.BOX_WALL
            full = sum(abs((o.center - r.center) @ deep) < long / 2 for o in read) >= PER_ROW     # every box of this row is read
            for side, step in enumerate((deep * long, along * wide, -along * wide)):
                if (side == 0 and BOXES <= PER_ROW) or (side > 0 and full) or (r.number, side) in self.empty:
                    continue
                if not self._room(r.center + step - deep * (long / 2 + BOX_DIST)):     # no box where the basket stands
                    continue
                if free(r.center + step):
                    spots.append((round(float(np.linalg.norm(r.center + step - middle)), 2), side > 0, len(spots), r, step, side))
        if not spots:
            raise motion.Rejected(f"box {number} cannot be looked for: there is no free place next to the boxes that were read")
        _, _, _, r, step, side = min(spots, key=lambda t: t[:3])
        self.sought = (r.number, side)
        return like(r, r.center + step)

    def _check_spacing(self, number):
        """Refuse a map in which the wanted box stands closer to another box than boxes can stand: a label was read
        wrongly, or one box was measured as two."""
        box = next(b for b in self.scene.boxes if b.number == number)
        for other in self.scene.boxes:                              # a box seen without a number may be this very box
            gap = np.linalg.norm(other.center - box.center)
            if other is not box and other.number is not None and other.number not in self.guessed and gap < 0.7 * min(min(box.size), min(other.size)):
                raise motion.Rejected(f"box {number} and box {other.number} are measured {gap * 100:.0f} cm apart: closer than two boxes can stand")
        return box

    def _measure_box(self, number, payload, go):
        """Look at the boxes again from here and put the whole map of boxes where they are seen now.

        All boxes stand on one table, so the numbers that are read fix the others too, also a row whose labels are
        hidden. Standing close, labels may be below the picture: then the trunk leans forward to see them.
        Raises Rejected if no number can be read after a walk: where a box was is only a guess then, and the item
        would go into the box next to it.
        """
        box = self._known_box(number)
        if not go:
            return self._check_spacing(number)
        deep = np.array([-np.sin(box.yaw), np.cos(box.yaw)])
        along = np.array([deep[1], -deep[0]])
        numbered = [b for b in self.scene.boxes if b.number is not None]
        front = min(b.center @ deep for b in numbered)
        near = min((b for b in numbered if b.center @ deep < front + 0.05), key=lambda b: abs((b.center - box.center) @ along))
        face = near.center - deep * near.size[1] / 2                # the label side of the box in front
        yaws = [float(np.clip(np.arctan2(face[1], face[0]), *motion.YAW_RANGE))]
        read = [b for b in numbered if b.number not in self.guessed]
        if read:                                                    # the wanted box may be out of view to the side: a read box close by fixes the map too
            b = min(read, key=lambda b: np.hypot(*b.center))
            yaw = float(np.clip(np.arctan2(b.center[1], b.center[0]), *motion.YAW_RANGE))
            if abs(yaw - yaws[0]) > 0.25:
                yaws.append(yaw)
        for yaw, lean in [(y, l) for y in yaws for l in LOOK_LEANS]:
            try:
                turn = self.planner.turn(self.q7, self.waist, np.array([yaw, lean]), motion.HAND_CLOSED, payload, name="look at the boxes")
            except motion.Rejected:
                continue
            self._play([turn], go)
            self.robot.hold(0.4, self.q7, self.waist, motion.HAND_CLOSED)
            frame = self.robot.frame()
            seen = geometry.find_boxes(frame, marker_size=MARKER_SIZE)
            for b, n in zip(seen, vlm.read_box_numbers(frame, seen)):
                b.number = b.number if b.number is not None else n
            if self._fit_map(seen, number):
                self.walked = False
                self._table_lip(frame)
                self._replan()
                return self._check_spacing(number)
        if self.walked:
            raise motion.Rejected(f"no box number can be read after the walk: not letting go over box {number} without a measurement")
        self.log(f"  box {number} is not seen from here: using where it was")
        return self._check_spacing(number)

    def _only_one_left(self, number):
        """True if the box whose number was not read can be no other: the numbers of all other boxes have been read,
        and there is one place left for it: a single box seen without a number next to them, or a single gap of one box
        between two of them in a row. Its place is then taken from there."""
        read = [b for b in self.scene.boxes if b.number is not None and b.number not in self.guessed]
        if number not in self.guessed or {b.number for b in read} != set(range(1, BOXES + 1)) - {number}:
            return False
        box = next(b for b in self.scene.boxes if b.number == number)
        gap = lambda p: min(np.linalg.norm(p - r.center) for r in read)
        blank = self._unread(read)
        if len(blank) == 1:
            b = blank[0]
            box.center, box.yaw, box.size, box.rim_z, box.floor_z = b.center, b.yaw, b.size, b.rim_z, b.floor_z
            self.scene.boxes = [o for o in self.scene.boxes if o is not b]
            self.log(f"  box {number}: every other number is read and one box without a number stands next to them")
            return True
        middles = []
        for i, a in enumerate(read):
            for b in read[i + 1:]:
                middle, apart = (a.center + b.center) / 2, a.center - b.center
                in_row = abs(apart @ np.array([-np.sin(a.yaw), np.cos(a.yaw)])) < 0.05
                if in_row and 1.6 * box.size[0] < np.linalg.norm(apart) < 2.6 * box.size[0] and gap(middle) > 0.7 * min(box.size):
                    middles.append((middle, a, b))
        if len(middles) == 1:
            box.center, a, b = middles[0]
            box.yaw, box.rim_z, box.floor_z = a.yaw, a.rim_z, a.floor_z
            self.log(f"  box {number}: every other number is read and the only gap is between {a.number} and {b.number}")
            return True
        return False

    def _fit_map(self, seen, number):
        """Move the map of boxes so that it fits the boxes seen now with a number, and take over the seen ones. Boxes
        seen without a number are kept as places where an unread box stands.
        False if none of the numbers is in the map or they do not fit it."""
        blank = [b for b in seen if b.number is None]
        seen = [b for b in seen if b.number is not None]
        for i, a in enumerate(seen):
            for b in seen[i + 1:]:
                gap = np.linalg.norm(a.center - b.center)
                if a.number == b.number or gap < 0.7 * min(min(a.size), min(b.size)):
                    self.log(f"  boxes {a.number} and {b.number} are seen {gap * 100:.0f} cm apart: not trusted, looking again")
                    return False
        known = {b.number: b for b in self.scene.boxes if b.number is not None}
        pairs = [(known[b.number], b) for b in seen if b.number in known and b.number not in self.guessed]
        if not pairs:                           # a guess is no measurement: nothing to fit the map to
            return False
        dyaw = float(np.mean([(b.yaw - o.yaw + np.pi) % (2 * np.pi) - np.pi for o, b in pairs]))
        c, s = np.cos(dyaw), np.sin(dyaw)
        R = np.array([[c, -s], [s, c]])
        shift = np.mean([b.center - R @ o.center for o, b in pairs], axis=0)
        worst = max(np.linalg.norm(b.center - R @ o.center - shift) for o, b in pairs)
        if worst > BOX_MERGE / 2:
            self.log(f"  the numbers read do not fit the known boxes ({worst * 1000:.0f} mm): looking again")
            return False
        off = max(np.linalg.norm(b.center - o.center) for o, b in pairs)
        if len(pairs) == 1 and (off > 0.5 * min(pairs[0][0].size) or abs(dyaw) > 0.35):
            # one number has nothing to be checked against: read wrongly, it would shift the whole map by a box
            self.log(f"  only box {pairs[0][1].number} is read, {off * 1000:.0f} mm from where it should be: not trusted, looking again")
            return False
        for b in self.scene.boxes:
            b.center, b.yaw = R @ b.center + shift, b.yaw + dyaw
        before = known[number].center.copy()
        read = {b.number: b for b in seen}
        self.scene.boxes = [read.pop(b.number) if b.number in read else b for b in self.scene.boxes] + list(read.values())
        self.guessed -= {b.number for b in seen}
        apart = lambda p, others: all(np.linalg.norm(p - o.center) > 0.7 * min(o.size) for o in others)
        sure = [b for b in self.scene.boxes if b.number is not None and b.number not in self.guessed]
        self.scene.boxes = [b for b in self.scene.boxes if b.number is not None or apart(b.center, sure)]    # its number is read now
        for b in blank:
            if apart(b.center, [o for o in self.scene.boxes if o.number not in self.guessed]):
                self.scene.boxes.append(b)
        if self._only_one_left(number):
            self.guessed.discard(number)
        elif number in self.guessed:            # still not read: look where an unread box can be, as seen from here
            self.scene.boxes = [b for b in self.scene.boxes if b.number != number]
            self.scene.boxes.append(self._guess_box(number))
        now = next(b for b in self.scene.boxes if b.number == number)
        self.log(f"  boxes measured again from {', '.join(str(b.number) for b in seen)}: box {number} at {now.center.round(3)}"
                 + (f", {np.linalg.norm(now.center - before) * 1000:.0f} mm from where the others put it" if number not in self.guessed else ", its own number still not read"))
        return True

    def _table_lip(self, frame):
        """How far the table reaches out in front of the near row of boxes, from the points seen below the boxes.
        The boxes do not stand at a fixed place on the table, so this is measured whenever the table front is in view."""
        boxes = [b for b in self.scene.boxes if b.number is not None and b.number not in self.guessed]
        if not boxes:
            return
        b0 = boxes[0]
        deep = np.array([-np.sin(b0.yaw), np.cos(b0.yaw)])
        along = np.array([deep[1], -deep[0]])
        front = min(b.center @ deep - b.size[1] / 2 for b in boxes)
        lo, hi = min(b.center @ along for b in boxes) - 0.10, max(b.center @ along for b in boxes) + 0.10
        pts, _ = frame.points()
        ahead = front - pts[:, :2] @ deep
        side = pts[:, :2] @ along
        table = (pts[:, 2] < b0.floor_z + 0.01) & (pts[:, 2] > b0.floor_z - 0.30) & (side > lo) & (side < hi) & (ahead > 0.005) & (ahead < 0.20)
        if table.sum() < 150:
            return
        lip = float(np.percentile(ahead[table], 98))
        self.lip = lip if self.lip is None else max(self.lip, lip)
        self.log(f"  the table reaches {lip * 1000:.0f} mm out in front of the boxes")

    def _walk_to_box(self, box, payload, go):
        """One walk towards the place in front of a box. The robot stands square to the table there: the arm then
        works straight ahead and the right arm stays beside the body, away from the boxes.
        The first walk only turns the feet; the last metres are walked in short steps, each measured again.
        False if the robot already stands there."""
        deep = np.array([-np.sin(box.yaw), np.cos(box.yaw)])
        az = float(np.arctan2(deep[1], deep[0]))                     # the robot should look this way
        if abs(az) > 0.30:
            self.face(0.0, go, motion.HAND_CLOSED, payload)          # trunk straight on the feet, then step back and turn the feet
            step = (-TURN_ROOM if not self.trip else 0.0, 0.0, float(np.clip(az, -TURN_MAX, TURN_MAX)))
        else:
            lip = TABLE_LIP if self.lip is None else max(self.lip, LIP_MIN)
            edge = min(b.center @ deep - b.size[1] / 2 for b in self.scene.boxes if b.number is not None) - lip
            to = None
            for _ in range(3):                                       # the room left for the walk's own error depends on its length
                n = 0.0 if to is None else float(np.linalg.norm(to))
                dist = max(BOX_DIST, box.center @ deep - (edge - TOES - FOOT_GAP - WALK_ERROR * min(n, LAST_STEP)))
                to = box.center - deep * dist
            if np.linalg.norm(to) < STANCE_OK:
                return False
            if not self._room(to):
                self.log(f"  not walking to the place in front of box {box.number}: the basket stands there")
                return False
            n = np.linalg.norm(to)
            if n > LAST_STEP + 0.05:                                 # stop short, measure, and only then go up to the table
                to = to * (n - LAST_STEP) / n
            self.face(float(np.clip(self.waist[0], -0.5, 0.5)), go, motion.HAND_CLOSED, payload)
            step = (float(to[0]), float(to[1]), 0.0)
        self.walk(*step, go, payload)
        self.trip.append(step)
        return True

    def _leave_table(self, go, payload=None):
        """Walk back the way the robot came to the table, so that it faces the basket again. It stays the step back
        it took before turning: walking back adds up the errors of every walk, and the basket is measured and
        approached anew before the next pick."""
        if not self.trip:
            return
        hand = motion.HAND_CLOSED if payload else motion.HAND_OPEN
        self.face(0.0, go, hand, payload)
        for dx, dy, dyaw in self.trip[::-1]:
            if dyaw:
                self.walk(0.0, 0.0, -dyaw, go, payload)              # the step back before the turn is not undone
            else:
                self.walk(-dx, -dy, 0.0, go, payload)
        self.trip = []

    def place(self, number, payload, go, flat=False):
        box = self._measure_box(number, payload, go)
        try:
            for walks_left in (4, 3, 2, 1, 0):
                try:
                    if go and number in self.guessed:
                        raise motion.Rejected(f"the number of box {number} has not been read: where it stands is only a guess")
                    segs, _ = self.planner.place(box, self.waist, payload, flat=flat)
                    break
                except motion.Rejected as e:
                    if not self.robot.can_walk or not walks_left:
                        raise
                    self.log(f"  cannot place in box {number} from here ({str(e).split(' | ')[0]}): stepping closer")
                    if not self._walk_to_box(box, payload, go):
                        if number in self.guessed and self.sought:  # stood in front of the place and read no number there
                            self.empty.add(self.sought)
                        raise
                    box = self._measure_box(number, payload, go)
            if go:
                gap = self.robot.hand_gap()
                if gap is not None and gap < EMPTY_GAP / 2:
                    raise motion.Rejected("the item was lost on the way")
            self.log(f"place in box {number} at {box.center.round(3)}")
            self._release(segs, go)
        except motion.Rejected:
            self._leave_table(go, payload)                           # still holding it: back to the basket with it
            raise
        self._leave_table(go)

    def stage_pick(self, kind, number, go):
        """Second check on the robot: take one item, turn to its box and measure the boxes, plan the place without doing it,
        turn back and let the item go over the basket. The hand never opens over the boxes."""
        self.start(go)
        payload = self.pick(kind, go)
        if payload is None:
            self.log("stage pick: nothing could be taken")
            return False
        ok = False
        try:
            box = self._measure_box(number, payload, go)
            self.planner.place(box, self.waist, payload, flat=kind == "bag")
            self.log(f"stage pick: box {number} measured at {np.round(box.center, 3)}; the place can be planned")
            ok = True
        except motion.Rejected as e:
            self.log(f"stage pick: the place into box {number} cannot be done from here: {e}")
        if abs(self.waist[1]) > 1e-3:
            self.face(self.waist[0], go)
        self.let_go(go, payload)
        self.finish(go)
        return ok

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

    def start(self, go):
        """Measure the basket, raise the arm, look at the boxes."""
        self.rest = (self.q7.copy(), self.waist.copy())
        if abs(self.waist[0] - self.basket_yaw) < 0.05:
            self.look(go)           # measured before the arm moves at all: the basket stands right in front of the hand
        self.to_carry(go)
        self.survey(go)

    def one(self, kind, number, go):
        """One order. True if the item was let go over its box."""
        t0 = time.time()
        try:
            payload = self.timed("pick", self.pick, kind, go)
            if payload is None:
                return False
            if self.left() < PLACE_TIME:
                raise motion.Rejected(f"only {self.left():.0f} s left: not enough to put it in the box")
            self.timed("place", self.place, number, payload, go, flat=kind == "bag")
            self.log(f"{kind} -> box {number}: done in {time.time() - t0:.0f} s")
            return True
        except motion.Rejected as e:
            self.log(f"{kind} -> box {number}: not possible: {e}")
            try:
                if abs(self.waist[1]) > 1e-3:                   # upright first
                    self.face(self.waist[0], go)
                if self.hand <= 0.05:                           # still holding it: back into the basket, not onto the boxes
                    self.let_go(go, grasping.PAYLOAD[kind])
                self.to_carry(go)
            except motion.Rejected as e2:
                raise Stopped(f"no safe way back after '{e}': {e2}") from e2
            return False

    def finish(self, go):
        """Take the arm back to where it was at the start, the way it can go without touching the basket."""
        try:
            self.face(self.basket_yaw, go)
        except motion.Rejected as e:
            self.log(f"  stays turned: {e}")
            return
        if self.walked or self.rest is None:
            return
        try:
            touching = self._touching_at(*self.rest)
            back = self.planner.route(self.rest[0], self.planner.carry, self.rest[1], motion.HAND_OPEN, skip_first=touching, name="to rest")
            self.face(self.rest[1][0], go)
            self._play([motion.Segment("to rest", s.q7[::-1], s.waist[::-1], s.hand) for s in back[::-1]], go)
        except motion.Rejected as e:
            self.log(f"  the arm stays up: {e}")

    def run(self, orders, go):
        self.start(go)
        done = 0
        for kind, number in orders:
            if self.left() < ORDER_TIME:
                self.log(f"only {self.left():.0f} s left: no new order")
                break
            done += self.one(kind, number, go)
        self.finish(go)
        self.report(done)
        return done

    def report(self, done):
        parts = ", ".join(f"{k} {v:.0f} s" for k, v in sorted(self.spent.items(), key=lambda kv: -kv[1]))
        self._print(f"{done} done; time spent: {parts}")

    def display_yaws(self, given):
        """Waist yaws to look at the display from: towards where it was last read first (it moves in the base frame
        with every walk), then the given yaws."""
        yaws = []
        if self.display_xy is not None:
            az = float(np.arctan2(self.display_xy[1], self.display_xy[0]))
            yaws.append(float(np.clip(az, -WAIST_COVERS, WAIST_COVERS)))
        return yaws + [y for y in given if all(abs(y - z) > 0.05 for z in yaws)]

    def read_display(self, go, given_yaws):
        """(kind, number) on the display, read the same STABLE_READS times in a row; (None, None) if not."""
        for yaw in self.display_yaws(given_yaws):
            try:
                self.face(yaw, go, name="look at the display", pitch=self.display_pitch)
            except motion.Rejected as e:
                self.log(f"  cannot turn to {np.degrees(yaw):+.0f} deg to look at the display: {e}")
                continue
            last, seen = None, 0
            for _ in range(READS_PER_LOOK):
                frame = self.robot.frame()
                r = display.read(frame.rgb)
                if not r.ok:
                    last, seen = None, 0
                    continue
                if r.screen is not None:
                    self.display_xy = display.screen_point(frame, r.screen)[:2]
                seen = seen + 1 if (r.kind, r.number) == last else 1
                last = (r.kind, r.number)
                if seen >= STABLE_READS:
                    self.log(f"display ({r.source}): '{r.text}' -> {r.kind} to box {r.number}")
                    if self.display_pitch:
                        self.face(yaw, go, name="upright")
                    return last
            self.log(f"  display not read from {np.degrees(yaw):+.0f} deg" + (f" (last: '{r.text}')" if r.text else ""))
        return None, None

    def run_display(self, go, seconds, display_yaws, redo_after=REDO_AFTER):
        """Read the display, do the order, look at the display again, until the time is up. The same number never
        comes twice in a row, so a number equal to the last one done means the slide has not moved on yet; if it
        still shows after redo_after seconds, the judge did not count it and it is done again (0: never)."""
        end = time.time() + seconds
        self.start(go)
        done, last, done_at = 0, None, 0.0
        while time.time() < end and self.left() >= ORDER_TIME:
            kind, number = self.read_display(go, display_yaws)
            if kind is None or number is None:
                self.robot.hold(1.0, self.q7, self.waist, self.hand)
                continue
            if number == last:
                if not redo_after or time.time() - done_at < redo_after:
                    self.robot.hold(1.0, self.q7, self.waist, self.hand)
                    continue
                self.log(f"display still shows {kind} -> {number} {time.time() - done_at:.0f} s after it was done: doing it again")
            if self.one(kind, number, go):
                done, last, done_at = done + 1, number, time.time()
        self.finish(go)
        self.report(done)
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
        self._q[22:29] = RIGHT_HANGING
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
        return 0.03 if self._hand < 0.5 else 0.085     # closed on something, or open


class _Tee:
    """Write what is printed to the terminal and to a file as well."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8", buffering=1)

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def main():
    log_dir = Path(__file__).resolve().parents[3] / "logs" / "sort_loop"     # <repo>/logs is not under git
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / time.strftime("%Y%m%d-%H%M%S.log")
    sys.stdout = _Tee(sys.stdout, log_path)
    sys.stderr = _Tee(sys.stderr, log_path)
    print("command: " + " ".join(sys.argv))
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", default="", help="product:box pairs, e.g. bag:3,can:2")
    ap.add_argument("--go", action="store_true", help="really send the motions")
    ap.add_argument("--replay", default=None, help="folder of recorded frames instead of the robot")
    ap.add_argument("--basket-yaw", type=float, default=0.0, help="waist yaw that faces the basket, deg")
    ap.add_argument("--box-yaws", default="-30,-60,-90", help="waist yaws from which the boxes are looked at, deg")
    ap.add_argument("--record", default=None, help="keep every grasp as an episode under this folder (for training a policy)")
    ap.add_argument("--basket-only", action="store_true", help="accept only the event's shopping basket at its known size (no carton, no outline)")
    ap.add_argument("--sam", action="store_true", help="outline the items with the SAM3 server on Thor")
    ap.add_argument("--no-walk", action="store_true", help="never move the feet (only what the waist and arm reach)")
    ap.add_argument("--minutes", type=float, default=5.0, help="time allowed (also with --orders); without --orders: follow the display this long")
    ap.add_argument("--start-on-enter", action="store_true", help="the clock starts when Enter is pressed (at the judge's signal), not at the first motion")
    ap.add_argument("--display-yaw", default=None, help="waist yaws to look for the display from, deg, tried in order (e.g. 0,-20,20); default: --basket-yaw")
    ap.add_argument("--display-pitch", type=float, default=0.0, help="waist pitch to look at the display, deg; negative leans back (display above the basket), at most -17")
    ap.add_argument("--redo-after", type=float, default=REDO_AFTER, help="an order still shown this long after it was done is done again, s (0: never)")
    ap.add_argument("--stage", choices=["all", "carry", "pick"], default="all",
                    help="carry: only raise the arm to the carry posture, wait for Enter, and take it back; "
                         "pick: take the first order's item, turn to its box and measure it, then let it go over the basket again")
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
    if a.no_walk:
        robot.can_walk = False
    global USE_SAM, BASKET_SIZE
    USE_SAM = a.sam
    if a.basket_only:
        BASKET_SIZE = geometry.BASKET_OPENING
    if a.record:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s3b_grasp_vla"))
        import robot_io
        from record_episodes import Recorder
        sorter.recorder = Recorder(robot, a.record, hand_rad=robot_io.HAND_RAD, gap_per_rad=robot_io.HAND_GAP_PER_RAD)
    if a.go and not a.replay:
        robot.engage()
    if a.start_on_enter and a.go and not a.replay:
        input("Enter starts the clock. ")
    if not orders and a.stage == "all":
        print("display: OCR fallback " + ("ready" if display.warm_up() else "not available") +
              ", LLM " + ("set" if vlm.vlm_ready() else "not set (VLM_BASE_URL, VLM_MODEL)"))
    sorter.deadline = sorter.now() + 60 * a.minutes
    try:
        if a.stage == "carry":
            sorter.stage_carry(go, (lambda: input("in the carry posture. Enter takes the arm back. ")) if a.go and not a.replay else (lambda: None))
            print("carry stage done" + ("" if go else " (plan only: nothing was sent)"))
            return
        if a.stage == "pick":
            if not orders:
                sys.exit("--stage pick needs --orders, e.g. --orders can:3")
            ok = sorter.stage_pick(*orders[0], go)
            print("pick stage: " + ("the place could be planned" if ok else "see the log") + ("" if go else " (plan only: nothing was sent)"))
            return
        if orders:
            done = sorter.run(orders, go)
            print(f"{done} of {len(orders)} orders done" + ("" if go else " (plan only: nothing was sent)"))
        else:
            yaws = [np.radians(float(v)) for v in (a.display_yaw or str(a.basket_yaw)).split(",")]
            sorter.display_pitch = float(np.clip(np.radians(a.display_pitch), -DISPLAY_LEAN_MAX, 0.0))
            print(f"{sorter.run_display(go, 60 * a.minutes, yaws, a.redo_after)} orders done")
    except (Stopped, motion.Rejected) as e:
        print(f"stopped: {e}")
        wait_for_person(a)
    except KeyboardInterrupt:
        print("stopped by Ctrl-C")
        wait_for_person(a)
    except Exception:                       # anything else (a camera that stops sending, a bug): hold the arm the same way
        import traceback
        traceback.print_exc()
        print("stopped by the error above")
        wait_for_person(a)
    finally:
        if a.go and not a.replay:
            robot.release()


def wait_for_person(a):
    """After a stop the arm is held where it is; given back at once it would swing down through whatever is below it."""
    if a.go and not a.replay:
        try:
            input("The arm is held where it is. Clear the space below it, then Enter gives it back to Unitree's controller. ")
        except (KeyboardInterrupt, EOFError):
            pass


if __name__ == "__main__":
    main()
