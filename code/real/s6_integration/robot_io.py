"""Send planned motions to the robot and read its state: the same calls for the real G1 and for a simulation.

A robot is anything with
  q()                               -> 29 measured joint angles (motor order)
  command(q7, waist, hand)          -> set the targets: 7 left-arm angles, waist (yaw, pitch), hand 0 closed .. 1 open
  tick(dt)                          -> let dt pass (real: sleep; simulation: step)
  frame()                           -> scene_types.Frame from the head camera
  hand_gap()                        -> measured distance between the finger pads [m], or None if unknown
  walk(dx, dy, dyaw, q7, waist, hand) -> step the feet: move by (dx, dy) in the base frame, then turn by dyaw, holding the
                                       arm and waist at the given targets (only if can_walk)
Robot.follow(segments) plays a plan from motion.py through those calls, with speed limits and a tracking check.
RealG1 is the G1 over rt/arm_sdk (Unitree's balance control stays on; only the arms and the waist are commanded).
"""
import sys
import threading
import time
from pathlib import Path

import numpy as np

from kinematics import LEFT_ARM, RIGHT_ARM, WAIST
from scene_types import Frame

RATE = 50.0                 # commands per second
ARM_SPEED = 0.5             # average speed limit of the arm joints [rad/s] (the peak is 1.5 times this)
YAW_SPEED = 0.30            # waist yaw [rad/s]
PITCH_SPEED = 0.15          # waist pitch [rad/s]
ARM_LAG = 0.35              # stop if an arm joint is this far from its command [rad]
WAIST_LAG = 0.20            # ... or a waist joint [rad]
LAG_TIME = 0.4              # for this long [s]
HAND_OPEN_RAD = 5.4          # Dex1-1 target for letting go: fully open [rad]
HAND_OPEN_KP = 12.0          # stronger than the 5.0 used while holding: the fingers must come off a gripped item
HAND_SQUEEZE = 0.6           # once the fingers stop on an item, the target stays this far inside it [rad]
HAND_RAD = 5.0              # Dex1-1 angle sent for "open" [rad]; 0 is closed
HAND_GAP_PER_RAD = 0.090 / 5.4   # pad distance per radian of the Dex1-1 [m/rad]
OPENED_GAP = 0.060           # after letting go the pads must be at least this far apart [m]
RELEASE_WAIT = 1.5          # hold still this long after opening the hand to let go [s]
WALK_SPEED = 0.12           # walking speed used for repositioning [m/s]
TURN_SPEED = 0.30           # turning on the spot [rad/s]
WALK_SETTLE = 1.2           # wait after a walk before measuring again [s]


class Stopped(Exception):
    """The motion was stopped before its end; the robot holds where it is."""


class Robot:
    arm = None              # kinematics.Arm, set by the subclass
    can_walk = False        # True if walk() moves the feet
    arm_speed = ARM_SPEED   # average arm joint speed used by follow() [rad/s]

    def follow(self, segments, log=print):
        """Play the segments. Raises Stopped if the robot does not follow or the plan does not start where the robot is."""
        dt = 1.0 / RATE
        q = self.q()
        cur7, curw = q[LEFT_ARM].copy(), np.array([q[12], q[14]])
        for seg in segments:
            start = np.abs(seg.q7[0] - cur7).max()
            if start > 0.30 or np.abs(seg.waist[0] - curw).max() > 0.30:
                raise Stopped(f"'{seg.name}' starts {start:.2f} rad (arm) / {np.abs(seg.waist[0] - curw).max():.2f} rad (waist) away from the last command")
            pts = np.concatenate([seg.q7, seg.waist], 1)
            if np.abs(pts[0] - np.concatenate([cur7, curw])).max() > 0.005:     # the joints lag a little behind: join up smoothly
                pts = np.concatenate([np.concatenate([cur7, curw])[None], pts])
            if len(pts) > 1:
                d = np.abs(np.diff(pts, axis=0))
                t = np.maximum.reduce([d[:, :7].max(1) / self.arm_speed, d[:, 7] / YAW_SPEED, d[:, 8] / PITCH_SPEED])
                cum = np.concatenate([[0.0], np.cumsum(t)])
                n = max(2, int(np.ceil(cum[-1] * 1.5 / dt)))            # 1.5: room for the slow start and end
                s = np.linspace(0.0, 1.0, n)
                s = s * s * (3 - 2 * s) * cum[-1]                        # ease in and out along the same path
                dense = np.stack([np.interp(s, cum, pts[:, k]) for k in range(9)], 1)
            else:
                dense = pts
            log(f"  {seg.name}: {len(dense) * dt:.1f} s, hand {seg.hand:.2f}")
            late = 0.0
            for p in dense:
                self.command(p[:7], p[7:9], seg.hand)
                self.tick(dt)
                m = self.q()
                lag_arm = np.abs(m[LEFT_ARM] - p[:7]).max()
                lag_waist = max(abs(m[12] - p[7]), abs(m[14] - p[8]))
                late = late + dt if (lag_arm > ARM_LAG or lag_waist > WAIST_LAG) else 0.0
                if late > LAG_TIME:
                    self.command(m[LEFT_ARM], np.array([m[12], m[14]]), seg.hand)   # hold where it is
                    raise Stopped(f"'{seg.name}': not following (arm {lag_arm:.2f} rad, waist {lag_waist:.2f} rad behind)")
            cur7, curw = dense[-1, :7], dense[-1, 7:9]
            pause = seg.pause
            if seg.hand >= 0.99 and seg.name == "release":
                pause = max(pause, RELEASE_WAIT)              # the Dex1-1 opens at about 2 rad/s
            for _ in range(int(pause * RATE)):
                self.command(cur7, curw, seg.hand)
                self.tick(dt)
            if seg.hand >= 0.99 and seg.name == "release":
                gap = self.hand_gap()
                if gap is not None and gap < OPENED_GAP:          # the hand did not open: do not carry the item off
                    raise Stopped(f"the hand did not open (pads {gap * 1000:.0f} mm apart)")

    def hold(self, seconds, q7, waist, hand):
        for _ in range(int(seconds * RATE)):
            self.command(q7, waist, hand)
            self.tick(1.0 / RATE)


class RealG1(Robot):
    arm_speed = 0.35        # slower than in simulation: a fast arm swing makes the balance control sway the body
    def __init__(self, arm, iface="enP2p1s0", camera_host="192.168.123.164"):
        here = Path(__file__).resolve()
        sys.path.insert(0, str(here.parents[1] / "s0b_teleop" / "web_teleop"))
        sys.path.insert(0, str(here.parents[2]))
        from arm_sdk import ARM_IDS, ArmSdkSender
        from real.camera import Camera
        self.arm = arm
        self._ids = ARM_IDS
        self.sender = ArmSdkSender(iface, hand_side="left")
        if not self.sender.wait_state(3.0):
            raise RuntimeError("no rt/lowstate. Is the G1 on and the LAN cable in?")
        self.camera = Camera(camera_host)
        self._right = self.q()[RIGHT_ARM].copy()      # the right arm is held where it is
        self._hand = None
        self._loco = None
        self._stall = None                            # (hand angle, since when) while closing
        self._iface = iface
        self._lock = threading.Lock()                 # one message at a time
        self._last, self._sent = None, 0.0            # the arm targets sent last, and when
        self._alive = False

    def q(self):
        return self.sender.measured_q(range(29))

    def imu_rpy(self):
        """Roll, pitch, yaw of the pelvis IMU [rad] from rt/lowstate, or None."""
        msg = getattr(self.sender, "_state_msg", None)
        return None if msg is None else np.array(msg.imu_state.rpy, float)

    def frame(self):
        rgb, depth, K, stamp = self.camera.read()
        q = self.q()
        return Frame(rgb=rgb, depth=depth, K=np.asarray(K, float), T_base_cam=self.arm.T_base_cam(q), q=q, stamp=stamp)

    def _send(self, arm14):
        with self._lock:
            self.sender.update(arm14, self._hand)
            self._last, self._sent = np.asarray(arm14, float).copy(), time.monotonic()

    def _keep_alive(self):
        """Repeat the last targets while the program is busy measuring, planning or waiting for an answer."""
        while self._alive:
            if self._last is not None and time.monotonic() - self._sent > 1.5 / RATE:
                self._send(self._last)
            time.sleep(1.0 / RATE)

    def someone_else_sends(self, seconds=1.0):
        """True if another program is commanding the arms on rt/arm_sdk right now."""
        from unitree_sdk2py.core.channel import ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        seen = []
        sub = ChannelSubscriber("rt/arm_sdk", LowCmd_)
        sub.Init(lambda m: seen.append(float(m.motor_cmd[29].q)), 10)
        time.sleep(seconds)
        sub.Close()
        return any(w > 0 for w in seen)

    def engage(self):
        """Take over the arms and the waist at their current angles (weight 0 -> 1, nothing moves)."""
        if self.someone_else_sends():
            raise RuntimeError("another program is commanding the arms on rt/arm_sdk: not starting")
        q = self.q()
        self._right = q[RIGHT_ARM].copy()
        self.sender.engage()
        self.sender.waist_hold[:] = q[WAIST]
        while not self.sender.arm_may_move():
            self._send(q[15:29])
            time.sleep(1.0 / RATE)
        self._alive = True
        threading.Thread(target=self._keep_alive, daemon=True).start()

    def release(self):
        """Give the arms and the waist back to Unitree's controller (weight 1 -> 0)."""
        self._alive = False
        time.sleep(2.0 / RATE)
        arm14 = self._last if self._last is not None else self.q()[15:29]
        self.sender.release()
        while self.sender.busy():
            self._send(arm14)
            time.sleep(1.0 / RATE)

    can_walk = True

    def walk(self, dx, dy, dyaw, q7, waist, hand):
        """Walk by (dx, dy) in the base frame, then turn by dyaw, with Unitree's own gait (LocoClient velocity commands).

        The distance is only as good as the gait follows the commanded speed: measure the scene again afterwards.
        """
        if self._loco is None:
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
            self._loco = LocoClient()
            self._loco.SetTimeout(5.0)
            self._loco.Init()
        dist = float(np.hypot(dx, dy))
        phases = []
        if dist > 1e-3:
            phases.append((dx / dist * WALK_SPEED, dy / dist * WALK_SPEED, 0.0, dist / WALK_SPEED))
        if abs(dyaw) > 1e-3:
            phases.append((0.0, 0.0, float(np.sign(dyaw)) * TURN_SPEED, abs(dyaw) / TURN_SPEED))
        dt = 1.0 / RATE
        try:
            for vx, vy, w, seconds in phases:
                for k in range(int(np.ceil(seconds * RATE))):
                    if k % int(0.3 * RATE) == 0:                     # each velocity command lasts 0.6 s: renew it before it runs out
                        self._loco.SetVelocity(vx, vy, w, 0.6)
                    self.command(q7, waist, hand)
                    time.sleep(dt)
                self._loco.StopMove()
        finally:
            self._loco.StopMove()
        self.hold(WALK_SETTLE, q7, waist, hand)

    def command(self, q7, waist, hand):
        """hand: 1 open (5.4 rad, with a stronger gain), 0 close. When the fingers stop on an item, the target is moved to
        just inside where they stopped, so the hand does not keep squeezing with its full error and can open again."""
        c = self.sender.hand_msg.cmds[0]
        if hand >= 0.99:
            self._hand, c.kp, self._stall = HAND_OPEN_RAD, HAND_OPEN_KP, None
        elif hand <= 0.01:
            c.kp = 5.0
            now = self.sender.measured_hand()
            if now is not None:
                prev, since = self._stall or (now, time.monotonic())
                if abs(now - prev) > 0.02:
                    prev, since = now, time.monotonic()
                self._stall = (prev, since)
                if now > 0.3 and time.monotonic() - since > 0.3:       # stopped on something
                    self._hand = max(0.0, now - HAND_SQUEEZE)
                elif self._hand is None or self._hand > now:
                    self._hand = 0.0
            else:
                self._hand = 0.0
        else:
            self._hand, c.kp, self._stall = float(hand) * HAND_RAD, 5.0, None
        self.sender.waist_hold[0], self.sender.waist_hold[2] = float(waist[0]), float(waist[1])
        self._send(np.concatenate([q7, self._right]))

    def tick(self, dt):
        time.sleep(dt)

    def hand_gap(self):
        a = self.sender.measured_hand()
        return None if a is None else float(a) * HAND_GAP_PER_RAD
