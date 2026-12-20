"""Send the arm command to the G1 on rt/arm_sdk, as unitree_sdk2_python's g1_arm7_sdk_dds_example.py does.

Unitree's balance controller keeps running; motor_cmd[29].q is the weight between Unitree's arm
command (0) and this one (1). The weight ramps 0 -> 1 on engage and 1 -> 0 on release.
motor_cmd 15-28 carry the arm joints, 12-14 hold the waist where it was at engage.
The Dex1-1 gets its target on rt/dex1/<side>/cmd as code/real/hand.py sends it, only while engaged or ramping;
from release on, the last target is kept until sending stops. A hand feedback fault
blocks further hand commands until a fresh engage; the arm ramp stays independent.
An interrupted rt/lowstate stream freezes the arm target and releases control without a return move.
"""
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__MotorCmd_,
    unitree_hg_msg_dds__LowCmd_,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from real.hand_feedback import HandFeedback

ARM_IDS = list(range(15, 29))
WAIST_IDS = [12, 13, 14]
WEIGHT_ID = 29
STATE_MAX_AGE = 0.1  # seconds since the last advancing robot tick
WRIST_IDS = {19, 20, 21, 26, 27, 28}

# Gains as xr_teleoperate's G1_29_ArmController uses in motion mode.
KP_ARM, KD_ARM = 80.0, 3.0
KP_WRIST, KD_WRIST = 40.0, 1.5
KP_WAIST, KD_WAIST = 300.0, 3.0
# Dex1-1: as code/real/hand.py (Unitree's dex1_1_service test and xr_teleoperate). 0 rad closed, 5.4 rad open.
KP_HAND, KD_HAND = 5.0, 0.05
HAND_MIN, HAND_MAX = 0.0, 5.4

IDLE, RAMP_UP, ENGAGED, RAMP_DOWN = "idle", "ramp_up", "engaged", "ramp_down"


class ArmSdkSender:
    def __init__(self, iface=None, ramp_time=2.0, hand_side="right"):
        if iface:
            ChannelFactoryInitialize(0, iface)
        else:
            ChannelFactoryInitialize(0)
        self.ramp_time = float(ramp_time)
        self.publisher = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.publisher.Init()
        self._lock = threading.Lock()
        self._state_msg = None
        self._received = 0.0
        self._ready = False
        self._stream = 0
        self._engaged_stream = None
        self.arm_fault = False
        self.subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.subscriber.Init(self._on_state, 1)
        self.hand_side = hand_side
        self.hand_feedback = HandFeedback()
        self.hand_blocked = False
        self.hand_stream = None
        self.hand_publisher = ChannelPublisher(f"rt/dex1/{hand_side}/cmd", MotorCmds_)
        self.hand_publisher.Init()
        self.hand_subscriber = ChannelSubscriber(f"rt/dex1/{hand_side}/state", MotorStates_)
        self.hand_subscriber.Init(self.hand_feedback.update, 1)
        self.hand_msg = MotorCmds_()
        self.hand_msg.cmds = [unitree_go_msg_dds__MotorCmd_()]
        c = self.hand_msg.cmds[0]
        c.mode, c.dq, c.tau, c.kp, c.kd = 1, 0.0, 0.0, KP_HAND, KD_HAND
        self.hand_hold = None
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        for i in ARM_IDS + WAIST_IDS:
            cmd = self.msg.motor_cmd[i]
            cmd.mode = 1
            cmd.dq = 0.0
            cmd.tau = 0.0
            if i in WAIST_IDS:
                cmd.kp, cmd.kd = KP_WAIST, KD_WAIST
            elif i in WRIST_IDS:
                cmd.kp, cmd.kd = KP_WRIST, KD_WRIST
            else:
                cmd.kp, cmd.kd = KP_ARM, KD_ARM
        self.mode = IDLE
        self.weight = 0.0
        self._ramp_t0 = 0.0
        self._ramp_w0 = 0.0
        self.waist_hold = np.zeros(3)

    def _on_state(self, msg):
        with self._lock:
            now = time.monotonic()
            if len(msg.motor_state) < 29 or not all(math.isfinite(msg.motor_state[i].q) for i in range(12, 29)):
                self._state_msg = None
                self._ready = False
                return
            last = self._state_msg
            if last is None or now - self._received >= STATE_MAX_AGE or msg.mode_machine != last.mode_machine:
                self._ready = False
            else:
                delta = (msg.tick - last.tick) % (1 << 32)
                if delta == 0:
                    return  # Duplicate packets cannot extend freshness.
                self._ready = delta < (1 << 31)
            if not self._ready:
                # Remember an interruption even if the stream recovers between control ticks.
                self._stream += 1
            self._state_msg = msg
            self._received = now

    def _fresh_locked(self):
        return self._ready and time.monotonic() - self._received < STATE_MAX_AGE

    def measured_hand(self):
        """Return None if the hand has no verified, current motor reply."""
        sample, _ = self.hand_feedback.read()
        return sample.q if sample else None

    def has_state(self):
        with self._lock:
            return self._fresh_locked()

    def wait_state(self, timeout):
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self.has_state():
                return True
            time.sleep(0.01)
        return False

    def measured_arms(self):
        """Return both arms and the stream that must still be live at Engage."""
        with self._lock:
            if not self._fresh_locked():
                return None, None
            return np.array([self._state_msg.motor_state[i].q for i in ARM_IDS], dtype=float), self._stream

    def engage(self, stream):
        """Start the ramp only from an uninterrupted measurement, never during release."""
        if self.busy():
            return False
        with self._lock:
            if not self._fresh_locked() or self._stream != stream:
                return False
            self._engaged_stream = stream
            self.msg.mode_machine = self._state_msg.mode_machine
            self.waist_hold = np.array([self._state_msg.motor_state[i].q for i in WAIST_IDS])
            for i in ARM_IDS:
                self.msg.motor_cmd[i].q = self._state_msg.motor_state[i].q
        self.arm_fault = False
        self.hand_hold = None
        sample, _ = self.hand_feedback.read()
        self.hand_blocked = sample is None
        self.hand_stream = sample.stream if sample else None
        self._start_ramp(RAMP_UP)
        return True

    def release(self):
        """Start the 1 -> 0 ramp from the current weight."""
        if self.mode in (RAMP_UP, ENGAGED):
            self._start_ramp(RAMP_DOWN)

    def _start_ramp(self, mode):
        self._ramp_t0 = time.monotonic()
        self._ramp_w0 = self.weight
        self.mode = mode

    def arm_may_move(self):
        return self.mode == ENGAGED

    def busy(self):
        return self.mode != IDLE

    def update(self, arm_q14, hand_q=None):
        """Publish one command if engaged or ramping. Returns the weight sent, or None if nothing was sent.

        hand_q is the Dex1-1 target; it is followed while ramping up or engaged and held from release on.
        """
        if self.mode == IDLE:
            return None
        with self._lock:
            if not self._fresh_locked() or self._stream != self._engaged_stream:
                self.arm_fault = True
        if self.arm_fault:
            self.release()
        # Do not replay an old target when feedback returns after a dropout.
        if self.arm_fault or self.hand_feedback.read(self.hand_stream)[0] is None:
            self.hand_blocked = True
            self.hand_hold = None
        if not self.hand_blocked and self.mode in (RAMP_UP, ENGAGED) and hand_q is not None:
            self.hand_hold = float(np.clip(hand_q, HAND_MIN, HAND_MAX))
        rate = 1.0 / self.ramp_time
        t = time.monotonic() - self._ramp_t0
        if self.mode == RAMP_UP:
            self.weight = min(1.0, self._ramp_w0 + rate * t)
            if self.weight >= 1.0:
                self.mode = ENGAGED
        elif self.mode == RAMP_DOWN:
            self.weight = max(0.0, self._ramp_w0 - rate * t)
        self.msg.motor_cmd[WEIGHT_ID].q = float(self.weight)
        # During release keep the last published setpoint, never a new IK or path target.
        if self.mode != RAMP_DOWN:
            for i, q in zip(ARM_IDS, arm_q14, strict=True):
                self.msg.motor_cmd[i].q = float(q)
        for i, q in zip(WAIST_IDS, self.waist_hold):
            self.msg.motor_cmd[i].q = float(q)
        self.msg.crc = self.crc.Crc(self.msg)
        self.publisher.Write(self.msg)
        if self.hand_hold is not None:
            self.hand_msg.cmds[0].q = self.hand_hold
            self.hand_publisher.Write(self.hand_msg)
        sent = self.weight
        if self.mode == RAMP_DOWN and self.weight <= 0.0:
            self.mode = IDLE
        return sent
