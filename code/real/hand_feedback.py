"""Validate Dex1-1 replies, independently of the DDS message delivery rate."""

import math
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class HandSample:
    q: float
    sequence: int
    lost: int
    received: float
    stream: int


class HandFeedback:
    """Require advancing PC2 sample IDs and expire the local receipt, even on silence."""

    def __init__(self, max_age=0.1):
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("max_age must be finite and positive")
        self.max_age = max_age
        self._lock = threading.Lock()
        self._last = None
        self._stream = 0
        self._problem = "no hand state received"

    def update(self, msg):
        with self._lock:
            now = time.monotonic()
            if len(msg.states) != 1 or len(msg.states[0].reserve) != 2:
                self._problem = "invalid Dex1-1 state"
                return
            state = msg.states[0]
            error, sequence = state.reserve
            if error:
                self._problem = f"Dex1-1 motor error 0x{error:x}"
                return
            if not sequence:
                self._problem = "unverified hand server: missing PC2 reply sequence"
                return
            if not all(math.isfinite(x) for x in (state.q, state.dq, state.tau_est)):
                self._problem = "non-finite Dex1-1 feedback"
                return
            last = self._last
            if last is None or now - last.received >= self.max_age:
                # A single queued packet after a disconnect is not evidence of a live motor.
                self._problem = "waiting for a second fresh Dex1-1 reply"
            elif not 0 < (sequence - last.sequence) % (1 << 32) < (1 << 31):
                self._problem = "repeated or out-of-order Dex1-1 reply"
                return
            else:
                # Remember even a brief fault that cleared between control ticks.
                if self._problem:
                    self._stream += 1
                self._problem = None
            self._last = HandSample(float(state.q), sequence, state.lost, now, self._stream)

    def read(self, stream=None):
        """Return (sample, None) or (None, reason); never substitute a command for a reading."""
        with self._lock:
            if self._problem:
                return None, self._problem
            if time.monotonic() - self._last.received >= self.max_age:
                return None, "stale Dex1-1 feedback"
            if stream is not None and self._stream != stream:
                return None, "Dex1-1 feedback interrupted; restart the operation"
            return self._last, None
