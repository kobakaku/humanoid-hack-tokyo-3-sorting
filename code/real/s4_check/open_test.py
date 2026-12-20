"""Check the left Dex1-1, then optionally measure one small empty-hand opening."""

import argparse
import csv
import struct
import sys
import threading
import time
from pathlib import Path
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from real.hand_feedback import HandFeedback

STEP = 0.20  # Output radians, opening only. Never close or replay a saved target.
OPEN_LIMIT = 5.1
PERIOD = 0.02
HAND_TOPIC = "rt/dex1/left/cmd"


class Stop(RuntimeError):
    pass


def signature(cmd):
    # DDS serializes the five floating-point fields as float32.
    return struct.pack("<B5f", cmd.mode, cmd.q, cmd.dq, cmd.tau, cmd.kp, cmd.kd)


class Monitor:
    def __init__(self):
        self.feedback = HandFeedback()
        self.lock = threading.Lock()
        self.allowed = {}
        self.problem = None
        self.tick = None
        self.mode = None
        self.received = None
        self.advancing = False

    def busy(self, topic):
        with self.lock:
            self.problem = f"Command traffic on {topic}"

    def hand_command(self, msg):
        with self.lock:
            try:
                if len(msg.cmds) == 1:
                    sent = self.allowed.pop(signature(msg.cmds[0]), None)
                    if sent is not None and time.monotonic() - sent < 0.1:
                        return
            except (AttributeError, OverflowError, TypeError, struct.error):
                pass
            self.problem = f"Unexpected command on {HAND_TOPIC}"

    def hand_state(self, msg):
        self.feedback.update(msg)
        if len(msg.states) != 1 or not 0 <= msg.states[0].temperature < 60:
            with self.lock:
                self.problem = "Invalid hand state or temperature outside test range"

    def lowstate(self, msg):
        with self.lock:
            now = time.monotonic()
            if self.tick is not None:
                delta = (msg.tick - self.tick) % (1 << 32)
                if msg.mode_machine != self.mode or delta >= 1 << 31:
                    self.problem = "Robot mode or tick changed unexpectedly"
                if now - self.received >= 0.1:
                    self.problem = "Interrupted robot state"
                if not delta:
                    return
                self.advancing = True
            self.tick, self.mode, self.received = msg.tick, msg.mode_machine, now

    def read(self, stream=None):
        with self.lock:
            if self.problem:
                raise Stop(self.problem)
            if not self.advancing or time.monotonic() - self.received >= 0.1:
                raise Stop("No fresh advancing robot ticks")
        sample, problem = self.feedback.read(stream)
        if sample is None:
            raise Stop(problem)
        if not 0 <= sample.q <= OPEN_LIMIT:
            raise Stop(f"Outside test range: {sample.q:.4f} rad")
        return sample


def measure(monitor, trace, publisher=None):
    """Preflight is always passive. Only construct the publisher after a quiet window."""
    time.sleep(1.0)  # DDS discovery; command callbacks already latch conflicts.
    first = monitor.read()
    start = time.monotonic()

    def observe(phase, target=None):
        sample = monitor.read(first.stream)
        trace.append(
            (
                time.monotonic() - start,
                phase,
                sample.q,
                target,
                sample.sequence,
                sample.lost,
            )
        )
        return sample

    while True:
        baseline = observe("preflight")
        if abs(baseline.q - first.q) > 0.01:
            raise Stop("Hand moved during preflight")
        if time.monotonic() - start >= 2.0:
            break
        time.sleep(PERIOD)
    print(
        f"Quiet preflight: {baseline.q:.4f} rad, sample {first.sequence} -> {baseline.sequence}, "
        f"serial rejects +{(baseline.lost - first.lost) % (1 << 32)}",
        flush=True,
    )
    if publisher is None:
        print("Read only. No publisher created.")
        return
    end = baseline.q + STEP
    if baseline.q < 0.05 or end > OPEN_LIMIT:
        # PC2 clamps low targets to 0.05 rad, which would distort the first step.
        raise Stop("Not enough unclamped opening range; no movement requested")
    pub, msg = publisher()
    cmd = msg.cmds[0]
    # Allow DDS discovery before the ramp; never use that time to advance the target.
    for _ in range(15):
        time.sleep(PERIOD)
        if abs(observe("armed").q - baseline.q) > 0.01:
            raise Stop("Hand moved while creating publisher")
    print(f"Opening LEFT only: {baseline.q:.4f} -> {end:.4f} rad", flush=True)
    last = time.monotonic()
    for i in range(1, 51):
        now = time.monotonic()
        if now - last >= 0.1:
            raise Stop("Control loop interrupted")
        last = now
        cmd.q = baseline.q + STEP * i / 50
        sample = observe("opening", cmd.q)
        if sample.q < baseline.q - 0.01 or sample.q > end + 0.01:
            raise Stop("Unexpected hand movement")
        # Keep even the last retained setpoint near the fingers if the hand stalls.
        if cmd.q - sample.q > 0.05:
            raise Stop("Opening lags the ramp by more than 0.05 rad")
        if sample.q >= cmd.q:
            # Do not send a closing correction, including after overshoot.
            time.sleep(PERIOD)
            continue
        with monitor.lock:
            if monitor.problem:
                raise Stop(monitor.problem)
            monitor.allowed[signature(cmd)] = time.monotonic()
        if pub.Write(msg) is False:
            raise Stop("Hand command write failed")
        trace[-1] = (trace[-1][0], "sent", *trace[-1][2:])
        time.sleep(PERIOD)
    # The server can retain the last setpoint for one second after the last write.
    # Observe through that interval without sending another command.
    until = time.monotonic() + 1.2
    while True:
        final = observe("settle")
        if final.q < baseline.q - 0.01 or final.q > end + 0.01:
            raise Stop("Unexpected hand movement during settling")
        if time.monotonic() >= until:
            break
        time.sleep(PERIOD)
    print(
        f"Measured {baseline.q:.4f} -> {final.q:.4f} rad, change {final.q - baseline.q:+.4f}, "
        f"target minus final {end - final.q:+.4f} rad. No return command."
    )
    if end - final.q > 0.05:
        raise Stop("Incomplete response; do not increase force or retry automatically")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--open-empty",
        action="store_true",
        help="supervised physical opening, requires terminal confirmation",
    )
    args = parser.parse_args()
    if args.open_empty:
        if not sys.stdin.isatty():
            parser.error("Physical test requires an interactive terminal")
        print(
            "Staff approval, gantry, Locked Standing, E-stop ready, exclusive control, empty left hand and clear area required."
        )
        if input("Open LEFT by 0.20 rad once? Type OPEN LEFT: ") != "OPEN LEFT":
            raise SystemExit("Cancelled before connecting")
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

    def publisher():
        from real.hand import KD, KP
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_

        pub = ChannelPublisher(HAND_TOPIC, MotorCmds_)
        pub.Init()
        cmd = unitree_go_msg_dds__MotorCmd_()
        cmd.mode, cmd.dq, cmd.tau, cmd.kp, cmd.kd = 1, 0.0, 0.0, KP, KD
        msg = MotorCmds_()
        msg.cmds = [cmd]
        return pub, msg

    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    path = Path(mkdtemp(dir=root, prefix="dex1-open-")) / "response.csv"
    monitor = Monitor()
    ChannelFactoryInitialize(0, "enP2p1s0")
    subscriptions = []
    for topic, cls, callback in [
        ("rt/arm_sdk", LowCmd_, lambda _: monitor.busy("rt/arm_sdk")),
        ("rt/lowcmd", LowCmd_, lambda _: monitor.busy("rt/lowcmd")),
        (HAND_TOPIC, MotorCmds_, monitor.hand_command),
        ("rt/lowstate", LowState_, monitor.lowstate),
        ("rt/dex1/left/state", MotorStates_, monitor.hand_state),
    ]:
        sub = ChannelSubscriber(topic, cls)
        sub.Init(callback, 1)
        subscriptions.append(sub)
    trace = []
    try:
        measure(monitor, trace, publisher if args.open_empty else None)
    except (Stop, KeyboardInterrupt) as exc:
        raise SystemExit(
            f"STOP: {str(exc) or 'interrupted'}. No return or retry."
        ) from exc
    finally:
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "elapsed_s",
                    "phase",
                    "measured_rad",
                    "planned_rad",
                    "reply_sequence",
                    "serial_rejects",
                ]
            )
            w.writerows(trace)
        print(f"Trace: {path}")


if __name__ == "__main__":
    main()
