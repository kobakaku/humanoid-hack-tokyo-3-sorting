"""Move the G1's feet a little with Unitree's own gait: step up to the basket before a pick, and turn the whole body
towards the boxes and back. Sends NOTHING unless --go is given.

  python body_moves.py align --stance DIR          # dry run: reads the basket, prints the step it would take
  python body_moves.py align --stance DIR --go     # steps (at most 3 times), reading the basket again after each
  python body_moves.py turn -90                    # dry run: prints the pieces of the turn
  python body_moves.py turn -90 --go               # turns the body 90 deg to the right on the spot
  python body_moves.py turn -90 --back 0.15 --go   # steps 15 cm back from the basket first
  python body_moves.py step 0.05 0 0 --go          # one bounded step: forward, left [m], turn [deg]

DIR is the folder that holds basket_stance.py (it says where the basket is and how far the robot stands from the place
where the left arm reaches into it).

From another program (the mover), with the arm sender it already holds:

  import body_moves as bm
  legs = bm.Legs(sender)                                           # once; the sender is real.arm_sdk.ArmSdkSender
  bm.align_to_basket(measure, legs, keep, stopped)                 # before a pick
  bm.turn_body(-90, legs, keep, stopped, back=bm.BACK_OFF)         # with the item: back from the basket, then towards the boxes
  bm.turn_body(+90, legs, keep, stopped)                           # back towards the basket; then align_to_basket again

  measure() -> (forward, left [m], turn [rad]) that brings the basket into reach, or None if it is not seen
  keep()    -> called 50 times a second while the feet move: send the arm targets once, so the arms stay as they are
  stopped() -> True ends the move: the feet stop at once and Stopped is raised

The feet do not land exactly where they are sent. After every move, what was measured before in the pelvis frame
(basket, boxes, plans) no longer holds: read the camera again. The legs are driven by velocity (LocoClient
SetVelocity) for a time; a turn ends on the pelvis IMU's yaw when it is there. Unitree's balance control stays on.
The G1 must be in its walking mode (the one in which the remote's sticks make it walk).

Stop: Ctrl-C, or a line "stop" on stdin. The feet stop, the arms stay held for a moment and are then given back.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

RATE = 50.0                    # keep() calls and checks per second
MAX_STEP = 0.10                # one step moves the pelvis at most this far [m]
MAX_TURN = np.radians(30.0)    # ... and turns it at most this far [rad]; a longer turn is made in pieces
WALK_SPEED = 0.10              # [m/s]
TURN_SPEED = 0.25              # [rad/s]
RENEW = 0.3                    # a velocity command is sent again this often [s]
LASTS = 0.6                    # ... and runs out by itself after this long, if the program dies [s]
SETTLE = 1.5                   # stand still this long after a move before anything is measured [s]
NEAR = 0.05                    # the basket counts as in reach when the step left is shorter than this [m]
SQUARE = np.radians(8.0)       # ... and the turn left is smaller than this [rad]
TRIES = 3                      # steps towards the basket, each measured again
BACK_OFF = 0.15                # step back this far from the basket before the body turns away from it [m]


class Stopped(Exception):
    """The move was stopped before its end; the feet stand still."""


class Legs:
    """The G1's legs through Unitree's LocoClient. `sender`: an ArmSdkSender, read for the pelvis IMU (or None)."""

    def __init__(self, sender=None):
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        self.sender = sender
        self.client = LocoClient()
        self.client.SetTimeout(5.0)
        self.client.Init()

    def yaw(self):
        """Yaw of the pelvis IMU [rad], or None when no state has arrived."""
        msg = getattr(self.sender, "_state_msg", None)
        return None if msg is None else float(msg.imu_state.rpy[2])

    def velocity(self, vx, vy, w):
        self.client.SetVelocity(float(vx), float(vy), float(w), LASTS)

    def stop(self):
        self.client.StopMove()


def clip_step(dx, dy, dyaw):
    """The step shortened to MAX_STEP and MAX_TURN, direction kept."""
    d = float(np.hypot(dx, dy))
    k = min(1.0, MAX_STEP / d) if d > 0 else 0.0
    return float(dx * k), float(dy * k), float(np.clip(dyaw, -MAX_TURN, MAX_TURN))


def _run(legs, vx, vy, w, seconds, keep, stopped, tick, done=lambda: False):
    """Drive the legs at one velocity for `seconds` or until done(). The feet are stopped on every way out."""
    try:
        t, sent = 0.0, -RENEW
        while t < seconds and not done():
            if stopped():
                raise Stopped("stopped while the feet were moving")
            if t - sent >= RENEW - 1e-9:
                legs.velocity(vx, vy, w)
                sent = t
            keep()
            tick(1.0 / RATE)
            t += 1.0 / RATE
    finally:
        legs.stop()


def _still(seconds, keep, stopped, tick):
    for _ in range(int(np.ceil(seconds * RATE))):
        if stopped():
            raise Stopped("stopped while standing")
        keep()
        tick(1.0 / RATE)


def move(legs, dx, dy, dyaw, keep=lambda: None, stopped=lambda: False, tick=time.sleep, log=print):
    """One bounded step: walk by (dx, dy) [m, pelvis frame: forward, left], then turn by dyaw [rad, + = left] on the
    spot, then stand still. Longer steps are shortened (clip_step). Returns the turn measured by the IMU [rad], or
    None without an IMU. Raises Stopped."""
    dx, dy, dyaw = clip_step(dx, dy, dyaw)
    dist = float(np.hypot(dx, dy))
    turned = None
    if dist > 1e-3:
        _run(legs, dx / dist * WALK_SPEED, dy / dist * WALK_SPEED, 0.0, dist / WALK_SPEED, keep, stopped, tick)
    if abs(dyaw) > 1e-3:
        y0 = legs.yaw()
        gone = lambda: 0.0 if y0 is None else (legs.yaw() - y0 + np.pi) % (2 * np.pi) - np.pi
        # by the IMU the turn ends a little early (the body still turns while the feet stop); without it, by time
        lead = TURN_SPEED * 0.15
        limit = abs(dyaw) / TURN_SPEED * (1.0 if y0 is None else 2.0) + (0.0 if y0 is None else 1.0)
        _run(legs, 0.0, 0.0, float(np.sign(dyaw)) * TURN_SPEED, limit, keep, stopped, tick,
             done=lambda: y0 is not None and abs(gone()) >= abs(dyaw) - lead)
        _still(SETTLE, keep, stopped, tick)
        turned = None if y0 is None else float(gone())
        log(f"  turned {'?' if turned is None else f'{np.degrees(turned):+.0f}'} deg (asked {np.degrees(dyaw):+.0f})")
    else:
        _still(SETTLE, keep, stopped, tick)
    return turned


def in_reach(step):
    return step is not None and np.hypot(step[0], step[1]) < NEAR and abs(step[2]) < SQUARE


def align_to_basket(measure, legs, keep=lambda: None, stopped=lambda: False, tick=time.sleep, log=print, go=True):
    """Step towards the place where the arm reaches into the basket: measure, step (bounded), measure again, at most
    TRIES steps. True when the basket is in reach at the end. With go=False nothing moves: the first step is printed."""
    for n in range(TRIES + 1):
        step = measure()
        if step is None:
            log("align: no basket in view")
            return False
        f, l, t = step
        log(f"align: the basket is off by {f * 100:+.0f} cm forward, {l * 100:+.0f} cm left, {np.degrees(t):+.0f} deg")
        if in_reach(step):
            log("align: in reach")
            return True
        if n == TRIES:
            break
        dx, dy, dyaw = clip_step(f, l, t if abs(t) >= SQUARE else 0.0)
        log(f"align: step {n + 1} of at most {TRIES}: {dx * 100:+.0f} cm forward, {dy * 100:+.0f} cm left, {np.degrees(dyaw):+.0f} deg")
        if not go:
            log("align: dry run, nothing sent")
            return False
        move(legs, dx, dy, dyaw, keep, stopped, tick, log)
    log(f"align: not in reach after {TRIES} steps")
    return False


def turn_body(deg, legs, keep=lambda: None, stopped=lambda: False, tick=time.sleep, log=print, go=True, back=0.0):
    """Turn the whole body on the spot by `deg` (+ = left), in pieces of at most MAX_TURN, each ended on the IMU.
    `back` [m]: step straight back this far first. Standing at the basket, the arms sweep over its near wall when
    the body turns: BACK_OFF makes room. Returns the turn measured [deg] (the asked one without an IMU). With
    go=False nothing moves."""
    left, total, measured = np.radians(float(deg)), 0.0, True
    pieces = int(np.ceil(abs(left) / MAX_TURN - 1e-9))
    log(f"turn: {'' if not back else f'{back * 100:.0f} cm back, then '}{deg:+.0f} deg in {pieces} piece(s) of at most {np.degrees(MAX_TURN):.0f} deg")
    if not go:
        log("turn: dry run, nothing sent")
        return 0.0
    for _ in range(int(np.ceil(back / MAX_STEP - 1e-9))):
        move(legs, -back / np.ceil(back / MAX_STEP - 1e-9), 0.0, 0.0, keep, stopped, tick, log)
    while abs(left) > np.radians(2.0):
        piece = float(np.clip(left, -MAX_TURN, MAX_TURN))
        got = move(legs, 0.0, 0.0, piece, keep, stopped, tick, log)
        if got is None:
            got, measured = piece, False
        total += got
        left -= got
        if abs(got) < 0.3 * abs(piece):
            log("turn: the body hardly turned: giving up (is the G1 in its walking mode?)")
            break
    log(f"turn: done, {np.degrees(total):+.0f} deg" + ("" if measured else " (not measured: no IMU)"))
    return float(np.degrees(total))


# ---------- on the robot, by itself ----------

def _others_send(seconds=1.0):
    """True if another program is commanding the arms on rt/arm_sdk right now."""
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    seen = []
    sub = ChannelSubscriber("rt/arm_sdk", LowCmd_)
    sub.Init(lambda m: seen.append(float(m.motor_cmd[29].q)), 10)
    time.sleep(seconds)
    sub.Close()
    return any(w > 0 for w in seen)


def _stance(folder, sender):
    """measure() for align_to_basket from basket_stance.py in `folder`, with the camera and the measured waist."""
    folder = Path(folder).resolve()
    sys.path[:0] = [str(folder), str(folder.parents[1])]
    import basket_stance
    from kinematics import Arm
    from real.camera import Camera
    from scene_types import Frame
    arm, cam = Arm(), Camera()

    def measure():
        rgb, depth, K, _ = cam.read()
        q = np.zeros(29) if sender is None else sender.measured_q(range(29))
        return basket_stance.offset(Frame(rgb=rgb, depth=depth, K=np.asarray(K, float), T_base_cam=arm.T_base_cam(q), q=q))
    return measure


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["align", "turn", "step"])
    ap.add_argument("values", nargs="*", type=float, help="turn: degrees (+ = left). step: forward, left [m], turn [deg]")
    ap.add_argument("--go", action="store_true", help="send to the robot (default: print only)")
    ap.add_argument("--stance", help="align: folder with basket_stance.py")
    ap.add_argument("--back", type=float, default=0.0, help="turn: step this far straight back first [m]")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    if a.what == "turn" and len(a.values) != 1 or a.what == "step" and len(a.values) != 3 or a.what == "align" and not a.stance:
        ap.error("turn needs the degrees, step needs forward left turn, align needs --stance")
    if a.what == "step":
        dx, dy, dyaw = clip_step(a.values[0], a.values[1], np.radians(a.values[2]))
        print(f"step: {dx * 100:+.0f} cm forward, {dy * 100:+.0f} cm left, {np.degrees(dyaw):+.0f} deg"
              + ("" if (dx, dy, dyaw) == (a.values[0], a.values[1], np.radians(a.values[2])) else "  (shortened to the limit of one step)"))
    if not a.go:
        if a.what == "align":
            align_to_basket(_stance(a.stance, None), None, go=False)
        elif a.what == "turn":
            turn_body(a.values[0], None, go=False, back=a.back)
        print("dry run: nothing was sent. Add --go to move the robot.")
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from real.arm_sdk import ArmSdkSender
    sender = ArmSdkSender(a.iface, hand_side="left")
    if not sender.wait_state(3.0):
        sys.exit("no rt/lowstate. Is the G1 on and the LAN cable in?")
    if _others_send():
        sys.exit("another program is commanding the arms on rt/arm_sdk: not starting")
    measure = _stance(a.stance, sender) if a.what == "align" else None
    arms = sender.measured_q(range(15, 29))
    flag = {"stop": False}

    def reader():
        for line in sys.stdin:
            if line.strip().lower() == "stop":
                flag["stop"] = True
    threading.Thread(target=reader, daemon=True).start()
    keep = lambda: sender.update(arms)
    legs = Legs(sender)
    sender.engage()                       # the arms are held where they are; the weight goes 0 -> 1, nothing moves
    try:
        while not sender.arm_may_move():
            keep()
            time.sleep(1.0 / RATE)
        if a.what == "align":
            align_to_basket(measure, legs, keep, lambda: flag["stop"])
        elif a.what == "turn":
            turn_body(a.values[0], legs, keep, lambda: flag["stop"], back=a.back)
        else:
            move(legs, dx, dy, dyaw, keep, lambda: flag["stop"])
    except (Stopped, KeyboardInterrupt) as e:
        print(f"stopped: {e or 'Ctrl-C'}")
    finally:
        legs.stop()
        sender.release()                  # the arms go back to Unitree's controller: weight 1 -> 0
        while sender.busy():
            keep()
            time.sleep(1.0 / RATE)
    print("done: the feet stand still and the arms are given back")


if __name__ == "__main__":
    main()
