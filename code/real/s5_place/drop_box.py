"""Drop into a box from the carried hold (exec_pick.py --carry-walk): the box openings from the head camera, and the
look-and-walk rounds that bring the gripper over the target opening (as s0a_connect/approach_basket.py).

Openings: ArUco box markers (ID = box number) on the back flap, upright above the back wall, facing the robot; the
opening is MARKER_AHEAD along pelvis x (negative: nearer the robot) and RIM_DZ above the marker. Only the target's own
marker is used: the boxes are not in number order.
All positions are in the pelvis frame (x forward, y left, z up).
"""
import threading
import time

import numpy as np

from real import hand_view as hv
from real import walk as real_walk
from real.s2b_find_boxes import boxes_in_view as BV

GAIN = 0.7                        # walk this share of the error each round
STEP_MAX = 0.15                   # at most this far per round, near [m]
STEP_FAR, FAR_ERR = 0.30, 0.25    # while the error is over FAR_ERR, at most STEP_FAR per round [m]
SPEED_MAX = 0.10                  # [m/s]


def walk_xy(loco, dx, dy, speed, tick):
    """Walk dx forward and dy left [m] at once, both ending together, by time. Same as approach_basket.walk_xy."""
    T = max(abs(dx), abs(dy)) / speed
    vx, vy = dx / T, dy / T
    t0, t_cmd = time.monotonic(), None
    try:
        while (t := time.monotonic() - t0) < T:
            if t_cmd is None or t - t_cmd >= real_walk.CMD_EVERY:
                code = loco.SetVelocity(vx, vy, 0.0, real_walk.CMD_LASTS)
                t_cmd = t
                if code != 0:
                    raise real_walk.Refused(f"the walking service refused the step (code {code})")
            tick()
    finally:
        loco.StopMove()
    return T


def plan_step(err, walked, max_fwd, max_side, gain=GAIN):
    """err: opening minus pads centre (x fwd, y left) [m]; walked: commanded so far. -> (dx, dy, what limited it)."""
    dx, dy = gain * err[0], gain * err[1]
    why = []
    n, cap = np.hypot(dx, dy), STEP_FAR if np.hypot(*err) > FAR_ERR else STEP_MAX
    if n > cap:
        dx, dy = dx * cap / n, dy * cap / n
        why.append(f"capped to {cap} m")
    nx, ny = np.clip(walked[0] + dx, -max_fwd, max_fwd), np.clip(walked[1] + dy, -max_side, max_side)
    if nx != walked[0] + dx:
        why.append(f"forward/back kept within {max_fwd} m in all")
    if ny != walked[1] + dy:
        why.append(f"side kept within {max_side} m in all")
    return float(nx - walked[0]), float(ny - walked[1]), "; ".join(why)


MARKER_AHEAD, RIM_DZ = -0.12, -0.04  # opening from the marker centre: ahead along pelvis x, rim above it [m]
MARKER_TO_FRONT = 0.25               # box front this far nearer the robot than the marker [m]
N_FRAMES = 3
ROUNDS = 4                           # look-and-walk rounds
TOL, DROP_TOL = 0.03, 0.05           # aligned within TOL; the gripper opens within DROP_TOL [m]
CLEAR = 0.12                         # pads centre at least this far above the rim [m]
MAX_SIDE, MAX_FWD = 0.45, 0.25       # walked in all, sideways and forward or back [m]
MIN_FRONT = 0.35                     # no forward step that brings a box front nearer than this [m]
SPEED = 0.10                         # [m/s]
BACK_AFTER_DROP = (0.25, 0.25)       # steps back after the release, before the arms come down [m]


def pads(q29):
    """Point between the Dex1-1 pads in the pelvis frame, from the measured joints."""
    T = hv.gripper_base(q_left=q29[15:22], qw=q29[12:15])
    return T[:3, 3] + hv.TCP_X * T[:3, 0]


class Looker:
    """Box openings from live head frames. q29(): the measured joints at capture."""

    def __init__(self, q29):
        from real.camera import Camera
        from real.s2b_find_boxes.marker_pose import MarkerPoser
        self.cam, self.poser, self.q29 = Camera(), MarkerPoser(), q29
        self.offsets = {k: {"offset": [0.0, 0.0, 0.0], "rim_dz": RIM_DZ} for k in range(1, BV.BOX_COUNT + 1)}

    def look(self, box, frames=N_FRAMES):
        """-> (boxes {n: entry}, target opening or None, why, nearest box front x or None)."""
        best, front = {}, None
        for _ in range(frames):
            rgb, depth, K, _ = self.cam.read()
            q = self.q29()
            found = BV.boxes_from(self.poser.detect(rgb, K, depth), q, self.offsets)
            for b in found.values():
                b["xyz"][0] = round(b["xyz"][0] + MARKER_AHEAD, 4)
                fx = b["marker"][0] - MARKER_TO_FRONT
                front = fx if front is None else min(front, fx)
            for k, b in found.items():
                old = best.get(k)
                if old is None or (b["ok"], -b["err"]) > (old["ok"], -old["err"]):
                    best[k] = b
        if box in best and best[box]["ok"]:
            return best, np.array(best[box]["xyz"], float), f"box {box} seen", front
        seen = sorted(best)
        return best, None, f"box {box} marker not read (read: {seen})" if box not in best else f"box {box} marker not trusted", front


def in_thread(fn, tick):
    """fn() in a thread while tick() runs (the arm hold); -> fn's result, or raises its exception."""
    out = {}

    def run():
        try:
            out["r"] = fn()
        except BaseException as e:
            out["e"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    while th.is_alive():
        tick()
    if "e" in out:
        raise out["e"]
    return out["r"]


def limit_front(dx, front, why):
    if front is not None and dx > 0 and front - dx < MIN_FRONT:
        return max(0.0, front - MIN_FRONT), (why + "; " if why else "") + f"forward cut to keep the boxes {MIN_FRONT} m ahead"
    return dx, why
