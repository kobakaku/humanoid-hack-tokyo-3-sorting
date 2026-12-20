"""How far the robot stands from where the left arm reaches into the basket, from one head-camera frame.

    python basket_stance.py                    # on Thor: prints the step to take, once a second (reads only)
    python basket_stance.py --frame f.npz      # a saved frame (rgb, depth, K, q or T_base_cam)

    step = offset(frame)                       # (forward, left [m], turn [rad]) for robot_io.RealG1.walk, None without a basket

The basket's opening is found in the frame (perceive_geometry.find_basket) and compared with STAND: where its centre
was, in the pelvis frame, when the arm reached and lifted an item. The step moves the pelvis so that the basket comes
to that place; the turn squares the robot to the basket's long side. After the step the frame has to be read again:
a walked step does not land exactly.
The waist angles of a live frame come from the conductor's page (GET /api/state) when it answers, else they are
taken as zero.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parent)]
import perceive_geometry as geometry  # noqa: E402
from kinematics import Arm  # noqa: E402
from scene_types import Frame  # noqa: E402

STAND = (0.374, -0.041)      # basket centre in the pelvis frame where a pick worked on the robot [m]
NEAR = 0.05                  # closer to STAND than this counts as in place [m]
SQUARE = np.radians(8)       # the basket's long side may be this far from square to the robot [rad]


def offset(frame, basket=None):
    """(forward, left, turn) that brings the basket to STAND: metres in the pelvis frame as it is now, and the
    turn [rad, + = left] about the pelvis after it. None when no basket is found."""
    basket = basket or geometry.find_basket(frame)
    if basket is None:
        return None
    # a side of the basket lies across the robot when square: its yaw is then a multiple of 90 deg
    turn = (float(basket.yaw) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    d = np.asarray(basket.center, float) - STAND
    return float(d[0]), float(d[1]), float(turn)


def words(step):
    if step is None:
        return "no basket in view"
    f, l, t = step
    if np.hypot(f, l) < NEAR and abs(t) < SQUARE:
        return f"in place (off by {np.hypot(f, l) * 100:.0f} cm, {np.degrees(t):+.0f} deg)"
    return (f"step {'forward' if f > 0 else 'back'} {abs(f) * 100:.0f} cm, {'left' if l > 0 else 'right'} {abs(l) * 100:.0f} cm"
            + (f", turn {'left' if t > 0 else 'right'} {abs(np.degrees(t)):.0f} deg" if abs(t) >= SQUARE else ""))


def _waist(url):
    try:
        with urllib.request.urlopen(url + "/api/state", timeout=1.0) as r:
            low = json.load(r).get("low") or {}
        return np.asarray(low["waist"], float) if low.get("age") is not None and low["age"] < 1.0 else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--frame", help="a saved frame instead of the camera")
    ap.add_argument("--url", default="http://127.0.0.1:8070", help="the conductor's page, for the waist angles")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    arm = Arm()
    if a.frame:
        d = np.load(a.frame)
        q = np.asarray(d["q"], float) if "q" in d.files else np.zeros(29)
        T = d["T_base_cam"] if "T_base_cam" in d.files else arm.T_base_cam(q)
        print(words(offset(Frame(rgb=d["rgb"], depth=d["depth"], K=np.asarray(d["K"], float), T_base_cam=T, q=q))))
        return
    from real.camera import Camera
    cam = Camera()
    while True:
        w = _waist(a.url)
        rgb, depth, K, _ = cam.read()
        q = np.zeros(29)
        if w is not None:
            q[12:15] = w
        frame = Frame(rgb=rgb, depth=depth, K=np.asarray(K, float), T_base_cam=arm.T_base_cam(q), q=q)
        print(time.strftime("%H:%M:%S"), words(offset(frame)) + ("" if w is not None else "  (waist taken as straight)"), flush=True)
        if a.once:
            return
        time.sleep(1.0)


if __name__ == "__main__":
    main()
