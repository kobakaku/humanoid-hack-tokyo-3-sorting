"""Is something in the LEFT Dex1-1 gripper? An answer also when the hand is low or at the edge of the picture.

Same call and same JSON line as hand_check.py, so exec_pick can run it with --check-cmd:
  python held_check.py --min-z <basket rim + 0.04> [--save <attempt folder>/hand_check_<where>.png] [--save-frame <npz>]
                       [--attempt <folder>] [--frame <npz>] [--q <29 joints>] [--hand <rad>] [--code <path to code/>]
Reading only: head camera, rt/lowstate, rt/dex1/left/state. Sends nothing.

Three signals, each of which may have no answer:
  column  hand_check.check(): depth points hanging from the fingertips or beside the pads, above min_z. Needs the hand
          lifted well out of the basket and inside the picture.
  spot    the pile where the fingers closed, now against the picture the plan was made from (the attempt's obs.npz):
          if the item went up with the hand, the surface there is lower than before; if the fingers closed on nothing it
          is where it was. Needs that place free of the hand in the picture. Works at any lift height.
  finger  the Dex1-1 angle: closed on nothing it runs to about 0 rad. Used for cans and boxes only (--rigid): a chips bag
          held by its film reads 0.06 rad on the robot, as an empty hand does.
held: true  if the column says held, or, for a can or a box, the spot went down and the fingers did not close to nothing;
      false if the column says empty, or the spot is seen unchanged, or the fingers closed to nothing on a rigid item;
      null  otherwise (the caller decides).
The JSON carries held, n, thr, visible (as hand_check.py) and "signals": what each one said and why.
"""
import argparse
import json
import sys
import time
from pathlib import Path

T0 = time.time()
import numpy as np

HERE = Path(__file__).resolve().parent
SPOT_R = 0.045          # the place looked at: this far around the point between the pads at the grasp [m]
SPOT_ABOVE, SPOT_BELOW = 0.06, 0.30   # the pile is looked for this far above and below the point between the pads [m]
SPOT_UP = 0.02          # points higher than this above the old surface are the hand or what it holds, not the pile [m]
SPOT_MIN = 80           # depth readings needed on the place, before and now
DOWN, SAME = 0.012, 0.005   # the surface went down by more than DOWN: taken; by less than SAME: still there [m]
FINGER_EMPTY = 0.1      # Dex1-1 angle under this after closing: nothing between the pads [rad] (as exec_pick --finger-empty-below)


def spot_check(before, depth, K, T_base_cam, p_grasp, r=SPOT_R):
    """The surface around p_grasp now against before. before: obs.npz (depth, K, T_base_cam). -> dict."""
    def cloud(d, k, T):
        v, u = np.nonzero(d > 0.1)
        z = d[v, u].astype(float)
        return np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]

    def near(P):   # the pile around the grasp: not the arm above it (at the start pose it hangs over the basket), not the floor
        return P[(np.hypot(P[:, 0] - p_grasp[0], P[:, 1] - p_grasp[1]) < r) & (P[:, 2] < p_grasp[2] + SPOT_ABOVE) & (P[:, 2] > p_grasp[2] - SPOT_BELOW)]

    old = near(cloud(before["depth"], before["K"], before["T_base_cam"]))
    out = {"n_before": int(len(old))}
    if len(old) < SPOT_MIN:
        return {**out, "taken": None, "why": "the place was not seen before the grasp"}
    top = float(np.percentile(old[:, 2], 90))
    new = near(cloud(depth, K, T_base_cam))
    new = new[new[:, 2] < top + SPOT_UP]             # not the hand, not what hangs from it
    out.update(n_now=int(len(new)), top_before=round(top, 3))
    if len(new) < SPOT_MIN:
        return {**out, "taken": None, "why": "the place is hidden now (behind the hand or what it holds)"}
    drop = top - float(np.percentile(new[:, 2], 90))
    out["drop_mm"] = round(drop * 1000, 1)
    return {**out, "taken": True if drop > DOWN else False if drop < SAME else None}


def decide(column, spot, finger, rigid):
    """-> (held, why). column: True/False/None; spot: taken True/False/None; finger: rad or None; rigid: a can or a box."""
    closed_on_nothing = finger is not None and finger < FINGER_EMPTY
    if column is True:
        return True, "column"
    if rigid and closed_on_nothing:
        return False, "the fingers closed to nothing"
    if column is False:
        return False, "column"
    # The place going down is not enough to say held: in the simulator a failed grasp moved the item away in 4 of 5
    # cases, and the place went down just the same. It counts only with open fingers on a rigid item.
    if spot is True and rigid and finger is not None and not closed_on_nothing:
        return True, "the place where the fingers closed went down and the fingers stayed open"
    if spot is False:
        return False, "the place where the fingers closed is as before"
    return None, "no signal"


def read_robot(iface, want_q, want_hand, wait=1.5):
    """One read of rt/lowstate (29 joints) and rt/dex1/left/state (angle). Missing ones stay None."""
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, iface)
    got = {}
    subs = []
    if want_q:
        s = ChannelSubscriber("rt/lowstate", LowState_)
        s.Init(lambda m: got.__setitem__("q", np.array([m.motor_state[i].q for i in range(29)])), 10)
        subs.append(s)
    if want_hand:
        s = ChannelSubscriber("rt/dex1/left/state", MotorStates_)
        s.Init(lambda m: got.__setitem__("hand", float(m.states[0].q)), 10)
        subs.append(s)
    t0 = time.time()
    while time.time() - t0 < wait and ((want_q and "q" not in got) or (want_hand and "hand" not in got)):
        time.sleep(0.01)
    return got.get("q"), got.get("hand")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", help="npz with rgb, depth, K (and q, hand); default: a fresh head frame")
    ap.add_argument("--q", help="29 joints, comma separated; default: the frame's q, else rt/lowstate")
    ap.add_argument("--hand", type=float, default=None, help="Dex1-1 angle [rad]; default: the frame's, else rt/dex1/left/state")
    ap.add_argument("--save", help="debug png (hand_check.py's picture); its folder is taken as the attempt folder")
    ap.add_argument("--save-frame", help="npz: the frame this check used (rgb, depth, K, q, hand)")
    ap.add_argument("--attempt", help="attempt folder with obs.npz and plan.npz; default: the folder of --save")
    ap.add_argument("--min-z", type=float, default=None)
    ap.add_argument("--thr", type=int, default=None)
    ap.add_argument("--rigid", action="store_true", help="the item is a can or a box: fingers closed to nothing mean empty")
    ap.add_argument("--code", default=str(HERE.parents[1]), help="the code/ folder that holds real/hand_view.py and real/s4_check/hand_check.py")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    r = {"held": None, "n": 0, "thr": a.thr, "visible": False}
    sig = {}
    try:
        sys.path.insert(0, a.code)
        sys.path.insert(0, str(Path(a.code) / "real/s4_check"))
        import hand_check as HC
        from real.hand_view import cam_pose, gripper_base, TCP_X
        rgb = q = hand = None
        if a.frame:
            f = np.load(a.frame)
            depth, K = f["depth"], f["K"]
            rgb = f["rgb"] if "rgb" in f.files and f["rgb"].ndim == 3 else None
            q = f["q"] if "q" in f.files else None
            hand = float(f["hand"]) if "hand" in f.files and np.isfinite(f["hand"]) else None
        if a.q:
            q = np.array([float(x) for x in a.q.split(",")])
        if a.hand is not None:
            hand = a.hand
        if q is None or (hand is None and not a.frame):
            q_live, hand_live = read_robot(a.iface, q is None, hand is None)
            q = q if q is not None else q_live
            hand = hand if hand is not None else hand_live
        if not a.frame:
            from real.camera import Camera
            rgb, depth, K, _ = Camera().read()
        if q is None:
            raise RuntimeError("no joint angles (rt/lowstate)")
        if a.save_frame:
            np.savez(a.save_frame, rgb=rgb if rgb is not None else np.zeros((0,)), depth=depth, K=K, q=np.asarray(q, float),
                     hand=np.nan if hand is None else hand)
        # column: the check as it was
        col = HC.check(depth, K, q, min_z=a.min_z, rgb=rgb, save=a.save, **({} if a.thr is None else {"thr": a.thr}))
        r.update({k: v for k, v in col.items() if k != "held"})
        sig["column"] = {"held": col.get("held"), "n": col.get("n"), "why": col.get("why", "")}
        # spot: the pile where the fingers closed, against the picture the plan was made from
        folder = Path(a.attempt) if a.attempt else Path(a.save).parent if a.save else None
        spot = {"taken": None, "why": "no attempt folder"}
        if folder is not None and (folder / "obs.npz").exists() and (folder / "plan.npz").exists():
            q_grasp = np.load(folder / "plan.npz")["reach"][-1]
            T_g = gripper_base(q_left=q_grasp, qw=q[12:15])
            p_grasp = T_g[:3, 3] + TCP_X * T_g[:3, 0]
            before = np.load(folder / "obs.npz")
            spot = spot_check(before, depth, K, cam_pose(q[12:15]), p_grasp)
            spot["p_grasp"] = p_grasp.round(3).tolist()
        sig["spot"] = spot
        sig["finger"] = {"rad": None if hand is None else round(hand, 3)}
        r["held"], sig["by"] = decide(col.get("held"), spot.get("taken"), hand, a.rigid)
    except Exception as e:   # the caller reads one JSON line and decides; never a traceback instead of it
        r.update(held=None, why=repr(e)[:200])
    r["signals"] = sig
    r["s"] = round(time.time() - T0, 2)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
