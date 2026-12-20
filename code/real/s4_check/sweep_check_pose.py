"""Can the head camera judge the LEFT Dex1-1 (holding a chips bag, or empty) as the hand moves? Move it over a fixed grid of
TCP positions in the pelvis frame, stop at each, and record hand_check's answer there with the picture.

  python sweep_check_pose.py                 # dry run (default): the grid, the IK and the path; sends nothing
  python sweep_check_pose.py --sim           # the same moves on the simulated arm (s5_place/sim.py) and a video; sends nothing
  python sweep_check_pose.py --go            # the real G1: a person stands by it and puts a chips bag in the hand
  python sweep_check_pose.py --go --empty    # the same grid with nothing in the hand

Nothing around the hand is checked: the basket is moved away, or --z-min keeps the grid where nothing is in reach (the bag
hangs about 15 cm under the fingertips).

--go, in order:
  1. Refuses if another sender runs (exec_pick --go, goto_pose, web teleop, hand.py; a --sim run sends nothing and is not
     counted) or the arm is not where the path starts.
  2. The weight ramps 0 -> 1 holding the arm, then --pre-path (arms down -> init) and a short joint move to --from-pose.
  3. The gripper opens. Without --empty: put the bag between the fingers, press Enter; it closes.
  4. The grid: TCP at every --xs x --ys x --zs (pelvis frame, z >= --z-min), the gripper as in a lift (approach tilted
     the first of --orients with an IK that links; closing axis level). Each pose's IK is solved on its own (several
     seeds, among them the planner's saved lifts; --ik-tol); the poses with a solution are visited one x plane at a time
     (the plane nearest init first, the highest z first), each reached by a
     straight joint-space move from the one before, or else by way of an earlier pose (straight to it, or back along the path)
     (no joint more than --max-jump in a move, the TCP never under --z-min - 3 cm).
  5. At each pose: held still --still s, then a head frame, the joints, hand_check (--check-min-z), the finger angle and
     the picture.
  6. Back the same way to init; there the gripper opens (with a bag: when you press Enter, hold the bag), then back along
     --pre-path and the weight ramps 1 -> 0.
  An empty line during the moves: back the same way at once, then release. Ctrl-C: release where it is (weight 1 -> 0).

Out (--out, default logs/check_sweep/<time>[_empty]): poses.jsonl (one line a pose), table.md, contact_x<x>.png (the
pictures of one x, by z and y), and per pose <x>_<y>_<z>.png (hand_check's picture) and .npz (rgb, depth, K, q).
Do not run with exec_pick --go, goto_pose, web teleop or hand.py: they send on the same topics.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REAL = HERE.parent
TEAM = REAL.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REAL.parent))                       # code/: real.*
from real import hand_view as hv  # noqa: E402

POSES = REAL / "s0b_teleop" / "poses" / "saved"
HAND_OPEN, HAND_CLOSED = 5.0, 0.0     # Dex1-1 rad: 0 closed, 5.4 open (as exec_pick)
OTHER_SENDERS = "web_teleop.py|teleop_hand_and_arm|hand.py|goto_pose.py|exec_pick.py|sweep_check_pose.py"
HZ = 50.0
K_HEAD = np.array([[606.4, 0.0, 324.3], [0.0, 606.0, 256.6], [0.0, 0.0, 1.0]])   # as real.camera.K_640x480 (for the prediction)
SHAPE = (480, 640)


# ---------------------------------------------------------------- kinematics (real.hand_view FK)
_LIM = None


def limits():
    global _LIM
    if _LIM is None:
        import xml.etree.ElementTree as ET
        lim = {j.get("name"): j.find("limit") for j in ET.parse(hv.URDF).getroot().findall("joint")}
        _LIM = np.array([[float(lim[n].get("lower")), float(lim[n].get("upper"))] for n in hv.LEFT_CHAIN])
    return _LIM


def tcp_pose(q7, qw):
    """TCP (between the pads) 4x4 in the pelvis frame: the gripper base's axes, origin moved TCP_X along its x."""
    T = hv.gripper_base(q_left=q7, qw=qw).copy()
    T[:3, 3] = T[:3, 3] + hv.TCP_X * T[:3, 0]
    return T


def rot_err(R, R_t):
    return 0.5 * sum(np.cross(R[:3, i], R_t[:3, i]) for i in range(3))


def target(x, y, z, tilt_deg, yaw_deg):
    """TCP pose: approach (gripper x) tilted tilt_deg from straight down toward the direction yaw_deg (0 = +x, negative = to
    the right), closing axis (gripper y) level and at yaw_deg + 90, as the planner's lifts with a level closing axis."""
    t, w = np.radians(tilt_deg), np.radians(yaw_deg)
    ax = np.array([np.sin(t) * np.cos(w), np.sin(t) * np.sin(w), -np.cos(t)])
    ay = np.array([-np.sin(w), np.cos(w), 0.0])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = ax, ay, np.cross(ax, ay), [x, y, z]
    return T


def tcp_jac(q7, qw):
    """TCP 4x4 and its 6x7 Jacobian (linear; angular) in the pelvis frame, from one pass of hand_view's URDF joints."""
    T = hv.torso(qw)
    J = np.zeros((6, 7))
    axes, orgs = [], []
    for n, q in zip(hv.LEFT_CHAIN, q7):
        T0 = T @ hv._joint(n, 0.0)
        axes.append(T0[:3, :3] @ np.asarray(hv._J[n][1], float))
        orgs.append(T0[:3, 3])
        T = T @ hv._joint(n, float(q))
    T = T @ hv._joint("left_base_joint")
    T[:3, 3] = T[:3, 3] + hv.TCP_X * T[:3, 0]
    for i, (z, o) in enumerate(zip(axes, orgs)):
        J[:3, i], J[3:, i] = np.cross(z, T[:3, 3] - o), z
    return T, J


def solve(q, qw, T_t, iters=80):
    """Damped least squares from the seed q toward the TCP pose T_t (steps up to 0.2 rad, kept in the joint limits).
    -> q, position error, rotation error"""
    lim = limits()
    q = np.array(q, float)
    for _ in range(iters):
        T, J = tcp_jac(q, qw)
        e = np.r_[T_t[:3, 3] - T[:3, 3], rot_err(T[:3, :3], T_t[:3, :3])]
        if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 3e-3:
            break
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        q = np.clip(q + dq * min(1.0, 0.2 / max(np.abs(dq).max(), 1e-9)), lim[:, 0], lim[:, 1])
    T = tcp_pose(q, qw)
    return q, float(np.linalg.norm(T_t[:3, 3] - T[:3, 3])), float(np.linalg.norm(rot_err(T[:3, :3], T_t[:3, :3])))


def ik_pose(T_t, seeds, qw, a, want=2):
    """Up to `want` distinct IK solutions of T_t from the seeds, in order. -> [q], best position error seen"""
    out, best = [], np.inf
    for sd in seeds:
        q, ep, er = solve(sd, qw, T_t)
        best = min(best, ep)
        if ep <= a.ik_tol and er <= 0.03 and all(np.abs(q - o).max() > 0.1 for o in out):
            out.append(q)
            if len(out) >= want:
                break
    return out, best


def joint_move(qa, qb, qw, a):
    """Straight in joint space qa -> qb, in steps of at most 0.02 rad. -> ([q], None) or (None, why)"""
    jump = float(np.abs(qb - qa).max())
    if jump > a.max_jump:
        return None, f"a joint moves {jump:.2f} rad from the pose before"
    n = max(1, int(np.ceil(jump / 0.02)))
    out = [qa + (qb - qa) * k / n for k in range(1, n + 1)]
    low = min(tcp_pose(q, qw)[2, 3] for q in out)
    if low < a.z_min - 0.03:
        return None, f"the TCP dips to z {low:+.2f} on the way"
    return out, None


def span(s):
    """'lo:hi:step' or 'v1,v2,...' -> sorted values"""
    if ":" in s:
        lo, hi, st = map(float, s.split(":"))
        return [round(v, 4) for v in np.arange(lo, hi + st / 2, st)]
    return sorted(float(v) for v in s.split(","))


def orients(a):
    """--orients 'tilt/yaw,...' -> [(tilt, yaw)] in degrees, in the order tried"""
    return [tuple(float(v) for v in o.split("/")) for o in a.orients.split(",")]


def plan_seeds(qw, a):
    """Arm joints the planner used on its lifts (every 4th point of logs/g1replay/plan_out/*/ikplan_*.npz, the newest
    --plan-seeds files): IK seeds on the branch the real lifts use. -> [q7], their TCP positions [N,3]"""
    import glob
    qs = []
    for f in sorted(glob.glob(str(TEAM / "logs" / "g1replay" / "plan_out" / "*" / "ikplan_*.npz")))[-a.plan_seeds:]:
        try:
            qs += [q[:7] for q in np.load(f)["lift"][::4]]
        except Exception:   # an unfinished or older plan file: no seeds from it
            continue
    return qs, np.array([tcp_pose(q, qw)[:3, 3] for q in qs]).reshape(-1, 3)


def plan_grid(q_init, qw, a):
    """-> poses [{x, y, z, o (index in orients(a)), T, n_ik, i (index in the path), why}], path [N,7] (from q_init, through
    every reached pose). At each position the orientations are tried in order; the first with an IK that links is kept."""
    xs, ys = span(a.xs), span(a.ys)
    zs = [z for z in span(a.zs) if z >= a.z_min - 1e-9][::-1]          # the highest plane first
    rng = np.random.default_rng(0)
    lim = limits()
    rand = [rng.uniform(lim[:, 0], lim[:, 1]) for _ in range(a.seeds)]
    bank, bank_xyz = plan_seeds(qw, a)
    x0 = tcp_pose(q_init, qw)[0, 3]
    xs = sorted(xs, key=lambda x: abs(x - x0))                         # the x plane nearest init first
    poses, found = [], []
    path = [np.array(q_init, float)]
    stops = [0]                     # path indices of init and of every reached pose: places a move may start from
    k = 0
    for x in xs:                    # one x plane at a time: neighbouring poses keep the arm on one IK branch
        for iz, z in enumerate(zs):
            row = ys[::-1] if (k + iz) % 2 == 0 else ys                  # back and forth; the first row starts on the init side (+y)
            for y in row:
                p = {"x": x, "y": y, "z": z, "o": None, "T": None, "n_ik": 0, "i": None, "why": None}
                poses.append(p)
                errs = []
                for io, (tilt, yaw) in enumerate(orients(a)):
                    T_t = target(x, y, z, tilt, yaw)
                    near = [c for _, c in sorted(found, key=lambda f: np.linalg.norm(f[0] - T_t[:3, 3]))[:3]]
                    lifts = [bank[i] for i in np.argsort(np.linalg.norm(bank_xyz - T_t[:3, 3], axis=1))[:3]] if len(bank) else []
                    cands, best = ik_pose(T_t, [path[-1]] + near + lifts + [np.asarray(q_init, float)] + rand, qw, a)
                    errs.append(best)
                    p["n_ik"] += len(cands)
                    found += [(T_t[:3, 3], c) for c in cands]
                    for c in sorted(cands, key=lambda c: np.abs(c - path[-1]).max()):
                        for j in stops[::-1][:a.back_stops]:       # here first; else by way of an earlier pose
                            seg, why = joint_move(path[j], c, qw, a)
                            if seg is not None and j != len(path) - 1:
                                back, _ = joint_move(path[-1], path[j], qw, a)    # straight to it, else back along the path
                                seg = (back if back is not None else path[j:len(path) - 1][::-1]) + seg
                            if seg is not None:
                                path += seg
                                stops.append(len(path) - 1)
                                p.update(i=len(path) - 1, o=io, T=T_t, why=None)
                                break
                            if p["why"] is None:
                                p["why"] = why
                        if p["i"] is not None:
                            break
                    if p["i"] is not None:
                        break
                if not p["n_ik"]:
                    p["why"] = f"no IK in any orientation ({min(errs) * 1000:.0f} mm off at best)"
        k += 1
    return poses, np.array(path)


def other_senders():
    out = subprocess.run(["pgrep", "-af", OTHER_SENDERS], capture_output=True, text=True).stdout.strip().splitlines()
    me = {str(os.getpid()), str(os.getppid())}
    return [ln for ln in out if ln.split()[0] not in me and "python" in ln.split()[1]   # a shell that started one is not a sender
            and "--sim" not in ln.split()[2:]]                                             # nor a simulated run (sends nothing)


def grid_table(poses, a):
    """Text: one block per x, rows z (high first), columns y. V reached + predicted visible, o reached + not visible,
    . IK but no joint-space way there, - no IK."""
    xs = sorted({p["x"] for p in poses})
    ys = sorted({p["y"] for p in poses})
    zs = sorted({p["z"] for p in poses}, reverse=True)
    by = {(p["x"], p["y"], p["z"]): p for p in poses}
    lines = [f"assumed: nothing under the grid down to z {a.z_min:+.2f} - 0.15 m (the basket moved away or under that); "
             f"hand_check --min-z {a.check_min_z:+.2f}",
             "V reached, predicted visible | o reached, not visible | . IK, no joint-space way | - no IK; the letter: hand orientation "
             + ", ".join(f"{'abcdefgh'[i]} tilt {t:g} yaw {w:+g}" for i, (t, w) in enumerate(orients(a)))]
    for x in xs:
        lines.append(f"x {x:+.2f}   y: " + " ".join(f"{y:+.2f}" for y in ys))
        for z in zs:
            cells = []
            for y in ys:
                p = by[(x, y, z)]
                pr = p.get("pred") or {}
                cells.append(f"  V{'abcdefgh'[p['o']]} " if p["i"] is not None and pr.get("visible") else f"  o{'abcdefgh'[p['o']]} "
                             if p["i"] is not None else "  .  " if p["n_ik"] else "  -  ")
            lines.append(f"  z {z:+.2f}      " + " ".join(cells))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-pose", default=str(POSES / "init.json"), help="the pose the sweep starts from and comes back to")
    ap.add_argument("--pre-path", default=str(POSES / "path_init.json"), help="make_path.py path from the arms down to --from-pose "
                    "(played first and backwards at the end); not played when the arm is already at --from-pose")
    ap.add_argument("--go", action="store_true", help="send to the real G1")
    ap.add_argument("--sim", action="store_true", help="simulated arm (s5_place/sim.py): sends nothing")
    ap.add_argument("--empty", action="store_true", help="nothing in the hand: no pause for the bag")
    ap.add_argument("--xs", default="0.30:0.45:0.05", help="TCP x, pelvis frame: lo:hi:step or a list [m] (x 0.50: no IK in the 4 "
                    "orientations below)")
    ap.add_argument("--ys", default="-0.05:0.25:0.05", help="TCP y, pelvis frame [m]")
    ap.add_argument("--zs", default="0.15:0.45:0.05", help="TCP z, pelvis frame [m]")
    ap.add_argument("--z-min", type=float, default=0.15, help="no pose under this TCP z, and no move dips 3 cm under it [m]")
    ap.add_argument("--orients", default="40/-30,45/-45,25/-30,45/0", help="hand orientations tried at each position, in order: "
                    "tilt/yaw [deg] (tilt of the approach from straight down, leaning toward yaw: 0 straight ahead, negative right; "
                    "the closing axis level). The planned lifts: tilt 25-50, yaw 0 to -45")
    ap.add_argument("--back-stops", type=int, default=12, help="a pose not reachable from the one before may be reached from one of "
                    "this many earlier poses (the arm first goes back along the path to it)")
    ap.add_argument("--plan-seeds", type=int, default=40, help="IK seeds also from the lifts of this many newest saved plans")
    ap.add_argument("--seeds", type=int, default=12, help="random IK seeds per pose and orientation, after the nearby solutions")
    ap.add_argument("--ik-tol", type=float, default=0.008, help="an IK this close to the pose counts [m]")
    ap.add_argument("--max-jump", type=float, default=1.2, help="no joint moves more than this from one pose to the next [rad]")
    ap.add_argument("--check-min-z", type=float, default=0.10, help="hand_check --min-z: points under this pelvis z are ignored [m] "
                    "(the planner passes basket rim + 0.04; the rims seen so far are 0.06-0.08)")
    ap.add_argument("--speed", type=float, default=0.3, help="max joint speed on the grid [rad/s]")
    ap.add_argument("--cart-speed", type=float, default=0.04, help="max TCP speed on the grid [m/s]")
    ap.add_argument("--path-speed", type=float, default=0.47, help="max joint speed on --pre-path and the move to --from-pose [rad/s]")
    ap.add_argument("--still", type=float, default=0.5, help="hold still this long before each frame [s]")
    ap.add_argument("--hang", type=float, default=0.15, help="--sim: the bag drawn hanging this far under the fingertips [m]")
    ap.add_argument("--start-tol", type=float, default=0.1, help="rad: --go starts only with the arm this close to the path's start")
    ap.add_argument("--end-tol", type=float, default=0.35, help="rad: --pre-path may end this far from --from-pose")
    ap.add_argument("--out", help="default: logs/check_sweep/<time>[_empty]")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    if a.go and a.sim:
        ap.error("--go or --sim, not both")
    if a.speed > 0.5 or a.path_speed > 0.6 or a.cart_speed > 0.08:
        ap.error("--speed <= 0.5, --path-speed <= 0.6, --cart-speed <= 0.08: this is a slow measuring run")
    mode = "go" if a.go else "sim" if a.sim else "dry run"
    out = Path(a.out) if a.out else TEAM / "logs" / "check_sweep" / (time.strftime("%Y%m%d-%H%M%S") + ("_empty" if a.empty else "") +
                                                                     ("" if a.go else "_" + mode.replace(" ", "")))
    print(f"mode: {mode}; out: {out}", flush=True)

    hp = json.load(open(a.from_pose))
    q_init = np.array(hp["q"], float)                     # 29
    pre = None
    if a.pre_path:
        d = json.load(open(a.pre_path))
        pre = np.array(d["path"], float)[:, 15:29]
        if d.get("arms", "left") == "left":
            pre[:, 7:] = np.nan
        gap = float(np.abs(pre[-1, :7] - q_init[15:22]).max())
        print(f"pre-path {a.pre_path}: {len(pre)} points, ends {gap:.3f} rad from {Path(a.from_pose).name} (tolerance {a.end_tol})")
        if gap > a.end_tol:
            sys.exit("the pre-path does not end at --from-pose")

    busy = other_senders()
    if busy:
        print("other senders running on the same topics:\n  " + "\n  ".join(busy))
        if a.go:
            sys.exit("refusing to send: stop them first (the page: Release; nothing else may send)")

    cam = None
    if a.go:
        from real.camera import Camera
        from real.arm_sdk import ArmSdkSender
        cam = Camera()
        s = ArmSdkSender(iface=a.iface, ramp_time=2.0, hand_side="left")
        if not s.wait_state(3.0):
            sys.exit("no rt/lowstate: is the G1 LAN up?")
        time.sleep(0.5)
        qw = np.array(s.measured_q([12, 13, 14]), float)   # the waist stays as it is
    else:
        qw = np.zeros(3)

    t = time.time()
    poses, path = plan_grid(q_init[15:22], qw, a)
    n_ok = sum(p["i"] is not None for p in poses)
    n_ik = sum(p["n_ik"] > 0 for p in poses)
    for p in poses:
        if p["i"] is None:
            continue
        v, _ = hv.view(path[p["i"]], qw, K_HEAD, min_z=a.check_min_z, shape=SHAPE)
        p["pred"] = {"in_image": v.get("in_image"), "column_cm": round(100 * (v["column_z"][1] - v["column_z"][0]), 1),
                     "visible": bool(v.get("visible")), "why": v.get("why")}
    tcps = np.array([tcp_pose(q, qw)[:3, 3] for q in path])
    min_dur = np.r_[0.0, np.linalg.norm(np.diff(tcps, axis=0), axis=1) / a.cart_speed]   # [k]: the TCP speed limit on the step into path[k]
    durs = [max(np.abs(path[k + 1] - path[k]).max() / a.speed, min_dur[k + 1], 0.02) for k in range(len(path) - 1)]
    n_vis = sum(1 for p in poses if p["i"] is not None and p["pred"]["visible"])
    print(f"grid: {len(poses)} poses; {n_ik} with an IK, {n_ok} reached; {n_vis} of those predicted visible "
          f"({time.time() - t:.1f} s to solve)")
    print(f"about {(2 * sum(durs) + n_ok * (a.still + 0.4)) / 60:.1f} min on the grid (there and back, {a.still} s still + about 0.4 s "
          f"to read at each pose)\n")
    print(grid_table(poses, a))
    if not a.go and not a.sim:
        print("\ndry run: nothing sent")
        return
    if n_ok == 0:
        sys.exit("no pose reached: nothing to do")

    # ------------------------------------------------------------ sending (--go or --sim)
    if a.sim:
        sys.path.insert(0, str(REAL / "s5_place"))
        os.environ.setdefault("MUJOCO_GL", "egl")   # the video is rendered off screen: must be set before mujoco loads
        from sim import SimSender, render
        q29 = q_init.copy(); q29[12:15] = 0.0
        if pre is not None:
            q29[15:29] = np.where(np.isnan(pre[0]), q29[15:29], pre[0])
        s = SimSender(q29, HAND_OPEN, state_file=str(REAL / "s5_place" / "out" / "sim_sweep_state.json"))
        s.wait_state(1.0)
    arm_now = s.measured_q(list(range(15, 29)))
    at_init = float(np.abs(arm_now[:7] - q_init[15:22]).max()) <= a.start_tol
    if not at_init:
        if pre is None:
            sys.exit(f"the left arm is {np.abs(arm_now[:7] - q_init[15:22]).max():.2f} rad from --from-pose and there is no --pre-path")
        gap = float(np.abs(arm_now[:7] - pre[0, :7]).max())
        if gap > a.start_tol:
            sys.exit(f"the left arm is {gap:.2f} rad from the start of --pre-path (tolerance {a.start_tol}): nothing sent")
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.txt").write_text(grid_table(poses, a) + "\n")
    right = q_init[22:29]
    hist = []                       # every 14-joint point commanded, in order: the way back
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(ln) for ln in iter(sys.stdin.readline, "")], daemon=True).start()
    state = {"h": s.measured_hand() if s.measured_hand() is not None else HAND_OPEN, "q": arm_now.copy()}

    class Back(Exception):
        pass

    def send(q14, h=None):
        if h is not None:
            state["h"] = h
        state["q"] = q14
        s.update(q14, state["h"])

    def move(q_to, speed, watch=True, record=True, min_t=0.02):
        q0 = state["q"].copy()
        q1 = np.where(np.isnan(q_to), q0, q_to)
        dur = max(float(np.abs(q1 - q0).max()) / speed, min_t)
        t0 = time.monotonic()
        while True:
            f = min(1.0, (time.monotonic() - t0) / dur)
            send(q0 + f * (q1 - q0))
            if f >= 1.0:
                break
            time.sleep(1.0 / HZ)
        if record:
            hist.append((q1.copy(), min_t))
        if watch and not lines.empty():
            lines.get()
            raise Back()

    def hold(sec, h=None):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            send(state["q"], h)
            time.sleep(1.0 / HZ)

    def wait_line(prompt):
        print(prompt, flush=True)
        while lines.empty():
            hold(0.1)
        lines.get()

    def fingers_still(timeout=4.0):
        """Holds until the measured Dex1-1 angle stops changing (or timeout). -> angle"""
        t0, last, t_last = time.monotonic(), None, time.monotonic()
        while time.monotonic() - t0 < timeout:
            hold(0.1)
            f = s.measured_hand()
            if f is None:
                continue
            if last is None or abs(f - last) > 0.02:
                last, t_last = f, time.monotonic()
            elif time.monotonic() - t_last > 0.5:
                break
        return s.measured_hand()

    from hand_check import check
    rows, i_hist_grid = [], None
    t_start = time.time()
    try:
        s.engage()
        while s.mode != "engaged":
            send(arm_now)
            time.sleep(1.0 / HZ)
        print("engaged" + ("" if at_init else "; along --pre-path to init"), flush=True)
        if not at_init:
            for p in pre:
                move(p, a.path_speed, watch=False)
        move(np.r_[q_init[15:22], right], a.path_speed, watch=False)
        i_hist_grid = len(hist)
        hold(0.5, HAND_OPEN)
        fingers_still()
        if a.sim and not a.empty:
            tip = hv.gripper_base(q_left=q_init[15:22], qw=qw)
            c = tip[:3, 3] + hv.TIP_X * tip[:3, 0] - [0, 0, a.hang / 2]
            s.set_item(np.r_[c, 0.12, 0.05, a.hang], "chips")
        if not a.empty and not a.sim:
            wait_line("at init, gripper open: put the chips bag between the fingers, then press Enter (Ctrl-C: release here)")
        hold(0.2, HAND_CLOSED)
        f_close = fingers_still()
        print(f"gripper closed: finger {f_close:.2f} rad" if f_close is not None else "gripper closed: no finger state", flush=True)
        print("on the grid (an empty line: back the same way; Ctrl-C: release here)", flush=True)
        k_prev = 0
        for p in poses:
            if p["i"] is None:
                continue
            for k in range(k_prev + 1, p["i"] + 1):
                move(np.r_[path[k], right], a.speed, min_t=min_dur[k])
            k_prev = p["i"]
            hold(a.still)
            q29 = s.measured_q(list(range(29)))
            fing = s.measured_hand()
            name = f"{p['x']:+.2f}_{p['y']:+.2f}_{p['z']:+.2f}"
            row = {"x": p["x"], "y": p["y"], "z": p["z"], "tilt_yaw": orients(a)[p["o"]], "pred": p.get("pred"), "finger": None if fing is None else round(float(fing), 3),
                   "q": np.round(q29, 4).tolist()}
            if cam is not None:
                rgb, depth, K, _ = cam.read()
                np.savez(out / f"{name}.npz", rgb=rgb, depth=depth, K=K, q=q29)
                r = check(depth, K, q29, min_z=a.check_min_z, rgb=rgb, save=out / f"{name}.png")
                row.update(visible=r.get("visible"), held=r.get("held"), n=r.get("n"), in_image=r.get("in_image"),
                           column_cm=round(100 * (r["column_z"][1] - r["column_z"][0]), 1) if r.get("column_z") else None,
                           why=r.get("why"), png=f"{name}.png" if (out / f"{name}.png").exists() else None)
            else:   # --sim: no camera, the FK prediction only
                v, _ = hv.view(q29[15:22], q29[12:15], K_HEAD, min_z=a.check_min_z, shape=SHAPE)
                row.update(visible=bool(v.get("visible")), held=None, n=None, in_image=v.get("in_image"),
                           column_cm=round(100 * (v["column_z"][1] - v["column_z"][0]), 1), why=v.get("why"), png=None)
            rows.append(row)
            with open(out / "poses.jsonl", "a") as fo:
                fo.write(json.dumps(row) + "\n")
            print(f"  x{p['x']:+.2f} y{p['y']:+.2f} z{p['z']:+.2f}: visible {row['visible']}, held {row['held']}, n {row['n']}, "
                  f"in image {row['in_image']}, column {row['column_cm']} cm, finger {row['finger']}" + (f" ({row['why']})" if row["why"] else ""),
                  flush=True)
        raise Back()
    except Back:
        try:
            print("going back the same way", flush=True)
            back = hist[i_hist_grid:][::-1]
            for k, (q, _) in enumerate(back):   # each step back takes the time of the step it undoes
                move(q, a.speed, watch=False, record=False, min_t=back[k - 1][1] if k else 0.02)
            if not a.empty and not a.sim:
                wait_line("at init: hold the bag and press Enter: the gripper opens")
            hold(0.2, HAND_OPEN)
            fingers_still()
            for q, _ in hist[:i_hist_grid][::-1]:
                move(q, a.path_speed, watch=False, record=False)
            if not at_init:
                move(arm_now, a.path_speed, watch=False, record=False)
            print("back at the start", flush=True)
        except KeyboardInterrupt:
            pass
    except KeyboardInterrupt:
        pass
    finally:
        s.release()
        while s.busy():
            s.update(state["q"])
            time.sleep(1.0 / HZ)
        print("released (weight 0)", flush=True)
    print(f"{len(rows)} poses in {time.time() - t_start:.0f} s")
    if not rows:
        return
    summarize(rows, poses, out, a)
    if a.sim:
        tr = out / "sim_trace.npz"
        if s.save_trace(0, tr, []):
            render(tr, out / "sim_sweep.mp4", speed=6.0)
            print(f"sim video: {out / 'sim_sweep.mp4'}")


def summarize(rows, poses, out, a):
    """table.md (every pose) and one contact sheet per x (rows z, columns y)."""
    by = {(r["x"], r["y"], r["z"]): r for r in rows}
    md = [f"assumed: nothing under the grid down to z {a.z_min:+.2f} - 0.15 m; hand_check --min-z {a.check_min_z:+.2f}", "",
          "| x | y | z | visible | held | n | column cm | in image | finger rad | predicted visible | why |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in poses:
        r = by.get((p["x"], p["y"], p["z"]))
        if r is None:
            md.append(f"| {p['x']:+.2f} | {p['y']:+.2f} | {p['z']:+.2f} | (skipped) | | | | | | | {p['why'] or ''} |")
        else:
            md.append(f"| {p['x']:+.2f} | {p['y']:+.2f} | {p['z']:+.2f} | {r['visible']} | {r['held']} | {r['n']} | {r['column_cm']} | "
                      f"{r['in_image']} | {r['finger']} | {(r.get('pred') or {}).get('visible')} | {r['why'] or ''} |")
    vis = [r for r in rows if r["visible"]]
    md += ["", f"visible at {len(vis)} of {len(rows)} poses visited"]
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-1:]))
    try:
        import cv2
        ys = sorted({p["y"] for p in poses})
        zs = sorted({p["z"] for p in poses}, reverse=True)
        cw, ch = 192, 144
        for x in sorted({p["x"] for p in poses}):
            sheet = np.full((len(zs) * ch + 24, len(ys) * cw + 70, 3), 40, np.uint8)
            for c, y in enumerate(ys):
                cv2.putText(sheet, f"y {y:+.2f}", (70 + c * cw + 60, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            for r_, z in enumerate(zs):
                y0 = 24 + r_ * ch
                cv2.putText(sheet, f"z{z:+.2f}", (4, y0 + ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                for c, y in enumerate(ys):
                    x0, r = 70 + c * cw, by.get((x, y, z))
                    name = f"{x:+.2f}_{y:+.2f}_{z:+.2f}"
                    if r and r.get("png") and (out / r["png"]).exists():
                        sheet[y0:y0 + ch, x0:x0 + cw] = cv2.resize(cv2.imread(str(out / r["png"])), (cw, ch))
                    elif r and (out / f"{name}.npz").exists():
                        rgb = np.load(out / f"{name}.npz")["rgb"]
                        sheet[y0:y0 + ch, x0:x0 + cw] = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (cw, ch))
                    txt = "skipped" if r is None else f"vis {r['visible']} n {r['n']}"
                    col = (0, 200, 0) if r and r["visible"] else (0, 0, 220)
                    cv2.rectangle(sheet, (x0, y0), (x0 + cw - 1, y0 + ch - 1), col, 2)
                    cv2.putText(sheet, txt, (x0 + 4, y0 + ch - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            cv2.imwrite(str(out / f"contact_x{x:+.2f}.png"), sheet)
        print(f"contact sheets: {out}/contact_x*.png")
    except Exception as e:   # the table and the poses are already written
        print(f"contact sheet not written: {e!r}")


if __name__ == "__main__":
    main()
