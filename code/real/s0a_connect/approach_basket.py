"""Walk the G1 up to the basket in small steps, looking at the basket markers with the head camera
(ID 1 on the far wall of the basket, ID 2 on the near wall; both 50 mm and move with the basket), and stop when the basket is in reach. Only the marker position is used (its R and yaw are ambiguous).

  python code/real/s0a_connect/approach_basket.py                       # dry run: reads the camera, sends nothing
  python code/real/s0a_connect/approach_basket.py --frames ~/basket_cal/cal_111940.npz,...   # saved frames only: the table
  python code/real/s0a_connect/approach_basket.py --go                  # walks: FSM 501, gantry, a person at the e-stop

Each round: 3 frames -> the median ID 1 xyz in the pelvis frame (real.s2b_find_boxes.marker_pose.basket_pose, all_ids);
in a frame without ID 1, ID 2 + ID2_TO_ID1 stands for it. The error to --target (default 0.55, 0.0: ID 1 0.55 m ahead,
centered; the hand reached with ID 1 at 0.519..0.591 m); within --tol
(2 cm) it ends; else it walks GAIN (70 %) of the error, at most STEP_FAR (0.30 m) per round while the error is over
FAR_ERR (0.25 m), else at most STEP_MAX (0.15 m), at --speed (0.10 m/s at most),
forward/back and sideways at once (Unitree's gait, LocoClient.SetVelocity), stops, waits --settle, and looks again.
At most --rounds rounds (6; up to ROUNDS_MAX). Never forward once the marker is nearer than NEAR_MIN, nor so that it would come nearer; at most
BACK_MAX back in all. The arms and the waist are held where they are over rt/arm_sdk the whole time (as check_walk.py).
--go refuses while the page (8070) runs a task (other than --page-task, the task whose Approach stage runs this), or while another program sends on rt/arm_sdk.
"""
import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import walk as real_walk
from real.s2b_find_boxes.marker_pose import MarkerPoser, basket_pose

PERIOD = 0.02                 # arm hold period [s]
GAIN = 0.7                    # walk this share of the error each round
STEP_MAX = 0.15               # at most this far per round, near [m]
STEP_FAR, FAR_ERR = 0.30, 0.25   # while the error is over FAR_ERR, at most STEP_FAR per round (the farthest basket: ID 1 at 1.20 m) [m]
ROUNDS_MAX = 8
SPEED_MAX = 0.30              # [m/s]
NEAR_MIN = 0.45               # ID 1 nearer than this: no step forward [m]
BACK_MAX = 0.10               # at most this far back in all [m]
REACH = (0.50, 0.59)          # ID 1 x at which the hand reaches the basket (measured 0.519 and 0.591 reach, 0.669 not; ~/basket_cal2) [m]
ACCEPT_X, ACCEPT_DY = 0.62, 0.15   # ID 1 at x <= ACCEPT_X: no more walking (no sideways steps near the basket: #56, #60);
                                   # |y| <= ACCEPT_DY: done (the plan decides), else stop (too far sideways) [m]
CLOSE = 0.08                  # the error to --target (forward and sideways together) under this: done (smaller steps hardly walk) [m]
STEP_MIN = 0.10               # a step is at least this (never more than the error itself): steps under 0.10 m hardly walk [m]
TURN_SPEED = 0.30             # in-place turns and the yaw hold while stepping, at most [rad/s]
YAW_HOLD_K = 1.0              # yaw hold while stepping: vyaw = K * (start yaw - IMU yaw) [1/s]
YAW_BACK = np.radians(2.0)    # after a step the IMU yaw is off the start by more than this: turn back on the spot
ALIGN_TOL = np.radians(5.0)   # the basket's direction (ID 2 -> ID 1, or a marker face) off by more than this: turn to it
ALIGN_MAX = np.radians(30.0)  # one alignment turn at most
ALIGN_SPREAD = np.radians(4.0)   # the 3 frames' basket directions spread more than this: not trusted, no turn
ALIGN_TRIES = 2               # turn, look again: at most this many turns at the start and at the end
ID_FAR, ID_NEAR = 1, 2        # basket markers: far wall, near wall
ID2_TO_ID1 = np.array([0.30, 0.0, 0.0])   # ID 1 = ID 2 + this, in the pelvis frame (measured: 0.30 m apart front-back) [m]
X_SANE, Y_SANE = (0.3, 1.6), 0.4   # a marker outside this is not trusted: stop [m]
N_FRAMES = 3
SENDERS = r"python[0-9.]* (-u )?(\S*/)?(web_teleop|goto_pose|exec_pick|hand|sweep_check_pose|check_walk)\.py( |$)|teleop_hand_and_arm"
PAGE = "http://127.0.0.1:8070/api/task"


def plan_step(xy, target, backed, gain=GAIN):
    """xy: marker (x fwd, y left) in the pelvis frame. -> (dx, dy, why): the walk this round [m] (+x forward, +y left),
    after the limits, and what limited it ("" if nothing)."""
    ex, ey = xy[0] - target[0], xy[1] - target[1]   # marker farther than target -> walk forward; left -> walk left
    dx, dy = gain * ex, gain * ey
    why = []
    n, e = np.hypot(dx, dy), np.hypot(ex, ey)
    if 0 < n < STEP_MIN:   # GAIN of a small error: raised to STEP_MIN, at most the error itself
        k = min(STEP_MIN, e) / n
        dx, dy = dx * k, dy * k
        why.append(f"raised to {min(STEP_MIN, e):.2f} m")
    n, cap = np.hypot(dx, dy), STEP_FAR if e > FAR_ERR else STEP_MAX
    if n > cap:
        dx, dy = dx * cap / n, dy * cap / n
        why.append(f"capped to {cap} m")
    if dx > 0 and xy[0] < NEAR_MIN:
        dx = 0.0
        why.append(f"marker nearer than {NEAR_MIN} m: no forward")
    elif dx > 0 and xy[0] - dx < NEAR_MIN:
        dx = max(0.0, xy[0] - NEAR_MIN)
        why.append(f"forward cut to keep the marker at {NEAR_MIN} m")
    if dx < 0 and backed - dx > BACK_MAX:
        dx = -max(0.0, BACK_MAX - backed)
        why.append(f"back cut ({BACK_MAX} m in all)")
    return dx, dy, "; ".join(why)


def far_marker(found):
    """found: basket_pose(..., all_ids=True) ({id: dict} or None). -> (ID 1 xyz, "id1" | "id2+0.30" | None)."""
    if not found:
        return None, None
    if ID_FAR in found:
        return np.array(found[ID_FAR]["xyz"]), "id1"
    if ID_NEAR in found:
        return np.array(found[ID_NEAR]["xyz"]) + ID2_TO_ID1, "id2+0.30"
    return None, None


def median_xyz(views):
    """views: [(xyz or None, source)] -> (median xyz or None, frames seen, sources)."""
    seen = [v for v, _ in views if v is not None]
    src = sorted({s for _, s in views if s})
    return (np.median(np.array(seen), axis=0), len(seen), src) if seen else (None, 0, src)


def sane(xyz):
    return X_SANE[0] < xyz[0] < X_SANE[1] and abs(xyz[1]) < Y_SANE


def in_reach(x):
    return REACH[0] <= x <= REACH[1]


def good_enough(xy, target, tol):
    """No more walking: within --tol, or the error under CLOSE, or ID 1 at x <= ACCEPT_X and |y| <= ACCEPT_DY."""
    e = np.hypot(xy[0] - target[0], xy[1] - target[1])
    return e <= max(tol, CLOSE) or (xy[0] <= ACCEPT_X and abs(xy[1]) <= ACCEPT_DY)


def too_far_sideways(xy):
    """ID 1 near (x <= ACCEPT_X) but more than ACCEPT_DY sideways: stop (no sideways steps near the basket)."""
    return xy[0] <= ACCEPT_X and abs(xy[1]) > ACCEPT_DY


def wrap(a):
    return float(np.angle(np.exp(1j * a)))


def basket_dir(found):
    """The basket's direction in the pelvis frame [rad] (0: straight ahead; + to the left): the line ID 2 -> ID 1 when
    both are seen, else the seen marker's face normal (the face looks back at the robot: normal yaw - 180 deg).
    -> (rad, "line" | "face ID n") or (None, None)."""
    if not found:
        return None, None
    if ID_FAR in found and ID_NEAR in found:
        a, b = np.array(found[ID_FAR]["xyz"]), np.array(found[ID_NEAR]["xyz"])
        return float(np.arctan2(a[1] - b[1], a[0] - b[0])), "line"
    for i in (ID_FAR, ID_NEAR):
        if i in found:
            return wrap(found[i]["yaw"] - np.pi), f"face ID {i}"
    return None, None


def median_dir(dirs):
    """dirs: [(rad or None, source)] -> (median rad or None, spread rad, sources)."""
    v = [d for d, _ in dirs if d is not None]
    if not v:
        return None, None, []
    return float(np.median(v)), float(np.ptp(v)), sorted({s for d, s in dirs if d is not None})


def frames_table(paths, target, tol):
    """Saved frames: what the first round would walk, and where the marker would be after it (if the gait walked it
    exactly), then the ideal rounds to within tol."""
    poser = MarkerPoser()
    print(f"target {target[0]:.3f}, {target[1]:+.3f} m; reach x {REACH[0]}..{REACH[1]} m; gain {GAIN}, step <= {STEP_FAR} m "
          f"while the error > {FAR_ERR} m, else <= {STEP_MAX} m")
    print(f"{'frame':<16}{'x':>7}{'y':>8}{'walk dx':>9}{'dy':>8}{'-> x':>8}{'y':>8}  reach  rounds(ideal)  limit")
    for p in paths:
        o = np.load(p)
        found = basket_pose(o["rgb"], o["K"], o["depth"], o["q"], poser, all_ids=True)
        xyz, src = far_marker(found)
        name = Path(p).stem
        seen = ", ".join(f"ID{i} {v['xyz'][0]:.3f},{v['xyz'][1]:+.3f}" for i, v in sorted((found or {}).items()))
        if xyz is None:
            print(f"{name:<16}  no basket marker seen: would stop")
            continue
        x, y = xyz[:2]
        print(f"{name:<16}  seen: {seen}  -> ID 1 from {src}")
        if np.hypot(x - target[0], y - target[1]) <= tol:
            print(f"{name:<16}{x:7.3f}{y:+8.3f}{0:+9.3f}{0:+8.3f}{x:8.3f}{y:+8.3f}  {'yes' if in_reach(x) else 'NO ':<5}  0              within tol")
            continue
        dx, dy, why = plan_step((x, y), target, 0.0)
        nx, ny = x - dx, y - dy
        # ideal rounds: the gait walks exactly what is asked
        cx, cy, backed, r = x, y, 0.0, 0
        while np.hypot(cx - target[0], cy - target[1]) > tol and r < 20:
            sx, sy, _ = plan_step((cx, cy), target, backed)
            if abs(sx) < 1e-4 and abs(sy) < 1e-4:
                break
            backed += max(0.0, -sx)
            cx, cy, r = cx - sx, cy - sy, r + 1
        print(f"{name:<16}{x:7.3f}{y:+8.3f}{dx:+9.3f}{dy:+8.3f}{nx:8.3f}{ny:+8.3f}  {'yes' if in_reach(nx) else 'NO ':<5}  "
              f"{r:<13}  {why}")


def page_busy(own=None):
    """The page's task state, if it is running one other than task `own` (else None). Unreachable page: None."""
    import json
    import urllib.request
    req = urllib.request.Request(PAGE, headers={"Origin": "http://127.0.0.1:8070", "Referer": "http://127.0.0.1:8070/"})
    try:
        t = json.load(urllib.request.urlopen(req, timeout=2))
    except Exception:
        return None
    return f"task {t.get('id')} {t.get('state')} (stage {t.get('stage')})" if t.get("state") == "running" and str(t.get("id")) != str(own) else None


def walk_xy(loco, dx, dy, speed, tick, imu_yaw=None, yaw0=None):
    """Walk dx forward and dy left [m] at once, the larger at speed, both ending together (by time: open loop).
    With imu_yaw and yaw0: the yaw is held at yaw0 (vyaw = YAW_HOLD_K * error, at most TURN_SPEED).
    StopMove() is always sent at the end."""
    T = max(abs(dx), abs(dy)) / speed
    vx, vy = dx / T, dy / T
    t0, t_cmd = time.monotonic(), None
    try:
        while (t := time.monotonic() - t0) < T:
            if t_cmd is None or t - t_cmd >= real_walk.CMD_EVERY:
                y = imu_yaw() if (imu_yaw is not None and yaw0 is not None) else None
                vyaw = 0.0 if y is None else float(np.clip(YAW_HOLD_K * wrap(yaw0 - y), -TURN_SPEED, TURN_SPEED))
                code = loco.SetVelocity(vx, vy, vyaw, real_walk.CMD_LASTS)
                t_cmd = t
                if code != 0:
                    raise real_walk.Refused(f"the walking service refused the step (code {code})")
            tick()
    finally:
        loco.StopMove()
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="really walk")
    ap.add_argument("--frames", help="comma-separated saved frames (rgb, depth, K, q): print the table, send nothing")
    ap.add_argument("--target", default="0.55,0.0", help="ID 1 x,y in the pelvis frame to stop at [m]")
    ap.add_argument("--tol", type=float, default=0.02, help="done within this [m]")
    ap.add_argument("--speed", type=float, default=0.20, help=f"[m/s], at most {SPEED_MAX}")
    ap.add_argument("--rounds", type=int, default=6, help=f"at most {ROUNDS_MAX}")
    ap.add_argument("--settle", type=float, default=1.0, help="stand still this long after each step [s]")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--page-task", help="the page's task that runs this (its Approach stage): not counted as busy")
    a = ap.parse_args()
    target = tuple(float(v) for v in a.target.split(","))
    if len(target) != 2 or not in_reach(target[0]):
        sys.exit(f"--target x,y with x in the measured reach {REACH[0]}..{REACH[1]} m")
    if not 0 < a.speed <= SPEED_MAX or not 1 <= a.rounds <= ROUNDS_MAX:
        sys.exit(f"--speed 0..{SPEED_MAX} m/s, --rounds 1..{ROUNDS_MAX}")

    if a.frames:
        frames_table([str(Path(p).expanduser()) for p in a.frames.split(",")], target, a.tol)
        return

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from real.camera import Camera

    s = None
    if a.go:
        why = page_busy(a.page_task)
        if why:
            sys.exit(f"the page is running {why}: nothing sent")
        busy = subprocess.run(["pgrep", "-af", SENDERS], capture_output=True, text=True).stdout.strip()
        busy = "\n".join(ln for ln in busy.splitlines() if " --sim" not in ln and (" --go" in ln or "teleop" in ln or "goto_pose" in ln or " hand.py" in ln))
        if busy:
            sys.exit("other senders are running on rt/arm_sdk; stop them first:\n  " + busy.replace("\n", "\n  "))
        from real.arm_sdk import ArmSdkSender
        s = ArmSdkSender(iface=a.iface, ramp_time=2.0, hand_side="left")
        if not s.wait_state(3.0):
            sys.exit("no rt/lowstate")
        q_now = lambda: s.measured_q(range(29))

        def imu_yaw():
            msg = s._state_msg
            return None if msg is None else float(msg.imu_state.rpy[2])
    else:
        try:
            ChannelFactoryInitialize(0, a.iface)
        except Exception:
            sys.exit(f"cannot open {a.iface}. Is the LAN cable to the G1 plugged in?")
        state = []
        sub = ChannelSubscriber("rt/lowstate", LowState_)
        sub.Init(lambda m: state.append(m) or (len(state) > 50 and state.pop(0)), 10)
        t0 = time.monotonic()
        while not state and time.monotonic() - t0 < 3:
            time.sleep(0.01)
        if not state:
            sys.exit("no rt/lowstate")
        q_now = lambda: np.array([state[-1].motor_state[i].q for i in range(29)])
        imu_yaw = lambda: float(state[-1].imu_state.rpy[2]) if state else None

    try:
        loco = real_walk.connect()
        print(f"walking service answers (fsm id {loco.fsm_id})")
        why = real_walk.not_walking(loco)
    except RuntimeError as e:
        loco, why = None, str(e)
    if why:
        print(why)
        if a.go:
            sys.exit("nothing sent")
    cam, poser = Camera(), MarkerPoser()

    LAST_DIR = {}

    def look():
        """-> median ID 1 xyz (as before); the basket direction of the same frames goes to LAST_DIR."""
        views, dirs = [], []
        for _ in range(N_FRAMES):
            rgb, depth, K, _ = cam.read()
            found = basket_pose(rgb, K, depth, q_now(), poser, all_ids=True)
            views.append(far_marker(found))
            dirs.append(basket_dir(found))
        LAST_DIR.update(zip(("dir", "spread", "src"), median_dir(dirs)))
        return median_xyz(views)

    def dir_text():
        d = LAST_DIR.get("dir")
        if d is None:
            return "basket direction: not seen"
        return (f"basket direction {np.degrees(d):+.1f} deg (spread {np.degrees(LAST_DIR['spread']):.1f} deg, "
                f"{'+'.join(LAST_DIR['src'])})")

    def turn_amount():
        """The alignment turn for the last look [rad] (0: none), and why."""
        d, sp = LAST_DIR.get("dir"), LAST_DIR.get("spread")
        if d is None:
            return 0.0, "direction not seen: no turn"
        if sp > ALIGN_SPREAD:
            return 0.0, f"spread {np.degrees(sp):.1f} deg > {np.degrees(ALIGN_SPREAD):.0f}: no turn"
        if abs(d) <= ALIGN_TOL:
            return 0.0, f"within {np.degrees(ALIGN_TOL):.0f} deg: no turn"
        t = float(np.clip(d, -ALIGN_MAX, ALIGN_MAX))
        return t, f"turn {np.degrees(t):+.1f} deg" + (f" (capped to {np.degrees(ALIGN_MAX):.0f})" if abs(d) > ALIGN_MAX else "")

    if not a.go:
        xyz, n, src = look()
        if xyz is None:
            print(f"no basket marker seen in {N_FRAMES} frames: would stop")
        else:
            x, y = xyz[:2]
            print(f"marker at x {x:.3f}, y {y:+.3f}, z {xyz[2]:+.3f} m (median of {n}/{N_FRAMES}, from {'+'.join(src)}); "
                  f"error {x - target[0]:+.3f}, {y - target[1]:+.3f} m; {'in' if in_reach(x) else 'out of'} reach")
            yw = imu_yaw()
            print(f"{dir_text()}; align: would {turn_amount()[1]}; IMU yaw {'?' if yw is None else f'{np.degrees(yw):+.1f}'} deg")
            if not sane(xyz):
                print("outside the trusted range: would stop")
            elif good_enough((x, y), target, a.tol):
                print(f"close enough (error under {CLOSE} m, or x <= {ACCEPT_X} and |y| <= {ACCEPT_DY} m): would not walk")
            elif too_far_sideways((x, y)):
                print(f"near (x <= {ACCEPT_X}) but |y| > {ACCEPT_DY} m: would stop (no sideways steps near the basket)")
            else:
                dx, dy, lim = plan_step((x, y), target, 0.0)
                print(f"first step would be: {dx:+.3f} m forward, {dy:+.3f} m left at {a.speed:g} m/s "
                      f"({max(abs(dx), abs(dy)) / a.speed:.1f} s){'; ' + lim if lim else ''}")
        print("nothing sent (add --go to walk)")
        return

    # --go: hold the arms and the waist where they are, from a thread, the whole time
    from real.arm_sdk import ARM_IDS
    arm = s.measured_q(ARM_IDS)
    stop = threading.Event()

    def hold():
        while not stop.is_set():
            s.update(arm)
            time.sleep(PERIOD)
    holder = threading.Thread(target=hold, daemon=True)
    backed, walked = 0.0, np.zeros(2)
    try:
        s.engage()
        holder.start()
        while not s.arm_may_move():
            time.sleep(PERIOD)
        print("arms and waist held")
        tick = lambda: time.sleep(PERIOD)

        def align(when):
            """Turn on the spot to the basket's direction (ALIGN_TRIES turns at most, looking again after each)."""
            turned = 0.0
            for _ in range(ALIGN_TRIES):
                look()
                t, why = turn_amount()
                print(f"align {when}: {dir_text()}: {why}", flush=True)
                if t == 0.0:
                    break
                turned += real_walk.move(loco, "turn", t, TURN_SPEED, tick, imu_yaw)
            print(f"align {when}: turned {np.degrees(turned):+.1f} deg in all", flush=True)
            return turned

        align("start")
        yaw0 = imu_yaw()   # held from here: each step holds it, and a drift over YAW_BACK is turned back
        for r in range(1, a.rounds + 1):
            xyz, n, src = look()
            yw = imu_yaw()
            yerr = None if (yw is None or yaw0 is None) else wrap(yw - yaw0)
            print(f"round {r}: IMU yaw {'?' if yerr is None else f'{np.degrees(yerr):+.1f}'} deg from the start; {dir_text()}")
            if xyz is None:
                print(f"round {r}: no basket marker seen in {N_FRAMES} frames: stop")
                break
            x, y = xyz[:2]
            print(f"round {r}: marker x {x:.3f}, y {y:+.3f} m ({n}/{N_FRAMES}, {'+'.join(src)}); error {x - target[0]:+.3f}, {y - target[1]:+.3f}")
            if not sane(xyz):
                print("  outside the trusted range: stop")
                break
            if good_enough((x, y), target, a.tol):
                print(f"  close enough (error under {CLOSE} m, or x <= {ACCEPT_X} and |y| <= {ACCEPT_DY} m): done")
                break
            if too_far_sideways((x, y)):
                print(f"  near (x <= {ACCEPT_X}) but |y| > {ACCEPT_DY} m: stop (no sideways steps near the basket)")
                break
            dx, dy, lim = plan_step((x, y), target, backed)
            if max(abs(dx), abs(dy)) < 0.005:
                print(f"  nothing left to walk within the limits ({lim}): stop")
                break
            print(f"  walk {dx:+.3f} m forward, {dy:+.3f} m left{'  (' + lim + ')' if lim else ''}", flush=True)
            walk_xy(loco, dx, dy, a.speed, tick, imu_yaw, yaw0)
            backed += max(0.0, -dx)
            walked += (dx, dy)
            time.sleep(a.settle)
            yw = imu_yaw()
            if yw is not None and yaw0 is not None and abs(wrap(yw - yaw0)) > YAW_BACK:
                print(f"  IMU yaw {np.degrees(wrap(yw - yaw0)):+.1f} deg off the start: turning back", flush=True)
                real_walk.move(loco, "turn", wrap(yaw0 - yw), TURN_SPEED, tick, imu_yaw)
                time.sleep(a.settle)
        else:
            xyz, n, _ = look()
            print(f"after {a.rounds} rounds: marker {'not seen' if xyz is None else f'x {xyz[0]:.3f}, y {xyz[1]:+.3f} m'}")
        print(f"walked in all (commanded): {walked[0]:+.3f} m forward, {walked[1]:+.3f} m left")
        if align("end") != 0.0:   # the marker moves with the turn: where it is now (for the plan's reach check)
            xyz, n, _ = look()
            if xyz is not None:
                print(f"aligned: marker x {xyz[0]:.3f}, y {xyz[1]:+.3f} m")
    except real_walk.Refused as e:
        print(f"{e}: the robot stands where it is")
    except KeyboardInterrupt:
        print("Ctrl-C: the gait is stopped")
    finally:
        if loco is not None:
            loco.StopMove()
        s.release()
        while s.busy():
            time.sleep(PERIOD)
        stop.set()
        print("arms given back (weight 0)")


if __name__ == "__main__":
    main()
