"""Play a planned pick (out/ikplan_<item>.npz or plan_<item>.npz) on the G1's LEFT arm over rt/arm_sdk.
Sends NOTHING unless --go is given. Default: print the plan and check it.

  python exec_pick.py out/ikplan_chips.npz            # dry run: steps, durations, joint jumps, checks
  python exec_pick.py out/ikplan_chips.npz --go       # sends: only with the operator's go-ahead

Sequence (as s0b_teleop/poses/goto_pose.py, same ArmSdkSender): weight 0 -> 1 holding the current arm; [--pre-path to init];
current -> plan start (joint line at --speed); open the Dex1-1; approach; reach; close; hold --close-s; lift; hold.
Release = Enter on stdin while holding: "opening" (the gripper opens at the lifted pose, the item drops back into the basket;
--keep-closed carries it back instead), "returning to init" (the plan's retreat: over the basket),
then "returning the same way" (--pre-path backwards, to where the arm was before), then weight 1 -> 0.
Stop = Ctrl-C / SIGINT at any time: weight 1 -> 0 at once, where the arm is.

--wait-plan (no plan file; needs --pre-path): ONE process goes to init, holds there and takes the plan later, so the
head frame and the plan can be made with the arm already at init (moving the arm shifts the feet):
  python exec_pick.py --pre-path saved/path_init.json --hold-pose saved/init.json --wait-plan --go
  prints "at init; waiting for plan", then reads lines on stdin while holding:
    plan <ikplan npz> [<attempt folder>]   checks it (limits, speed, waist, distance from the held pose); on failure prints
                                           "plan refused: <why>" and keeps holding; else prints "plan accepted: <npz>" and
                                           plays plan start -> open -> approach -> reach -> close -> lift -> holding
    (empty line)                           at init: "returning the same way" -> weight 0.  While holding the item:
                                           "opening" -> "returning to init" -> "returning the same way" -> weight 0
  SIGINT: weight -> 0 at once, at any stage.
The right arm and the waist stay where they are at engage (ArmSdkSender holds the waist; a waist lean is not sent).

--cycle grasp check: after the lift the arm goes to the plan's check pose (its carry path: the top of the lift -> the check
pose, over the basket) and holds still --check-settle s; hand_check (and the Dex1-1 angle for --finger-items) decides. Empty:
open there, back to init, "task: retry". Held: the arm keeps the check pose until the place. The waist turns with it and the
head camera turns with the torso, so the hand stays at the same place in the image: during the turn (and a --carry-walk)
hand_check runs again every --carry-check-every s ("carry check <n>: held|empty|unknown"). --carry-empties empties in a
row (an unknown is passed over, a held starts the count again) stop the turn: back the same way to the check pose, open,
back to init, "task: failed dropped while carrying". At the box: the check pose -> over the box -> down, open; no check there.

--carry-walk BACK,TURN (with --cycle): carry after a passed check at the check pose is: a step BACK m backwards and a turn of the whole robot by TURN deg (negative = right) with Unitree's gait (LocoClient), the arm,
waist and gripper held. The waist does not turn in carry and nothing is placed: the arm holds there ("holding"), prints
"task: carried <item>" and waits. Release (an empty line) then walks back, goes back over the basket, opens there, goes
back to init and ends as a Release at init (the init path backwards, weight 0). Stop walks back too, then holds at init.
A finger-checked item whose fingers closed below --finger-empty-below during the walk walks back and ends in a retry;
--carry-empties empties in a row stop the walk, walk back and end in "task: failed dropped while carrying".
The walking service must answer at the start, else nothing is sent. --sim: the walk is printed and timed, nothing moves.

--sim: the same flow on a simulated robot (sim.py): nothing is sent (no DDS, no rt/arm_sdk, no Dex1). It starts at the
first point of --pre-path (default sim_path_init.json: from the arms down; --hold-pose defaults to the saved init pose),
waist 0, and follows the commands at the real timing. Release (an empty line, or the first Ctrl-C, at any stage) plays
the way back instead of dropping the weight: open the gripper if it is closed, the task's own motion backwards to init,
--pre-path backwards to its start, then "released (weight 0)". A second Ctrl-C ends at once. The grasp check always says held. A refused plan also prints "task: failed plan refused: <why>". The simulated
joints go to --sim-state (sim.py says the format) and to live.json; after each task a MuJoCo video is rendered and
"sim video: <mp4>" is printed when it is written.
"""
import argparse, collections, json, queue, shlex, sys, threading, time, subprocess
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import walk as real_walk   # --carry-walk: the step and the turn (LocoClient)
LEFT = slice(0, 7)
HAND_OPEN, HAND_CLOSED = 5.0, 0.0   # Dex1-1 rad: 0 closed, 5.4 open (arm_sdk.py)
HAND_MAX = 5.4                      # the Dex1-1 open limit: the release over the box
# waist turns, as s0a_connect/turn_waist.py: the yaw stays within WAIST_MAX_DEG of where it was at init and within YAW_LIMIT,
# at most WAIST_MAX_SPEED, and the target waits while the measured yaw is more than WAIST_LAG_DEG behind it
WAIST_MAX_DEG, WAIST_MAX_SPEED, WAIST_LAG_DEG, YAW_LIMIT = 90.0, 20.0, 8.0, 2.4
LIMITS = np.array([[-3.0892, 2.6704], [-1.5882, 2.2515], [-2.618, 2.618], [-1.0472, 2.0944],
                   [-1.9722, 1.9722], [-1.6144, 1.6144], [-1.6144, 1.6144]])   # left arm, URDF g1_29dof
# --carry-walk limits: one short step and one turn on the spot, slow (Unitree's gait; the arm is held out with the item)
WALK_BACK_MAX, WALK_TURN_MAX_DEG, WALK_SPEED_MAX, TURN_SPEED_MAX = 0.30, 180.0, 0.20, 0.50
VMAX_PLAY = 1.45   # rad/s: a planned segment faster than this at --speed is played slower, to this (plans at 1.5 rad/s or more were refused)
LIMITS = LIMITS + np.array([-0.002, 0.002])   # the URDF values have more digits (1.614429558): a path that ends on a limit is inside it


def check_plan(path, a):
    """Load a plan npz, print it, check it. Returns (plan dict, list of problems)."""
    P = np.load(path)
    dt = float(P["dt"]) * a.slow / a.speed   # every planned segment at --speed (default 2x of --slow)
    why, dts = [], {}
    print(f"plan {path}: start {np.round(P['start'], 3).tolist()}, waist {np.round(P['waist'], 3).tolist() if 'waist' in P.files else 'not saved'}")

    def chk(k, tr):
        step = float(np.abs(np.diff(tr, axis=0)).max()) if len(tr) > 1 else 0.0
        out = bool(((tr < LIMITS[:, 0]) | (tr > LIMITS[:, 1])).any())
        if out:
            why.append(f"{k}: out of joint limits")
        dts[k] = d = max(dt, step / VMAX_PLAY)   # too fast at --speed: only this segment slower
        slowed = f" (slowed from {step / dt:.2f} rad/s at --speed {a.speed:g})" if d > dt else ""
        if slowed:
            print(f"speed: {k} slowed to {VMAX_PLAY} rad/s", flush=True)
        return f"  {k:8s} {len(tr):4d} steps, {len(tr) * d:5.2f} s, largest step {step:.3f} rad, max joint speed {step / d:.2f} rad/s{slowed}, out of limits: {out}"
    for k in ("approach", "reach", "lift"):
        print(chk(k, P[k]))
    carry = np.array(P["carry"], float) if "carry" in P.files and len(P["carry"]) else None
    if carry is not None:
        print(chk("carry", carry) + " (the top of the lift -> the check pose)")
        if float(np.abs(carry[0] - P["lift"][-1]).max()) > 0.05:
            why.append("carry path does not start at the lifted pose")
    place = np.array(P["place"], float) if "place" in P.files and len(P["place"]) else None
    place_yaw = float(P["place_yaw"]) if "place_yaw" in P.files else 0.0
    if place is not None:
        print(chk("place", place) + f"; waist yaw for the place {np.degrees(place_yaw):+.1f} deg")
        if float(np.abs(place[0] - (carry[-1] if carry is not None else P["lift"][-1])).max()) > 0.05:
            why.append("place path does not start where the carry (or the lift) ends")
        if abs(place_yaw) > 2.4:
            why.append("place yaw over the waist limit")
        if abs(place_yaw) > np.radians(WAIST_MAX_DEG):
            why.append(f"place yaw over {WAIST_MAX_DEG:g} deg from init")
    # way back on Release: the plan's own retreat (checked against the basket in ik_pick), else lifted pose -> pre-grasp -> approach backwards
    if "retreat" in P.files:
        retreat, rsrc = P["retreat"], "from the plan"
    else:
        n = max(2, int(np.ceil(np.abs(P["approach"][-1] - P["lift"][-1]).max() / 0.015)))
        retreat = np.concatenate([P["lift"][-1] + (P["approach"][-1] - P["lift"][-1]) * np.linspace(0, 1, n + 1)[:, None], P["approach"][::-1][1:]])
        rsrc = "built here: lifted pose -> pre-grasp -> approach backwards (not checked against the basket)"
    rend = float(np.abs(retreat[-1] - P["start"]).max())
    print(chk("retreat", retreat) + f", ends {rend:.3f} rad from the plan start ({rsrc})")
    if rend >= 0.05:
        why.append("retreat does not end at the plan start")
    if "waist" not in P.files:
        why.append("no waist angles in the plan (re-plan with the current ik_pick.py)")
    if a.cycle and ("check_q" not in P.files or carry is None):
        why.append("no check pose in the plan (re-plan with the current ik_pick.py)")
    gap = float(P["gap"]) if "gap" in P.files else None
    print(f"  gripper: open {HAND_OPEN} -> closed {HAND_CLOSED} (planned opening {gap} m; the opening is not mapped to rad yet)")
    pl = {k: np.array(P[k], float) for k in ("start", "approach", "reach", "lift")}
    pl.update(retreat=np.array(retreat, float), dt=dt, dts=dts, waist=np.array(P["waist"], float) if "waist" in P.files else None, path=str(path),
              lift_marks=np.array(P["lift_marks"], float) if "lift_marks" in P.files else np.zeros((0, 2)),
              turn=json.loads(str(P["turn"])) if "turn" in P.files else None,
              rim=float(P["rim"]) if "rim" in P.files and np.isfinite(P["rim"]) else None,
              reach_yaw=float(P["reach_yaw"]) if "reach_yaw" in P.files else 0.0,
              pre_turn=json.loads(str(P["pre_turn"])) if "pre_turn" in P.files else None,
              turn_init=json.loads(str(P["turn_init"])) if "turn_init" in P.files else None,
              place=place, place_yaw=place_yaw, carry=carry,
              place_via=int(P["place_via"]) if "place_via" in P.files else -1,   # place[] index above the box, before going down
              place_alt_off=np.array(P["place_alt_off"], float) if "place_alt_off" in P.files else np.zeros((0, 2)),   # place for a moved box
              place_alt_via=np.array(P["place_alt_via"], float) if "place_alt_via" in P.files else np.zeros((0, 7)),
              place_alt_drop=np.array(P["place_alt_drop"], float) if "place_alt_drop" in P.files else np.zeros((0, 7)),
              place_xyz=[float(v) for v in P["place_xyz"]] if "place_xyz" in P.files and len(P["place_xyz"]) else None,
              item=str(P["item"]) if "item" in P.files else None,
              item_box=np.array(P["item_box"], float) if "item_box" in P.files else None)
    if abs(pl["reach_yaw"]) > 1e-6:
        pt = pl["pre_turn"]
        print(f"  reach yaw {np.degrees(pl['reach_yaw']):+.1f} deg (the waist turns there before the approach, and back after the return): " +
              ("not checked by the plan" if not pt else f"arm at the start pose clear: {pt['arm_ok']}"))
        if not pt or not pt["arm_ok"] or abs(pt["deg"] - np.degrees(pl["reach_yaw"])) > 1.0:
            why.append("the turn to the reach yaw was not checked clear by the plan")
        if abs(pl["reach_yaw"]) > np.radians(50):
            why.append("reach yaw over 50 deg")
    if a.cycle:
        t = pl["turn"]
        print(f"  waist turn {a.waist_deg} deg: " + ("not checked by the plan (no turn will be made)" if not t else
              f"planned for {t['deg']} deg, arm clear: {t['arm_ok']}" + ("" if t["arm_ok"] else f" (stops at {t['arm_stop_deg']})") +
              f", item clear: {t['item_ok']}" + ("" if t["item_ok"] else f" (touches at {t['item_stop_deg']})")))
    return pl, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--go", action="store_true", help="really send (only with the operator's go-ahead)")
    ap.add_argument("--line-speed", type=float, default=0.4, help="rad/s for the move to the plan start and back to the hold pose")
    ap.add_argument("--speed", type=float, default=2.0, help="time scale of the planned paths (approach, reach, lift, carry, place, retreat) "
                    "and of the waist turns: 2 = twice as fast as --slow alone. A segment over 1.45 rad/s is played at that speed")
    ap.add_argument("--path-speed", type=float, default=1.2, help="rad/s along --pre-path, both ways. "
                    "The speed ramps up and down over 0.4 s at the ends of the path")
    ap.add_argument("--slow", type=float, default=2.0, help="play the planned paths this many times slower")
    ap.add_argument("--close-s", type=float, default=1.5)
    ap.add_argument("--keep-closed", action="store_true", help="Release while holding: keep the gripper closed and carry the item back "
                    "(default: open first, at the lifted pose over the basket, so the item drops back in)")
    ap.add_argument("--record", help="g1replay attempt folder from ik_pick.py (its attempt_dir): live events and joints for the web viewer")
    ap.add_argument("--pre-path", help="path json from make_path.py (e.g. poses/saved/path_init.json): played first with this same sender, "
                                       "so one process does init path -> approach -> reach -> close -> lift")
    ap.add_argument("--wait-plan", action="store_true", help="no plan file: play --pre-path, hold there, read 'plan <npz> [<attempt folder>]' lines on stdin")
    ap.add_argument("--hold-pose", help="with --wait-plan: pose json (poses/saved/init.json); after --pre-path the left arm goes to its joints "
                                        "(the plans' --start-pose), so nothing moves between the head frame and the approach")
    ap.add_argument("--cycle", action="store_true", help="after the lift: check that something is in the gripper; if so turn the waist by "
                    "--waist-deg, open, turn back, go back to init; if not, open and go back to init. With --wait-plan it then waits for the next plan")
    ap.add_argument("--waist-deg", type=float, default=-90.0, help="--cycle: waist yaw turn with the item, negative = clockwise seen from above "
                    "0 = no turn. Only done when the plan checked this same turn (ik_pick --waist-deg)")
    ap.add_argument("--waist-speed", type=float, default=10.0, help=f"deg/s of the waist turn (0.4 s ramps), times --speed, at most {WAIST_MAX_SPEED:g}")
    ap.add_argument("--place-check-timeout", type=float, default=3.0, help="--cycle: above the box, wait this long for the box check "
                    "(place ok | place offset dx dy | place unknown); then place as planned [s]")
    ap.add_argument("--place-ok-m", type=float, default=0.03, help="box check: an offset up to this is placed as planned [m]")
    ap.add_argument("--place-shift-m", type=float, default=0.08, help="box check: up to this the place moves with the box; further: "
                    "back to the basket, task: retry box moved [m]")
    ap.add_argument("--scan-settle", type=float, default=0.5, help="scan <deg>: hold still this long at the angle before \"scan: at\" [s]")
    ap.add_argument("--scan-timeout", type=float, default=10.0, help="scan <deg>: turn back after this long without another scan line [s]")
    ap.add_argument("--check-cmd", default="auto", help="--cycle: command that prints one JSON line {\"held\": true|false|null, ...} (hand_check.py). "
                    "auto = s4_check/hand_check.py if it exists; '' = none. A line 'held' or 'empty' on stdin during the check overrides it")
    ap.add_argument("--check-timeout", type=float, default=10.0)
    ap.add_argument("--check-unknown", choices=["held", "empty"], default="empty", help="--cycle: what the check at the check pose assumes when the "
                    "camera gives no answer (not visible, timeout, error); empty: open over the basket and retry. The carry checks pass over it")
    ap.add_argument("--check-settle", type=float, default=0.5, help="--cycle: every check first holds the arm still this long [s]")
    ap.add_argument("--check-above", type=float, default=0.04, help="--cycle: the camera check ignores points lower than this above the basket rim [m]")
    ap.add_argument("--carry-check-every", type=float, default=0.4, help="--cycle: while carrying at the check pose, a hand_check this often [s]")
    ap.add_argument("--carry-empties", type=int, default=2, help="--cycle: this many carry checks in a row say empty: dropped (stop, back to the basket)")
    ap.add_argument("--finger-items", default="pringles,caramel", help="--cycle: items whose Dex1-1 angle is a second check (comma separated "
                    "item keys); not for a bag that squashes flat")
    ap.add_argument("--finger-empty-below", type=float, default=0.8, help="--cycle, --finger-items: a Dex1-1 angle below this [rad] (after the "
                    "close, and at each check) means the fingers closed on nothing (the real empty gripper closes to 0.49)")
    ap.add_argument("--grip-still", type=float, default=0.3, help="--cycle, --finger-items: the fingers have stopped when they move less than "
                    "--grip-still-rad over this long [s]")
    ap.add_argument("--grip-still-rad", type=float, default=0.02, help="see --grip-still [rad]")
    ap.add_argument("--grip-timeout", type=float, default=3.0, help="--cycle, --finger-items: after the close command, wait at most this long "
                    "for the fingers to stop, then take the angle as it is [s]")
    ap.add_argument("--release-timeout", type=float, default=2.0, help="the release over the box waits at most this long for the fingers to "
                    "open to the limit [s]")
    ap.add_argument("--carry-walk", default=None, help="--cycle: BACK,TURN (m, deg; negative turn = right), e.g. 0.10,-90: in carry, step back "
                    "and turn the whole robot, then hold for the place (see the top of this file)")
    ap.add_argument("--walk-speed", type=float, default=0.20, help="--carry-walk: speed of the step [m/s]")
    ap.add_argument("--turn-speed", type=float, default=0.40, help="--carry-walk: speed of the turn [rad/s]")
    ap.add_argument("--walk-settle", type=float, default=1.2, help="--carry-walk: hold still this long after each walk [s]")
    ap.add_argument("--start-tol", type=float, default=0.1, help="rad: the arm must be this close to the plan start (or to the first "
                                                                 "point of --pre-path) when sending starts; else nothing is sent")
    ap.add_argument("--end-tol", type=float, default=0.35, help="rad: the last point of --pre-path may be this far from the plan start "
                    "(make_path's IK ends at init's wrist pose with slightly different joints: 0.08-0.20 rad seen); the gap is closed by a short joint move")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--sim", action="store_true", help="simulated robot (sim.py): sends nothing, needs no --go")
    ap.add_argument("--sim-state", default=str(Path(__file__).resolve().parent / "out" / "sim_state.json"),
                    help="--sim: json with the simulated joints and the held item, for the page")
    ap.add_argument("--sim-drop-at", choices=["check", "carry"], default=None, help="--sim: check: the check at the check pose says empty "
                    "(retry); carry: the item falls after the first carry check (dropped while carrying)")
    ap.add_argument("--sim-at-init", action="store_true", help="--sim: the arm is already at the end of --pre-path (init): start there "
                    "and do not play it; Release still plays it backwards to its start")
    ap.add_argument("--sim-out", default=str(Path(__file__).resolve().parent / "out" / "sim"),
                    help="--sim: trace npz and mp4 of each task go here when the plan has no attempt folder")
    a = ap.parse_args()
    if a.speed <= 0:
        sys.exit("--speed must be > 0")
    print(f"speed: {a.speed:g}x (planned paths at dt = plan dt x {a.slow:g} / {a.speed:g}; waist {min(a.waist_speed * a.speed, WAIST_MAX_SPEED):g} deg/s)",
          flush=True)
    if a.sim and not a.hold_pose:   # the simulated arm waits at the saved init pose
        a.hold_pose = str(Path(__file__).resolve().parents[1] / "s0b_teleop" / "poses" / "saved" / "init.json")
    if a.sim and not a.pre_path:    # and comes there from the arms down, as the real one after Init
        a.pre_path = str(Path(__file__).resolve().parent / "sim_path_init.json")
    if a.wait_plan and (a.plan or not (a.pre_path or (a.sim and a.hold_pose)) or a.record):
        ap.error("--wait-plan takes --pre-path and no plan file / --record (the plan and its attempt folder come on stdin)")
    if not a.wait_plan and (not a.plan or a.hold_pose):
        ap.error("give a plan file (or --wait-plan); --hold-pose is for --wait-plan")
    carry_walk = None   # (step back [m], turn [rad]) of --carry-walk
    if a.carry_walk:
        try:
            back_m, turn_deg = (float(v) for v in a.carry_walk.split(","))
        except ValueError:
            ap.error("--carry-walk takes BACK,TURN, e.g. 0.10,-90")
        if not a.cycle:
            ap.error("--carry-walk is a carry step: it needs --cycle")
        if not (0.0 <= back_m <= WALK_BACK_MAX and abs(turn_deg) <= WALK_TURN_MAX_DEG):
            ap.error(f"--carry-walk: the step back is 0..{WALK_BACK_MAX} m and the turn at most {WALK_TURN_MAX_DEG:g} deg")
        if not (0.0 < a.walk_speed <= WALK_SPEED_MAX and 0.0 < a.turn_speed <= TURN_SPEED_MAX):
            ap.error(f"--walk-speed is 0..{WALK_SPEED_MAX} m/s and --turn-speed 0..{TURN_SPEED_MAX} rad/s")
        carry_walk = (back_m, float(np.radians(turn_deg)))
        print(f"carry walk: {back_m:.2f} m back at {a.walk_speed:g} m/s, then turn {turn_deg:+g} deg at {a.turn_speed:g} rad/s"
              + (" (sim: printed and timed only)" if a.sim else ""), flush=True)
    ok = True
    plan = None
    if a.plan:
        plan, why = check_plan(a.plan, a)
        ok &= not why
    pre = hold = None
    hand_init = HAND_OPEN   # Dex1-1 on arrival at init: open, the value saved with the pose when there is one
    if a.pre_path:
        d = json.load(open(a.pre_path))
        if d.get("dex1_left_q") is not None:
            hand_init = float(np.clip(d["dex1_left_q"], 0.0, 5.4))
        pre = np.array(d["path"], float)[:, 15:29]          # [N,14] motors 15-28
        pre_arms = d.get("arms", "left")
        if pre_arms == "left":
            pre[:, 7:] = np.nan                               # right arm: held where it is
        pstep = float(np.nanmax(np.abs(np.diff(pre, axis=0)))) if len(pre) > 1 else 0.0
        pout = bool(((pre[:, LEFT] < LIMITS[:, 0]) | (pre[:, LEFT] > LIMITS[:, 1])).any())
        tail = ""
        if plan is not None:
            end_err = float(np.abs(pre[-1, LEFT] - plan["start"]).max())
            tail = f"ends {end_err:.3f} rad from the plan start (tolerance {a.end_tol}), "
            ok &= end_err <= a.end_tol
        plen = float(np.nansum(np.nanmax(np.abs(np.diff(pre, axis=0)), axis=1))) if len(pre) > 1 else 0.0
        print(f"  pre-path {a.pre_path} (made {d.get('time')}, arms {pre_arms}): {len(pre)} points, largest step {pstep:.3f} rad, {tail}out of limits: {pout}, "
              f"{plen:.2f} rad long, about {plen / a.path_speed + 0.4:.1f} s at {a.path_speed} rad/s")
        ok &= not pout and 0 < a.path_speed <= 1.5
    else:
        print(f"  no --pre-path: with --go the left arm must already be within {a.start_tol} rad of the plan start")
    if a.hold_pose:
        hp = json.load(open(a.hold_pose))
        if hp.get("dex1_left_q") is not None:
            hand_init = float(np.clip(hp["dex1_left_q"], 0.0, 5.4))
        hold = np.array(hp["left_arm_q_15_21"] if "left_arm_q_15_21" in hp else hp["q"][15:22], float)
        herr = float(np.abs(pre[-1, LEFT] - hold).max()) if pre is not None else 0.0
        hout = bool(((hold < LIMITS[:, 0]) | (hold > LIMITS[:, 1])).any())
        print(f"  hold-pose {a.hold_pose}: {herr:.3f} rad from the end of --pre-path (tolerance {a.end_tol}), out of limits: {hout}")
        ok &= herr <= a.end_tol and not hout
    if pre is not None:
        print(f"  gripper on the way to init: -> {hand_init:.2f} rad (0 closed, 5.4 open)")
    print("checks:", "OK" if ok else "FAILED")
    busy = subprocess.run(["pgrep", "-af", "web_teleop.py|teleop_hand_and_arm|hand.py|goto_pose.py"], capture_output=True, text=True).stdout.strip()
    if busy:
        print("other senders running on the same topics:\n  " + busy.replace("\n", "\n  "))
    rec = {"A": None}
    say_later = collections.deque()   # lines from other threads, printed by the main thread (send)

    def attempt(folder):
        from real.attempt_log import Attempt
        return Attempt.open(folder)
    if a.record:
        rec["A"] = attempt(a.record)

    def ev(st, **kw):
        if rec["A"]:
            rec["A"].event(st, **kw)
    if not a.go and not a.sim:
        ev("dry-run", ok=ok, busy=bool(busy))
        print("dry run: nothing sent")
        return
    if not ok or (busy and not a.sim):
        sys.exit("refusing to send: fix the checks / stop the other senders first")
    if a.sim:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from sim import ARM_IDS, SimSender
        q29 = np.zeros(29)
        if a.hold_pose:
            q29 = np.array(json.load(open(a.hold_pose))["q"], float)
        elif plan is not None:
            q29[15:22] = plan["start"]
        q29[12:15] = 0.0
        if pre is not None:
            p0 = pre[-1] if a.sim_at_init else pre[0]
            q29[15:29] = np.where(np.isnan(p0), q29[15:29], p0)
        s = SimSender(q29, hand_init, state_file=a.sim_state)
        print(f"sim: no robot, nothing sent; state -> {a.sim_state}", flush=True)
    else:
        from real.arm_sdk import ARM_IDS, ArmSdkSender
        s = ArmSdkSender(iface=a.iface, ramp_time=2.0, hand_side="left")
    if not s.wait_state(3.0):
        sys.exit("no rt/lowstate")
    time.sleep(0.5)
    loco = None
    if carry_walk is not None and not a.sim:   # before anything is sent: a walk that cannot start is found out here, not mid-task
        try:
            loco = real_walk.connect()
        except RuntimeError as e:
            sys.exit(f"--carry-walk: {e}: not sending")
        why = real_walk.not_walking(loco)
        if why:
            sys.exit(f"--carry-walk: {why}: not sending")
        print(f"carry walk: walking service answers (fsm id {loco.fsm_id})", flush=True)

    def waist_gap(pl):   # a plan holds only for the waist it was made with; ArmSdkSender keeps the waist as it is
        w = s.measured_q([12, 13, 14])
        if np.abs(w - pl["waist"]).max() > 0.05:
            return f"waist now {np.round(w, 3).tolist()} but the plan was made at {np.round(pl['waist'], 3).tolist()}"
    if plan is not None:
        g = waist_gap(plan)
        if g:
            s.release()
            sys.exit(g + ": not sending")
    cur = s.measured_q(ARM_IDS)
    hand = s.measured_hand()
    # start check: never a long straight joint move from an unknown pose (it could cut through the box in front)
    if pre is not None:
        p0 = pre[-1] if a.sim and a.sim_at_init else pre[0]
        sel = ~np.isnan(p0)
        err, what = float(np.abs(cur[sel] - p0[sel]).max()), "the first point of --pre-path (make the path again from the current pose)"
    elif plan is not None:
        err, what = float(np.abs(cur[LEFT] - plan["start"]).max()), "the plan start (move to init first, or give --pre-path)"
    else:   # --sim --wait-plan without --pre-path: the simulated arm starts at --hold-pose
        err, what = float(np.abs(cur[LEFT] - hold).max()), "--hold-pose"
    if err > a.start_tol:
        s.release()
        ev("refused", reason=f"arm {err:.2f} rad from the start")
        sys.exit(f"arm is {err:.3f} rad from {what}; tolerance {a.start_tol}: not sending")
    last = {"q": cur, "h": hand}
    period = 0.02

    class SimRelease(Exception):
        pass

    class Stopped(Exception):
        """A "stop" line during a task: pick() goes the task's own motion back to init and holds there."""

    def send(q, h):
        while say_later:   # lines from the carry checks' thread: printed here, so no two lines run into each other
            print(say_later.popleft(), flush=True)
        if a.sim and rec.get("sim_stop") and not rec.get("sim_back"):
            raise SimRelease()
        if rec.get("stop") and not rec.get("going_back"):
            raise Stopped()
        watch_finger()
        last["q"], last["h"] = q, h
        s.update(q, h)
        if rec.get("hist") is not None:   # this task's commands, for the way back after a drop
            rec["hist"].append((time.monotonic(), np.array(q, float), h, np.array(s.waist_hold, float)))
        if rec["A"]:
            rec["A"].live(q_left=np.asarray(q)[LEFT], hand=h)

    def line(q0, q1, h0, h1, speed=None, dur=None):
        dur = dur or max(float(np.abs(q1 - q0).max()) / speed, 0.5)
        t0 = time.monotonic()
        while True:
            x = min(1.0, (time.monotonic() - t0) / dur)
            send(q0 + x * (q1 - q0), None if h0 is None or h1 is None else h0 + x * (h1 - h0))
            if x >= 1.0:
                return
            time.sleep(period)

    def play(tr, h, dt):
        base = last["q"].copy()
        for qa in tr:
            q = base.copy(); q[LEFT] = qa
            send(q, h)
            time.sleep(dt)

    def say(text, stage=None, **kw):
        print(text, flush=True); ev(stage or text, **kw)
        if a.sim:
            rec.setdefault("sim_stages", []).append((time.monotonic() - s.t0, text))

    def sim_video():
        """--sim: the trace since the last video -> npz + mp4 (rendered in the background), in the attempt folder if there is one."""
        if not a.sim:
            return
        i0, rec["sim_i0"] = rec.get("sim_i0", 0), len(s.rows)
        d = Path(rec["A"].dir) if rec["A"] else Path(a.sim_out)
        d.mkdir(parents=True, exist_ok=True)
        stem = f"sim_{rec.get('item') or 'task'}_{time.strftime('%H%M%S')}"
        if s.save_trace(i0, d / f"{stem}.npz", rec.get("sim_stages", []), rec.get("sim_plan")):
            rec.setdefault("sim_render", []).append(s.start_render(d / f"{stem}.npz", d / f"{stem}.mp4"))

    def phase(name):
        """One of init / pick / check / carry / place / return: printed as "stage: <name>" when it changes (the conductor's stages)."""
        if rec.get("phase") != name:
            rec["phase"] = name
            print(f"stage: {name}", flush=True); ev("stage", phase=name)

    def task_end(ok, why=""):
        """The end of one task: "task: done <item>" (the item is in the box, the arm is back at init) or "task: failed <why>"."""
        if rec.get("in_task"):
            rec["in_task"] = False
            print(f"task: done {rec.get('item') or ''}".rstrip() if ok else f"task: failed {why}", flush=True)
            ev("task", result="done" if ok else "failed", why=why, item=rec.get("item"))
            if not rec.get("sim_stop"):   # on Release the video is made after the way back
                sim_video()

    def profile(t, L, v, tr=0.4):
        """Distance covered at time t along a move of length L: speed ramps to v over tr s and back. -> (dist, total time)"""
        if L < v * tr:                       # short move: triangle profile
            tr = (L * tr / v) ** 0.5
            v = L / tr
        T = L / v + tr
        acc = v / tr
        t = min(t, T)
        return (0.5 * acc * t * t if t < tr else (L - 0.5 * acc * (T - t) ** 2 if t > T - tr else 0.5 * v * tr + v * (t - tr))), T

    def along(points, h, h1=None):   # h1: the hand goes from h to h1 along the path
        # through the --pre-path points at --path-speed (largest joint), ramping up/down over 0.4 s at the two ends
        pts = [last["q"].copy()]
        for pt in points:
            pts.append(np.where(np.isnan(pt), pts[-1], pt))
        pts = np.array(pts)
        d = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(pts, axis=0)).max(1))])
        L = float(d[-1])
        if L < 1e-6:
            return
        t0 = time.monotonic()
        while True:
            t = time.monotonic() - t0
            dist, T = profile(t, L, a.path_speed)
            i = int(min(np.searchsorted(d, dist, side="right") - 1, len(pts) - 2))
            x = (dist - d[i]) / max(d[i + 1] - d[i], 1e-9)
            hh = h if h1 is None else (h1 if h is None else h + (dist / L) * (h1 - h))
            send(pts[i] + min(max(x, 0.0), 1.0) * (pts[i + 1] - pts[i]), hh)
            if t >= T:
                return
            time.sleep(period)

    def waist_ok(yaw):
        """None if the waist may turn to this yaw [rad], else why not."""
        if abs(yaw) > YAW_LIMIT:
            return f"waist yaw {np.degrees(yaw):+.0f} deg is past the yaw limit ({YAW_LIMIT} rad)"
        if abs(yaw - rec["yaw_init"]) > np.radians(WAIST_MAX_DEG) + 1e-6:
            return f"waist yaw {np.degrees(yaw):+.0f} deg is more than {WAIST_MAX_DEG:g} deg from init ({np.degrees(rec['yaw_init']):+.0f})"
        return None

    def turn_waist(delta, abort=None):   # waist yaw by delta [rad] with the arms held: the sender's waist target is moved, nothing else
        """abort(): checked every command; True stops the turn where it is. -> False if aborted"""
        w0 = np.array(s.waist_hold, float)
        bad = waist_ok(w0[0] + delta) if abs(delta) > 1e-6 else None
        if bad:
            raise RuntimeError("waist turn refused: " + bad)
        L, sgn = abs(float(delta)), float(np.sign(delta))
        v = np.radians(min(a.waist_speed * a.speed, WAIST_MAX_SPEED))
        tp, t_prev, lagging = 0.0, time.monotonic(), False   # tp: the turn's own clock, held while the joint lags
        while L > 1e-6:
            now = time.monotonic()
            behind = sgn * (float(s.waist_hold[0]) - float(s.measured_q([12])[0]))   # only a joint that trails the target counts
            if behind > np.radians(WAIST_LAG_DEG):
                if not lagging:
                    print(f"waist: the joint is {np.degrees(behind):.1f} deg behind the target: waiting for it", flush=True)
                lagging = True
            else:
                tp += now - t_prev
                lagging = False
            t_prev = now
            dist, T = profile(tp, L, v)
            s.waist_hold = w0 + np.array([sgn * dist, 0.0, 0.0])
            send(last["q"], last["h"])
            if abort is not None and abort():
                return False
            if tp >= T:
                break
            time.sleep(period)
        s.waist_hold = w0 + np.array([delta, 0.0, 0.0])
        return True

    def hold_still(sec):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            send(last["q"], last["h"]); time.sleep(period)

    WalkRefused = real_walk.Refused

    def imu_yaw():
        """Pelvis IMU yaw from rt/lowstate [rad], or None."""
        msg = getattr(s, "_state_msg", None)
        return None if msg is None else float(msg.imu_state.rpy[2])

    class WalkAborted(Exception):
        """walk()'s abort() said stop: the walk ended where it was (what was walked is in rec["walked"])."""

    def walk(dist, dyaw, what, abort=None):
        """Step by dist [m] (+ forward, - back), then turn the whole robot by dyaw [rad] (+ left, - right) with Unitree's gait
        (real/walk.py). The arm, waist and gripper targets are sent every period meanwhile, so the arm holds. What was
        walked is added to rec["walked"], also when a Stop or an error ends it early. abort(): checked every period; True
        ends the walk where it is (StopMove) and nothing more is walked. --sim: printed and timed only; the simulated robot
        does not move."""
        stop = lambda: abort is not None and abort()

        def tick():
            send(last["q"], last["h"]); time.sleep(period)
            if stop():
                raise WalkAborted()
        for kind, v, amount in (("step", a.walk_speed, dist), ("turn", a.turn_speed, dyaw)):
            if abs(amount) < 1e-3:
                continue
            if stop():
                break
            T = abs(amount) / v
            say(f"{what}: {kind} {'%+.2f m' % amount if kind == 'step' else '%+.0f deg' % np.degrees(amount)} "
                f"({T:.1f} s{', sim: not moving' if a.sim else ''})", "walk", kind=kind, amount=round(float(amount), 3))
            if a.sim:
                t0 = time.monotonic()
                try:
                    while time.monotonic() - t0 < T and not stop():
                        hold_still(period)
                finally:
                    rec["walked"].append((kind, amount * min(1.0, (time.monotonic() - t0) / T)))
                continue
            try:
                done = real_walk.move(loco, kind, amount, v, tick, imu_yaw, log=lambda t: print(f"{what}: {t}", flush=True))
            except WalkAborted as e:
                rec["walked"].append((kind, getattr(e, "done", 0.0)))
                break
            except BaseException as e:
                rec["walked"].append((kind, getattr(e, "done", 0.0)))
                raise
            rec["walked"].append((kind, done))
        hold_still(a.walk_settle)   # the gait settles before anything else moves

    def walk_back(what):
        """Undo rec["walked"] in reverse order: the turn back, then the step the other way."""
        steps, rec["walked"] = list(rec.get("walked") or []), []
        for kind, done in steps[::-1]:
            if kind == "turn":
                walk(0.0, -done, what)
            else:
                walk(-done, 0.0, what)
        rec["walked"] = []

    # stdin: one reader thread. Plans are loaded and checked there, so the 50 Hz hold loop never waits on a file.
    inbox = queue.Queue()

    def reader():
        for ln in sys.stdin:
            ln = ln.strip()
            if not ln:
                if rec.get("scanning"):   # Release during a scan: it turns back first, then the Release runs
                    rec["scan_release"] = True
                if a.sim and rec.get("in_task"):   # --sim: Release during a task plays the way back (sim_back)
                    rec["sim_stop"] = True
                inbox.put(("enter",))
            elif ln == "stop":   # Stop: the task ends, the arm goes back to init and holds there (not a Release)
                if rec.get("scanning"):   # a scan turns back to its start and the arm holds at init
                    rec["scan_stop"] = True
                elif rec.get("in_task") and not rec.get("going_back"):
                    rec["stop"] = True
                else:
                    print("stop: no task moving (holding)" if not rec.get("going_back") else "stop: already going back", flush=True)
            elif ln.split()[0] == "scan" and rec.get("in_task"):
                print("scan: refused (a task is running)", flush=True)
            elif ln.split()[0] == "plan":
                try:
                    parts = shlex.split(ln)
                    if len(parts) not in (2, 3):
                        raise ValueError("expected: plan <ikplan npz> [<attempt folder>]")
                    pl, why = check_plan(parts[1], a)
                    A = attempt(parts[2]) if len(parts) == 3 else None
                    inbox.put(("plan", pl, why, A))
                except Exception as e:
                    inbox.put(("plan", None, [repr(e)[:200]], None))
            else:
                inbox.put(("other", ln))
        # EOF (stdin closed) is not a Release: then only Ctrl-C ends the hold
    threading.Thread(target=reader, daemon=True).start()

    def take():
        try:
            return inbox.get_nowait()
        except queue.Empty:
            return None

    check_cmd, check_auto = a.check_cmd, a.check_cmd == "auto"
    if check_auto:
        hc = Path(__file__).resolve().parents[1] / "s4_check" / "hand_check.py"
        check_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(hc))}" if hc.exists() else ""

    class Dropped(Exception):
        """A check after the lift found the gripper empty: args[0] is the stage (carry / place)."""

    class BoxMoved(Dropped):
        """The box check at the place: the box is too far from the planned place. Back as for a drop, then a retry."""

    def finger_now():
        """Dex1-1 angle measured now, or None (no rt/dex1/left/state)."""
        h = s.measured_hand()
        return None if h is None else float(h)

    def uses_finger(pl):
        return (pl.get("item") or "") in [x.strip() for x in a.finger_items.split(",") if x.strip()]

    def check_grasp(pl, where="check pose", min_z=None):
        """Is the item in the gripper? The arm stops and holds still for --check-settle s, then a fresh picture (hand_check.py)
        and, for the --finger-items, the Dex1-1 angle (closed on nothing = near 0).
        check pose: held only if every signal says held; unknown is empty (--check-unknown). Elsewhere only a clear empty stops.
        Prints "grasp check <where>: held|empty|unknown|unknown (kept) (...)". -> True (go on) / False (empty)"""
        say(f"checking grasp {where}")
        hold_still(a.check_settle)   # stop and let the arm and the item settle before the picture
        words = [f"still {a.check_settle:g} s"]
        cam, info = None, ""
        wf = where.replace(" ", "_")   # in file names
        if a.sim:
            drop = a.sim_drop_at == {"check pose": "check"}.get(where, where)
            if drop:
                s.drop_item()
            cam, info = not drop, "sim" + (", --sim-drop-at" if drop else "")
        else:
            cmd = shlex.split(check_cmd)
            if cmd and check_auto:   # hand_check.py: points above min_z only; its picture goes into the attempt folder
                if min_z is not None:
                    cmd += ["--min-z", f"{min_z:.3f}"]
                if rec["A"]:
                    cmd += ["--save", str(Path(rec["A"].dir) / f"hand_check_{wf}.png")]
                    if where == "place":   # the same frame is the conductor's box check
                        rec["place_frame"] = str(Path(rec["A"].dir).resolve() / "place_check_frame.npz")
                        cmd += ["--save-frame", rec["place_frame"]]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) if cmd else None
            rec["check_proc"] = proc   # killed by a Stop while it runs
            t0, info = time.monotonic(), "no check command" if proc is None else ""
            while proc is not None:
                m = take()
                if m and m[0] == "other" and m[1] in ("held", "empty"):   # the page (or a person) decides
                    cam, info = m[1] == "held", "from stdin"
                    break
                if proc.poll() is not None:
                    try:
                        r = json.loads(proc.stdout.read().strip().splitlines()[-1])
                        cam = r.get("held")
                        info = ", ".join(f"{k}={r[k]}" for k in ("n", "thr", "visible") if k in r)
                    except Exception as e:
                        info = f"check gave no answer ({repr(e)[:60]})"
                    proc = None
                    break
                if time.monotonic() - t0 > a.check_timeout:
                    info = f"no answer in {a.check_timeout} s"
                    break
                send(last["q"], last["h"]); time.sleep(period)
            if proc is not None and proc.poll() is None:
                proc.kill()
            if rec["A"] and (Path(rec["A"].dir) / f"hand_check_{wf}.png").exists():   # the page shows the latest as hand_check.png
                try:
                    import shutil
                    shutil.copyfile(Path(rec["A"].dir) / f"hand_check_{wf}.png", Path(rec["A"].dir) / "hand_check.png")
                except OSError:
                    pass
        words += [f"camera={'unknown' if cam is None else 'held' if cam else 'empty'}", info]
        finger_ok = None   # None: the fingers are not used for this item
        if uses_finger(pl):
            f = finger_now()
            finger_ok = f is not None and f >= a.finger_empty_below
            words.append(f"finger={'none' if f is None else f'{f:.2f}'} rad" + ("" if finger_ok else f" < {a.finger_empty_below:g}"))
            if rec.get("finger_min") is not None:
                words.append(f"finger min while moving={rec['finger_min']:.2f} rad")
        rec["finger_min"] = None
        if finger_ok is not None:   # --finger-items: the fingers decide empty; the camera can only add held (else logged only)
            go = finger_ok
            verdict = "held" if go else "empty"
            if go and not cam:
                words[1] = words[1].replace("camera=", "camera (not used)=")
        elif cam is False:
            verdict, go = "empty", False
        elif cam:
            verdict, go = "held", True
        elif where != "check pose":   # after a passed check: an unknown camera is not a reason to stop
            verdict, go = "unknown (kept)", True
        else:
            go = a.check_unknown == "held"
            verdict = "unknown" + (" (taken as held, --check-unknown held)" if go else "")
        say(f"grasp check {where}: {verdict} ({', '.join(w for w in words if w)})", "grasp check", where=where, held=go, verdict=verdict, info=info)
        return go

    def watch_finger():
        """Called on every command while carrying a --finger-items item: the lowest angle is kept and printed by the next
        check, which decides. Nothing is decided on the move."""
        if not rec.get("watch") or rec.get("going_back"):
            return
        f = finger_now()
        if f is None:
            return
        if f < a.finger_empty_below and (rec.get("finger_min") is None or rec["finger_min"] >= a.finger_empty_below):
            print(f"finger {f:.2f} rad while moving (the next check decides)", flush=True)
        rec["finger_min"] = f if rec.get("finger_min") is None else min(rec["finger_min"], f)

    class CarryWatch:
        """hand_check again and again while the item is carried at the check pose, from the passed check until the place:
        a thread, a check every --carry-check-every s. A check is empty or held as check_grasp's would be (the Dex1-1 angle
        for --finger-items, else the camera), or unknown. --carry-empties empties in a row: dropped (an unknown is passed
        over, a held starts the count again). Prints "carry check <n>: <verdict> (...)"."""
        cam = None   # real.camera.Camera, opened by the first watch (the head camera; hand_check.py opens its own)

        def __init__(self, pl, min_z):
            self.pl, self.min_z, self.n, self.run, self.dropped, self.on = pl, min_z, 0, 0, False, True
            self.th = threading.Thread(target=self.loop, daemon=True)
            self.th.start()

        def stop(self):
            self.on = False
            self.th.join(timeout=3.0)

        def one(self):
            """-> (camera held True / False / None, info)"""
            if a.sim:   # no camera: the simulated item; --sim-drop-at carry drops it after the first check
                if a.sim_drop_at == "carry" and self.n >= 1:
                    s.drop_item()
                it = s.item
                return (None if it is None else bool(it["held"])), "sim"
            if CarryWatch.cam is None:
                from real.camera import Camera
                CarryWatch.cam = Camera()
            chk_dir = str(Path(__file__).resolve().parents[1] / "s4_check")   # the grasp check's own code, as --check-cmd auto
            if chk_dir not in sys.path:
                sys.path.insert(0, chk_dir)
            from hand_check import check as hand_check
            rgb, depth, K, _ = CarryWatch.cam.read()
            r = hand_check(depth, K, s.measured_q(list(range(29))), min_z=self.min_z)
            return r.get("held"), f"n={r.get('n')}, visible={r.get('visible')}"

        def loop(self):
            while self.on:
                t0 = time.monotonic()
                try:
                    cam, info = self.one()
                except Exception as e:   # no frame or no check: unknown, the next one may work
                    cam, info = None, repr(e)[:80]
                if not self.on:
                    return
                self.n += 1
                words = [f"camera={'unknown' if cam is None else 'held' if cam else 'empty'}", info]
                if uses_finger(self.pl):   # the fingers decide, as in check_grasp
                    f = finger_now()
                    v = "unknown" if f is None else "held" if f >= a.finger_empty_below else "empty"
                    words.append(f"finger={'none' if f is None else f'{f:.2f}'} rad")
                else:
                    v = "unknown" if cam is None else "held" if cam else "empty"
                self.run = self.run + 1 if v == "empty" else 0 if v == "held" else self.run
                say_later.append(f"carry check {self.n}: {v} ({', '.join(words)})")
                if self.run >= a.carry_empties and not self.dropped:   # the main loop sees it and goes back (its say() logs the event)
                    self.dropped = True
                    say_later.append(f"carry check: {self.run} empty in a row: dropped")
                    self.on = False   # nothing more to check: the main loop takes it from here
                    break
                time.sleep(max(0.0, a.carry_check_every - (time.monotonic() - t0)))

    def carrying_dropped():
        w = rec.get("carry_watch")
        return bool(w is not None and w.dropped)

    def stop_watch():
        w = rec.pop("carry_watch", None)
        if w is not None:
            w.stop()

    def back_from_check(pl):
        """From the check pose to the plan start: the carry path backwards to the top of the lift, then the plan's retreat."""
        return np.concatenate([pl["carry"][::-1], pl["retreat"][1:]]) if pl["carry"] is not None else pl["retreat"]

    def jline(q0, q1):
        """Joint line as the planner makes them (core/ikpick._line: 0.6 rad/s at 0.025 s steps)."""
        k = max(2, int(np.ceil(np.abs(q1 - q0).max() / 0.6 / 0.025)))
        return q0 + (q1 - q0) * np.linspace(0, 1, k + 1)[:, None]

    def box_check(pl):
        """Held still above the box (after the grasp check there): the conductor finds the box marker in the same frame
        and answers on stdin "place ok" / "place offset <dx> <dy>" (box opening minus the planned place, pelvis frame, m) /
        "place unknown". -> None (place as planned) or (via, drop) joints for the moved box; raises BoxMoved (retry)."""
        print(f"place check frame: {'sim' if a.sim else rec.pop('place_frame', None) or 'none'}", flush=True)
        t0, d = time.monotonic(), None
        while True:
            m = take()
            if m and m[0] == "other" and m[1].split()[0] == "place":
                w = m[1].split()
                try:
                    d = "unknown" if w[1:] == ["unknown"] else np.zeros(2) if w[1:] == ["ok"] else np.array([float(w[2]), float(w[3])]) if w[1] == "offset" and len(w) == 4 else None
                except ValueError:
                    d = None
                if d is not None:
                    break
                print(f"place check: unknown line {m[1][:60]!r} (expected: place ok | place offset <dx> <dy> | place unknown)", flush=True)
            elif m and m[0] == "other":
                print(f"place check: ignored {m[1][:60]!r}", flush=True)
            if time.monotonic() - t0 > a.place_check_timeout:
                d = "timeout"
                break
            send(last["q"], last["h"]); time.sleep(period)
        if isinstance(d, str):
            say(f"place check: {'no answer in %g s: ' % a.place_check_timeout if d == 'timeout' else ''}box not seen -> as planned",
                "place check", result="as planned")
            return None
        r = float(np.hypot(*d))
        head = f"place check: box seen {d[0]:+.3f} {d[1]:+.3f}"
        if r <= a.place_ok_m:
            say(f"{head} -> ok", "place check", result="ok", dx=float(d[0]), dy=float(d[1]))
            return None
        alt = alt_for(pl, d) if r <= a.place_shift_m else None
        if alt is None:
            say(f"{head} -> retry" + ("" if r > a.place_shift_m else " (no clear shift planned)"), "place check", result="retry",
                dx=float(d[0]), dy=float(d[1]))
            raise BoxMoved("place")
        say(f"{head} -> shift", "place check", result="shift", dx=float(d[0]), dy=float(d[1]))
        return alt

    def alt_for(pl, d):
        """The planner's place for box offsets on a grid (place_alt_*): blended (joint space) over the grid cell around d, or
        over a triangle of 3 of its corners that contains d, all on one branch; else the nearest within 1.5 cm. -> (via, drop) or None"""
        off = pl["place_alt_off"]
        if not len(off):
            return None
        step = 0.02
        at = {tuple(x): k for k, x in enumerate(np.round(off / step).astype(int))}
        i0, j0 = int(np.floor(d[0] / step + 1e-9)), int(np.floor(d[1] / step + 1e-9))
        fx, fy = d[0] / step - i0, d[1] / step - j0
        c = {(a_, b_): at.get((i0 + a_, j0 + b_)) for a_ in (0, 1) for b_ in (0, 1)}
        for corners, wts, fits in (
                (((0, 0), (0, 1), (1, 0), (1, 1)), ((1 - fx) * (1 - fy), (1 - fx) * fy, fx * (1 - fy), fx * fy), True),
                (((0, 0), (1, 0), (0, 1)), (1 - fx - fy, fx, fy), fx + fy <= 1 + 1e-9),
                (((1, 1), (0, 1), (1, 0)), (fx + fy - 1, 1 - fx, 1 - fy), fx + fy >= 1 - 1e-9),
                (((0, 0), (1, 0), (1, 1)), (1 - fx, fx - fy, fy), fx >= fy - 1e-9),
                (((0, 0), (0, 1), (1, 1)), (1 - fy, fy - fx, fx), fy >= fx - 1e-9)):
            keep = [k_ for k_, w_ in enumerate(wts) if w_ > 1e-9]   # a corner with no weight need not be planned
            corners, wts = [corners[k_] for k_ in keep], [wts[k_] for k_ in keep]
            ks = [c[x] for x in corners]
            if not fits or None in ks:
                continue
            if max(np.abs(pl["place_alt_drop"][k] - pl["place_alt_drop"][ks[0]]).max() for k in ks) >= 0.3:   # not one branch
                continue
            return tuple(sum(w_ * pl[n][k] for w_, k in zip(wts, ks)) for n in ("place_alt_via", "place_alt_drop"))
        dist = np.linalg.norm(off - d, axis=1)
        k = int(dist.argmin())
        return (pl["place_alt_via"][k], pl["place_alt_drop"][k]) if dist[k] <= 0.015 else None

    def wait_fingers(t_cmd, timeout, done=lambda f: False):
        """Hold still until the Dex1-1 stops moving (range under --grip-still-rad over --grip-still s) or done(f), at most
        timeout s after t_cmd (the command time). -> (angle or None, seconds since t_cmd)"""
        seen = []
        while True:
            t = time.monotonic()
            f = finger_now()
            if f is not None:
                seen.append((t, f))
                if done(f):
                    break
                win = [x for tt, x in seen if tt >= t - a.grip_still]
                if seen[0][0] <= t - a.grip_still and max(win) - min(win) < a.grip_still_rad:
                    break
            if t - t_cmd >= timeout:
                break
            send(last["q"], last["h"]); time.sleep(period)
        return (seen[-1][1] if seen else None), time.monotonic() - t_cmd

    def grip_held(pl, t_cmd):
        """--finger-items: after the close command, wait until the fingers stop; stopped on something = held."""
        f, dt = wait_fingers(t_cmd, a.grip_timeout)
        held = f is not None and f >= a.finger_empty_below
        say(f"grip: {'no finger reading' if f is None else f'stopped at {f:.2f} rad'} after {dt:.1f} s -> {'held' if held else 'empty'}",
            "grip", angle=f, held=held)
        return held

    def release_open():
        """Over the box: open to the Dex1-1 limit and wait until the fingers are there (or stopped near it) before moving away."""
        t_cmd = time.monotonic()
        if a.sim:
            send(last["q"], HAND_MAX)
            f, dt = HAND_MAX, 0.0
        else:
            line(last["q"], last["q"], last["h"], HAND_MAX, dur=1.0)
            f, dt = wait_fingers(t_cmd, a.release_timeout, done=lambda x: x >= HAND_MAX - 0.1)
        say(f"release: opened to {'?' if f is None else f'{f:.2f}'} rad after {dt:.1f} s", "release", angle=f)

    def _pick(pl):
        """From the held pose: plan start -> open -> approach -> reach -> close -> lift.
        Without --cycle: hold until Enter, open, back to the plan start. -> "released"
        With --cycle: check the gripper part way up; empty -> open, back down the same way to the plan start -> "empty";
        held -> rest of the lift, waist turn, open, turn back, retreat to the plan start -> "held"."""
        tgt = last["q"].copy(); tgt[LEFT] = pl["start"]
        rec["placed"], rec["hist"], rec["watch"], rec["going_back"] = False, [], None, False
        rec["walked"] = []   # --carry-walk: (kind, amount) walked this task, for the way back
        rec["i_hist_chk"], rec["releasing"] = None, False
        phase("pick")
        say("-> plan start", "plan start"); line(last["q"].copy(), tgt, last["h"], last["h"], speed=a.line_speed)
        ry = float(pl.get("reach_yaw") or 0.0)   # the pick was planned with the waist turned by this much (the arm reaches further)
        if abs(ry) > 1e-6:
            say("turning waist to reach", "turning waist", deg=round(float(np.degrees(ry)), 1)); turn_waist(ry)

        def unturn():
            if abs(ry) > 1e-6:
                say("turning back"); turn_waist(-ry)
        rec["carried"] = False

        def carry_up():
            phase("carry")
            if pl["carry"] is not None and not rec["carried"]:
                say("carry"); play(pl["carry"], HAND_CLOSED, pl["dts"]["carry"])
                rec["carried"] = True

        def carry_down(h):   # the plan's retreat starts at the lifted pose
            if rec["carried"]:
                say("carry back", "carry back"); play(pl["carry"][::-1], h, pl["dts"]["carry"])
                rec["carried"] = False

        def place_item():
            """Held item from the lifted pose to the plan's place point: waist to the place yaw, arm along the place path,
            open, the same path back, waist back to the reach yaw. False if it was not done."""
            d = float(pl["place_yaw"]) - ry
            if waist_ok(float(s.waist_hold[0]) + d):
                print(f"place skipped: {waist_ok(float(s.waist_hold[0]) + d)}", flush=True)
                return False
            if abs(d) > 1e-6:
                say("turning waist", deg=round(float(np.degrees(pl["place_yaw"])), 1))
                if not turn_waist(d, abort=carrying_dropped):
                    raise Dropped("while carrying")
            if carrying_dropped():
                raise Dropped("while carrying")
            stop_watch()   # the arm leaves the check pose: no more checks
            iv = pl["place_via"] if 0 <= pl["place_via"] < len(pl["place"]) else len(pl["place"]) - 1
            say("place"); play(pl["place"][:iv + 1], HAND_CLOSED, pl["dts"]["place"])
            down = pl["place"][iv:]
            if len(down) > 1:
                say("place (down)", "place down"); play(down, HAND_CLOSED, pl["dts"]["place"])
            rec["watch"] = None
            phase("place")
            rec["releasing"] = True
            release_open()
            rec["placed"] = True
            phase("return")
            say("back from place", "place back"); play(np.concatenate([down[::-1], pl["place"][:iv][::-1]]), HAND_MAX, pl["dts"]["place"])
            if abs(d) > 1e-6:
                say("turning back"); turn_waist(-d)
            return True
        say("open"); line(tgt, tgt, last["h"], HAND_OPEN, dur=1.0)
        say("approach"); play(pl["approach"], HAND_OPEN, pl["dts"]["approach"])
        say("reach"); play(pl["reach"], HAND_OPEN, pl["dts"]["reach"])
        t_close = time.monotonic()
        say("close"); line(last["q"], last["q"], HAND_OPEN, HAND_CLOSED, dur=a.close_s)
        lift = pl["lift"]
        if a.cycle and uses_finger(pl) and not grip_held(pl, t_close):   # closed on nothing: open, back the way it came, retry
            phase("return")
            say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
            say("returning to init"); play(np.concatenate([pl["reach"][::-1], pl["approach"][::-1][1:]]), HAND_OPEN, max(pl["dts"]["reach"], pl["dts"]["approach"]))
            unturn()
            return "empty"
        if not a.cycle:
            say("lift"); play(lift, HAND_CLOSED, pl["dts"]["lift"])
            if pl["place"] is not None:
                carry_up()
            if pl["place"] is not None and place_item():   # a plan with a place: no waiting for Release; put it in the box and go back
                carry_down(HAND_OPEN)
                say("returning to init"); play(pl["retreat"], HAND_OPEN, pl["dts"]["retreat"])
                unturn()
                return "released"
            while take() is not None:   # lines typed during the motion are dropped: only an Enter after "holding" releases
                pass
            say("holding; Enter to release (back to init, then back the same way, then weight 0); Ctrl-C to stop here", "holding")
            while True:
                m = take()
                if m and m[0] == "enter":
                    break
                if m:
                    print("holding the item: only an empty line (Release) is read now", flush=True)
                send(last["q"], HAND_CLOSED); time.sleep(period)
            h = HAND_CLOSED
            if not a.keep_closed:   # let go where the item was lifted (over the basket), then go back with an empty, open gripper
                say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
                h = HAND_OPEN
            phase("return")
            carry_down(h)
            say("returning to init"); play(pl["retreat"], h, pl["dts"]["retreat"])
            unturn()
            return "released"
        i_chk = len(lift) - 1
        say("lift"); play(lift, HAND_CLOSED, pl["dts"]["lift"])
        phase("check")
        say("to the check pose", "check pose"); play(pl["carry"], HAND_CLOSED, pl["dts"]["carry"])
        rec["carried"] = True
        while take() is not None:
            pass
        i_hist_chk = rec["i_hist_chk"] = len(rec["hist"])   # the check pose, over the basket: a drop or a Stop later goes back to it
        min_z = None if pl["rim"] is None else pl["rim"] + a.check_above
        if not check_grasp(pl, "check pose", min_z):
            phase("return")
            say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
            say("returning to init"); play(back_from_check(pl), HAND_OPEN, max(pl["dts"].values()))
            rec["carried"] = False
            unturn()
            return "empty"
        phase("carry")
        rec["watch"], rec["finger_min"] = uses_finger(pl), None
        rec["carry_watch"] = CarryWatch(pl, min_z)
        if carry_walk is not None:
            return carry_and_walk(pl, lift, i_chk, i_hist_chk)
        try:
            if pl["place"] is not None and place_item():
                carry_down(HAND_OPEN)
                say("returning to init"); play(pl["retreat"], HAND_OPEN, pl["dts"]["retreat"])
                unturn()
                return "held"
            turned = 0.0
            more = a.waist_deg - float(np.degrees(ry))   # the waist is already at the reach yaw: the rest of the way to --waist-deg
            if abs(a.waist_deg) > 1e-6 and abs(more) > 0.5:
                # With the arm lifted nothing is in the way of the turn, so the plan's turn check (pl["turn"], printed by
                # check_plan) does not stop it. Only the yaw limit does.
                if waist_ok(float(s.waist_hold[0]) + np.radians(more)):
                    print(f"waist turn skipped: {waist_ok(float(s.waist_hold[0]) + np.radians(more))}", flush=True)
                else:
                    say("turning waist", deg=a.waist_deg)
                    if not turn_waist(np.radians(more), abort=carrying_dropped):
                        raise Dropped("while carrying")
                    turned = np.radians(more)
            if carrying_dropped():
                raise Dropped("while carrying")
            stop_watch()
            rec["watch"] = None
        except Dropped as e:
            stop_watch()
            moved = isinstance(e, BoxMoved)
            rec["drop_stage"], rec["watch"], rec["going_back"] = e.args[0], None, True
            phase("return")
            # the same way back to the check pose over the basket (holds skipped), open there, then back to init as an empty try
            hs = rec["hist"][i_hist_chk:]
            keep = [k for k in range(len(hs)) if k == 0 or np.abs(hs[k][1] - hs[k - 1][1]).max() > 1e-6 or np.abs(hs[k][3] - hs[k - 1][3]).max() > 1e-6]
            say("box moved: going back the same way" if moved else f"dropped {e.args[0]}: going back the same way")
            for j in range(len(keep) - 1, -1, -1):
                t_k, q_k, _, w_k = hs[keep[j]]
                s.waist_hold = w_k.copy()
                send(q_k.copy(), HAND_CLOSED)
                time.sleep(min(0.1, t_k - hs[keep[j - 1]][0]) if j > 0 else 0.0)
            say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
            say("returning to init"); play(back_from_check(pl), HAND_OPEN, max(pl["dts"].values()))
            rec["carried"] = False
            unturn()
            return "box moved" if moved else "dropped"
        phase("place")
        say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
        hold_still(0.5)   # the item falls
        phase("return")
        if turned:
            say("turning back"); turn_waist(-turned)
        carry_down(HAND_OPEN)
        say("returning to init"); play(pl["retreat"], HAND_OPEN, pl["dts"]["retreat"])
        unturn()
        return "held"

    def carry_and_walk(pl, lift, i_chk, i_hist_chk):
        """--carry-walk carry, after a passed check at the check pose (the arm keeps it): the step back and the turn, the
        waist where the pick left it, the carry checks going on. Then the arm holds for the place.
        -> "empty" (fingers closed during the walk: walked back, retry), "dropped" (--carry-empties empties: the walk stops,
        walked back) or "carried" (Release while holding: walked back, opened over the basket, at init). A Stop raises
        Stopped: pick() walks back first."""
        rec["walked"] = []
        if pl["carry"] is not None and not rec["carried"]:
            say("carry"); play(pl["carry"], HAND_CLOSED, pl["dts"]["carry"])
            rec["carried"] = True
        if pl["place"] is not None:
            print("carry walk: the plan has a place: not used (the place starts from where the walk ends)", flush=True)
        back_m, turn = carry_walk
        if a.sim and a.sim_drop_at == "carry":   # --sim: the item falls on the way; the finger watch finds it after the walk
            s.drop_item()
        try:
            walk(-back_m, turn, "carry", abort=carrying_dropped)
        except WalkRefused as e:   # the robot stands where the refused command left it: hold the item there for a person
            rec["watch"] = None
            say(f"{e}: holding the item here", "walk refused")
            print(f"task: failed {e}", flush=True); ev("task", result="failed", why=str(e))
            wait_enter("holding (walk refused); Enter (Release) walks back what was walked, opens over the basket, goes back to init")
            rec["going_back"] = True
            phase("return")
            home_over_basket(pl, lift, i_chk, i_hist_chk, "walking back")
            rec["going_back"] = False
            return "walk refused"
        fm = rec.get("finger_min")
        rec["watch"] = None
        dropped = carrying_dropped()
        stop_watch()
        if dropped:
            rec["going_back"], rec["drop_stage"] = True, "while carrying"
            phase("return")
            home_over_basket(pl, lift, i_chk, i_hist_chk, "walking back")
            rec["going_back"] = False
            return "dropped"
        if uses_finger(pl) and fm is not None and fm < a.finger_empty_below:   # the finger watch: the item fell on the way
            rec["going_back"] = True
            phase("return")
            say(f"carry: the fingers closed to {fm:.2f} rad during the walk: walking back", "carry empty", finger=fm)
            home_over_basket(pl, lift, i_chk, i_hist_chk, "walking back")
            rec["going_back"] = False
            return "empty"
        what = f"back {back_m:.2f} m, {'right' if turn < 0 else 'left'} {abs(np.degrees(turn)):.0f} deg"
        say(f"carry: done ({what}); holding for the place", "carried", back=back_m, turn_deg=round(float(np.degrees(turn)), 1))
        print(f"task: carried {pl.get('item') or ''}".rstrip(), flush=True); ev("task", result="carried", item=pl.get("item"))
        wait_enter("holding; Enter (Release) walks back, opens over the basket and goes back to init; Stop walks back and holds at init")
        rec["going_back"] = True
        phase("return")
        home_over_basket(pl, lift, i_chk, i_hist_chk, "walking back")
        rec["going_back"] = False
        return "carried"

    def wait_enter(text):
        """Hold the arm where it is until an empty line (Release). A "stop" line raises Stopped (through send).
        --sim: this Release takes the same way back as on the robot, not sim_back (which opens where the hand is)."""
        while take() is not None:   # lines typed during the motion are dropped: only an Enter after "holding" releases
            pass
        say(text, "holding")
        while True:
            m = take()
            if m and m[0] == "enter":
                rec["sim_stop"] = False
                return
            if m:
                print("holding: only an empty line (Release) or stop is read now", flush=True)
            if a.sim and rec.get("sim_stop"):   # the reader marks a Release in a task for sim_back: the Enter is read above
                time.sleep(period)
                continue
            send(last["q"], last["h"]); time.sleep(period)

    def home_over_basket(pl, lift, i_chk, i_hist_chk, what):
        """After a carry walk: walk back, the arm the same way back to the check pose over the basket, open there, then to
        init as after an empty check (the carry path backwards, then the plan's retreat)."""
        say(what); walk_back("back")
        hs = rec["hist"][i_hist_chk:]
        if len(hs):
            say("back the same way to the basket"); back_along(hs, last["h"])
        if last["h"] is None or last["h"] < HAND_OPEN - 0.5:
            say("opening"); line(last["q"], last["q"], last["h"] if last["h"] is not None else HAND_CLOSED, HAND_OPEN, dur=1.0)
            hold_still(0.5)   # the item falls into the basket
        say("returning to init"); play(back_from_check(pl), HAND_OPEN, max(pl["dts"].values()))
        rec["carried"] = False
        ry = float(pl.get("reach_yaw") or 0.0)
        if abs(ry) > 1e-6:
            say("turning back"); turn_waist(-ry)

    def sim_back():
        """--sim Release: open, the motion since the task start (or since the start of the run) backwards at its own
        timing, then --pre-path backwards if the arm was at init."""
        rec["sim_back"] = True
        if last["h"] is None or last["h"] < HAND_OPEN - 0.5:
            say("opening"); line(last["q"], last["q"], last["h"] if last["h"] is not None else HAND_CLOSED, HAND_OPEN, dur=1.0)
        i0 = rec.get("sim_i_init")
        rows = np.array(s.rows[i0 if i0 is not None else 0:], float)
        if len(rows) > 1:   # only the rows where something moved: the waits and holds are not played back
            mv = np.r_[True, np.abs(np.diff(rows[:, 1:19], axis=0)).max(1) > 1e-6]
            rows = rows[mv]
        if len(rows) > 1:
            say("returning to init" if i0 is not None else "returning the same way")
            for k in range(len(rows) - 1, -1, -1):
                s.waist_hold = rows[k, 16:19].copy()
                send(rows[k, 1:15].copy(), HAND_OPEN)
                time.sleep(min(0.1, rows[k, 0] - rows[k - 1, 0]) if k > 0 else 0.0)
        if i0 is not None and pre is not None:   # the task started at init: then the init path backwards
            say("returning the same way"); along(pre[::-1], HAND_OPEN)
        say("back at the start")

    def scan_deg(cmd):
        """ "scan <deg>" -> deg; "scan back" or "scan 0" -> 0.0 (back to where the scan started); else None (printed)"""
        parts = cmd.split()
        if len(parts) == 2 and parts[1] == "back":
            return 0.0
        try:
            deg = float(parts[1]) if len(parts) == 2 else None
        except ValueError:
            deg = None
        if deg is None:
            print("scan: refused (expected: scan <deg>, or scan back)", flush=True)
        elif waist_ok(rec["scan_yaw0"] + np.radians(deg)):   # the yaw limit and at most WAIST_MAX_DEG from init
            print(f"scan: refused ({waist_ok(rec['scan_yaw0'] + np.radians(deg))})", flush=True)
            deg = None
        return deg

    def scan(cmd):
        """At init with no task: "scan <deg>" turns the waist yaw to <deg> with the arms held and holds still for the head
        camera. Another "scan <deg>" turns on to that angle; "scan back" (or "scan 0"), --scan-timeout without a scan line,
        Stop or Release turn back to where the scan started."""
        rec["scan_yaw0"] = yaw0 = float(s.waist_hold[0])
        deg = scan_deg(cmd)
        if deg is None:
            return
        if deg == 0.0:
            print("scan: back", flush=True)   # not scanning: already there
            return
        rec["scanning"], rec["scan_stop"], rec["scan_release"] = True, False, False
        why = None
        while deg:
            say(f"scan: turning to {deg:g}", "scan", deg=deg)
            if not turn_waist(yaw0 + np.radians(deg) - float(s.waist_hold[0]), abort=lambda: rec["scan_stop"] or rec["scan_release"]):
                why = "Stop" if rec["scan_stop"] else "Release"
                break
            hold_still(a.scan_settle)
            yaw = float(s.measured_q([12])[0])
            say(f"scan: at {deg:g} (still, waist {yaw:.3f} rad)", "scan still", deg=deg, waist=round(yaw, 4))
            t0, deg = time.monotonic(), None
            while why is None and deg is None:
                m = take()
                if m and m[0] == "other" and m[1].split()[0] == "scan":
                    deg = scan_deg(m[1])   # None (refused): keep holding here
                    if deg is not None:
                        break
                    continue
                if m and m[0] == "enter":
                    inbox.put(m)   # the Release runs once the waist is back
                if m and m[0] == "plan":
                    print("plan refused: scanning (send scan back first)", flush=True)
                elif m and m[0] == "other":
                    print(f"scan: ignored while scanning: {m[1][:60]!r}", flush=True)
                if rec["scan_stop"] or rec["scan_release"]:
                    why = "Stop" if rec["scan_stop"] else "Release"
                elif time.monotonic() - t0 > a.scan_timeout:
                    why = f"no scan line in {a.scan_timeout:g} s"
                else:
                    send(last["q"], last["h"]); time.sleep(period)
            if why:
                break
        if why:
            print(f"scan: {why}: turning back", flush=True)
        turn_waist(yaw0 - float(s.waist_hold[0]))
        rec["scanning"] = False
        say("scan: back", "scan back")

    def back_along(hs, h):
        """Commands hs (this task's history: t, q, hand, waist) backwards, holds skipped, at their own pace, hand h."""
        keep = [k for k in range(len(hs)) if k == 0 or np.abs(hs[k][1] - hs[k - 1][1]).max() > 1e-6 or np.abs(hs[k][3] - hs[k - 1][3]).max() > 1e-6]
        for j in range(len(keep) - 1, -1, -1):
            t_k, q_k, _, w_k = hs[keep[j]]
            s.waist_hold = w_k.copy()
            send(q_k.copy(), h)
            time.sleep(min(0.1, t_k - hs[keep[j - 1]][0]) if j > 0 else 0.0)

    def pick(pl):
        """_pick(), and on a "stop" line: hold, open (past the basket: first back to the lift-check pose over it), the task's
        own motion backwards to init. -> _pick's result, or "stopped" """
        try:
            return _pick(pl)
        except Stopped:
            pass
        finally:
            stop_watch()
        rec["going_back"], rec["watch"], rec["stop"] = True, None, False
        p = rec.pop("check_proc", None)
        if p is not None and p.poll() is None:
            p.kill()
        say(f"stop: holding, then back to init (at {rec.get('phase')})", "stop")
        hold_still(0.3)
        phase("return")
        if rec.get("walked"):   # --carry-walk: the feet first, back to where the pick was planned
            say("walking back"); walk_back("back")
        hs = list(rec["hist"])
        k = rec.get("i_hist_chk")
        if rec.get("placed") or rec.get("releasing"):   # let go over the box already: open fully, then all the way back
            h = max(last["h"], HAND_OPEN)
            if h > last["h"] + 1e-6:
                line(last["q"], last["q"], last["h"], h, dur=1.0)
        else:
            if last["h"] < HAND_OPEN - 0.5 and k is not None and len(hs) > k:   # past the basket with the item: back over it first
                say("back the same way to the basket"); back_along(hs[k:], last["h"]); hs = hs[:k]
            h = HAND_OPEN
            if last["h"] < HAND_OPEN - 0.5:
                say("opening"); line(last["q"], last["q"], last["h"], HAND_OPEN, dur=1.0)
        say("returning to init the same way"); back_along(hs, h)
        say("back at init (Stop)")
        return "stopped"

    if a.sim:
        import signal

        def on_sigint(sig, frame):   # first Ctrl-C: the way back (SimRelease at the next command); second: at once
            if rec.get("sim_stop") or rec.get("sim_back"):
                raise KeyboardInterrupt
            rec["sim_stop"] = True
        signal.signal(signal.SIGINT, on_sigint)

    n_placed = n_empty = 0
    try:
        s.engage()
        while s.mode != "engaged":
            send(cur, hand); time.sleep(period)
        rec["yaw_init"] = float(s.waist_hold[0])   # waist turns stay within WAIST_MAX_DEG of this
        if pre is not None:
            phase("init")
            if not (a.sim and a.sim_at_init):
                say("init path"); along(pre, hand, hand_init)
        if a.wait_plan:
            while True:
                if hold is not None and np.abs(last["q"][LEFT] - hold).max() > 1e-6:
                    tgt = last["q"].copy(); tgt[LEFT] = hold
                    line(last["q"].copy(), tgt, last["h"], last["h"], speed=a.line_speed)
                if a.sim:
                    rec["sim_i_init"] = len(s.rows)   # the way back on Release starts by undoing what came after this
                print("at init; waiting for plan", flush=True)
                while True:
                    m = take()
                    if m is None:
                        send(last["q"], last["h"]); time.sleep(period)
                        continue
                    if m[0] == "other" and m[1].split()[0] == "scan":
                        scan(m[1])
                        continue
                    if m[0] == "other":
                        print(f"unknown line: {m[1][:80]!r} (expected: plan <ikplan npz> [<attempt folder>], or an empty line)", flush=True)
                        continue
                    break
                if m[0] == "enter":
                    break
                _, pl, why, A = m
                if pl is not None:
                    if pl["waist"] is not None and waist_gap(pl):
                        why.append(waist_gap(pl))
                    y_reach = float(s.waist_hold[0]) + float(pl.get("reach_yaw") or 0.0)
                    for y, what in ((y_reach, "reach"), (y_reach + (pl["place_yaw"] - float(pl.get("reach_yaw") or 0.0) if pl["place"] is not None else 0.0), "place")):
                        if waist_ok(y):
                            why.append(f"{what} turn: {waist_ok(y)}")
                    gap = float(np.abs(last["q"][LEFT] - pl["start"]).max())
                    if gap > a.end_tol:
                        why.append(f"plan start is {gap:.3f} rad from the held pose (tolerance {a.end_tol})")
                if why:
                    print("plan refused: " + "; ".join(why), flush=True)
                    if A:
                        A.event("refused", reason="; ".join(why)[:200])
                    if a.sim:
                        print("task: failed plan refused: " + "; ".join(why), flush=True)
                    continue
                rec["A"] = A
                print(f"plan accepted: {pl['path']}", flush=True)
                rec["stop"] = False
                rec["in_task"], rec["item"] = True, pl["item"]
                if a.sim:
                    rec["sim_plan"] = pl["path"]
                    s.set_item(pl["item_box"], pl.get("item"))
                res = pick(pl)
                rec["hist"] = None
                if res == "empty":   # not the end of the task: the caller plans the same task again
                    rec["in_task"] = False
                    print("task: retry (nothing in the gripper)", flush=True); ev("task", result="retry", item=pl["item"])
                    sim_video()
                elif res == "box moved":   # not the end of the task: the conductor scans the boxes and plans again
                    rec["in_task"] = False
                    print("task: retry box moved", flush=True); ev("task", result="retry", why="box moved", item=pl["item"])
                    sim_video()
                elif res == "dropped":   # the item fell after the lift: never a done
                    task_end(False, f"dropped {rec['drop_stage']}")
                elif res == "stopped":
                    task_end(False, "stopped (Stop)")
                elif res in ("carried", "walk refused"):   # task line already printed; the Release that ended the hold ends the run
                    rec["in_task"] = False
                    phase("init")
                    say(f"cycle done: {res} (Release: back the same way, then weight 0)", "cycle done", result=res)
                    break
                else:
                    task_end(rec["placed"], "" if rec["placed"] else ("no place target: dropped over the basket" if pl["place"] is None
                                                                       else "place skipped: dropped over the basket"))
                phase("init")
                if not a.cycle:
                    break
                n_placed, n_empty = n_placed + (res == "held"), n_empty + (res == "empty")
                say(f"cycle done: {res} (placed {n_placed}, empty {n_empty})", "cycle done", result=res, placed=n_placed, empty=n_empty)
                rec["A"] = None   # one pick per task: back at init, waiting for the plan of the next task (or of the same one after "retry")
        else:
            rec["stop"] = False
            rec["in_task"], rec["item"] = True, plan["item"]
            if a.sim:
                rec["sim_plan"] = plan["path"]
                rec["sim_i_init"] = len(s.rows)
                s.set_item(plan["item_box"], plan.get("item"))
            res = pick(plan)
            rec["hist"] = None
            if a.cycle:
                say(f"cycle done: {res}", "cycle done", result=res)
            if res == "empty":
                rec["in_task"] = False
                print("task: retry (nothing in the gripper)", flush=True); ev("task", result="retry", item=plan["item"])
                sim_video()
            elif res == "box moved":
                rec["in_task"] = False
                print("task: retry box moved", flush=True); ev("task", result="retry", why="box moved", item=plan["item"])
                sim_video()
            elif res == "dropped":
                task_end(False, f"dropped during {rec['drop_stage']}")
            elif res == "stopped":
                task_end(False, "stopped (Stop)")
            elif res in ("carried", "walk refused"):
                pass   # task line already printed
            else:
                task_end(rec["placed"], "" if rec["placed"] else "no place target or place skipped: dropped over the basket")
        if pre is not None:
            rec["sim_back"] = True   # --sim: already the way back (a Ctrl-C now ends at once)
            say("returning the same way"); along(pre[::-1], last["h"])
            if a.sim:
                say("back at the start")
    except SimRelease:
        task_end(False, "stopped (Release): going back to the start")
        try:
            sim_back()
        except KeyboardInterrupt:
            print("stopped where the arm is (second Ctrl-C)", flush=True)
        sim_video()
    except KeyboardInterrupt:
        task_end(False, "stopped (Ctrl-C / Release): weight 0 where the arm is")
    except Exception as e:
        task_end(False, f"error: {type(e).__name__}: {e}"[:200])
        raise
    finally:
        s.release()
        while s.busy():
            s.update(last["q"]); time.sleep(period)
        print("released (weight 0)", flush=True); ev("released")
        for p in rec.get("sim_render", []):   # --sim: the last task's video is written before the process ends
            p.wait()


if __name__ == "__main__":
    main()
