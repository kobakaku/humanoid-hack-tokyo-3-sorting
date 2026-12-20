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

--carry-walk BACK,TURN (with --cycle): carry after a passed lift check is: the rest of the lift, the planned carry raise, a step
BACK m backwards and a turn of the whole robot by TURN deg (negative = right) with Unitree's gait (LocoClient), the arm,
waist and gripper held. The waist does not turn in carry and nothing is placed: the arm holds there ("holding"), prints
"task: carried <item>" and waits. Release (an empty line) then walks back, goes back over the basket, opens there, goes
back to init and ends as a Release at init (the init path backwards, weight 0). Stop walks back too, then holds at init.
A finger-checked item whose fingers closed below --finger-empty-below during the walk walks back and ends in a retry.
The walking service must answer at the start, else nothing is sent. --sim: the walk is printed and timed, nothing moves.

--sim: the same flow on a simulated robot (sim.py): nothing is sent (no DDS, no rt/arm_sdk, no Dex1). It starts at the
first point of --pre-path (default sim_path_init.json: from the arms down; --hold-pose defaults to the saved init pose),
waist 0, and follows the commands at the real timing. Release (an empty line, or the first Ctrl-C, at any stage) plays
the way back instead of dropping the weight: open the gripper if it is closed, the task's own motion backwards to init,
--pre-path backwards to its start, then "released (weight 0)". A second Ctrl-C ends at once. The grasp check always says held. A refused plan also prints "task: failed plan refused: <why>". The simulated
joints go to --sim-state (sim.py says the format) and to live.json; after each task a MuJoCo video is rendered and
"sim video: <mp4>" is printed when it is written.
"""
import argparse, json, os, queue, shlex, sys, threading, time, subprocess
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import walk as real_walk   # --carry-walk: the step and the turn (LocoClient)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drop_box as DB  # noqa: E402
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
        print(chk("carry", carry) + " (raises the item before the waist turns)")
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
              check_shift=float(P["check_shift"]) if "check_shift" in P.files else 0.0,
              check_i=int(P["check_i"]) if "check_i" in P.files else -1,   # lift index the planner chose for the grasp check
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
    ap.add_argument("--check-tip-above-rim", type=float, default=0.12, help="--cycle, a plan without check_i: the lift pauses for the check at "
                    "the first lift mark with the fingertips this far above the basket rim (else at the top of the lift) [m]")
    ap.add_argument("--check-timeout", type=float, default=10.0)
    ap.add_argument("--check-unknown", choices=["held", "empty"], default="empty", help="--cycle: what the lift check assumes when the camera gives no answer "
                    "(not visible, timeout, error); empty: open over the basket and retry. Later checks keep going on no answer")
    ap.add_argument("--check-settle", type=float, default=0.5, help="--cycle: every check first holds the arm still this long [s]")
    ap.add_argument("--check-above", type=float, default=0.04, help="--cycle: the camera check ignores points lower than this above the basket rim "
                    "(the box rim for the check right before opening) [m]")
    ap.add_argument("--finger-items", default="pringles,caramel", help="--cycle: items whose Dex1-1 angle is a second check (comma separated "
                    "item keys); not for a bag that squashes flat")
    ap.add_argument("--grip-squeeze", type=float, default=1.2, help="--cycle, --finger-items: while closing and holding, the Dex1-1 target is "
                    "never more than this far past where the fingers are [rad], so they press with a limited force instead of the motor's "
                    "full one (which dents a can); 0 = close fully as for a bag")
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
    ap.add_argument("--sim-drop-at", choices=["lift", "carry", "place"], default=None, help="--sim: the grasp check at this point says empty "
                    "(lift: retry; carry, place: dropped)")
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

    def walk(dist, dyaw, what):
        """Step by dist [m] (+ forward, - back), then turn the whole robot by dyaw [rad] (+ left, - right) with Unitree's gait
        (real/walk.py). The arm, waist and gripper targets are sent every period meanwhile, so the arm holds. What was
        walked is added to rec["walked"], also when a Stop or an error ends it early.
        --sim: printed and timed only; the simulated robot does not move."""
        for kind, v, amount in (("step", a.walk_speed, dist), ("turn", a.turn_speed, dyaw)):
            if abs(amount) < 1e-3:
                continue
            T = abs(amount) / v
            say(f"{what}: {kind} {'%+.2f m' % amount if kind == 'step' else '%+.0f deg' % np.degrees(amount)} "
                f"({T:.1f} s{', sim: not moving' if a.sim else ''})", "walk", kind=kind, amount=round(float(amount), 3))
            if a.sim:
                t0 = time.monotonic()
                try:
                    hold_still(T)
                finally:
                    rec["walked"].append((kind, amount * min(1.0, (time.monotonic() - t0) / T)))
                continue
            try:
                done = real_walk.move(loco, kind, amount, v, lambda: (send(last["q"], last["h"]), time.sleep(period)), imu_yaw,
                                      log=lambda t: print(f"{what}: {t}", flush=True))
            except BaseException as e:
                rec["walked"].append((kind, getattr(e, "done", 0.0)))
                raise
            rec["walked"].append((kind, done))
        hold_still(a.walk_settle)   # the gait settles before anything else moves

    def walk_back(what):
        """Undo rec["walked"] in reverse order: the turn back, then the step the other way."""
        steps, rec["walked"] = list(rec.get("walked") or []), []
        defer = rec.pop("defer", None)   # walked after the drop, undone last: kept in the robot's current frame
        for kind, done in steps[::-1]:
            if kind == "turn":
                walk(0.0, -done, what)
                if defer is not None:
                    c, sn = np.cos(done), np.sin(done)
                    defer = np.array([c * defer[0] - sn * defer[1], sn * defer[0] + c * defer[1]])
            elif kind == "xy":
                walk_xy(-done[0], -done[1], what)
            else:
                walk(-done, 0.0, what)
        if defer is not None and np.hypot(*defer) > 0.005:
            walk_xy(-defer[0], -defer[1], what)
        rec["walked"] = []

    def walk_xy(dx, dy, what):
        """Forward dx and left dy at once (drop_box.walk_xy), in pieces of at most STEP_FAR, arm held; adds to rec["walked"]."""
        n = max(1, int(np.ceil(max(abs(dx), abs(dy)) / DB.STEP_FAR - 1e-9)))
        for _ in range(n):
            px, py = dx / n, dy / n
            T = max(abs(px), abs(py)) / DB.SPEED
            if T < 0.05:
                continue
            say(f"{what}: walk {px:+.3f} m forward, {py:+.3f} m left ({T:.1f} s{', sim: not moving' if a.sim else ''})", "walk",
                kind="xy", dx=round(px, 3), dy=round(py, 3))
            t0 = time.monotonic()
            try:
                if a.sim:
                    hold_still(T)
                else:
                    DB.walk_xy(loco, px, py, DB.SPEED, lambda: (send(last["q"], last["h"]), time.sleep(period)))
            finally:
                f = min(1.0, (time.monotonic() - t0) / T)
                rec["walked"].append(("xy", (px * f, py * f)))
            hold_still(a.walk_settle)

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

    def check_grasp(pl, where="lift", min_z=None):
        """Is the item in the gripper? The arm stops and holds still for --check-settle s, then a fresh picture (hand_check.py)
        and, for the --finger-items, the Dex1-1 angle (closed on nothing = near 0).
        lift: held only if every signal says held; unknown is empty (--check-unknown).
        carry / place (after a passed lift check): only a clear empty stops; unknown is kept (the hand may be out of the head
        camera's view over the boxes).
        Prints "grasp check <where>: held|empty|unknown|unknown (kept) (...)". -> True (go on) / False (empty)"""
        say(f"checking grasp {where}")
        hold_still(a.check_settle)   # stop and let the arm and the item settle before the picture
        words = [f"still {a.check_settle:g} s"]
        cam, info = None, ""
        if a.sim:
            if a.sim_drop_at == where:
                s.drop_item()
            cam, info = a.sim_drop_at != where, "sim" + (", --sim-drop-at" if a.sim_drop_at == where else "")
        else:
            cmd = shlex.split(check_cmd)
            if cmd and check_auto:   # hand_check.py: points above min_z only; its picture goes into the attempt folder
                if min_z is not None:
                    cmd += ["--min-z", f"{min_z:.3f}"]
                if rec["A"]:
                    cmd += ["--save", str(Path(rec["A"].dir) / f"hand_check_{where}.png")]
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
            if rec["A"] and (Path(rec["A"].dir) / f"hand_check_{where}.png").exists():   # the page shows the latest as hand_check.png
                try:
                    import shutil
                    shutil.copyfile(Path(rec["A"].dir) / f"hand_check_{where}.png", Path(rec["A"].dir) / "hand_check.png")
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
        elif where != "lift":   # after a passed lift check: an unknown camera is not a reason to stop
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
        if held and a.grip_squeeze > 0:   # hold it there with the limited force: every later HAND_CLOSED of this pick is this target
            globals()["HAND_CLOSED"] = max(0.0, float(f) - a.grip_squeeze)
            send(last["q"], HAND_CLOSED)
            print(f"grip: held with the target {HAND_CLOSED:.2f} rad ({a.grip_squeeze:g} rad past the fingers)", flush=True)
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
                say("turning waist", deg=round(float(np.degrees(pl["place_yaw"])), 1)); turn_waist(d)
            if a.cycle and not check_grasp(pl, "carry", None if pl["rim"] is None else pl["rim"] + a.check_above):
                raise Dropped("carry")
            iv = pl["place_via"] if 0 <= pl["place_via"] < len(pl["place"]) else len(pl["place"]) - 1
            say("place"); play(pl["place"][:iv + 1], HAND_CLOSED, pl["dts"]["place"])
            # checked right above the box, before going down to the release height: there the head camera still sees the hand
            if a.cycle and not check_grasp(pl, "place", pl["place_xyz"][2] + a.check_above if pl["place_xyz"] else None):
                raise Dropped("place")
            down = pl["place"][iv:]
            if a.cycle and iv < len(pl["place"]) - 1:
                alt = box_check(pl)   # None: as planned; else (via, drop) for the moved box
                if alt is not None:
                    shift = jline(pl["place"][iv], alt[0])
                    down = np.concatenate([shift, jline(alt[0], alt[1])[1:]])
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
        globals()["HAND_CLOSED"] = 0.0   # a soft grip of the pick before may have raised it
        say("close")
        if a.cycle and uses_finger(pl) and a.grip_squeeze > 0:
            # a can or a box: the same ramp, but the target stops --grip-squeeze past the measured fingers once they meet the item
            n_close = max(1, int(round(a.close_s / period)))
            for k_close in range(1, n_close + 1):
                f_now = finger_now()
                ramp = HAND_OPEN * (1.0 - k_close / n_close)
                send(last["q"], ramp if f_now is None else max(ramp, f_now - a.grip_squeeze)); time.sleep(period)
        else:
            line(last["q"], last["q"], HAND_OPEN, HAND_CLOSED, dur=a.close_s)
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
        if 0 <= pl["check_i"] < len(lift):   # the planner's choice: where the head camera can judge the hand
            i_chk = pl["check_i"]
        else:   # an older plan: the first lift mark with the fingertips --check-tip-above-rim over the rim, else the top of the lift
            i_chk = len(lift) - 1
            if pl["rim"] is not None and pl["waist"] is not None:
                from real import hand_view as hv
                for up, ix in pl["lift_marks"]:
                    T = hv.gripper_base(q_left=lift[int(ix)], qw=pl["waist"])
                    if T[2, 3] + hv.TIP_X * T[2, 0] >= pl["rim"] + a.check_tip_above_rim:
                        i_chk = int(ix)
                        break
        if pl["check_shift"] > 0:
            print(f"check pose shifted by {pl['check_shift']:.2f} m toward the image centre", flush=True)
        say("lift"); play(lift[:i_chk + 1], HAND_CLOSED, pl["dts"]["lift"])
        while take() is not None:
            pass
        phase("check")
        i_hist_chk = rec["i_hist_chk"] = len(rec["hist"])   # the arm is over the basket here: a drop or a Stop later goes back to this pose
        if not check_grasp(pl, "lift", None if pl["rim"] is None else pl["rim"] + a.check_above):
            phase("return")
            say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
            # checked at the top of the lift: the plan's retreat starts there. Lower: back the way it came (known clear).
            back = pl["retreat"] if i_chk == len(lift) - 1 else np.concatenate([lift[:i_chk + 1][::-1], pl["reach"][::-1][1:], pl["approach"][::-1][1:]])
            say("returning to init"); play(back, HAND_OPEN, max(pl["dts"].values()))
            unturn()
            return "empty"
        phase("carry")
        rec["watch"], rec["finger_min"] = uses_finger(pl), None
        if carry_walk is not None:
            return carry_and_walk(pl, lift, i_chk, i_hist_chk)
        try:
            if i_chk < len(lift) - 1:
                say("lift (rest)", "lift"); play(lift[i_chk + 1:], HAND_CLOSED, pl["dts"]["lift"])
            carry_up()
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
                    say("turning waist", deg=a.waist_deg); turn_waist(np.radians(more)); turned = np.radians(more)
            if not check_grasp(pl, "carry", None if pl["rim"] is None else pl["rim"] + a.check_above):
                raise Dropped("carry")
            rec["watch"] = None
        except Dropped as e:
            moved = isinstance(e, BoxMoved)
            rec["drop_stage"], rec["watch"], rec["going_back"] = e.args[0], None, True
            phase("return")
            # the same way back to the check pose over the basket (holds skipped), open there, then back to init as an empty try
            hs = rec["hist"][i_hist_chk:]
            keep = [k for k in range(len(hs)) if k == 0 or np.abs(hs[k][1] - hs[k - 1][1]).max() > 1e-6 or np.abs(hs[k][3] - hs[k - 1][3]).max() > 1e-6]
            say("box moved: going back the same way" if moved else f"dropped during {e.args[0]}: going back the same way")
            for j in range(len(keep) - 1, -1, -1):
                t_k, q_k, _, w_k = hs[keep[j]]
                s.waist_hold = w_k.copy()
                send(q_k.copy(), HAND_CLOSED)
                time.sleep(min(0.1, t_k - hs[keep[j - 1]][0]) if j > 0 else 0.0)
            say("opening"); line(last["q"], last["q"], HAND_CLOSED, HAND_OPEN, dur=1.0)
            back = pl["retreat"] if i_chk == len(lift) - 1 else np.concatenate([lift[:i_chk + 1][::-1], pl["reach"][::-1][1:], pl["approach"][::-1][1:]])
            say("returning to init"); play(back, HAND_OPEN, max(pl["dts"].values()))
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
        """--carry-walk carry, after a passed lift check: the rest of the lift and the planned carry raise (the item clears
        the basket rim), then the step back and the turn, the waist where the pick left it. Then the arm holds for the place.
        -> "empty" (fingers closed during the walk: walked back, retry) or "carried" (Release while holding: walked back,
        opened over the basket, at init). A Stop raises Stopped: pick() walks back first."""
        rec["walked"] = []
        if i_chk < len(lift) - 1:
            say("lift (rest)", "lift"); play(lift[i_chk + 1:], HAND_CLOSED, pl["dts"]["lift"])
        if pl["carry"] is not None:
            say("carry"); play(pl["carry"], HAND_CLOSED, pl["dts"]["carry"])
        if pl["place"] is not None:
            print("carry walk: the plan has a place: not used (the place starts from where the walk ends)", flush=True)
        back_m, turn = carry_walk
        if a.sim and a.sim_drop_at == "carry":   # --sim: the item falls on the way; the finger watch finds it after the walk
            s.drop_item()
        try:
            walk(-back_m, turn, "carry")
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
        while True:
            box = wait_enter("holding; Enter (Release) walks back, opens over the basket and goes back to init; drop N walks to "
                             "box N and drops; Stop walks back and holds at init", drops=True)
            if box is None or drop_into_box(box):
                break
        rec["going_back"] = True
        phase("return")
        if rec["placed"]:   # arms already down by the waist
            say("walking back"); walk_back("back")
            ry = float(pl.get("reach_yaw") or 0.0)
            if abs(ry) > 1e-6:
                say("turning back"); turn_waist(-ry)
        else:
            home_over_basket(pl, lift, i_chk, i_hist_chk, "walking back")
        rec["going_back"] = False
        return "carried"

    def drop_into_box(box):
        """From the carried hold: look-and-walk rounds until the pads are over box's opening, open, arms down by the waist
        (--pre-path backwards). False (still holding, nothing opened) when refused."""
        if a.sim and not os.environ.get("DROP_SIM_XYZ"):
            say("drop: no camera in sim; still holding", "drop refused"); return False
        if pre is None:
            say("drop: needs --pre-path for the arms-down pose; still holding", "drop refused"); return False
        q29 = lambda: s.measured_q(list(range(29)))  # noqa: E731
        tick = lambda: (send(last["q"], last["h"]), time.sleep(period))  # noqa: E731
        if a.sim:
            sim_xyz = np.array([float(v) for v in os.environ["DROP_SIM_XYZ"].split(",")])
            look = lambda: ({}, sim_xyz - np.array(sum((np.array(d) for k, d in rec["walked"] if k == "xy"), np.zeros(2)).tolist() + [0.0]),  # noqa: E731
                            "sim", None)
        else:
            if rec.get("looker") is None:
                rec["looker"] = DB.in_thread(lambda: DB.Looker(q29), tick)
            look = lambda: DB.in_thread(lambda: rec["looker"].look(tgt["box"]), tick)  # noqa: E731
        tgt = {"box": box}
        phase("place")
        walked0 = len(rec["walked"])
        walked = np.zeros(2)
        err = None
        final_look = None
        for r in range(1, DB.ROUNDS + 1):
            seen, xyz, why, front = look()
            if xyz is None and seen:   # the target's marker not read: the nearest box whose marker is read
                tcp0 = DB.pads(q29())
                ok = {k: b for k, b in seen.items() if b["ok"]}
                if ok:
                    k = min(ok, key=lambda n: np.hypot(ok[n]["xyz"][0] - tcp0[0], ok[n]["xyz"][1] - tcp0[1]))
                    say(f"fallback: target {tgt['box']} not seen, dropping in nearest box {k}", "drop fallback",
                        target=tgt["box"], box=k)
                    tgt["box"], xyz, why = k, np.array(ok[k]["xyz"], float), f"box {k} seen (fallback)"
            if xyz is None:
                say(f"drop: {why}; still holding", "drop refused", why=why)
                return back_from_drop(walked0)
            tcp = DB.pads(q29())
            err, above = np.array([xyz[0] - tcp[0], xyz[1] - tcp[1]]), float(tcp[2] - xyz[2])
            say(f"drop round {r}: {why}; opening {np.round(xyz, 3).tolist()}, pads {np.round(tcp, 3).tolist()}: "
                f"error {err[0]:+.3f} forward, {err[1]:+.3f} left, pads {above:.2f} m above the rim", "drop look",
                box=box, round=r, source=why, opening=np.round(xyz, 3).tolist(), pads=np.round(tcp, 3).tolist(),
                err=np.round(err, 3).tolist(), above=round(above, 3), front=front)
            if above < DB.CLEAR:
                say(f"drop: pads only {above:.2f} m above the rim (needs {DB.CLEAR}); still holding", "drop refused",
                    why=f"rim clearance {above:.3f} m below {DB.CLEAR} m minimum")
                return back_from_drop(walked0)
            if np.hypot(*err) <= DB.TOL:
                break
            dx, dy, lim = DB.plan_step(err, walked, DB.MAX_FWD, DB.MAX_SIDE)
            dx, lim = DB.limit_front(dx, front, lim)
            if max(abs(dx), abs(dy)) < 0.005:
                say(f"drop: nothing left to walk within the limits ({lim})")
                break
            if lim:
                print(f"drop: {lim}", flush=True)
            walk_xy(dx, dy, "drop")
            walked += (dx, dy)
        else:
            _, xyz, why, _ = look()
            final_look = dict(t=time.time(), source=why, opening=None)
            if xyz is not None:
                tcp = DB.pads(q29())
                err = np.array([xyz[0] - tcp[0], xyz[1] - tcp[1]])
                final_look.update(opening=np.round(xyz, 3).tolist(), pads=np.round(tcp, 3).tolist(),
                                  err=np.round(err, 3).tolist(), above=round(float(tcp[2] - xyz[2]), 3))
        if err is None or np.hypot(*err) > DB.DROP_TOL:
            say(f"drop: pads {'?' if err is None else f'{np.hypot(*err):.3f}'} m from the opening (over {DB.DROP_TOL}); still holding",
                "drop refused", why=f"alignment outside {DB.DROP_TOL} m or unavailable", final_look=final_look)
            return back_from_drop(walked0)
        rec["watch"] = None
        release_open()
        hold_still(1.0)   # the item falls into the box
        rec["placed"] = True
        say("drop: released over the box", "placed", box=box, final_look=final_look)
        for d in DB.BACK_AFTER_DROP:   # away from the table before the arms come down; walked back last (walk_back)
            T = d / DB.SPEED
            say(f"drop: step back {d:.2f} m ({T:.1f} s{', sim: not moving' if a.sim else ''})", "walk", kind="back", amount=-d)
            t0 = time.monotonic()
            try:
                if a.sim:
                    hold_still(T)
                else:
                    DB.walk_xy(loco, -d, 0.0, DB.SPEED, lambda: (send(last["q"], last["h"]), time.sleep(period)))
            finally:
                rec["defer"] = rec.get("defer", np.zeros(2)) + (-d * min(1.0, (time.monotonic() - t0) / T), 0.0)
            hold_still(a.walk_settle)
        say("drop: arms down")
        tgt = last["q"].copy(); tgt[LEFT] = pre[-1][LEFT]
        tgt = np.where(np.isnan(tgt), last["q"], tgt)
        line(last["q"].copy(), tgt, last["h"], last["h"], speed=a.line_speed)
        along(pre[::-1], last["h"])
        rec["at_low"] = True
        return True

    def back_from_drop(walked0):
        """A refused drop: walk back the drop's own steps (the carry walk stays) and keep holding."""
        steps = rec["walked"][walked0:]
        del rec["walked"][walked0:]
        for kind, done in steps[::-1]:
            walk_xy(-done[0], -done[1], "drop back")
            del rec["walked"][walked0:]
        return False

    def wait_enter(text, drops=False):
        """Hold the arm where it is until an empty line (Release). A "stop" line raises Stopped (through send).
        drops=True: a "drop N" line (also one sent during the motion before) ends it too: -> N; Release -> None.
        --sim: this Release takes the same way back as on the robot, not sim_back (which opens where the hand is)."""
        def drop_no(m):
            if drops and m and m[0] == "other" and m[1].split()[0] == "drop":
                try:
                    return int(m[1].split()[1])
                except (IndexError, ValueError):
                    print("drop: expected drop N (box number)", flush=True)
            return None
        early = None
        while (m := take()) is not None:   # lines typed during the motion are dropped: only an Enter after "holding" releases
            early = drop_no(m) or early
        say(text, "holding")
        if early is not None:
            return early
        while True:
            m = take()
            if m and m[0] == "enter":
                rec["sim_stop"] = False
                return None
            if drop_no(m) is not None:
                return drop_no(m)
            if m:
                print("holding: only an empty line (Release), drop N or stop is read now" if drops else
                      "holding: only an empty line (Release) or stop is read now", flush=True)
            if a.sim and rec.get("sim_stop"):   # the reader marks a Release in a task for sim_back: the Enter is read above
                time.sleep(period)
                continue
            send(last["q"], last["h"]); time.sleep(period)

    def home_over_basket(pl, lift, i_chk, i_hist_chk, what):
        """After a carry walk: walk back, the arm the same way back to the lift-check pose over the basket, open there,
        then to init as after an empty lift check (the plan's retreat, or the lift, reach and approach backwards)."""
        say(what); walk_back("back")
        hs = rec["hist"][i_hist_chk:]
        if len(hs):
            say("back the same way to the basket"); back_along(hs, last["h"])
        if last["h"] is None or last["h"] < HAND_OPEN - 0.5:
            say("opening"); line(last["q"], last["q"], last["h"] if last["h"] is not None else HAND_CLOSED, HAND_OPEN, dur=1.0)
            hold_still(0.5)   # the item falls into the basket
        back = pl["retreat"] if i_chk == len(lift) - 1 else np.concatenate([lift[:i_chk + 1][::-1], pl["reach"][::-1][1:], pl["approach"][::-1][1:]])
        say("returning to init"); play(back, HAND_OPEN, max(pl["dts"].values()))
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
                    task_end(False, f"dropped during {rec['drop_stage']}")
                elif res == "stopped":
                    task_end(False, "stopped (Stop)")
                elif res in ("carried", "walk refused"):   # task line already printed; the Release that ended the hold ends the run
                    if res == "carried" and rec["placed"]:
                        task_end(True)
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
            elif res in ("carried", "walk refused"):   # task line already printed
                if res == "carried" and rec["placed"]:
                    task_end(True)
            else:
                task_end(rec["placed"], "" if rec["placed"] else "no place target or place skipped: dropped over the basket")
        if pre is not None and rec.get("at_low"):
            say("arms already down by the waist")
        elif pre is not None:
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
