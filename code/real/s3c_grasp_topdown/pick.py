"""Pick the item perceive.py found with the left arm and left Dex1-1: top-down approach, close, lift.

Runs in .conda-teleop (G1_29_ArmIK needs casadi). Commands the arm over rt/arm_sdk (Unitree's balance
controller keeps running) and the gripper over rt/dex1/left/cmd, as goto_pose.py does.

  python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json --dry-run   # plan and IK only, sends nothing
  python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json             # each move waits for Enter
  python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json --via left_raised_1713   # through a saved pose

Moves, each after Enter (s = skip this move, q = stop and hold, then choose how to finish):
  1 open the gripper     2 joint move to the pre-grasp (through --via first)   3 straight in to the grasp
  4 close the gripper    5 straight up 15 cm                        6 hold; then open/keep and release the weight
The right arm and the waist are held where they are at the start.
Do not run together with web_teleop.py, goto_pose.py, xr_teleoperate or hand.py: they send on the same topics.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(HERE.parent / "s0b_teleop" / "web_teleop"))
from real.types import GraspTarget  # noqa: E402

LEFT = slice(0, 7)    # left arm inside the 14 arm joints (motor 15-21)
RIGHT = slice(7, 14)

# Point between the Dex1-1 pads along the wrist x axis, from G1_29_ArmIK's L_ee frame (wrist yaw link + 5 cm).
# URDF: Dex1 base 4.15 cm past the wrist yaw link, finger tips 14.3 cm past the base; pads centred ~2 cm from the tip.
TCP_FROM_EE = 0.0415 + 0.143 - 0.02 - 0.05
PRE_DIST = 0.12        # pre-grasp: this far back along the approach line from the grasp point [m]
TILTS_DEG = (0, 15, 30, 45)   # approach tilts from straight down that are tried, smallest first
LIFT_HEIGHT = 0.15     # lift after closing [m]
CART_STEP = 0.01       # IK every 1 cm along straight moves [m]
MAX_POS_ERR = 0.01     # reject a plan whose IK misses a waypoint by more than this [m]
MAX_ROT_ERR = 10.0     # ... or turns the gripper more than this off the wanted orientation [deg]
# Dex1-1 angles (0 rad closed, 5.4 rad open, code/real/hand.py)
HAND_OPEN = 5.0
HAND_CLOSE = 0.0
# After closing on an item the fingers stop short of closed. Below this angle the hand closed on nothing.
# Not yet measured on the robot: set it from a closed-empty reading and a closed-on-item reading.
HAND_EMPTY_BELOW = 0.4


def grasp_rotation(approach, closing):
    """Wrist rotation: x (towards the finger tips) along approach, y (finger closing direction) along closing."""
    x = np.asarray(approach, float)
    x /= np.linalg.norm(x)
    y = np.asarray(closing, float)
    y = y - x * (y @ x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def candidate_rotations(approach, closing):
    """Gripper rotations to try, smallest tilt first. The fingers always close along +-closing (horizontal);
    the finger tips point down, tilted about the closing axis towards or away from the robot."""
    down = np.asarray(approach, float) / np.linalg.norm(approach)
    c = np.asarray(closing, float) / np.linalg.norm(closing)
    side = np.cross(c, down)                  # horizontal, perpendicular to the closing axis
    out = []
    for tilt in TILTS_DEG:
        t = np.radians(tilt)
        for lean in ((1.0,) if tilt == 0 else (1.0, -1.0)):
            a = np.cos(t) * down + np.sin(t) * lean * side
            for sign in (1.0, -1.0):
                out.append((grasp_rotation(a, sign * c), float(tilt)))
    return out


def ee_pose(tcp_pos, R):
    """L_ee pose (what G1_29_ArmIK solves for) that puts the pad centre at tcp_pos with rotation R."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tcp_pos, float) - R[:, 0] * TCP_FROM_EE
    return T


class Planner:
    """Offline IK with G1_29_ArmIK: solve each waypoint to convergence, keep the right arm where it is."""

    def __init__(self, xr_dir):
        from arm_ik import ArmTeleop, pose_error
        self.arm = ArmTeleop(xr_dir)
        self.pose_error = pose_error

    def solve(self, T_left, T_right, q_seed, iters=30):
        ik = self.arm.ik
        q = np.asarray(q_seed, float).copy()
        for _ in range(iters):
            ik.smooth_filter._data_queue = []          # plain solution, no moving average
            q_new, _ = ik.solve_ik(T_left, T_right, q)
            if q_new is None:
                break
            q_new = np.clip(np.asarray(q_new, float), self.arm.lower, self.arm.upper)
            done = np.max(np.abs(q_new - q)) < 1e-4
            q = q_new
            if done:
                break
        L, _ = self.arm.fk(q)
        dp, dr = self.pose_error(L, T_left)
        return q, dp, dr

    def line(self, p0, p1, R, T_right, q_seed):
        """Joint waypoints that move the pad centre in a straight line p0 -> p1 at fixed rotation."""
        n = max(1, int(np.ceil(np.linalg.norm(np.subtract(p1, p0)) / CART_STEP)))
        qs, worst = [], (0.0, 0.0)
        q = q_seed
        for k in range(1, n + 1):
            p = np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * k / n
            q, dp, dr = self.solve(ee_pose(p, R), T_right, q)
            qs.append(q)
            worst = (max(worst[0], dp), max(worst[1], dr))
        return qs, worst


class Commander:
    """Sends the current arm and hand command at a fixed rate from a thread, so the arm holds between moves."""

    def __init__(self, sender, q, hand, hz):
        self.s, self.q, self.hand, self.period = sender, np.asarray(q, float), hand, 1.0 / hz
        self.lock = threading.Lock()
        self.run = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.run:
            with self.lock:
                q, h = self.q.copy(), self.hand
            self.s.update(q, h)
            time.sleep(self.period)

    def set(self, q=None, hand=None):
        with self.lock:
            if q is not None:
                self.q = np.asarray(q, float)
            if hand is not None:
                self.hand = float(hand)

    def joint_move(self, q_goal, speed):
        """Straight line in joint space; the joint that moves farthest takes max speed [rad/s]."""
        q0 = self.q.copy()
        dur = max(float(np.max(np.abs(q_goal - q0))) / speed, 0.3)
        t0 = time.monotonic()
        while True:
            a = min(1.0, (time.monotonic() - t0) / dur)
            self.set(q=q0 + a * (q_goal - q0))
            if a >= 1.0:
                return
            time.sleep(self.period)

    def follow(self, qs, speed):
        for q in qs:
            self.joint_move(q, speed)

    def hand_move(self, target, seconds=1.5):
        self.set(hand=target)
        time.sleep(seconds)

    def stop(self):
        self.run = False
        self.t.join()


def gate(text):
    """Enter = do it, s = skip, q = stop."""
    a = input(f"\n>> {text}  [Enter = go, s = skip, q = stop] ").strip().lower()
    return {"": "go", "s": "skip", "q": "stop"}.get(a, "stop")


def measured_or_saved(args):
    """Current arm joints and hand angle: from the robot, or (dry run without a robot) the saved init pose."""
    from real.arm_sdk import ARM_IDS, ArmSdkSender
    if args.dry_run and args.offline:
        import json
        pose = json.load(open(HERE.parent / "s0b_teleop" / "poses" / "saved" / "init.json"))
        return None, np.array([pose["q"][i] for i in ARM_IDS]), pose.get("dex1_left_q")
    s = ArmSdkSender(iface=args.iface, ramp_time=2.0, hand_side="left")
    if not s.wait_state(3.0):
        sys.exit("no rt/lowstate: is the G1 LAN up? (or use --dry-run --offline)")
    time.sleep(0.5)
    return s, s.measured_q(ARM_IDS), s.measured_hand()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", help="GraspTarget JSON written by perceive.py")
    p.add_argument("--dry-run", action="store_true", help="plan and print, send nothing")
    p.add_argument("--offline", action="store_true", help="with --dry-run: start from saved/init.json, no robot")
    p.add_argument("--speed", type=float, default=0.3, help="max joint speed [rad/s]")
    p.add_argument("--iface", default="enP2p1s0")
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--via", help="saved pose (s0b_teleop/poses/saved/<name>.json) to pass through before the "
                   "pre-grasp, so the arm comes from above the basket rim instead of sweeping across it")
    p.add_argument("--xr-teleoperate", default=str(REPO / "external" / "xr_teleoperate"))
    args = p.parse_args()

    g = GraspTarget.load(args.target)
    if g.side != "left" or g.frame != "ik":
        sys.exit(f"expected a left-hand target in the ik frame, got {g.side} / {g.frame}")
    print(f"item '{g.item}': grasp {np.round(g.position, 3).tolist()} m, width {g.width * 100:.1f} cm")
    for n in g.notes:
        print("  note:", n)

    sender, q_now, hand_now = measured_or_saved(args)
    planner = Planner(args.xr_teleoperate)
    _, T_right = planner.arm.fk(q_now)            # right arm stays where it is

    grasp = np.asarray(g.position, float)
    lift = grasp + np.array([0.0, 0.0, LIFT_HEIGHT])
    plan, tried = None, []
    for R, tilt in candidate_rotations(g.approach_axis, g.closing_axis):
        pre = grasp - R[:, 0] * PRE_DIST
        q_pre, dp, dr = planner.solve(ee_pose(pre, R), T_right, q_now)
        worst = {"pre-grasp": (dp, dr)}
        if dp <= MAX_POS_ERR and dr <= MAX_ROT_ERR:
            down, worst["descend"] = planner.line(pre, grasp, R, T_right, q_pre)
            up, worst["lift"] = planner.line(grasp, lift, R, T_right, down[-1])
        fits = all(e[0] <= MAX_POS_ERR and e[1] <= MAX_ROT_ERR for e in worst.values()) and len(worst) == 3
        tried.append((tilt, R[:, 0], R[:, 1], worst))
        if fits:
            plan = (R, tilt, pre, q_pre, down, up, worst)
            break

    print("\norientations tried (approach = direction the finger tips point; IK error = worst along the move)")
    for tilt, a, c, worst in tried:
        errs = "  ".join(f"{k} {v[0] * 100:.1f} cm {v[1]:.1f} deg" for k, v in worst.items())
        print(f"  tilt {tilt:2.0f} deg approach {np.round(a, 2).tolist()} close {np.round(c, 2).tolist()}: {errs}")
    if plan is None:
        sys.exit(f"\nno orientation reaches the item within {MAX_POS_ERR * 100:.0f} cm / {MAX_ROT_ERR:.0f} deg. "
                 "Nothing sent.")
    R, tilt, pre, q_pre, down, up, worst = plan
    # Only the left arm moves; the IK may nudge the right arm, so pin it to where it is.
    for q in [q_pre] + down + up:
        q[RIGHT] = q_now[RIGHT]

    print(f"\nplan: tilt {tilt:.0f} deg, pad centre in the ik frame")
    print(f"  pre-grasp {np.round(pre, 3).tolist()}   grasp {np.round(grasp, 3).tolist()}   "
          f"lift to {np.round(lift, 3).tolist()}")
    for name, (dp, dr) in worst.items():
        print(f"  {name:10s} IK error {dp * 100:5.1f} cm {dr:5.1f} deg")
    print(f"  left arm now  {np.round(q_now[LEFT], 2).tolist()}")
    print(f"  left arm pre  {np.round(q_pre[LEFT], 2).tolist()}  (largest joint move "
          f"{np.max(np.abs(q_pre - q_now)):.2f} rad, {np.max(np.abs(q_pre - q_now)) / args.speed:.1f} s)")
    print(f"  hand now {hand_now}")
    q_via = None
    if args.via:
        import json
        from real.arm_sdk import ARM_IDS
        pose = json.load(open(HERE.parent / "s0b_teleop" / "poses" / "saved" / f"{args.via}.json"))
        q_via = q_now.copy()
        q_via[LEFT] = np.array([pose["q"][i] for i in ARM_IDS])[LEFT]
        print(f"  via '{args.via}'  {np.round(q_via[LEFT], 2).tolist()}")
    if args.dry_run:
        print("\ndry run: nothing sent")
        return

    cmd = None
    try:
        sender.engage()
        cmd = Commander(sender, q_now, hand_now, args.hz)
        while sender.mode != "engaged":
            time.sleep(0.05)
        print("engaged (arm held where it was)")

        steps = [
            ("open the gripper", lambda: cmd.hand_move(HAND_OPEN)),
        ] + ([(f"move to the via pose '{args.via}'", lambda: cmd.joint_move(q_via, args.speed))] if args.via else []) + [
            (f"move to the pre-grasp ({PRE_DIST * 100:.0f} cm back along the approach)", lambda: cmd.joint_move(q_pre, args.speed)),
            ("move in to the grasp", lambda: cmd.follow(down, args.speed)),
            ("close the gripper", lambda: cmd.hand_move(HAND_CLOSE, 2.0)),
            ("lift 15 cm", lambda: cmd.follow(up, args.speed)),
        ]
        for text, act in steps:
            a = gate(text)
            if a == "stop":
                print("stopped; holding here")
                break
            if a == "go":
                act()
            if text == "close the gripper":
                h = sender.measured_hand()
                held = h is not None and h > HAND_EMPTY_BELOW
                print(f"  hand at {h} rad -> {'item held' if held else 'looks EMPTY'}")
        finish(cmd, sender, q_pre)
    except KeyboardInterrupt:
        print("\nCtrl-C: holding here")
        if cmd is not None:
            finish(cmd, sender, q_pre)
    finally:
        if cmd is not None:
            cmd.stop()
        sender.release()
        while sender.busy():
            sender.update(cmd.q if cmd is not None else q_now)
            time.sleep(1.0 / args.hz)
        print("released (weight 0)")


def finish(cmd, sender, q_pre):
    """Hold until the operator chooses how to hand control back to Unitree's arm controller."""
    while True:
        a = input("\n>> holding. o = open gripper, p = back up to pre-grasp, r = release weight (arm goes to "
                  "Unitree's pose, gripper keeps its target) ").strip().lower()
        if a == "o":
            cmd.hand_move(HAND_OPEN)
        elif a == "p":
            cmd.joint_move(q_pre, 0.3)
        elif a == "r":
            return


if __name__ == "__main__":
    main()
