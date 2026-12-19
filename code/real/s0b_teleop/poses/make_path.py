"""Make a left-arm path to a saved pose that swings in from the side (default) or rises first, then goes forward:
for when a box is in front of the robot.

  make_path.py init                         # from the current arm (rt/lowstate) -> saved/path_init.json (side swing)
  make_path.py init --side 0                # straight up, then a straight line forward
  goto_pose.py path_init --dry-run              # then run it like a saved pose (the arms and speed the path names)

With --side 0 the left wrist (L_ee of xr_teleoperate's G1_29_ArmIK model; pelvis frame, waist at 0) moves in straight lines:
  1. straight up from where it is now to the height --top (or --lift above the higher of the two hand heights),
  2. in a straight line to the target wrist position (or to above it, then 3. straight down, if --top is higher).
By default (--side 90 --top 0.20) the hand comes in from the side instead: 1. up and out to the left, to a point --side degrees to the
left of the target on a circle around the left shoulder (seen from above, at the target's distance from the
shoulder), 2. along that circle to the target, its height going from --top to the target's (a sideways swing).
Each point (every --step m) is solved by damped least squares on the 7 left-arm joints, warm-started from the
previous point. While rising the hand keeps its orientation loosely (--up-rot); on the way across the weight on
the orientation grows to 1, so the hand ends in the target orientation. The path ends on that IK solution, which
puts the hand at the saved pose (the printout gives the worst position error); its elbow may differ from the saved
joints. --end-saved appends the saved joints themselves. The right arm goes to the saved pose's right arm in a straight
line in joint space spread over the whole path (--right hold keeps it where it is); the path json says arms: both,
so goto_pose.py moves both arms unless --arms is given.
Read only: sends nothing to the robot. Check the printout and goto_pose.py --dry-run before moving.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pinocchio as pin

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "web_teleop"))
from arm_ik import ArmTeleop

ARM_IDS = list(range(15, 29))


def read_state(iface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, iface)
    last = {}
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda m: last.__setitem__("st", m), 10)
    t_end = time.monotonic() + 3.0
    while "st" not in last and time.monotonic() < t_end:
        time.sleep(0.05)
    if "st" not in last:
        sys.exit("no rt/lowstate: is the G1 LAN up?")
    time.sleep(0.3)
    return [last["st"].motor_state[i].q for i in range(29)]


def segment(p0, p1, step):
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    return [p0 + (p1 - p0) * k / n for k in range(1, n + 1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", help="saved pose name (or json path)")
    p.add_argument("--from-pose", default=None, help="start from a saved pose instead of the current arm")
    p.add_argument("--lift", type=float, default=0.0, help="with --top -1: m above the higher of the start and target wrist heights")
    p.add_argument("--top", type=float, default=0.20, help="height (m, pelvis frame) to rise to first; overrides --lift")
    p.add_argument("--up-rot", type=float, default=0.1, help="weight on keeping the hand's orientation while rising")
    p.add_argument("--damping", type=float, default=1e-2, help="IK damping: larger keeps joint changes between points smaller")
    p.add_argument("--pull", type=float, default=0.0, help="how strongly the elbow swivel is drawn to the saved joints on the way across")
    p.add_argument("--end-saved", action="store_true", help="finish with the saved joints themselves (the elbow may swing at the end)")
    p.add_argument("--side", type=float, default=90.0, help="degrees around the shoulder to the left of the target to swing in from (0: straight up, then forward)")
    p.add_argument("--right", choices=["target", "hold"], default="target", help="right arm: go to the saved pose along the path, or stay")
    p.add_argument("--speed", type=float, default=0.47, help="rad/s written into the path for goto_pose.py (0.47: about 10 s on the default path from the arms down)")
    p.add_argument("--step", type=float, default=0.02, help="m between path points")
    p.add_argument("--iface", default="enP2p1s0")
    p.add_argument("--out", default=None, help="name for saved/<out>.json (default path_<target>)")
    args = p.parse_args()

    def load(name):
        path = Path(name) if name.endswith(".json") else HERE / "saved" / f"{name}.json"
        return json.loads(path.read_text())

    target = load(args.target)
    q_start29 = load(args.from_pose)["q"] if args.from_pose else read_state(args.iface)
    q0 = np.array([q_start29[i] for i in ARM_IDS])
    q1 = q0.copy()
    q1[:7] = [target["q"][i] for i in range(15, 22)]

    arm = ArmTeleop(REPO / "external" / "xr_teleoperate")
    L0, _ = arm.fk(q0)
    L1, _ = arm.fk(q1)
    top = args.top if args.top >= 0 else max(L0[2, 3], L1[2, 3]) + args.lift
    a = L0[:3, 3].copy()
    d = L1[:3, 3].copy()
    if args.side:
        pin.framesForwardKinematics(arm.model, arm.data, q1)
        sh = arm.data.oMf[arm.model.getFrameId("left_shoulder_pitch_joint")].translation.copy()
        rad = float(np.hypot(d[0] - sh[0], d[1] - sh[1]))
        th_d = float(np.arctan2(d[1] - sh[1], d[0] - sh[0]))
        th_b = th_d + np.radians(args.side)
        b = np.array([sh[0] + rad * np.cos(th_b), sh[1] + rad * np.sin(th_b), top])
        c = d.copy()
    else:
        b = np.array([a[0], a[1], top])
        # across: straight to above the target, or (when the target is higher than top) straight to the target itself
        c = np.array([L1[0, 3], L1[1, 3], max(top, L1[2, 3])])
    R_start, R_end = L0[:3, :3], L1[:3, :3]

    # 1. up: from the current arm, warm-started forward from q0
    up = [(x, R_start) for x in segment(a, b, args.step)]
    # 2.-3. Build the across and down targets for the forward, warm-started solve.
    if args.side:
        n = max(2, int(np.ceil(rad * np.radians(args.side) / args.step)))
        across = [np.array([sh[0] + rad * np.cos(th_b + (th_d - th_b) * k / n), sh[1] + rad * np.sin(th_b + (th_d - th_b) * k / n),
                            top + (d[2] - top) * k / n]) for k in range(1, n + 1)]
    else:
        across = segment(b, c, args.step)
    tail = []
    for k, x in enumerate(across, 1):
        s = k / len(across)
        tail.append((x, R_start @ pin.exp3(s * pin.log3(R_start.T @ R_end))))
    if np.linalg.norm(c - d) > 1e-3:
        tail += [(x, R_end) for x in segment(c, d, args.step)]

    def ik_left(T, q_init, iters=300, w_rot=0.3, pull=0.0):
        """Damped least squares on the left arm only (7 joints), warm-started: small joint changes between points.

        pull > 0 also draws the arm's spare freedom (the elbow swivel) toward the saved joints q1, in the null space
        of the hand task, so the path arrives in the saved arm configuration instead of jumping at the end.
        """
        damping = args.damping
        q = q_init.copy()
        W = np.diag([1.0, 1.0, 1.0, w_rot, w_rot, w_rot])
        target = pin.SE3(T[:3, :3], T[:3, 3])
        for _ in range(iters):
            pin.framesForwardKinematics(arm.model, arm.data, q)
            cur = arm.data.oMf[arm.l_frame]
            err = pin.log6(cur.actInv(target)).vector  # in the wrist frame
            if pull == 0.0 and np.linalg.norm(err[:3]) < 1e-4 and np.linalg.norm(err[3:]) < 1e-3:
                break
            J = pin.computeFrameJacobian(arm.model, arm.data, q, arm.l_frame, pin.LOCAL)[:, :7]
            JW = W @ J
            J_pinv = JW.T @ np.linalg.inv(JW @ JW.T + damping * np.eye(6))
            dq = J_pinv @ (W @ err)
            if pull:
                dq += (np.eye(7) - J_pinv @ JW) @ (pull * (q1[:7] - q[:7]))
            q[:7] = np.clip(q[:7] + 0.5 * dq, arm.lower[:7], arm.upper[:7])
        return q

    def solve(points, q_init, w_rot, pull=lambda k, n: 0.0):
        out, errs, q_prev = [], [], q_init.copy()
        for k, (x, R) in enumerate(points):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, x
            q_ik = ik_left(T, q_prev, w_rot=w_rot(k, len(points)), pull=pull(k, len(points)))
            q_ik[7:] = q0[7:]  # right arm stays
            errs.append(float(np.linalg.norm(arm.fk(q_ik)[0][:3, 3] - x)))
            out.append(q_ik)
            q_prev = q_ik
        return out, errs

    # the hand's turn is free while rising; across, the orientation weight grows so the hand ends in the target orientation
    up_q, up_err = solve(up, q0, lambda k, n: args.up_rot)
    fwd_q, back_err = solve(tail, up_q[-1] if up_q else q0, lambda k, n: 0.05 + 0.95 * (k + 1) / n,
                           lambda k, n: args.pull * (k + 1) / n)
    # end on the IK solution (the hand at the saved pose, within the reported error); --end-saved adds the saved joints
    path = [q0] + up_q + fwd_q + ([q1] if args.end_saved else [])
    errs = up_err + back_err
    worst = max(errs) if errs else 0.0
    path = path[1:]
    if args.right == "target":
        r0, r1 = q0[7:].copy(), np.array([target["q"][i] for i in range(22, 29)])
        for k, q in enumerate(path):
            q[7:] = r0 + (r1 - r0) * (k + 1) / len(path)
    out29 = []
    for q in path:
        full = list(q_start29)
        for i, v in zip(ARM_IDS, q):
            full[i] = float(v)
        out29.append(full)
    name = args.out or f"path_{target['name']}"
    out = {"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "start_q": q_start29, "path": out29,
           "q": out29[-1], "arms": "both" if args.right == "target" else "left", "speed": args.speed, "dex1_left_q": target.get("dex1_left_q"),
           "note": f"left wrist {np.linalg.norm(b - a):.3f} m up{' and out' if args.side else ''} to z {top:.3f}, then {'a sideways swing around the shoulder' if args.side else f'{np.linalg.norm(c - b):.3f} m in a straight line'}, then {np.linalg.norm(d - c):.3f} m {'in from the side' if args.side else 'down'} to {target['name']}; right arm {'to the saved pose along the way' if args.right == 'target' else 'held'}"}
    path_out = HERE / "saved" / f"{name}.json"
    path_out.write_text(json.dumps(out, indent=1) + "\n")
    # The first move starts at the measured pose, not at the first IK waypoint.
    steps = np.max(np.abs(np.diff(np.vstack([q0, *path]), axis=0)), axis=1)
    big = max(steps)
    print(path_out)
    print(f"wrist now  {np.round(a, 3)}  target {np.round(d, 3)}  top z {top:.3f}")
    print(f"{len(path)} points; worst IK position error {worst * 1000:.1f} mm (up {max(up_err, default=0) * 1000:.1f}, across/down {max(back_err, default=0) * 1000:.1f}, at the end {errs[-1] * 1000:.1f}); largest joint step including start {big:.3f} rad at point {int(np.argmax(steps)) + 1}")


if __name__ == "__main__":
    main()
