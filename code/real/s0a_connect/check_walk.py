"""Try the carry walk on the G1 alone, one move per Enter: step back, turn, turn back, step forward. The arms are held
where they are over rt/arm_sdk the whole time (as exec_pick holds them in carry); the gripper is not commanded.
It uses real/walk.py, the same step and turn as exec_pick.py --carry-walk.

  python code/real/s0a_connect/check_walk.py                 # nothing sent: asks the walking service and prints the moves
  python code/real/s0a_connect/check_walk.py --go            # moves: FSM 501 (set_fsm.py), a person at the emergency stop
  python code/real/s0a_connect/check_walk.py --go --back 0.10 --turn -90

--no-return does only the step back and the turn and stays there, as carry ends.

Each move waits for Enter; "q" + Enter walks back what was walked and ends. Ctrl-C stops the gait at once and gives the
arms back to Unitree's controller where they are. Mark the feet on the floor before the first move: the walk is open
loop, so how far the robot really went is measured there (the turn is also printed from the pelvis IMU).
"""
import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import walk as real_walk

PERIOD = 0.02
# programs that command rt/arm_sdk, as their python command lines start (not a shell line that only mentions a name)
SENDERS = r"python[0-9.]* (-u )?(\S*/)?(web_teleop|goto_pose|exec_pick|hand|sweep_check_pose)\.py( |$)|teleop_hand_and_arm"
# the same limits as exec_pick --carry-walk
BACK_MAX, TURN_MAX_DEG, WALK_SPEED_MAX, TURN_SPEED_MAX = 0.30, 180.0, 0.20, 0.50
LEFT_STEP, LEFT_TURN = 0.01, np.radians(2.0)   # less than this left over is not walked back [m, rad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="really move the robot")
    ap.add_argument("--back", type=float, default=0.10, help="step back this far [m]")
    ap.add_argument("--turn", type=float, default=-90.0, help="then turn this much [deg], negative = right")
    ap.add_argument("--walk-speed", type=float, default=0.20, help="[m/s]")
    ap.add_argument("--turn-speed", type=float, default=0.40, help="[rad/s]")
    ap.add_argument("--no-return", action="store_true", help="only step back and turn, and stay there (as carry ends)")
    ap.add_argument("--settle", type=float, default=1.2, help="hold still this long after each move [s]")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    if not (0.0 <= a.back <= BACK_MAX and abs(a.turn) <= TURN_MAX_DEG and 0 < a.walk_speed <= WALK_SPEED_MAX and 0 < a.turn_speed <= TURN_SPEED_MAX):
        sys.exit(f"limits: --back 0..{BACK_MAX} m, --turn up to {TURN_MAX_DEG:g} deg, --walk-speed up to {WALK_SPEED_MAX} m/s, "
                 f"--turn-speed up to {TURN_SPEED_MAX} rad/s")
    turn = float(np.radians(a.turn))
    moves = [("step", -a.back, a.walk_speed), ("turn", turn, a.turn_speed), ("turn", -turn, a.turn_speed), ("step", a.back, a.walk_speed)]
    if a.no_return:
        moves = moves[:2]
    moves = [m for m in moves if abs(m[1]) > 1e-3]
    for kind, amount, v in moves:
        print(f"  {kind} {'%+.2f m' % amount if kind == 'step' else '%+.0f deg' % np.degrees(amount)} at {v:g} "
              f"{'m/s' if kind == 'step' else 'rad/s'} ({abs(amount) / v:.1f} s)")

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    if not a.go:
        try:
            ChannelFactoryInitialize(0, a.iface)
        except Exception:
            sys.exit(f"cannot open {a.iface}. Is the LAN cable to the G1 plugged in?")
        state = []
        sub = ChannelSubscriber("rt/lowstate", LowState_)
        sub.Init(lambda m: state.append(m), 10)
        try:
            loco = real_walk.connect()
            print(f"walking service answers (fsm id {loco.fsm_id})")
            print(real_walk.not_walking(loco) or "this FSM walks from velocity commands")
        except RuntimeError as e:
            print(e)
        time.sleep(0.5)
        print(f"pelvis IMU yaw {np.degrees(state[-1].imu_state.rpy[2]):+.1f} deg" if state else "no rt/lowstate")
        print("nothing sent (add --go to move)")
        return

    busy = subprocess.run(["pgrep", "-af", SENDERS], capture_output=True, text=True).stdout.strip()
    busy = "\n".join(ln for ln in busy.splitlines() if " --go" in ln or "teleop" in ln or "goto_pose" in ln or " hand.py" in ln)   # dry runs and --sim send nothing
    if busy:
        sys.exit("other senders are running on rt/arm_sdk; stop them first:\n  " + busy.replace("\n", "\n  "))
    from real.arm_sdk import ARM_IDS, ArmSdkSender
    s = ArmSdkSender(iface=a.iface, ramp_time=2.0, hand_side="left")
    if not s.wait_state(3.0):
        sys.exit("no rt/lowstate")
    try:
        loco = real_walk.connect()
    except RuntimeError as e:
        sys.exit(f"{e}: nothing sent")
    print(f"walking service answers (fsm id {loco.fsm_id})")
    why = real_walk.not_walking(loco)
    if why:
        sys.exit(f"{why}: nothing sent")

    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(ln.strip()) for ln in sys.stdin], daemon=True).start()
    arm = s.measured_q(ARM_IDS)   # both arms held where they are

    def tick():
        s.update(arm)
        time.sleep(PERIOD)

    def imu_yaw():
        msg = getattr(s, "_state_msg", None)
        return None if msg is None else float(msg.imu_state.rpy[2])

    def wait_line(prompt):
        print(prompt, flush=True)
        while True:
            try:
                return lines.get_nowait()
            except queue.Empty:
                tick()

    walked = []
    yaw_start = None
    try:
        s.engage()
        while not s.arm_may_move():   # weight 0 -> 1 at the current angles: nothing moves
            tick()
        yaw_start = imu_yaw()
        print("arms held. Mark the feet on the floor now.")
        ended_early = False
        for i, (kind, amount, v) in enumerate(moves):
            what = f"{kind} {'%+.2f m' % amount if kind == 'step' else '%+.0f deg' % np.degrees(amount)}"
            if wait_line(f"Enter: {what}   (q + Enter: walk back and end)") == "q":
                ended_early = True
                break
            try:
                done = real_walk.move(loco, kind, amount, v, tick, imu_yaw, log=lambda t: print("  " + t, flush=True))
            except real_walk.Refused as e:
                print(f"  {e}: the robot stands where it is")
                walked.append((kind, getattr(e, "done", 0.0)))
                ended_early = True
                break
            walked.append((kind, done))
            t0 = time.monotonic()
            while time.monotonic() - t0 < a.settle:
                tick()
            y = imu_yaw()
            rel = f"; pelvis yaw {np.degrees(real_walk.wrap(y - yaw_start)):+.1f} deg from the start" if y is not None and yaw_start is not None else ""
            print(f"  done: {kind} {'%+.3f m (by time)' % done if kind == 'step' else '%+.1f deg' % np.degrees(done)}{rel}")
            if i == 1 and len(moves) == 4:
                print("  -> this is where carry holds the item for the place. Measure the feet now.")
        net = {k: sum(d for kk, d in walked if kk == k) for k in ("step", "turn")}
        if a.no_return and not ended_early:
            print("staying where the walk ended (--no-return)")
        elif abs(net["step"]) > LEFT_STEP or abs(net["turn"]) > LEFT_TURN:   # ended early: undo what is left, turn first, then the step
            print(f"walking back: turn {np.degrees(-net['turn']):+.0f} deg, step {-net['step']:+.2f} m")
            for kind, amount, v in (("turn", -net["turn"], a.turn_speed), ("step", -net["step"], a.walk_speed)):
                if abs(amount) > (LEFT_STEP if kind == "step" else LEFT_TURN):
                    real_walk.move(loco, kind, amount, v, tick, imu_yaw, log=lambda t: print("  " + t, flush=True))
        y = imu_yaw()
        if y is not None and yaw_start is not None:
            print(f"end: pelvis yaw {np.degrees(real_walk.wrap(y - yaw_start)):+.1f} deg from the start. Compare the feet with the marks.")
        wait_line("Enter: give the arms back to Unitree's controller (weight 0)")
    except KeyboardInterrupt:
        print("Ctrl-C: the gait is stopped; giving the arms back where they are")
    finally:
        loco.StopMove()
        s.release()
        while s.busy():
            s.update(arm)
            time.sleep(PERIOD)
        print("released (weight 0)")


if __name__ == "__main__":
    main()
