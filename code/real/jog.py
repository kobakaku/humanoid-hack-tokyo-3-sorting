"""Move the right arm in small steps, on text commands from a person or an LLM.

A person starts the server next to the robot, with the remote's stop in hand, and ends it with Ctrl+C. Commands come
from another terminal (or an agent over ssh). Nobody can start the arm through a command.

  python code/real/jog.py --serve [--iface enP2p1s0]     # takes the arms (rt/arm_sdk); Ctrl+C gives them back
  python code/real/jog.py --serve --fake                 # no robot
  python code/real/jog.py state                          # joint angles [deg] and wrist position [cm]
  python code/real/jog.py move 0 0 3                     # wrist 3 cm up (forward, left, up), direction kept
  python code/real/jog.py joint elbow -5                 # one joint, degrees
  python code/real/jog.py move 0 0 3 10                  # the same, and turn the wrist 10 deg about the vertical
  python code/real/jog.py hand 5.0                       # right Dex1-1 to 5.0 rad (open); 0 is closed
  python code/real/jog.py save ready                     # keep the pose in results/poses.json
  python code/real/jog.py goto look                      # from one saved pose to another, straight in joint space
  python code/real/jog.py back                           # retrace the moves made since the last saved pose
  python code/real/jog.py poses                          # the saved poses
  python code/real/jog.py stop                           # hold where the arm is now and refuse motion...
  python code/real/jog.py resume                         # ...until this

Needs Locked Standing or Regular: rt/arm_sdk does nothing in debug mode. Every answer is one line of JSON.
The server holds the arm if it is pushed off its command, and gives the arms back if rt/lowstate stops or no command
comes for IDLE_S. There is no collision check: the person watches the arm.
After the first `hand` command the server keeps sending to the hand, because the hand lets go when commands stop: ending
the server drops a held item.
"""
import argparse
import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real import right_arm as ra  # noqa: E402

PORT = 5560
MAX_CM, MAX_DEG = 5.0, 10.0    # largest step of one command
MAX_JOINT_STEP = 0.6           # largest joint change of one wrist move [rad]
SPEED = 0.2                    # [rad/s], --speed changes it
MAX_SPEED = 0.6
HAND_SPEED = 4.0               # [rad/s]
HAND_MAX, HAND_KP, HAND_KD = 5.4, 5.0, 0.05   # as in hand.py
AT_POSE = 0.05                 # distance that counts as being at a saved pose [rad]
PUSHED = 0.30                  # distance between command and measurement that means contact [rad]
STALE_S, IDLE_S = 0.2, 300.0
HZ = 100
BOX = np.array([(0.0, 0.60), (-0.60, 0.10), (-0.40, 0.45)])   # wrist in the torso frame [m]
ARMS, WAIST, WEIGHT = list(range(15, 29)), [12, 13, 14], 29
KP = dict(zip(ARMS, [80, 80, 80, 80, 40, 40, 40] * 2)) | {i: 300 for i in WAIST}   # as in xr_teleoperate
KD = dict(zip(ARMS, [3, 3, 3, 3, 1.5, 1.5, 1.5] * 2)) | {i: 3 for i in WAIST}
POSES = Path(__file__).resolve().parents[2] / "results/poses.json"


class G1:
    def __init__(self, iface, side="right"):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_, unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC
        ChannelFactoryInitialize(0, iface)
        self.state, self.cmd, self.crc = None, unitree_hg_msg_dds__LowCmd_(), CRC()
        self.pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 1)
        self.hand = None               # (time, angle)
        self.hand_cmd = MotorCmds_()
        self.hand_cmd.cmds = [unitree_go_msg_dds__MotorCmd_()]
        self.hand_pub = ChannelPublisher(f"rt/dex1/{side}/cmd", MotorCmds_)
        self.hand_pub.Init()
        self.hand_sub = ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_)
        self.hand_sub.Init(self._on_hand, 1)

    def _on_hand(self, m):
        self.hand = (time.monotonic(), float(m.states[0].q))

    def send_hand(self, q):
        c = self.hand_cmd.cmds[0]
        c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(q), 0.0, 0.0, HAND_KP, HAND_KD
        self.hand_pub.Write(self.hand_cmd)

    def _on_state(self, m):
        self.state = (time.monotonic(), np.array([m.motor_state[i].q for i in range(29)]), m.mode_machine)

    def send(self, q, weight):
        self.cmd.mode_machine = self.state[2]
        for i in WAIST + ARMS:
            c = self.cmd.motor_cmd[i]
            c.mode, c.q, c.dq, c.tau, c.kp, c.kd = 1, float(q[i]), 0.0, 0.0, float(KP[i]), float(KD[i])
        self.cmd.motor_cmd[WEIGHT].q = float(weight)
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)


class FakeG1:
    """Follows the command at once."""

    def __init__(self):
        q = np.zeros(29)
        q[ra.MOTORS] = [0.2, -0.2, 0.0, 0.8, 0.0, 0.0, 0.0]
        self.q, self.sent = q, []
        self.hand = (time.monotonic(), 0.0)
        self.state = (time.monotonic(), q.copy(), 0)

    def send(self, q, weight):
        self.q = np.array(q)
        self.sent.append((self.q.copy(), weight))
        self.state = (time.monotonic(), self.q.copy(), 0)
        self.hand = (time.monotonic(), self.hand[1])

    def send_hand(self, q):
        self.hand = (time.monotonic(), float(q))


class Jog:
    def __init__(self, robot, speed=SPEED):
        self.robot, self.lock, self.speed = robot, threading.RLock(), speed
        self.hand_cmd = self.hand_target = None   # nothing is sent to the hand before the first command
        self.trail = []                           # where the arm stopped since the last saved pose, that pose first
        self.moving = threading.Lock()            # one motion at a time
        self.stopped = False
        self.weight, self.note, self.done = 0.0, "", threading.Event()
        self.cmd = self.target = None
        self.last = time.monotonic()

    def start(self):
        t0 = time.monotonic()
        while self.robot.state is None:
            if time.monotonic() - t0 > 5:
                raise RuntimeError("no rt/lowstate. Check the cable and the port name (check_g1.py)")
            time.sleep(0.05)
        self.cmd = self.robot.state[1].copy()
        self.target = self.cmd.copy()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        try:
            while not self.done.is_set():
                with self.lock:
                    self._tick()
                time.sleep(1 / HZ)
        except Exception as e:
            self.note = f"control loop failed: {e!r}"
        finally:
            for w in np.linspace(self.weight, 0, 2 * HZ):   # hand the arms back over 2 s, holding the pose
                self.robot.send(self.cmd, w)
                if self.hand_cmd is not None:
                    self.robot.send_hand(self.hand_cmd)
                time.sleep(1 / HZ)
            self.weight = 0.0
            self.done.set()

    def _tick(self):
        t, q, _ = self.robot.state
        now = time.monotonic()
        if now - t > STALE_S:
            self.note = "rt/lowstate stopped; gave the arms back"
            return self.done.set()
        if now - self.last > IDLE_S:
            self.note = "no command for a while; gave the arms back"
            return self.done.set()
        self.weight = min(1.0, self.weight + 0.5 / HZ)
        if self.weight == 1.0 and np.abs(self.cmd - q)[ra.MOTORS].max() > PUSHED:
            self.note = "the arm is pushed off its command (contact?); holding where it is"
            self.cmd = self.cmd.copy()
            self.cmd[ra.MOTORS] = q[ra.MOTORS]
            self.target = self.cmd.copy()
        d = self.target - self.cmd
        self.cmd = self.cmd + d * min(1.0, self.speed / HZ / max(np.abs(d).max(), 1e-9))
        self.robot.send(self.cmd, self.weight)
        if self.hand_cmd is not None:
            step = HAND_SPEED / HZ
            self.hand_cmd += min(max(self.hand_target - self.hand_cmd, -step), step)
            self.robot.send_hand(self.hand_cmd)

    def report(self, ok=True, error=""):
        q = self.robot.state[1][ra.MOTORS]
        T, _ = ra.forward(q)
        r = {"ok": ok, "joints_deg": {n: round(float(np.degrees(v)), 1) for n, v in zip(ra.JOINTS, q)},
             "wrist_cm": {n: round(float(v) * 100, 1) for n, v in zip(("forward", "left", "up"), T[:3, 3])},
             "wrist_axes": np.round(T[:3, :3].T, 3).tolist()}   # its x (towards the fingers), y and z axes
        hand = self._hand()
        r["hand_rad"] = None if hand is None else round(hand, 2)
        if error:
            r["error"] = error
        if self.note:
            r["note"], self.note = self.note, ""
        return r

    def _hand(self):
        h = self.robot.hand
        return h[1] if h and time.monotonic() - h[0] < STALE_S else None

    def _move_hand(self, q):
        now = self._hand()
        if now is None:
            return self.report(False, "no hand state. Is the hand server running?")
        with self.lock:
            if self.stopped:
                return self.report(False, "stopped; send resume to move again")
            if self.hand_cmd is None:
                self.hand_cmd = now
            self.hand_target = goal = min(max(q, 0.0), HAND_MAX)
        late, seen = time.monotonic() + HAND_MAX / HAND_SPEED + 2, [now]
        while time.monotonic() < late and not self.done.is_set():   # until the command is there and the fingers rest
            time.sleep(0.05)
            now = self._hand()
            if now is None:
                return self.report(False, "the hand state stopped")
            seen.append(now)
            if abs(self.hand_cmd - goal) < 1e-3 and len(seen) > 8 and np.ptp(seen[-8:]) < 0.02:
                break
        return self.report()

    def _poses(self):
        return json.loads(POSES.read_text()) if POSES.exists() else {}

    def _goto(self, name):
        poses = self._poses()
        if name not in poses:
            return self.report(False, f"no saved pose {name!r}; saved: {', '.join(poses) or 'none'}")
        q, goal = self.cmd[ra.MOTORS], np.array(poses[name])
        if min(np.abs(q - p).max() for p in poses.values()) > AT_POSE:
            return self.report(False, "goto starts only at a saved pose; use back first, or move there by hand commands")
        if any(self._outside(q + (goal - q) * k) > 1e-6 for k in np.linspace(0, 1, 30)):
            return self.report(False, "the wrist would leave the allowed box on the way")
        r = self._go(goal)
        if r["ok"]:
            self.trail = [goal]
        return r

    def _back(self):
        if not self.trail:
            return self.report(False, "no saved pose to go back to")
        while True:
            r = self._go(self.trail[-1])
            if not r["ok"] or len(self.trail) == 1:
                return r
            self.trail.pop()

    @staticmethod
    def _outside(q):
        p = ra.forward(q)[0][:3, 3]
        return np.maximum(0, np.maximum(BOX[:, 0] - p, p - BOX[:, 1])).sum()

    def _go(self, q):
        with self.lock:
            if self.stopped:
                return self.report(False, "stopped; send resume to move again")
            self.target = self.cmd.copy()
            self.target[ra.MOTORS] = q
            goal = self.target
            late = time.monotonic() + np.abs(goal - self.cmd).max() / self.speed + 3
        while not self.done.is_set() and self.target is goal and np.abs(self.cmd - goal).max() > 1e-3:
            if time.monotonic() > late:
                return self.report(False, "did not arrive")
            time.sleep(0.02)
        time.sleep(0.3)
        reached = self.target is goal and not self.done.is_set()
        return self.report(reached, "" if reached else "interrupted")

    def handle(self, line):
        words = line.split()
        name, args = (words[0], words[1:]) if words else ("", [])
        if self.done.is_set():
            return {"ok": False, "error": self.note or "the server has given the arms back"}
        self.last = time.monotonic()
        if name == "stop":
            with self.lock:
                self.stopped, self.target = True, self.cmd.copy()
            return self.report()
        if name == "resume":
            self.stopped = False
            return self.report()
        if name == "state":
            return self.report()
        if name == "save" and len(args) == 1:
            POSES.parent.mkdir(exist_ok=True)
            if self.moving.locked():
                return self.report(False, "still moving")
            poses = self._poses()
            q = self.cmd[ra.MOTORS]   # the command, not the measurement: the arm sags the same way when it returns
            poses[args[0]] = [round(float(v), 4) for v in q]
            POSES.write_text(json.dumps(poses, indent=1))
            self.trail = [q.copy()]
            return self.report()
        if name == "poses" and not args:
            return {"ok": True, "poses": self._poses()}
        if name in ("move", "joint", "goto", "back", "hand"):
            if self.weight < 1.0:
                return self.report(False, "still taking the arms; try again in 2 s")
            if not self.moving.acquire(blocking=False):
                return self.report(False, "still moving")
            try:
                return self._motion(name, args)
            finally:
                self.moving.release()
        return self._help()

    def _help(self):
        return self.report(False, "commands: state | move <forward> <left> <up> [cm] [<turn> deg] | joint <name> <deg> | "
                                  "hand <rad> | save <name> | goto <name> | back | poses | stop | resume; "
                                  f"joints: {', '.join(ra.JOINTS)}")

    def _motion(self, name, args):
        q = self.cmd[ra.MOTORS]
        if name == "hand" and len(args) == 1 and np.isfinite(float(args[0])):
            return self._move_hand(float(args[0]))
        if name == "goto" and len(args) == 1:
            return self._goto(args[0])
        if name == "back" and not args:
            return self._back()
        if name == "joint" and len(args) == 2 and args[0] in ra.JOINTS:
            step = float(args[1])
            if not abs(step) <= MAX_DEG:
                return self.report(False, f"one step is at most {MAX_DEG:.0f} deg")
            new = q.copy()
            new[ra.JOINTS.index(args[0])] += np.radians(step)
            if (new < ra.LOWER + 0.05).any() or (new > ra.UPPER - 0.05).any():
                return self.report(False, "joint limit")
        elif name == "move" and len(args) in (3, 4):
            step, turn = np.array([float(v) for v in args[:3]]), float(args[3]) if len(args) == 4 else 0.0
            if not np.linalg.norm(step) <= MAX_CM:
                return self.report(False, f"one step is at most {MAX_CM:.0f} cm")
            T, _ = ra.forward(q)
            if not abs(turn) <= MAX_DEG:
                return self.report(False, f"one step is at most {MAX_DEG:.0f} deg")
            T[:3, 3] += step / 100
            T[:3, :3] = ra.rot((0, 0, np.radians(turn))) @ T[:3, :3]
            new = ra.inverse(q, T)
            if new is None:
                return self.report(False, "cannot reach that point with the wrist kept in this direction")
            if np.abs(new - q).max() > MAX_JOINT_STEP:
                return self.report(False, f"{ra.JOINTS[int(np.abs(new - q).argmax())]} would turn too far; take a smaller step or turn a joint")
        else:
            return self._help()
        if self._outside(new) > self._outside(q) + 1e-6:
            return self.report(False, "the wrist would leave the allowed box")
        r = self._go(new)
        if r["ok"] and self.trail:
            self.trail.append(new)
        return r


def serve(robot, port=PORT, speed=SPEED):
    jog = Jog(robot, speed)
    jog.start()
    srv = socket.create_server(("127.0.0.1", port))
    srv.settimeout(0.5)

    def answer(conn):
        with conn:
            line = conn.makefile().readline().strip()
            try:
                r = jog.handle(line)
            except ValueError as e:
                r = jog.report(False, str(e))
            print(f"{line} -> {json.dumps(r)}", flush=True)
            conn.sendall((json.dumps(r) + "\n").encode())
    print("taking the arms; Ctrl+C gives them back", flush=True)
    try:
        while not jog.done.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=answer, args=(conn,), daemon=True).start()   # `stop` gets through during a move
    except KeyboardInterrupt:
        pass
    finally:
        jog.done.set()
        srv.close()
        while jog.weight > 0:
            time.sleep(0.05)
        print("arms given back", jog.note, flush=True)


def send(line, port=PORT):
    with socket.create_connection(("127.0.0.1", port), timeout=90) as s:   # goto and back take a while
        s.sendall((line + "\n").encode())
        return s.makefile().readline().strip()


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--side", choices=["right", "left"], default="right", help="side name of the hand server")
    ap.add_argument("--speed", type=float, default=SPEED, help=f"fastest joint [rad/s], at most {MAX_SPEED}")
    a, words = ap.parse_known_args()
    if a.serve:
        if not 0 < a.speed <= MAX_SPEED:
            ap.error(f"--speed is above 0 and at most {MAX_SPEED}")
        serve(FakeG1() if a.fake else G1(a.iface, a.side), speed=a.speed)
    elif words:
        try:
            print(send(" ".join(words)))
        except OSError:
            print(json.dumps({"ok": False, "error": "no jog server. A person starts it: python code/real/jog.py --serve"}))
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
