"""Record demonstrations for policy training from the real G1, without taking part in the control.

It only listens, so it runs beside whatever drives the arm over rt/arm_sdk (web_teleop.py --send, xr_teleoperate).
Each sample holds the head-camera picture, the measured angles of both arms and the hand (state), and the angles
being commanded at that moment (action). Episodes are written in xr_teleoperate's layout
(<task-dir>/<task-name>/episode_0000/data.json and colors/), which unitree_IL_lerobot's
convert_unitree_json_to_lerobot.py reads with --robot-type Unitree_G1_Dex1_Mono.

  python code/real/s3b_grasp_vla/record_demo.py --task-name pick_bag --goal "pick up the bag"
  Enter         start an episode; Enter again ends and saves it
  d + Enter     drop the episode being recorded
  q + Enter     quit

While nothing commands the arm (weight below 1 on rt/arm_sdk, or no command for 0.2 s) the action is the measured
state, and the episode is marked: the converter still reads it, but such samples teach the policy to stand still.
"""
import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))

LEFT_ARM, RIGHT_ARM, WAIST, WEIGHT = list(range(15, 22)), list(range(22, 29)), [12, 13, 14], 29
STALE = 0.2          # a command or a picture older than this is not used [s]


class Listener:
    """Newest robot state and newest commands, from DDS. Publishes nothing."""

    def __init__(self, iface, side):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        ChannelFactoryInitialize(0, iface)
        self.q = self.cmd = self.hand = self.hand_cmd = None      # (arrival time, values)
        self.subs = [ChannelSubscriber("rt/lowstate", LowState_), ChannelSubscriber("rt/arm_sdk", LowCmd_),
                     ChannelSubscriber(f"rt/dex1/{side}/state", MotorStates_), ChannelSubscriber(f"rt/dex1/{side}/cmd", MotorCmds_)]
        self.subs[0].Init(lambda m: setattr(self, "q", (time.time(), np.array([m.motor_state[i].q for i in range(29)]))), 1)
        self.subs[1].Init(lambda m: setattr(self, "cmd", (time.time(), np.array([m.motor_cmd[i].q for i in range(30)]))), 1)
        self.subs[2].Init(lambda m: setattr(self, "hand", (time.time(), float(m.states[0].q))), 1)
        self.subs[3].Init(lambda m: setattr(self, "hand_cmd", (time.time(), float(m.cmds[0].q))), 1)

    def sample(self):
        """(state, action, commanded) or None if the robot state is missing. state and action: 14 arm angles
        (left then right), hand angle, 3 waist angles."""
        now = time.time()
        if self.q is None or now - self.q[0] > STALE or self.hand is None or now - self.hand[0] > 1.0:
            return None
        q, hand = self.q[1], self.hand[1]
        state = np.r_[q[LEFT_ARM], q[RIGHT_ARM], hand, q[WAIST]]
        commanded = self.cmd is not None and now - self.cmd[0] < STALE and self.cmd[1][WEIGHT] > 0.99
        action = state.copy()
        if commanded:
            c = self.cmd[1]
            action[:14], action[15:] = np.r_[c[LEFT_ARM], c[RIGHT_ARM]], c[WAIST]
        if self.hand_cmd is not None and now - self.hand_cmd[0] < 1.0:
            action[14] = self.hand_cmd[1]
        return state, action, commanded


class Pictures(threading.Thread):
    """Newest head-camera picture."""

    def __init__(self, host):
        super().__init__(daemon=True)
        from real.camera import Camera
        self.cam, self.rgb, self.t, self.error = Camera(host), None, 0.0, None
        self.start()

    def run(self):
        try:
            while True:
                rgb = self.cam.read()[0]
                self.rgb, self.t = rgb, time.time()
        except Exception as e:      # shown by the recording loop
            self.error = repr(e)


def part(values):
    return {"qpos": [float(v) for v in values], "qvel": [], "torque": []}


def parts(v, side):
    """One state or action vector in the converter's layout; the side without a hand is 0, as in xr_teleoperate."""
    hand = {"left": 0.0, "right": 0.0, side: v[14]}
    return {"left_arm": part(v[:7]), "right_arm": part(v[7:14]), "left_ee": part([hand["left"]]),
            "right_ee": part([hand["right"]]), "body": part(v[15:18])}


class Episode:
    def __init__(self, folder, goal, hz, side):
        self.folder, self.goal, self.hz, self.side, self.items, self.idle = folder, goal, hz, side, [], 0
        (folder / "colors").mkdir(parents=True)

    def add(self, rgb, state, action, commanded):
        name = f"colors/{len(self.items):06d}_color_0.jpg"
        cv2.imwrite(str(self.folder / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.items.append({"idx": len(self.items), "colors": {"color_0": name}, "depths": {},
                           "states": parts(state, self.side), "actions": parts(action, self.side),
                           "tactiles": None, "audios": None, "sim_state": None})
        self.idle += not commanded

    def save(self):
        h, w = cv2.imread(str(self.folder / self.items[0]["colors"]["color_0"])).shape[:2]
        info = {"version": "1.0.0", "date": time.strftime("%Y-%m-%d"), "author": "record_demo",
                "image": {"width": w, "height": h, "fps": self.hz}, "depth": {"width": w, "height": h, "fps": self.hz},
                "joint_names": {"left_arm": [], "left_ee": [], "right_arm": [], "right_ee": [], "body": ["waist_yaw", "waist_roll", "waist_pitch"]},
                "tactile_names": {"left_ee": [], "right_ee": []}, "sim_state": ""}
        text = {"goal": self.goal, "desc": f"{len(self.items)} samples, {self.idle} without a command", "steps": ""}
        (self.folder / "data.json").write_text(json.dumps({"info": info, "text": text, "data": self.items}), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", default=str(ROOT / "records" / "demo"), help="folder that holds one folder per task")
    ap.add_argument("--task-name", default="pick_bag")
    ap.add_argument("--goal", default="pick up the bag", help="task text stored with every episode")
    ap.add_argument("--side", choices=["left", "right"], default="left", help="the side that has the hand")
    ap.add_argument("--hz", type=int, default=30)
    ap.add_argument("--iface", default="enP2p1s0")
    ap.add_argument("--camera-host", default="192.168.123.164")
    ap.add_argument("--seconds", type=float, default=0.0, help="record one episode of this length without the keyboard, then quit")
    a = ap.parse_args()
    task = Path(a.task_dir) / a.task_name
    task.mkdir(parents=True, exist_ok=True)
    robot, pictures = Listener(a.iface, a.side), Pictures(a.camera_host)
    t0 = time.time()
    while (robot.sample() is None or pictures.rgb is None) and time.time() - t0 < 5:
        time.sleep(0.05)
    if robot.sample() is None:
        sys.exit("no rt/lowstate or no hand state. Is the G1 on, and the hand server running?")
    if pictures.rgb is None:
        sys.exit(f"no picture from the camera ({pictures.error or 'teleimager on PC2?'})")

    keys = []
    if not a.seconds:
        threading.Thread(target=lambda: [keys.append(line.strip().lower()) for line in sys.stdin], daemon=True).start()
    episode, due, t_start = None, time.perf_counter(), 0.0
    print(f"ready: episodes go to {task}. Enter starts one.", flush=True)
    try:
        while True:
            key = keys.pop(0) if keys else None
            timed_out = episode is not None and a.seconds and time.time() - t_start >= a.seconds
            if a.seconds and episode is None:
                key = ""
            if key == "q":
                break
            if key is not None or timed_out:
                if episode is None:
                    n = 1 + max([int(p.name.split("_")[-1]) for p in task.glob("episode_*")], default=-1)
                    episode, t_start = Episode(task / f"episode_{n:04d}", a.goal, a.hz, a.side), time.time()
                    print(f"recording episode {n} ... Enter ends it, d drops it", flush=True)
                elif key == "d" or not episode.items:
                    shutil.rmtree(episode.folder)
                    print("dropped", flush=True)
                    episode = None
                else:
                    episode.save()
                    n, idle = len(episode.items), episode.idle
                    print(f"saved {episode.folder.name}: {n} samples, {n / a.hz:.1f} s"
                          + (f"; {idle} of them had no arm command (is the teleop engaged?)" if idle > n // 10 else ""), flush=True)
                    episode = None
                    if a.seconds:
                        break
            if episode is not None:
                s = robot.sample()
                if s is None or time.time() - pictures.t > STALE:
                    shutil.rmtree(episode.folder)
                    episode = None
                    print(f"dropped: {'the robot state' if s is None else 'the camera'} stopped ({pictures.error or ''})", flush=True)
                else:
                    episode.add(pictures.rgb, *s)
            due += 1.0 / a.hz
            time.sleep(max(0.0, due - time.perf_counter()))
            due = max(due, time.perf_counter() - 1.0 / a.hz)
    finally:
        if episode is not None:
            shutil.rmtree(episode.folder, ignore_errors=True)


if __name__ == "__main__":
    main()
