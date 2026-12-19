"""Record what the robot sees and does while it picks by itself, as episodes a grasping policy can be trained on.

No person steers: the planned pick is the demonstration. Each try is one episode in the layout that xr_teleoperate
writes, so unitree_IL_lerobot's convert_unitree_json_to_lerobot.py (robot type Unitree_G1_Dex1_Mono) reads it:

  <root>/<task>/episode_0007/colors/000012_color_0.jpg, data.json      tries that ended with the item in the hand
  <root>-failed/<task>/episode_0003/...                                the others

The converter takes every folder under <root> as a task, so only episodes to train on are kept there.

One sample every 1/30 s: the head-camera picture, the measured arm and hand (state) and the targets sent last
(action), as 7 left-arm angles, 7 right-arm angles and the hand angle [rad] of each side. Samples in which
nothing moves (the program is measuring or waiting) are left out after the first 0.4 s. The waist is not among
the 16 numbers a policy gets; where it stood and how far it moved is noted with each episode.

  rec = Recorder(robot, "records")          # robot: anything with the calls of robot_io.Robot
  rec.start("bag")                          # before the arm leaves for the item
  ...play the pick...
  rec.stop(holding)                         # after the check that tells whether something is in the hand

Recorder hooks the robot's command() and tick(), so everything that goes through the robot is seen, whoever calls it.
On the real robot a thread takes the samples and reads the camera through a connection of its own, so the 50 Hz
command loop is not slowed; with `threaded=False` (a simulation, where time passes only in tick) the samples are
taken inside tick().
"""
import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

FPS = 30
MIN_FRAMES = 15                  # shorter than this is not an episode
IDLE = 0.4                       # a standstill is recorded for this long, then left out until something moves [s]
STILL = 0.003                    # an arm joint or a target that changed less than this between samples did not move [rad]
STILL_HAND = 0.03                # the same for the measured hand angle, which is noisier [rad]
LEFT_ARM, RIGHT_ARM, WAIST = slice(15, 22), slice(22, 29), slice(12, 15)
GOALS = {"can": "pick up the can", "bag": "pick up the bag of chips", "caramel": "pick up the caramel box"}


def _part(values):
    return {"qpos": [float(v) for v in values], "qvel": [], "torque": []}


class Recorder:
    def __init__(self, robot, root, grab=None, threaded=True, hand_rad=5.0, gap_per_rad=0.090 / 5.4):
        """grab: a call that gives the newest head picture, RGB [H, W, 3] or the bytes of a JPEG; by default the
        robot's own camera stream (on the real G1 through a second connection) or robot.frame().
        hand_rad, gap_per_rad: the hand angle sent for "open" and the pad distance per radian, as in robot_io."""
        self.robot, self.root, self.threaded = robot, Path(root), threaded
        self._failed = self.root.with_name(self.root.name + "-failed")
        self.hand_rad, self.gap_per_rad = hand_rad, gap_per_rad
        self.grab = grab or self._camera_of(robot)
        self._command, self._tick = robot.command, robot.tick
        robot.command, robot.tick = self._on_command, self._on_tick
        self._lock = threading.Lock()
        self._target = None          # (q7, waist, hand 0..1) sent last
        self._dir = None             # the episode being written
        self._thread = None

    def detach(self):
        """Give the robot its own command() and tick() back."""
        self.robot.command, self.robot.tick = self._command, self._tick

    @staticmethod
    def _camera_of(robot):
        stream = getattr(getattr(robot, "camera", None), "color", None)
        if stream is None or not hasattr(stream, "endpoint"):
            return lambda: robot.frame().rgb
        from real.camera import _Latest   # the newest JPEG as it arrives, without decoding it
        import zmq
        host, port = stream.endpoint.rsplit("/", 1)[1].split(":")
        own = _Latest(zmq.Context.instance(), host, int(port))
        seen = [0]

        def newest():
            jpg, _, seen[0] = own.wait_newer(seen[0], 1.0)
            return jpg
        return newest

    # ---- the hooks ----

    def _on_command(self, q7, waist, hand):
        with self._lock:
            self._target = (np.array(q7, float), np.array(waist, float), float(hand))
        self._command(q7, waist, hand)

    def _on_tick(self, dt):
        self._tick(dt)
        if self._dir is not None and not self.threaded:
            self._clock += dt
            while self._clock >= self._due:
                self._sample()
                self._due += 1.0 / FPS

    # ---- one episode ----

    def start(self, kind, **note):
        """Begin an episode for a pick of this product. `note` is kept with it (grasp style, try number, ...)."""
        if self._dir is not None:
            self.stop(False, "a new episode began before this one ended")
        self._task = f"pick_{kind}"
        self._dir = self._failed / "recording" / f"{self._task}_{time.strftime('%Y%m%d-%H%M%S')}"
        (self._dir / "colors").mkdir(parents=True, exist_ok=True)
        self._goal, self._note = GOALS.get(kind, f"pick up the {kind}"), dict(note, kind=kind)
        self._rows, self._clock, self._due = [], 0.0, 0.0
        self._pose, self._moved, self._still = None, 0.0, 0
        q = np.asarray(self.robot.q(), float)
        self._right = q[RIGHT_ARM].copy()                  # the right arm is held where it is
        self._note["waist_start"] = [round(float(v), 3) for v in q[WAIST]]   # the policy does not see the waist
        if self.threaded:
            self._run = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        due = time.monotonic()
        while self._run:
            try:
                self._sample()
            except Exception as e:                        # a missing picture must not stop the robot
                self._note.setdefault("errors", []).append(str(e))
            due += 1.0 / FPS
            time.sleep(max(0.0, due - time.monotonic()))
            due = max(due, time.monotonic() - 1.0 / FPS)   # after a stall, go on from now instead of catching up

    def _sample(self):
        q = np.asarray(self.robot.q(), float)
        with self._lock:
            target = self._target
        q7, waist, hand = target if target is not None else (q[LEFT_ARM], np.array([q[12], q[14]]), None)
        gap = self.robot.hand_gap() if hasattr(self.robot, "hand_gap") else None
        sent = None if hand is None else hand * self.hand_rad
        seen = gap / self.gap_per_rad if gap is not None else sent
        if seen is None:                                   # nothing known about the hand yet
            return
        sent = seen if sent is None else sent
        # while the program measures, plans or waits for an answer the arm stands still: those samples would teach
        # a policy to do nothing, so only the first moments of a standstill are kept
        now = time.monotonic() if self.threaded else self._clock
        pose = np.concatenate([q[LEFT_ARM], [seen], q7, [sent]])
        if self._pose is None or np.abs(pose - self._pose)[[*range(7), *range(8, 16)]].max() > STILL or abs(pose[7] - self._pose[7]) > STILL_HAND:
            self._moved = now
        self._pose = pose
        if now - self._moved > IDLE:
            self._still += 1
            return
        picture = self.grab()
        i = len(self._rows)
        name = f"colors/{i:06d}_color_0.jpg"
        if isinstance(picture, (bytes, bytearray, memoryview)):
            (self._dir / name).write_bytes(picture)
        else:
            cv2.imwrite(str(self._dir / name), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        self._rows.append({
            "idx": i, "colors": {"color_0": name}, "depths": {},
            "states": {"left_arm": _part(q[LEFT_ARM]), "right_arm": _part(q[RIGHT_ARM]), "left_ee": _part([seen]),
                       "right_ee": _part([0.0]), "body": {"qpos": [float(v) for v in q[WAIST]]}},
            "actions": {"left_arm": _part(q7), "right_arm": _part(self._right), "left_ee": _part([sent]),
                        "right_ee": _part([0.0]), "body": {"qpos": [float(waist[0]), 0.0, float(waist[1])]}},
            "tactiles": None, "audios": None, "sim_state": None})

    def stop(self, success, why=""):
        """End the episode. Returns the folder it was kept in, or None if it was too short to keep."""
        if self._dir is None:
            return None
        if self._thread is not None:
            self._run = False
            self._thread.join(2.0)
            self._thread = None
        folder, rows, self._dir = self._dir, self._rows, None
        if len(rows) < MIN_FRAMES:
            shutil.rmtree(folder, ignore_errors=True)
            return None
        shape = cv2.imread(str(folder / rows[0]["colors"]["color_0"])).shape
        waist = np.array([r["states"]["body"]["qpos"] for r in rows])
        note = dict(self._note, success=bool(success), why=why, frames=len(rows), seconds=round(len(rows) / FPS, 1),
                    still_frames_left_out=self._still, waist_moved=round(float(np.abs(waist - waist[0]).max()), 3))
        data = {"info": {"version": "1.0.0", "date": time.strftime("%Y-%m-%d"), "author": "autonomous pick",
                         "image": {"width": shape[1], "height": shape[0], "fps": FPS},
                         "depth": {"width": shape[1], "height": shape[0], "fps": FPS},
                         "audio": {"sample_rate": 16000, "channels": 1, "format": "PCM", "bits": 16},
                         "joint_names": {"left_arm": [], "left_ee": [], "right_arm": [], "right_ee": [], "body": []},
                         "tactile_names": {"left_ee": [], "right_ee": []}, "sim_state": ""},
                "text": {"goal": self._goal, "desc": json.dumps(note), "steps": ""},
                "data": rows}
        (folder / "data.json").write_text(json.dumps(data))
        home = (self.root if success else self._failed) / self._task
        home.mkdir(parents=True, exist_ok=True)
        kept = home / f"episode_{sum(1 for p in home.iterdir() if p.is_dir()):04d}"
        folder.rename(kept)
        return kept


def summary(root):
    """How many episodes of each task are under `root`: {task: (kept, failed, frames kept)}."""
    root, out = Path(root), {}
    for home, col in ((root, 0), (root.with_name(root.name + "-failed"), 1)):
        if not home.is_dir():
            continue
        for task in sorted(p for p in home.iterdir() if p.is_dir() and p.name.startswith("pick_")):
            row = out.setdefault(task.name, [0, 0, 0])
            for ep in task.glob("episode_*/data.json"):
                row[col] += 1
                if col == 0:
                    row[2] += len(list((ep.parent / "colors").glob("*.jpg")))
    return {k: tuple(v) for k, v in out.items()}


if __name__ == "__main__":
    import sys
    for task, (kept, failed, frames) in summary(sys.argv[1] if len(sys.argv) > 1 else "records").items():
        print(f"{task}: {kept} episodes with the item in the hand ({frames} frames, {frames / FPS / 60:.1f} min), {failed} without")
