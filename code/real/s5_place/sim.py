"""Sim mode of exec_pick.py (--sim): a kinematic stand-in for ArmSdkSender. Nothing is sent: no DDS, no rt/arm_sdk, no Dex1.

The simulated robot follows the commanded joints exactly, at the real timing (exec_pick's own loop and sleeps).
The held item is a box the size of the item's points (the plan's item_box), attached to the left gripper from the
close until the open, then left where it was let go.

State for the page, written at most every 0.05 s to the --sim-state file (json, replaced atomically):
  {"t": unix time, "q": [29 motor angles, rt/lowstate order], "hand" and "hand_left": Dex1-1 left rad (0 closed, 5.4 open),
   "item": null | {"pos": [x,y,z], "quat": [w,x,y,z], "size": [dx,dy,dz], "held": bool}}   (pelvis frame)

Video of one task:  python sim.py render <trace npz> <mp4> [--speed 3]   (exec_pick --sim starts it after each task)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ARM_IDS = list(range(15, 29))
URDF = Path(__file__).resolve().parents[3] / "external/unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
G1_JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
             "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
             "waist_yaw", "waist_roll", "waist_pitch",
             "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
             "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
ANCHOR = "left_wrist_yaw_link"     # the held item moves rigidly with this body
F_OPEN, F_CLOSED = 0.0245, -0.02   # Dex1-1 finger slide [m] in the URDF
HAND_MAX = 5.4
GRIP_SHUT, GRIP_OPEN = 1.0, 2.0    # hand rad: below = closed on the item, above = let go
GRIP_STOP = {"pringles": 1.6, "caramel": 0.9, "chips": 0.3}   # where the sim fingers stop on each item [rad] (made up, not measured)
BOX_DIMS = (0.30, 0.25, 0.20)      # target box drawn in the video: opening centre at place_xyz (rim height)
W, H = 720, 600


def _model(width=W, height=H):
    import mujoco
    text = URDF.read_text().replace('meshdir="meshes"', f'meshdir="{URDF.parent}"')
    spec = mujoco.MjSpec.from_string(text)
    spec.body("pelvis").pos = [0, 0, 0]   # pelvis at the origin: MuJoCo's world is the pelvis frame
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    m = spec.compile()
    return mujoco, m, mujoco.MjData(m)


def _pose(mj, m, d, q29, hand):
    adr = {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt)}
    for n, v in zip(G1_JOINTS, q29):
        if n + "_joint" in adr:
            d.qpos[adr[n + "_joint"]] = v
    f = F_CLOSED + (F_OPEN - F_CLOSED) * float(np.clip(hand / HAND_MAX, 0, 1))
    for k in (1, 2):
        for side, v in (("left", f), ("right", F_OPEN)):
            if f"{side}_dex1_finger_joint_{k}" in adr:
                d.qpos[adr[f"{side}_dex1_finger_joint_{k}"]] = v
    mj.mj_kinematics(m, d)


def mat_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SimSender:
    """The ArmSdkSender calls exec_pick.py makes, on a simulated state."""

    def __init__(self, q29, hand, state_file=None):
        self.mj, self.m, self.d = _model(64, 64)
        self.q = np.array(q29, float)
        self.hand = float(hand)
        self.waist_hold = self.q[12:15].copy()
        self.mode = "idle"
        self.state_file = Path(state_file) if state_file else None
        self.t0 = time.monotonic()
        self.rows, self.items = [], []   # trace: [t, 14 arm joints, hand, waist 3], item [pos 3, quat 4, shown 1]
        self.item = None                 # {"T": 4x4 pelvis frame, "size", "held", "off": 4x4 in the anchor frame}
        self._t_write = 0.0
        self._write()

    # --- the ArmSdkSender interface used by exec_pick.py
    def wait_state(self, timeout=None):
        return True

    def measured_q(self, ids):
        return self.q[list(ids)].copy()

    def measured_hand(self):
        """The commanded angle, except that the fingers stop on an item they close on (GRIP_STOP) until it is let go or dropped."""
        it = self.item
        if it is not None and not it["done"] and it.get("stop") is not None and self.hand < it["stop"]:
            return it["stop"]
        return self.hand

    def engage(self):
        self.mode = "engaged"
        return True

    def release(self):
        self.mode = "idle"

    def busy(self):
        return False

    def update(self, q14, h=None):
        if self.mode != "engaged":
            return None
        self.q[15:29] = q14
        self.q[12:15] = self.waist_hold
        if h is not None:
            self.hand = float(h)
        self._item_step()
        t = time.monotonic() - self.t0
        self.rows.append(np.concatenate([[t], self.q[15:29], [self.measured_hand()], self.q[12:15]]))   # the fingers as drawn
        it = self.item
        self.items.append(np.r_[it["T"][:3, 3], mat_quat(it["T"][:3, :3]), 1.0] if it else np.r_[np.zeros(3), 1, 0, 0, 0, 0.0])
        if time.monotonic() - self._t_write >= 0.05:
            self._write()

    # --- the held item
    def set_item(self, box, name=None):
        """box [6]: centre [3] and size [3] in the pelvis frame (the plan's item_box), axis-aligned; None = no item.
        name: the item key, for where the fingers stop on it (GRIP_STOP)."""
        if box is None or len(box) < 6:
            self.item = None
            return
        T = np.eye(4); T[:3, 3] = box[:3]
        self.item = {"T": T, "size": np.asarray(box[3:6], float), "held": False, "off": None, "done": False, "stop": GRIP_STOP.get(name)}

    def drop_item(self):
        """--sim-drop-at: the item falls out of the gripper here (it stays where it is)."""
        if self.item is not None and self.item["held"]:
            self.item["held"], self.item["done"] = False, True

    def _anchor(self):
        _pose(self.mj, self.m, self.d, self.q, self.hand)
        b = self.d.body(ANCHOR)
        T = np.eye(4); T[:3, :3] = b.xmat.reshape(3, 3); T[:3, 3] = b.xpos
        return T

    def _item_step(self):
        it = self.item
        if it is None:
            return
        if not it["held"] and not it["done"] and self.hand < GRIP_SHUT:
            A = self._anchor()
            it["held"], it["off"] = True, np.linalg.inv(A) @ it["T"]
        elif it["held"] and self.hand > GRIP_OPEN:
            it["held"], it["done"] = False, True   # let go: it stays where it is (over the box)
        if it["held"]:
            it["T"] = self._anchor() @ it["off"]

    def _write(self):
        self._t_write = time.monotonic()
        if not self.state_file:
            return
        it = self.item
        st = {"t": round(time.time(), 3), "q": [round(float(v), 5) for v in self.q], "hand": round(self.measured_hand(), 4), "hand_left": round(self.measured_hand(), 4),
              "item": None if it is None else {"pos": it["T"][:3, 3].round(4).tolist(), "quat": mat_quat(it["T"][:3, :3]).round(5).tolist(),
                                               "size": it["size"].round(4).tolist(), "held": bool(it["held"])}}
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_name(self.state_file.name + ".tmp")
        tmp.write_text(json.dumps(st))
        os.replace(tmp, self.state_file)

    # --- one task's video
    def save_trace(self, i0, path, stages, plan_npz=None):
        """Trace rows i0.. -> npz for render(). stages: [(t, name)] in the sender's time. -> number of rows"""
        n = min(len(self.rows), len(self.items))   # a Ctrl-C between the two appends leaves one row without its item
        tr = np.array(self.rows[i0:n], float)
        if len(tr) < 2:
            return 0
        extra = {}
        if plan_npz:
            P = np.load(plan_npz)
            for k in ("world", "place_xyz", "item_box"):
                if k in P.files:
                    extra[k] = P[k]
        np.savez(path, tr=tr, item=np.array(self.items[i0:n], float), q29=self.q,
                 item_size=self.item["size"] if self.item else np.zeros(3),
                 stages=np.array([f"{t}|{n}" for t, n in stages if t >= tr[0, 0] - 1e-6]), **extra)
        return len(tr)

    def start_render(self, trace, mp4, speed=3.0):
        """Render in a separate process (the 50 Hz loop is not held up). -> Popen; prints 'sim video: <mp4>' when written."""
        return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "render", str(trace), str(mp4), "--speed", str(speed)],
                                stdout=None, stderr=subprocess.DEVNULL)


def render(trace, out, speed=3.0, fps=20):
    """MuJoCo video of a sim trace: the robot, the basket walls, the target box and the item box; front-left and top views."""
    import cv2
    os.environ.setdefault("MUJOCO_GL", "egl")
    z = np.load(trace, allow_pickle=False)
    tr, items = np.asarray(z["tr"], float), np.asarray(z["item"], float)
    q29 = np.asarray(z["q29"], float).copy()
    size = np.asarray(z["item_size"], float)
    world = json.loads(str(z["world"])) if "world" in z.files else {}
    place = np.asarray(z["place_xyz"], float) if "place_xyz" in z.files and len(z["place_xyz"]) else None
    stages = sorted((float(s.split("|", 1)[0]), s.split("|", 1)[1]) for s in map(str, z["stages"])) if "stages" in z.files else []
    mj, m, d = _model()
    r = mj.Renderer(m, H, W, max_geom=20000)
    S = mj.mjtGeom
    cs = [np.array(c["pose"][:3]) for k, c in world.items() if "wall" in k] or [np.array([0.40, 0.0, 0.0])]
    look = 0.6 * np.mean(cs, 0) + 0.4 * np.array([0.0, 0.0, 0.25])
    if place is not None:
        look = 0.5 * look + 0.5 * np.array([place[0] * 0.5, place[1] * 0.5, 0.2])
    views = {"front": (205.0, -22.0, 2.1, "front-left"), "top": (0.0, -89.0, 2.0, "top (robot faces up, its left is on the left)")}

    def geom(typ, size, pos, rgba, mat=None):
        scn = r.scene
        if scn.ngeom < scn.maxgeom:
            mj.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, float), np.asarray(pos, float),
                            (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
            scn.ngeom += 1

    def frame(view, it):
        az, el, dist, label = views[view]
        cam = mj.MjvCamera()
        cam.lookat[:] = look if view != "top" else [look[0] * 0.8, look[1], 0.0]
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        r.update_scene(d, cam)
        for k, c in world.items():
            wall = "wall" in k
            geom(S.mjGEOM_BOX, np.array(c["dims"]) / 2, c["pose"][:3], [0.2, 0.6, 1.0, 0.45] if wall else [0.5, 0.5, 0.5, 0.15], quat_mat(c["pose"][3:7]))
        if place is not None:   # target box: 4 walls and a floor, opening centre at place_xyz
            bx, by, bz = BOX_DIMS
            c = np.array([place[0], place[1], place[2] - bz / 2])
            th = 0.006
            for pos, half in (([0, 0, -bz / 2], [bx / 2, by / 2, th]), ([bx / 2, 0, 0], [th, by / 2, bz / 2]), ([-bx / 2, 0, 0], [th, by / 2, bz / 2]),
                              ([0, by / 2, 0], [bx / 2, th, bz / 2]), ([0, -by / 2, 0], [bx / 2, th, bz / 2])):
                geom(S.mjGEOM_BOX, half, c + np.array(pos), [0.55, 0.55, 0.55, 0.6])
        if it[7] > 0.5 and size.any():
            geom(S.mjGEOM_BOX, size / 2, it[:3], [1.0, 0.55, 0.1, 0.9], quat_mat(it[3:7]))
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(img, label, (10, H - 12), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (10, H - 12), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W * 2}x{H}", "-r", str(fps), "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(tmp)], stdin=subprocess.PIPE)
    t0, t1 = tr[0, 0], tr[-1, 0]
    n = int(np.ceil((t1 - t0) / speed * fps)) + fps
    for k in range(n):
        t = min(t0 + k / fps * speed, t1)
        i = int(min(np.searchsorted(tr[:, 0], t, side="right") - 1, len(tr) - 1))
        q = q29.copy()
        q[15:29], q[12:15] = tr[i, 1:15], tr[i, 16:19]
        _pose(mj, m, d, q, tr[i, 15])
        img = np.hstack([frame(v, items[i]) for v in views])
        name = ""
        for ts, nm in stages:
            if ts <= t + 1e-9:
                name = nm
        y = 30
        for txt, sc, th, col in [(f"SIM  {name or '-'}", 0.9, 2, (120, 255, 255)),
                                 (f"t {t - t0:5.1f} / {t1 - t0:.1f} s   x{speed:g}   waist yaw {np.degrees(tr[i, 16]):+5.1f} deg   hand {tr[i, 15]:.1f} rad",
                                  0.55, 1, (255, 255, 255))]:
            cv2.putText(img, txt, (10, y), 0, sc, (0, 0, 0), th + 3, cv2.LINE_AA)
            cv2.putText(img, txt, (10, y), 0, sc, col, th, cv2.LINE_AA)
            y += 26
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    os.replace(tmp, out)
    return n


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "render":
        sp = float(sys.argv[sys.argv.index("--speed") + 1]) if "--speed" in sys.argv else 3.0
        render(sys.argv[2], sys.argv[3], speed=sp)
        print(f"sim video: {sys.argv[3]}", flush=True)
    else:
        sys.exit(__doc__)
