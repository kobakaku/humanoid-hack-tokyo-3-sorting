"""One task's video: head camera | 3D of the measured robot | status, from the conductor's recording.

    render_task.py <logs/g1replay/tasks/NNNN_...> [--attempt <attempt folder>] [--keep-jpg]

The conductor (TaskRecorder) writes rec.jsonl (~5 Hz: q = 29 lowstate joints, hand = Dex1 state, img = head jpg,
stage; and the lines: stage / grasp check / place check / task / notes) and head/*.jpg while a task runs, and starts
this after the task, with nice 15. The 3D shows the robot as measured, the basket cloud and the plan's hand path
from the attempt folder (the task's last plan), and the boxes table as it was at the start (the target in blue).
Writes task_<id>.mp4 (+ .png, its first frame) into the attempt folder (else the task folder) and deletes head/*.jpg
after a good render. Played at the recorded time (one frame per sample).
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(1, str(Path.home() / "humanoid-hack-tokyo-3-sorting/code"))
from real.s6_integration.render_attempt import G1_JOINTS, LEFT, URDF  # noqa: E402

W, H, SW = 640, 480, 420
FPS = 5


def read(task_dir):
    samples, events, info = [], [], {}
    for ln in (task_dir / "rec.jsonl").read_text().splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if "task" in r:
            info = r["task"]
        elif any(k in r for k in ("line", "note", "end", "drop", "drop_end")):
            events.append(r)
        elif "approach" in r and info.get("schema", 0) >= 3:
            events.append(r)
        elif "plan" not in r and "side_step" not in r:
            samples.append(r)
    return info, samples, events


class View3D:
    def __init__(self, att, boxes, target):
        import mujoco
        self.mj = mujoco
        spec = mujoco.MjSpec.from_string(URDF.read_text().replace('meshdir="meshes"', f'meshdir="{URDF.parent}"'))
        spec.body("pelvis").pos = [0, 0, 0]   # pelvis frame, like every pose in the logs
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.r = mujoco.Renderer(self.model, H, W, max_geom=8000)
        self.qadr = {self.model.joint(j).name: self.model.jnt_qposadr[j] for j in range(self.model.njnt)}
        self.boxes, self.target = boxes, str(target) if target is not None else None
        self.cloud, self.cloud_rgb, self.path = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))
        rng = np.random.default_rng(0)
        if att and (att / "obs.npz").exists():   # the basket as the head camera saw it when the task planned
            o = np.load(att / "obs.npz")
            dep, K = o["depth"], o["K"]
            v, u = np.nonzero((dep > 0.1) & (dep < 2.0))
            k = rng.choice(len(u), min(2500, len(u)), replace=False)
            v, u = v[k], u[k]
            z = dep[v, u]
            P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
            c = (o["T_base_cam"] @ P.T).T[:, :3]
            keep = np.linalg.norm(c[:, :2], axis=1) < 1.1
            self.cloud, self.cloud_rgb = c[keep], (o["rgb"][v, u] / 255.0)[keep]
        if att and (att / "plan.npz").exists():   # the plan's hand path (approach, reach, lift), by FK
            p = np.load(att / "plan.npz")
            qs = np.concatenate([p[k] for k in ("approach", "reach", "lift") if k in p.files])
            hand = self.model.body("left_wrist_yaw_link").id
            pts = []
            for q7 in qs[::3]:
                self.arm(q7)
                mujoco.mj_kinematics(self.model, self.data)
                pts.append(self.data.xpos[hand].copy())
            self.path = np.array(pts)

    def set(self, name, v):
        if name in self.qadr:
            self.data.qpos[self.qadr[name]] = v

    def arm(self, q7):
        for n, v in zip(LEFT, q7):
            self.set(n + "_joint", v)

    def _geom(self, typ, size, pos, rgba):
        scn = self.r.scene
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return g

    def _line(self, a, b, rgba, w=0.004):
        g = self._geom(self.mj.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], rgba)
        if g is not None:
            self.mj.mjv_connector(g, self.mj.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(a, float), np.asarray(b, float))

    def render(self, q):
        mj = self.mj
        if q is not None:
            for n, v in zip(G1_JOINTS, q):
                self.set(n + "_joint", v)
        mj.mj_kinematics(self.model, self.data)
        cam = mj.MjvCamera()
        cam.lookat[:] = [0.4, 0.0, -0.1]
        cam.distance, cam.azimuth, cam.elevation = 1.7, 40, -58   # from above, behind the right shoulder: the basket is not hidden
        self.r.update_scene(self.data, cam)
        S = mj.mjtGeom
        for p, c in zip(self.cloud, self.cloud_rgb):
            self._geom(S.mjGEOM_BOX, [0.004] * 3, p, [*c, 1])
        for k, xyz in self.boxes.items():   # the box opening points (a thin square at the rim)
            t = k == self.target
            self._geom(S.mjGEOM_BOX, [0.06, 0.06, 0.004], xyz, [0.15, 0.4, 0.95, 0.85] if t else [0.6, 0.6, 0.6, 0.5])
            if t:
                self._line(xyz, np.asarray(xyz) + [0, 0, 0.25], [0.15, 0.4, 0.95, 1], 0.006)
        for a, b in zip(self.path[:-1], self.path[1:]):
            self._line(a, b, [1.0, 0.55, 0.0, 1], 0.003)
        img = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(img, "3D measured (pelvis frame)", (8, 20), 0, 0.6, (255, 255, 255), 2)
        return img


def text(img, s, y, col=(30, 30, 30), sc=0.5, th=1, w=SW - 16):
    """Wrapped text; returns the next y."""
    words, line = s.split(), ""
    for wd in words:
        if cv2.getTextSize(line + " " + wd, 0, sc, th)[0][0] > w and line:
            cv2.putText(img, line, (8, y), 0, sc, col, th)
            y, line = y + int(22 * sc / 0.5), wd
        else:
            line = (line + " " + wd).strip()
    if line:
        cv2.putText(img, line, (8, y), 0, sc, col, th)
        y += int(22 * sc / 0.5)
    return y


def status(info, s, seen, t0, end):
    img = np.full((H, SW, 3), 250, np.uint8)
    y = text(img, f"Task {info.get('id')}: {info.get('item_en') or info.get('item')} -> box {info.get('box')}", 26, sc=0.65, th=2)
    y = text(img, ("Sim" if info.get("sim") else "Real") + f"   t = {s['t'] - t0:5.1f} s", y + 2, (90, 90, 90))
    stage = s.get("stage") or "-"
    cv2.rectangle(img, (8, y), (SW - 8, y + 36), (235, 99, 37), -1)
    cv2.putText(img, stage.upper(), (16, y + 26), 0, 0.85, (255, 255, 255), 2)
    y += 50
    retries = sum(1 for e in seen if (e.get("line") or "").startswith("task: retry") and "box moved" not in e["line"])
    if retries:
        y = text(img, f"retry {retries}/3", y, (0, 110, 200), 0.6, 2)
    g = s.get("hand")
    if g is not None:
        y = text(img, f"gripper {g:.2f}", y, (90, 90, 90))
    for pre, col in (("grasp check", None), ("place check", (120, 60, 0))):
        last = next((e["line"] for e in reversed(seen) if (e.get("line") or "").startswith(pre)), None)
        if last:
            c = col or ((0, 140, 0) if ": held" in last else (0, 0, 200) if ": empty" in last else (0, 120, 200))
            y = text(img, last, y + 6, c)
    note = next((e.get("drop_end") or e.get("drop") or e.get("note") or e.get("approach")
                 for e in reversed(seen) if any(k in e for k in ("drop_end", "drop", "note", "approach"))), None)
    if note:
        y = text(img, note, y + 6, (90, 90, 90))
    if end:
        e = end["end"]
        col = (0, 140, 0) if e["state"] == "done" else (0, 0, 200)
        msg = "CARRIED - landing unverified" if e.get("follow_drop") else e["state"].upper() + ("  " + e["error"] if e.get("error") else "")
        text(img, msg[:180], max(y + 10, H - 120), col, 0.55, 2)   # up to ~5 lines, above the bottom edge
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("--attempt", default=None)
    ap.add_argument("--keep-jpg", action="store_true")
    a = ap.parse_args()
    td = Path(a.task_dir)
    att = Path(a.attempt) if a.attempt else None
    info, samples, events = read(td)
    if not samples:
        print("no samples"); return
    out = (att if att and att.is_dir() else td) / f"task_{info.get('id')}.mp4"
    v3 = View3D(att, info.get("boxes") or {}, info.get("box"))
    blank = np.full((H, W, 3), 40, np.uint8)
    cv2.putText(blank, "no head camera" + (" (Sim)" if info.get("sim") else ""), (20, H // 2), 0, 0.8, (200, 200, 200), 2)
    if info.get("sim") and att and (att / "rgb.png").exists():   # Sim: the planning picture
        blank = cv2.resize(cv2.imread(str(att / "rgb.png")), (W, H))
        cv2.putText(blank, "Sim: the planning image", (8, 22), 0, 0.6, (255, 255, 255), 2)
    end = next((e for e in events if "end" in e), None)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W + SW}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "26",
                           str(out)], stdin=subprocess.PIPE)
    t0, head, q, ei = samples[0]["t"], blank, None, 0
    for i, s in enumerate(samples):
        while ei < len(events) and events[ei]["t"] <= s["t"]:
            ei += 1
        if s.get("img"):
            im = cv2.imread(str(td / "head" / s["img"]))
            if im is not None:
                head = cv2.resize(im, (W, H))
        q = s.get("q", q)
        last = i == len(samples) - 1
        f = np.hstack([head, v3.render(q), status(info, s, events[:ei], t0, end if last or (end and s["t"] >= end["t"]) else None)])
        ff.stdin.write(f.tobytes())
        if i == 0:
            cv2.imwrite(str(out.with_suffix(".png")), f)
    for _ in range(FPS * 2):   # hold the last frame 2 s
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", out, len(samples), "frames", flush=True)
    if ff.returncode == 0 and not a.keep_jpg:
        shutil.rmtree(td / "head", ignore_errors=True)
    (td / "video.txt").write_text(str(out) + "\n")


if __name__ == "__main__":
    main()
