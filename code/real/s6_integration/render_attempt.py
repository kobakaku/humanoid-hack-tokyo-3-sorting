"""One video of one attempt folder: head image | 3D view (MuJoCo) | status panel.

    python render_attempt.py <attempt folder> [--gif] [--out video.mp4]

Colors (head image and 3D view):
    cyan    chosen grasp (the one with a full plan)
    green   IK ok for pre-grasp and grasp
    orange  IK fails at the pre-grasp (8 cm back along the approach)
    red     IK fails at the grasp
    purple  filtered: hand would hit other scene points
    grey    filtered: approach does not point down enough
    blue    passed the filters, IK not checked (beyond --max-ik)
"""
import argparse
import os
import subprocess
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real.attempt_log import load  # noqa: E402

W, H, SW = 640, 480, 420
FPS = 20
URDF = Path.home() / "humanoid-hack-tokyo-3-sorting/external/unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
G1_JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
             "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
             "waist_yaw", "waist_roll", "waist_pitch",
             "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
             "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw"]
LEFT = G1_JOINTS[15:22]
Q_OPEN, Q_CLOSED = 0.0245, -0.02
PRE_BACK = 0.08
# BGR for cv2; RGB(A) 0-1 for MuJoCo built from the same table
COL = {"chosen": (255, 255, 0), "ok": (60, 200, 60), "pre": (0, 150, 255), "grasp": (40, 40, 230),
       "hits_scene": (200, 80, 160), "not_down": (150, 150, 150), "unchecked": (230, 150, 60)}
LABEL = {"chosen": "chosen", "ok": "IK ok", "pre": "IK fail: pre-grasp", "grasp": "IK fail: grasp",
         "hits_scene": "filtered: hits scene", "not_down": "filtered: not down", "unchecked": "IK not checked"}


def classes(d):
    g = d.get("grasps")
    if g is None:
        return np.zeros(0, object)
    n = len(g["T"])
    cl = np.array(g["status"], dtype=object)
    ik = d.get("ik")
    for i in range(n):
        if cl[i] != "ok":
            continue
        if ik is None or i >= len(ik["checked"]) or not ik["checked"][i]:
            cl[i] = "unchecked"
        elif not ik["pre_ok"][i]:
            cl[i] = "pre"
        elif not ik["grasp_ok"][i]:
            cl[i] = "grasp"
    if "plan" in d:
        cl[int(d["plan"]["grasp"])] = "chosen"
    return cl


# ---------------------------------------------------------------- head image
def head_panel(d, cl, hi=None):
    o = d["obs"]
    img = cv2.cvtColor(o["rgb"], cv2.COLOR_RGB2BGR).copy()
    meta = d["meta"]
    if "masks" in d:
        m = d["masks"]
        over = img.copy()
        pal = [(0, 210, 255), (255, 120, 60), (200, 90, 255), (60, 160, 255), (255, 200, 60), (150, 255, 150), (255, 90, 160), (90, 255, 255)]
        for i, mk in enumerate(m["masks"]):  # every SAM3 mask filled in its own colour; the target green and stronger
            tgt = i == meta.get("target")
            c = (60, 220, 60) if tgt else pal[i % len(pal)]
            a = 0.5 if tgt else 0.3
            over[mk] = ((1 - a) * over[mk] + a * np.array(c)).astype(np.uint8)
            cnt, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(over, cnt, -1, c, 2 if tgt else 1)
            v, u = np.nonzero(mk)
            if len(u):
                txt = f"{m['prompts'][i]} {m['scores'][i]:.2f}" + (" TARGET" if tgt else "")
                cv2.putText(over, txt, (int(u.min()), max(14, int(v.min()) - 5)), 0, 0.45, (0, 0, 0), 3)
                cv2.putText(over, txt, (int(u.min()), max(14, int(v.min()) - 5)), 0, 0.45, c, 1)
        img = over
    if len(cl):
        T_cam = np.linalg.inv(o["T_base_cam"])
        K = o["K"]
        g = d["grasps"]
        rank = {"not_down": 0, "hits_scene": 1, "unchecked": 2, "pre": 3, "grasp": 4, "ok": 5, "chosen": 6}
        for i in sorted(range(len(cl)), key=lambda i: rank[cl[i]]):
            T = g["T"][i]
            half = g["gap"][i] / 2
            pts = np.array([T[:3, 3] - PRE_BACK * T[:3, 2], T[:3, 3], T[:3, 3] + half * T[:3, 0], T[:3, 3] - half * T[:3, 0]])
            P = (T_cam @ np.c_[pts, np.ones(4)].T)[:3]
            if (P[2] < 0.05).any():
                continue
            uv = ((K @ P)[:2] / P[2]).T.astype(int)
            th = 3 if cl[i] == "chosen" or i == hi else (2 if cl[i] in ("ok", "pre", "grasp") else 1)
            c = (255, 255, 255) if i == hi else COL[cl[i]]
            cv2.line(img, tuple(uv[0]), tuple(uv[1]), c, th, cv2.LINE_AA)
            cv2.line(img, tuple(uv[2]), tuple(uv[3]), c, th, cv2.LINE_AA)
    # legend
    y = H - 10
    for k in ("chosen", "ok", "pre", "grasp", "hits_scene", "not_down"):
        n = int((cl == k).sum()) if len(cl) else 0
        if n == 0 and k != "chosen":
            continue
        txt = f"{LABEL[k]} ({n})"
        cv2.rectangle(img, (6, y - 11), (18, y + 1), COL[k], -1)
        cv2.putText(img, txt, (24, y), 0, 0.45, (0, 0, 0), 3)
        cv2.putText(img, txt, (24, y), 0, 0.45, (255, 255, 255), 1)
        y -= 17
    cv2.putText(img, "head camera", (8, 20), 0, 0.6, (255, 255, 255), 2)
    return img


# ---------------------------------------------------------------- 3D view
class View3D:
    def __init__(self, d, cl):
        import mujoco
        self.mj = mujoco
        text = URDF.read_text().replace('meshdir="meshes"', f'meshdir="{URDF.parent}"')
        spec = mujoco.MjSpec.from_string(text)
        spec.body("pelvis").pos = [0, 0, 0]  # base frame = pelvis, like every pose in the log
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.r = mujoco.Renderer(self.model, H, W, max_geom=20000)
        self.qadr = {}
        for j in range(self.model.njnt):
            self.qadr[self.model.joint(j).name] = self.model.jnt_qposadr[j]
        q = d["obs"]["q"]
        for name, v in zip(G1_JOINTS, q):
            self.set(name + "_joint", v)
        self.fingers(Q_OPEN)
        self.d, self.cl = d, cl
        o = d["obs"]
        rng = np.random.default_rng(0)
        # scene cloud from the depth image (coloured by RGB), subsampled
        dep = o["depth"]
        v, u = np.nonzero((dep > 0.1) & (dep < 2.0))
        k = rng.choice(len(u), min(5000, len(u)), replace=False)
        v, u = v[k], u[k]
        z = dep[v, u]
        K = o["K"]
        P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
        self.cloud = (o["T_base_cam"] @ P.T).T[:, :3]
        self.cloud_rgb = o["rgb"][v, u] / 255.0
        keep = np.linalg.norm(self.cloud[:, :2], axis=1) < 1.1
        self.cloud, self.cloud_rgb = self.cloud[keep], self.cloud_rgb[keep]
        self.item = d["scene"]["item_pc"] if "scene" in d else np.zeros((0, 3))
        if len(self.item) > 1500:
            self.item = self.item[rng.choice(len(self.item), 1500, replace=False)]
        self.look = np.median(self.item, 0) if len(self.item) else np.array([0.4, 0.1, 0.0])
        self.look = 0.5 * self.look + 0.5 * np.array([0.15, 0.1, 0.1])

    def set(self, name, v):
        if name in self.qadr:
            self.data.qpos[self.qadr[name]] = v

    def arm(self, q7):
        for n, v in zip(LEFT, q7):
            self.set(n + "_joint", v)

    def fingers(self, v):
        for s in ("left", "right"):
            for k in (1, 2):
                self.set(f"{s}_dex1_finger_joint_{k}", v)

    def _geom(self, typ, size, pos, rgba, mat=None):
        scn = self.r.scene
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float),
                             (np.eye(3) if mat is None else mat).flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return g

    def _line(self, a, b, rgba, width=0.003):
        g = self._geom(self.mj.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], rgba)
        if g is not None:
            self.mj.mjv_connector(g, self.mj.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))

    def render(self, az, hi=None, show_grasps=True):
        mj = self.mj
        mj.mj_kinematics(self.model, self.data)
        cam = mj.MjvCamera()
        cam.lookat[:] = self.look
        cam.distance, cam.azimuth, cam.elevation = 1.6, az, -28
        self.r.update_scene(self.data, cam)
        S = mj.mjtGeom
        for p, c in zip(self.cloud, self.cloud_rgb):
            self._geom(S.mjGEOM_BOX, [0.004] * 3, p, [*c, 1])
        for p in self.item:
            self._geom(S.mjGEOM_SPHERE, [0.004] * 3, p, [0.2, 1.0, 0.2, 1])
        m = self.d["meta"]
        if m.get("table_z") is not None:  # table top as cuRobo sees it
            tz = m["table_z"]
            self._geom(S.mjGEOM_BOX, [0.3, 0.575, 0.001], [0.45, 0.175, tz], [0.3, 0.5, 1.0, 0.18])
        o = self.d["obs"]  # head camera
        Tc = o["T_base_cam"]
        self._line(Tc[:3, 3], Tc[:3, 3] + 0.12 * Tc[:3, 2], [1, 1, 0, 1], 0.004)
        if show_grasps and len(self.cl):
            g = self.d["grasps"]
            for i in range(len(self.cl)):
                if self.cl[i] in ("not_down", "hits_scene") and i != hi:
                    continue
                T = g["T"][i]
                bgr = (255, 255, 255) if i == hi else COL[self.cl[i]]
                rgba = [bgr[2] / 255, bgr[1] / 255, bgr[0] / 255, 1]
                w = 0.004 if (i == hi or self.cl[i] == "chosen") else 0.0018
                p, z, x = T[:3, 3], T[:3, 2], T[:3, 0]
                half = g["gap"][i] / 2
                self._line(p - PRE_BACK * z, p - 0.06 * z, rgba, w)  # approach stem
                for s in (1, -1):  # two fingers
                    self._line(p - 0.06 * z + s * half * x, p + s * half * x, rgba, w)
                self._line(p - 0.06 * z + half * x, p - 0.06 * z - half * x, rgba, w)
        img = self.r.render()
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(img, "3D (pelvis frame)", (8, 20), 0, 0.6, (255, 255, 255), 2)
        return img


# ---------------------------------------------------------------- status panel
def status_panel(d, now):
    m = d["meta"]
    c = m.get("counts", {})
    img = np.full((H, SW, 3), 30, np.uint8)
    y = [24]

    def put(t, col=(230, 230, 230), s=0.5, th=1, dy=20):
        cv2.putText(img, t, (12, y[0]), 0, s, col, th, cv2.LINE_AA)
        y[0] += dy
    put(m.get("name", ""), (200, 200, 200), 0.5)
    ok = m.get("status") == "ok"
    put("PLAN OK" if ok else f"FAILED at {m.get('fail_stage')}", (80, 220, 80) if ok else (80, 80, 255), 0.9, 2, 30)
    for line in textwrap.wrap(str(m.get("reason", "")), 44)[:3]:
        put(line, (255, 255, 255), 0.5)
    y[0] += 6
    put(f"target: {m.get('target_name')}   start: {m.get('start')}   table_z {m.get('table_z')}", (200, 200, 200), 0.45)
    put(f"waist ypr {m.get('q_waist')}", (200, 200, 200), 0.45)
    y[0] += 6
    t = m.get("time_s", {})
    stages = [("observe", "camera + lowstate", None), ("sam3", "SAM3 masks", f"{c.get('masks', '-')} masks"),
              ("graspgenx", "GraspGenX", f"{c.get('grasps_raw', '-')} raw -> {c.get('grasps', '-')} kept"),
              ("ik", "IK per grasp", f"{c.get('ik_ok', '-')}/{c.get('ik_checked', '-')} ok"),
              ("curobo_plan", "cuRobo plan_pick", "chosen #%s" % c["chosen"] if "chosen" in c else "-")]
    order = [s[0] for s in stages]
    fs = m.get("fail_stage")
    fidx = order.index(fs) if fs in order else (order.index("curobo_plan") if fs == "curobo" else (2 if fs == "graspgenx" else 99))
    for k, (key, name, cnt) in enumerate(stages):
        if fs is None and ok:
            mark, col = "OK", (80, 220, 80)
        elif k < fidx:
            mark, col = "OK", (80, 220, 80)
        elif k == fidx:
            mark, col = "X ", (80, 80, 255)
        else:
            mark, col = "--", (120, 120, 120)
        tt = sum(v for kk, v in t.items() if kk.startswith(key.split("_")[0]))
        put(f"{mark} {name:<17}{(cnt or ''):<18}{tt:5.1f}s", col, 0.45, 1, 19)
    y[0] += 6
    put("grasp filter / IK:", (200, 200, 200), 0.45)
    put(f"  not down {c.get('not_down', '-')}   hits scene {c.get('hits_scene', '-')}", (200, 200, 200), 0.45, dy=18)
    put(f"  IK pre-grasp ok {c.get('ik_pre_ok', '-')}   grasp ok {c.get('ik_grasp_ok', '-')}", (200, 200, 200), 0.45, dy=18)
    if "plan_calls" in d:
        pc = d["plan_calls"]
        put(f"  cuRobo plan() calls {len(pc)}, ok {sum(x['ok'] for x in pc)}", (200, 200, 200), 0.45, dy=18)
    put(f"total {m.get('total_s', '-')} s", (200, 200, 200), 0.45)
    y[0] = H - 70
    cv2.line(img, (8, y[0] - 16), (SW - 8, y[0] - 16), (90, 90, 90), 1)
    for line in now[:3]:
        put(line, (255, 255, 120), 0.5)
    return img


# ---------------------------------------------------------------- frames
def frames(d):
    cl = classes(d)
    v3 = View3D(d, cl)
    ik = d.get("ik")
    q0 = ik["q0"] if ik is not None else d["obs"]["q"][15:22]
    az0 = 200.0
    k = [0]

    def frame(hi=None, now=(), grasps=True):
        az = az0 + 0.6 * k[0]
        k[0] += 1
        return np.hstack([head_panel(d, cl, hi), v3.render(az, hi, grasps), status_panel(d, list(now))])

    v3.arm(q0)
    for _ in range(int(2.5 * FPS)):
        yield frame(now=["start pose (%s)" % d["meta"].get("start"), "all grasp candidates"])
    if "plan" in d:
        p = d["plan"]
        gi = int(p["grasp"])
        for seg, fing in (("approach", Q_OPEN), ("reach", Q_OPEN), ("lift", Q_CLOSED)):
            tr, dt = p[seg], float(p[f"dt_{seg}"])
            v3.fingers(fing)
            step = max(1, int(round(1 / (FPS * dt))))
            for i in range(0, len(tr), step):
                v3.arm(tr[i])
                yield frame(gi, [f"plan: {seg}  t={i * dt:4.1f}/{len(tr) * dt:.1f}s", f"grasp #{gi}"])
        for _ in range(FPS * 2):
            yield frame(gi, ["plan end (lifted)", f"grasp #{gi}"])
        return
    # no plan: walk through the grasps the IK checked, best first, showing the arm at its IK solution
    if ik is not None:
        g = d["grasps"]
        idx = [i for i in np.argsort(np.where(g["order"] >= 0, g["order"], 10 ** 6)) if ik["checked"][i]]
        show = [i for i in idx if ik["pre_ok"][i]][:6] + [i for i in idx if not ik["pre_ok"][i]][:3]
        for i in show:
            for phase, key in (("pre-grasp", "pre"), ("grasp", "grasp")):
                qs = ik[f"{key}_q"][i]
                v3.arm(qs if np.isfinite(qs).all() else q0)
                okk = bool(ik[f"{key}_ok"][i])
                err = ik[f"{key}_pos_err"][i] * 100
                for _ in range(int(0.9 * FPS)):
                    yield frame(i, [f"grasp #{i} (rank {g['order'][i]}) {phase} IK", f"{'OK' if okk else 'FAIL'}  pos err {err:.1f} cm",
                                    str(ik["reason"][i])[:44]])
    v3.arm(q0)
    for _ in range(FPS * 2):
        yield frame(now=["end: " + str(d["meta"].get("reason"))[:40]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gif", action="store_true", help="also write a half-size GIF")
    a = ap.parse_args()
    d = load(a.folder)
    out = Path(a.out or Path(a.folder) / "attempt.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * W + SW}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out)],
                          stdin=subprocess.PIPE)
    n = 0
    for f in frames(d):
        ff.stdin.write(f.tobytes())
        if n == 0:
            cv2.imwrite(str(out.with_suffix(".png")), f)
        n += 1
    ff.stdin.close()
    ff.wait()
    print("wrote", out, n, "frames")
    if a.gif:
        g = out.with_suffix(".gif")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf",
                        "fps=10,scale=850:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse", str(g)], check=True)
        print("wrote", g)


if __name__ == "__main__":
    main()
