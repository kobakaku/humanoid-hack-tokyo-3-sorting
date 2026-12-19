"""Play saved poses or a make_path.py path on the G1 MuJoCo model and write an mp4 (side view, front view, head camera).

  render_path.py path_init --speed 0.3 --out path_init.mp4

The legs are timed as goto_pose.py times them (straight lines in joint space, the joint that has farthest to go
sets the time). The wrist path is drawn as dots: blue = the path points, red = where the left wrist has been.
It starts at the recorded arm pose when available, otherwise at the first point. No robot connection.
"""
import argparse
import json
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "web_teleop"))
from g1_scene import G1Scene

ARM_IDS = list(range(15, 29))
URDF = REPO / "external" / "unitree_ros" / "robots" / "g1_description" / "g1_29dof_mode_15_with_dex1_1.urdf"


def load(name):
    path = Path(name) if name.endswith(".json") else HERE / "saved" / f"{name}.json"
    pose = json.loads(path.read_text())
    return pose.get("path", [pose["q"]]), pose


def add_sphere(scene, pos, rgba, size=0.008):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                        np.asarray(pos, dtype=float), np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    scene.ngeom += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("poses", nargs="+")
    p.add_argument("--speed", type=float, help="override the first path's speed (rad/s)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--out", default="path.mp4")
    args = p.parse_args()

    qs, hand = [], None
    for n in args.poses:
        pts, pose = load(n)
        if not qs:
            if args.speed is None:
                args.speed = pose.get("speed", 0.5)
            if "start_q" in pose:
                qs.append(pose["start_q"])
        qs += pts
        hand = pose.get("dex1_left_q", hand)
    if not np.isfinite(args.speed) or args.speed <= 0 or args.fps <= 0:
        p.error("speed and fps must be finite and positive")
    waist = np.array(qs[0][12:15])
    qs = [np.array([q[i] for i in ARM_IDS]) for q in qs]

    g = G1Scene(str(URDF))
    m, d = g.model, g.data
    g.set_waist(waist)
    g.set_gripper(0.0, hand or 0.0)

    def wrist(q):
        g.set_arm(q)
        g.forward()
        return g.wrist_pose("left")[:3, 3].copy()

    plan = [wrist(q) for q in qs]

    frames = []  # arm joints per frame
    for q0, q1 in pairwise(qs):
        t = max(float(np.max(np.abs(q1 - q0))) / args.speed, 0.02)
        n = max(1, round(t * args.fps))
        frames += [q0 + (q1 - q0) * k / n for k in range(n)]
    frames.append(qs[-1])
    frames = [qs[0]] * args.fps + frames + [qs[-1]] * args.fps  # 1 s still at both ends

    W, H = 480, 480
    r = mujoco.Renderer(m, height=H, width=W)
    cams = []
    for az, el in ((90, -15), (180, -25)):  # side (from the robot's left), front
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = [0.2, 0.15, 0.1]
        c.distance, c.azimuth, c.elevation = 1.6, az, el
        cams.append(c)

    out = Path(args.out)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W * 2 + 640 * H // 480}x{H}", "-r", str(args.fps), "-i", "-",
                           "-pix_fmt", "yuv420p", "-vcodec", "libx264", str(out)], stdin=subprocess.PIPE)
    trail = []
    for q in frames:
        g.set_arm(q)
        g.forward()
        trail.append(g.wrist_pose("left")[:3, 3].copy())
        imgs = []
        for c in cams:
            r.update_scene(d, camera=c)
            for x in plan:
                add_sphere(r.scene, x, (0.2, 0.4, 1.0, 0.8))
            for x in trail[::3]:
                add_sphere(r.scene, x, (1.0, 0.2, 0.2, 1.0), 0.006)
            imgs.append(r.render())
        head = g.render_head()
        head = head[:, :, :3] if head.shape[0] == H else np.asarray(
            __import__("PIL.Image", fromlist=["Image"]).fromarray(head).resize((640 * H // 480, H)))
        ff.stdin.write(np.concatenate(imgs + [head], axis=1).astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out, f"{len(frames) / args.fps:.1f} s")


if __name__ == "__main__":
    main()
