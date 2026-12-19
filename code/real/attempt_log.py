"""One folder per pick attempt: what the pipeline saw, computed and decided. npz + json + png, nothing else.

Writer (used by record_attempt.py, or as a hook inside another pipeline script):
    A = Attempt("/tmp/g1replay/attempts")          # makes <root>/<YYYYmmdd-HHMMSS>[-tag]
    A.obs(rgb, depth, K, T_base_cam, q29)
    with A.stage("sam3"): ...                        # wall time per stage -> meta.json "time_s"
    A.masks(masks, scores, prompts, target_index, target_name)
    A.grasps(T [N,4,4], conf [N], gap [N], status [N] str, clear_dist [N])
    A.ik(...); A.plan(...)
    A.fail("curobo", "no plan for any of 41 grasps")  or  A.done()
Live (web viewer, serve_attempts.py):
    A.event("sam3")                                  # stage now running; also done by `with A.stage(...)`
    A = Attempt.open(folder); A.event("executing"); A.live(q_left=q7, hand=h)   # from the executor

Files:
    obs.npz     rgb uint8 HxWx3, depth float32 m, K 3x3, T_base_cam 4x4, q float 29 (lowstate motor q)
    rgb.png     the same image (for a quick look)
    masks.npz   masks bool [M,H,W], scores [M], prompts [M] str
    grasps.npz  T [N,4,4] base frame (GraspGenX root: z approach, x closing), conf, gap, status str, clear_dist
    ik.npz      per grasp (same N order): pre_ok, pre_pos_err, pre_rot_err, pre_q [N,7], grasp_ok, ..., reason str
    plan.npz    approach/reach/lift [T,7], dt_*, grasp index, q0 [7]
    plan_calls.json  every cuRobo plan() call inside plan_pick: stage, number of targets, ok, seconds
    meta.json   target, counts, table_z, start, time_s per stage, status, fail_stage, reason
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

LEFT_ARM = list(range(15, 22))
WAIST = [12, 13, 14]


class Attempt:
    def __init__(self, root, tag=""):
        name = time.strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
        self.dir = Path(root) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = {"name": name, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "time_s": {}, "counts": {},
                     "status": "running", "fail_stage": None, "reason": None}
        self._t0 = time.time()
        self._write_meta()

    @classmethod
    def open(cls, folder):
        """Reopen an attempt folder (e.g. exec_pick.py adding the execution events to the planning attempt)."""
        self = cls.__new__(cls)
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.meta.setdefault("events", [])
        self._t0 = time.time()
        self._tq = 0.0
        return self

    def _write_meta(self):
        _atomic(self.dir / "meta.json", json.dumps(self.meta, indent=1, default=_py))

    def event(self, stage, **info):
        """Live progress: the stage now running (camera, sam3, graspgenx, ik, plan, dry-run, executing, approach,
        reach, close, lift, holding, released, ...). The web viewer shows it at once."""
        self.meta["stage"] = stage
        self.meta.setdefault("events", []).append({"t": round(time.time(), 2), "stage": stage, **info})
        self._write_meta()

    def live(self, q_left=None, hand=None, min_dt=0.1):
        """Current left-arm joints [7] and hand angle while executing (live.json, at most every min_dt s)."""
        now = time.time()
        if now - getattr(self, "_tq", 0.0) < min_dt:
            return
        self._tq = now
        _atomic(self.dir / "live.json", json.dumps({"t": round(now, 3), "q_left": q_left, "hand": hand}, default=_py))

    def set(self, **kw):
        self.meta.update(kw)
        self._write_meta()

    def count(self, **kw):
        self.meta["counts"].update(kw)
        self._write_meta()

    @contextmanager
    def stage(self, name):
        self.event(name)
        t = time.time()
        try:
            yield
        finally:
            self.meta["time_s"][name] = round(time.time() - t, 2)
            self._write_meta()

    def obs(self, rgb, depth, K, T_base_cam, q):
        self.arrays("obs", rgb=rgb, depth=depth.astype(np.float32), K=K, T_base_cam=T_base_cam, q=np.asarray(q))
        import cv2
        cv2.imwrite(str(self.dir / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.set(q_waist=np.round(q[WAIST], 3), q_left_arm=np.round(q[LEFT_ARM], 3), T_base_cam_xyz=np.round(T_base_cam[:3, 3], 3))

    def masks(self, masks, scores, prompts, target=None, target_name=None):
        m = np.asarray(masks, bool).reshape(-1, *np.asarray(masks).shape[-2:]) if len(masks) else np.zeros((0, 1, 1), bool)
        self.arrays("masks", masks=m, scores=np.asarray(scores, float), prompts=np.asarray(prompts, str))
        self.set(target=target, target_name=target_name)
        self.count(masks=len(m))

    def arrays(self, name, **arrs):
        tmp = self.dir / f".{name}.tmp.npz"
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in arrs.items()})
        tmp.replace(self.dir / f"{name}.npz")

    def fail(self, stage, reason):
        self.set(status="fail", fail_stage=stage, reason=reason, total_s=round(time.time() - self._t0, 1))

    def done(self, reason="plan found"):
        self.set(status="ok", fail_stage=None, reason=reason, total_s=round(time.time() - self._t0, 1))


def _atomic(path, text):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _py(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def load(folder):
    """Everything in an attempt folder as a dict of dicts (missing files -> absent keys)."""
    d = Path(folder)
    out = {"dir": d, "meta": json.loads((d / "meta.json").read_text())}
    for n in ("obs", "masks", "grasps", "ik", "plan", "scene"):
        if (d / f"{n}.npz").exists():
            z = np.load(d / f"{n}.npz", allow_pickle=False)
            out[n] = {k: z[k] for k in z.files}
    if (d / "live.json").exists():
        try:
            out["live"] = json.loads((d / "live.json").read_text())
        except ValueError:
            pass
    if (d / "plan_calls.json").exists():
        out["plan_calls"] = json.loads((d / "plan_calls.json").read_text())
    return out
