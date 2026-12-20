"""Resident planner for the :8070 Plan button: code/real/s3a_grasp_graspgenx/ik_pick.py, run in this process so SAM3,
GraspGenX and cuRobo IK are loaded once and stay warm. ik_pick.main() is called as
is, with two loaders cached (GraspGenerator(), ikpick.BatchIK(joints)). SAM3 already caches itself in core.segment.
Sends nothing to the robot.

  ../../.venv/bin/python -u plan_server.py            # 127.0.0.1:8075
  GET  /health -> {"ready": bool, "runs": n}
  POST /plan   body {"argv": [...ik_pick.py args...], "log": path} -> ik_pick's stdout, streamed line by line

If ik_pick.py changes it is reloaded before the next run; if core/*.py, pick_target.py, code/real/g1_head.py or config/ change, the process restarts
itself after the run (the models load once more).
"""
import contextlib
import importlib
import io
import json
import os

# one OpenBLAS thread: numpy's many small products in the planner (core/shape_grasp.py) are 10x slower when a thread per
# core fights the rest of Thor's load. Must be set before numpy loads (ik_pick.py sets it too, for a run outside this server).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TEAM = Path.home() / "humanoid-hack-tokyo-3-sorting"
G1PICK = TEAM / "code/real/s3a_grasp_graspgenx"   # the planner (ik_pick.py, core/)
HERE = TEAM / "logs/g1replay"                      # data: plan_out/, frames/
sys.path.insert(0, str(G1PICK))
os.chdir(G1PICK)

STATE = {"ready": False, "runs": 0, "busy": False, "loaded_at": None}
LOCK = threading.Lock()


def sources():
    fs = ([G1PICK / "ik_pick.py", G1PICK / "pick_target.py", TEAM / "code/real/g1_head.py"] + sorted((G1PICK / "core").glob("*.py"))
          + sorted(f for f in (G1PICK / "config").rglob("*") if f.is_file()))   # core reads config/ at import
    return {str(f): f.stat().st_mtime_ns for f in fs if f.exists()}


SRC0 = sources()
ik_pick = importlib.import_module("ik_pick")
from core import grasp as _grasp, ikpick as _ikpick  # noqa: E402

_GEN, _BIK = [None], {}
_RealGen, _RealBIK = _grasp.GraspGenerator, _ikpick.BatchIK


def cached_gen():
    if _GEN[0] is None:
        _GEN[0] = _RealGen()
    return _GEN[0]


WAIST_TOL = 0.01   # rad: reuse a solver built for a waist this close (cuRobo bakes the locked joints in; a rebuild is ~12 s)


def cached_bik(joints, **kw):
    """BatchIK with the other joints locked at `joints`. Reused when every locked joint is within WAIST_TOL of an
    existing solver's (the waist jitters a few mrad between frames); otherwise built (and the oldest of 4 dropped)."""
    kws = tuple(sorted(kw.items()))
    for key, (jj, bik) in _BIK.items():
        if key[0] == kws and set(jj) == set(joints) and max(abs(float(joints[k]) - jj[k]) for k in joints) <= WAIST_TOL:
            return bik
    if len(_BIK) >= 4:
        _BIK.pop(next(iter(_BIK)))
    print("BatchIK: building for", {k: round(float(v), 3) for k, v in joints.items() if "waist" in k}, flush=True)
    bik = _RealBIK(joints, **kw)
    _BIK[(kws, time.time())] = ({k: float(v) for k, v in joints.items()}, bik)
    return bik


_grasp.GraspGenerator = cached_gen
_ikpick.BatchIK = cached_bik


class Tee(io.TextIOBase):
    def __init__(self, *outs):
        self.outs = outs

    def write(self, s):
        for o in self.outs:
            try:
                o.write(s)
                o.flush()
            except Exception:
                pass
        return len(s)

    def flush(self):
        pass


class LineSink(io.TextIOBase):
    """Write to the HTTP client line by line."""
    def __init__(self, wfile):
        self.w, self.buf = wfile, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.w.write((line + "\n").encode())
            self.w.flush()
        return len(s)


def run(argv, sink):
    global ik_pick
    if (G1PICK / "ik_pick.py").stat().st_mtime_ns != SRC0.get(str(G1PICK / "ik_pick.py")):
        ik_pick = importlib.reload(ik_pick)
        SRC0[str(G1PICK / "ik_pick.py")] = (G1PICK / "ik_pick.py").stat().st_mtime_ns
    old = sys.argv
    sys.argv = ["ik_pick.py"] + list(argv)
    code = 0
    try:
        with contextlib.redirect_stdout(sink):
            ik_pick.main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    except Exception:
        sink.write(traceback.format_exc())
        code = 1
    finally:
        sys.argv = old
        import logging   # loggers created during a run may hold this run's sink: point them back at the real stderr
        for lg in [logging.getLogger()] + [logging.getLogger(n) for n in logging.root.manager.loggerDict]:
            for h in getattr(lg, "handlers", []):
                if isinstance(h, logging.StreamHandler) and h.stream not in (sys.__stderr__, sys.__stdout__):
                    h.setStream(sys.__stderr__)
    STATE["runs"] += 1
    return code


def restart_if_core_changed():
    now = sources()
    changed = [f for f, t in now.items() if f != str(G1PICK / "ik_pick.py") and SRC0.get(f) != t]
    if changed:
        print("core changed, restarting:", changed, flush=True)
        os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).resolve())] + sys.argv[1:])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/health"):
            b = json.dumps({"ready": STATE["ready"] and not STATE["busy"], **STATE}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_error(404)

    def do_POST(self):
        if not self.path.startswith("/plan"):
            return self.send_error(404)
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not LOCK.acquire(blocking=False):
            return self.send_error(409, "busy")
        try:
            STATE["busy"] = True
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            t0 = time.time()
            log = open(req["log"], "w") if req.get("log") else None
            sink = Tee(*(x for x in (LineSink(self.wfile), log) if x is not None))
            code = run(req.get("argv", []), sink)
            msg = json.dumps({"plan_server": {"exit": code, "s": round(time.time() - t0, 2)}})
            sink.write(msg + "\n")
            print(time.strftime("%H:%M:%S"), "plan", req.get("argv", [])[:2], "exit", code, f"{time.time() - t0:.1f} s", flush=True)
            if log:
                log.close()
        finally:
            STATE["busy"] = False
            LOCK.release()
        restart_if_core_changed()


def warm(frame):
    """One short plan on a saved frame at start (into a scratch folder) so the first real Plan is warm: SAM3, the cuRobo IK
    and its CUDA graph load here. As the conductor plans (shape grasps: GraspGenX is not loaded), one target, a short budget."""
    out = HERE / "plan_out" / "_warm"
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with open(out / "warm.log", "w") as f:
        code = run(["--item", "ポテトチップス", "--frame", str(frame), "--out", str(out), "--soft", "--grasps", "shape",
                    "--waist-deg", "-45", "--max-targets", "1", "--plan-budget", "5",
                    "--start-pose", str(Path.home() / "humanoid-hack-tokyo-3-sorting/code/real/s0b_teleop/poses/saved/init.json")], f)
    print(f"warm-up exit {code}, {time.time() - t:.1f} s", flush=True)


def main():
    frames = sorted((HERE / "frames").glob("web_*.npz"))
    if frames:
        try:
            warm(frames[-1])
        except Exception:
            traceback.print_exc()
    STATE.update(ready=True, loaded_at=time.strftime("%H:%M:%S"))
    print("plan_server ready on 127.0.0.1:8075", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8075), H).serve_forever()


if __name__ == "__main__":
    main()
