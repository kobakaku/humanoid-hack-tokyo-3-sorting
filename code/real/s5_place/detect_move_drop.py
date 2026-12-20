"""Standalone drop test: the G1 faces the boxes with an item in the LEFT Dex1-1. Read the box markers, side-step (and
step forward/back) in rounds until the gripper is over the target box opening, open, walk back.

  python code/real/s5_place/detect_move_drop.py --box 4         # dry run: camera + joints -> plan; sends nothing
  python code/real/s5_place/detect_move_drop.py --box 4 --go    # sends (gantry, a person at the e-stop, FSM 501)

--go sequence (Enter at each prompt goes on; "q" + Enter or Ctrl-C stops):
  1. weight 0 -> 1 holding the measured arms; from any pose a slow joint line (--approach-speed) to the first point of
     --pre-path (arms down), the path to init, then the left arm to --init-pose (the page's init, as exec_pick
     --hold-pose). Already at init: only the last short move
  2. load: gripper opens to --open-to; Enter closes it on the item (--no-load: keep the gripper as it is)
  3. each round: markers in --frames head frames -> target opening (pelvis frame); pads centre from the measured
     joints; walk GAIN of the error, sideways and forward at once (as approach_basket.py), settle, look again.
     Ends within --tol, or after --rounds. Enter before the first walk (--confirm-each: before every walk)
  4. gripper opens if the pads are within --drop-tol of the opening (else Enter drops anyway), wait
  5. arms down along --pre-path backwards (hands by the waist), walk back what was walked (--no-return: stay),
     weight 1 -> 0
Needs the walking service in FSM 501 (real/walk.py), as check_walk.py and approach_basket.py.
Ctrl-C: walking stops, weight 1 -> 0 where the arm is.
"""
import argparse
import json
import signal
import threading
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real import hand_view as hv  # noqa: E402
from real import walk as real_walk  # noqa: E402
from real.s2b_find_boxes import boxes_in_view as BV  # noqa: E402

HERE = Path(__file__).resolve().parent
SAVED = HERE.parent / "s0b_teleop" / "poses" / "saved"
LEFT = slice(0, 7)
HAND_CLOSED, HAND_MAX = 0.0, 5.4
PERIOD = 0.02
END_TOL = 0.35                    # --init-pose may be this far from the end of --pre-path, as exec_pick --end-tol [rad]
GAIN = 0.7                        # walk this share of the error each round
STEP_MAX = 0.15                   # at most this far per round, near [m]
STEP_FAR, FAR_ERR = 0.30, 0.25    # while the error is over FAR_ERR, at most STEP_FAR per round [m]
ROUNDS_MAX = 8
SPEED_MAX = 0.10                  # [m/s]
SENDERS = r"python[0-9.]* (-u )?(\S*/)?(web_teleop|goto_pose|exec_pick|hand|sweep_check_pose|check_walk|approach_basket)\.py( |$)|teleop_hand_and_arm"
PAGE = "http://127.0.0.1:8070/api/task"


def page_busy():
    """The page's task state if it is running one, else None (also when unreachable)."""
    import urllib.request
    req = urllib.request.Request(PAGE, headers={"Origin": "http://127.0.0.1:8070", "Referer": "http://127.0.0.1:8070/"})
    try:
        t = json.load(urllib.request.urlopen(req, timeout=2))
    except Exception:
        return None
    return f"task {t.get('id')} {t.get('state')} (stage {t.get('stage')})" if t.get("state") == "running" else None


def walk_xy(loco, dx, dy, speed, tick):
    """Walk dx forward and dy left [m] at once, both ending together, by time. Same as approach_basket.walk_xy."""
    T = max(abs(dx), abs(dy)) / speed
    vx, vy = dx / T, dy / T
    t0, t_cmd = time.monotonic(), None
    try:
        while (t := time.monotonic() - t0) < T:
            if t_cmd is None or t - t_cmd >= real_walk.CMD_EVERY:
                code = loco.SetVelocity(vx, vy, 0.0, real_walk.CMD_LASTS)
                t_cmd = t
                if code != 0:
                    raise real_walk.Refused(f"the walking service refused the step (code {code})")
            tick()
    finally:
        loco.StopMove()
    return T


CARD_SAT, CARD_VAL, CARD_MIN_AREA = 50, 170, 1500   # white number cards: HSV saturation below, value above, px area
BOX_H = 0.162                                       # box height: rim above the table [m]


def _digit_shape(b):
    ys, xs = np.nonzero(b)
    if len(xs) == 0:
        return None
    import cv2
    return cv2.resize(b[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32), (24, 36), interpolation=cv2.INTER_AREA)


def _templates():
    import cv2
    t = {}
    for f in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
        for th in (10, 14, 18):
            for n in range(1, BV.BOX_COUNT + 1):
                img = np.zeros((200, 160), np.uint8)
                cv2.putText(img, str(n), (20, 170), f, 6, 255, th)
                t.setdefault(n, []).append(_digit_shape(img > 0))
    return t


def _digit_scores(gray):
    """Template scores {n: corr} for the largest dark blob on a card crop, or None."""
    import cv2
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = b.shape
    b[:int(.08 * h)] = 0; b[h - int(.08 * h):] = 0; b[:, :int(.08 * w)] = 0; b[:, w - int(.08 * w):] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return None
    g = _digit_shape(lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA]))
    T = _digit_scores.T = getattr(_digit_scores, "T", None) or _templates()
    return {d: max(float(np.corrcoef(g.ravel(), t.ravel())[0, 1]) for t in ts) for d, ts in T.items()}


def number_cards(rgb, depth, K, q, inward, rim_dz):
    """Boxes from their white number cards: {n: {"xyz": opening, "front": card centre, ...}} in the pelvis frame.
    Numbers: the consecutive run (left to right, by 3D spacing) that best fits the digit templates."""
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 1] < CARD_SAT) & (hsv[..., 2] > CARD_VAL)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    Tc = BV.cam_pose(q)
    K = np.asarray(K, float)

    def up(u, v, z):
        return (Tc @ np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0]))[:3]
    cards = []
    for c in cs:
        if cv2.contourArea(c) < CARD_MIN_AREA:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not 0.8 < w / h < 2.5:
            continue
        dz = depth[y:y + h, x:x + w]
        dz = dz[(dz > 0.1) & (dz < 3.0)]
        sc = _digit_scores(gray[y:y + h, x:x + w])
        if len(dz) < 50 or sc is None:
            continue
        z = float(np.median(dz))
        cards.append({"c": up(x + w / 2, y + h / 2, z), "bottom": up(x + w / 2, y + h, z), "sc": sc, "px": [x, y, w, h]})
    if not cards:
        return {}
    cards.sort(key=lambda k: -k["c"][1])   # robot's left to right
    ys = np.array([k["c"][1] for k in cards])
    pitch = float(np.median(-np.diff(ys))) if len(cards) > 1 else 0.17
    pitch = pitch if 0.12 < pitch < 0.30 else 0.17
    idx = np.round((ys[0] - ys) / pitch).astype(int)
    best, n0 = -1e9, None
    for s0 in range(1, BV.BOX_COUNT + 1):
        if s0 + idx[-1] > BV.BOX_COUNT:
            break
        tot = sum(k["sc"][s0 + i] for k, i in zip(cards, idx))
        if tot > best:
            best, n0 = tot, s0
    out = {}
    for k, i in zip(cards, idx):
        n = n0 + int(i)
        top = k["sc"][n]
        xyz = k["c"] + np.array([inward, 0.0, 0.0])
        xyz[2] = k["bottom"][2] + BOX_H + rim_dz
        out[n] = {"xyz": [round(float(v), 4) for v in xyz], "front": [round(float(v), 4) for v in k["c"]], "ok": True,
                  "err": 0.0, "ambiguity": 0.0, "digit_score": round(top, 2), "px": k["px"]}
    return out


def plan_step(err, walked, max_fwd, max_side, gain=GAIN):
    """err: opening minus pads centre (x fwd, y left) [m]; walked: commanded so far. -> (dx, dy, what limited it)."""
    dx, dy = gain * err[0], gain * err[1]
    why = []
    n, cap = np.hypot(dx, dy), STEP_FAR if np.hypot(*err) > FAR_ERR else STEP_MAX
    if n > cap:
        dx, dy = dx * cap / n, dy * cap / n
        why.append(f"capped to {cap} m")
    nx, ny = np.clip(walked[0] + dx, -max_fwd, max_fwd), np.clip(walked[1] + dy, -max_side, max_side)
    if nx != walked[0] + dx:
        why.append(f"forward/back kept within {max_fwd} m in all")
    if ny != walked[1] + dy:
        why.append(f"side kept within {max_side} m in all")
    return float(nx - walked[0]), float(ny - walked[1]), "; ".join(why)


class Quit(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box", type=int, required=True, help="target box 1..6")
    ap.add_argument("--go", action="store_true", help="send to the robot (else dry run)")
    ap.add_argument("--pre-path", default=str(SAVED / "path_init.json"), help="arms down -> init path")
    ap.add_argument("--init-pose", default=str(SAVED / "init.json"), help="pose json: the left arm goes here after --pre-path")
    ap.add_argument("--path-speed", type=float, default=0.6, help="along --pre-path, largest joint [rad/s]")
    ap.add_argument("--start-tol", type=float, default=0.15, help="this close to init: no path [rad]")
    ap.add_argument("--approach-speed", type=float, default=0.25, help="joint line to arms down, largest joint [rad/s]")
    ap.add_argument("--approach-max", type=float, default=1.2, help="refuse if any joint is farther than this from arms down [rad]")
    ap.add_argument("--open-to", type=float, default=4.6, help="gripper angle for loading the item [rad]")
    ap.add_argument("--no-load", action="store_true", help="skip the load step")
    ap.add_argument("--frames", type=int, default=3, help="head frames to read markers from")
    ap.add_argument("--speed", type=float, default=0.10, help=f"walk speed, at most {SPEED_MAX} [m/s]")
    ap.add_argument("--rounds", type=int, default=4, help=f"look-and-walk rounds, at most {ROUNDS_MAX}")
    ap.add_argument("--tol", type=float, default=0.03, help="aligned when the pads are this close to the opening [m]")
    ap.add_argument("--drop-tol", type=float, default=0.05, help="open without asking within this [m]")
    ap.add_argument("--confirm-each", action="store_true", help="Enter before every walk, not only the first")
    ap.add_argument("--settle", type=float, default=1.0, help="hold still after each walk [s]")
    ap.add_argument("--drop-clear", type=float, default=0.12, help="pads centre must be this far above the rim [m]")
    ap.add_argument("--max-side", type=float, default=0.45, help="sideways in all [m]")
    ap.add_argument("--max-fwd", type=float, default=0.25, help="forward or back in all [m]")
    ap.add_argument("--marker-ahead", type=float, default=-0.12, help="opening this far ahead of the marker, pelvis x (negative: nearer) [m]")
    ap.add_argument("--rim-dz", type=float, default=-0.04, help="rim height above the marker centre, pelvis z [m]")
    ap.add_argument("--cards", choices=["auto", "on", "off"], default="off",
                    help="number cards instead of markers: auto = when no marker is read")
    ap.add_argument("--card-inward", type=float, default=0.08, help="opening this far behind the card, pelvis x [m]")
    ap.add_argument("--card-rim-dz", type=float, default=0.0, help="rim = card bottom + box height + this [m]")
    ap.add_argument("--min-front", type=float, default=0.35, help="no forward step that brings a card nearer than this [m]")
    ap.add_argument("--no-return", action="store_true", help="do not walk back after the drop")
    ap.add_argument("--out", default=str(HERE / "out" / "drop_test"), help="frames and pictures go here")
    ap.add_argument("--iface", default="enP2p1s0")
    a = ap.parse_args()
    if not 1 <= a.box <= BV.BOX_COUNT:
        sys.exit(f"--box is 1..{BV.BOX_COUNT}")
    if not (0 < a.speed <= SPEED_MAX and 1 <= a.rounds <= ROUNDS_MAX):
        sys.exit(f"--speed 0..{SPEED_MAX} m/s, --rounds 1..{ROUNDS_MAX}")
    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def say(*t):
        line = " ".join(str(x) for x in t)
        print(line, flush=True)
        log_f.write(time.strftime("%H:%M:%S ") + line + "\n"); log_f.flush()

    if a.go:
        why = page_busy()
        if why:
            sys.exit(f"the page is running {why}: nothing sent")
        busy = subprocess.run(["pgrep", "-af", SENDERS], capture_output=True, text=True).stdout.strip()
        busy = "\n".join(ln for ln in busy.splitlines() if " --go" in ln or "teleop" in ln or "goto_pose" in ln or " hand.py" in ln)
        if busy:
            sys.exit("other senders are running on rt/arm_sdk; stop them first:\n  " + busy.replace("\n", "\n  "))

    from real.arm_sdk import ARM_IDS, ArmSdkSender
    from real.camera import Camera
    s = ArmSdkSender(iface=a.iface, ramp_time=2.0, hand_side="left")
    if not s.wait_state(3.0):
        sys.exit("no rt/lowstate")
    time.sleep(0.3)
    cam = Camera()
    offsets = {k: {"offset": [0.0, 0.0, 0.0], "rim_dz": a.rim_dz} for k in range(1, BV.BOX_COUNT + 1)}
    from real.s2b_find_boxes.marker_pose import MarkerPoser, draw
    poser = MarkerPoser()

    def q29():
        return s.measured_q(list(range(29)))

    def hand_tcp():
        q = q29()
        T = hv.gripper_base(q_left=q[15:22], qw=q[12:15])
        return T[:3, 3] + hv.TCP_X * T[:3, 0]

    down = {"now": False}    # arms back at the first point of --pre-path
    near = {"front": None}   # nearest card face x of the last look, for --min-front

    def look(tag, tick=None):
        """Markers in a.frames head frames -> (best box entries, target opening or None, why)."""
        import cv2
        best, n = {}, 0
        t_end = time.monotonic() + 6.0
        while n < a.frames and time.monotonic() < t_end:
            rgb, depth, K, _ = cam.read()
            q = q29()
            poses = [] if a.cards == "on" else poser.detect(rgb, K, depth)
            found = BV.boxes_from(poses, q, offsets)
            for b in found.values():   # marker on the front flap; the opening is ahead of it
                b["xyz"][0] = round(b["xyz"][0] + a.marker_ahead, 4)
            if not found and a.cards != "off":
                found = number_cards(rgb, depth, K, q, a.card_inward, a.card_rim_dz)
                if found:
                    near["front"] = min(b["front"][0] for b in found.values())
            for k, b in found.items():
                old = best.get(k)
                if old is None or (b["ok"], -b["err"]) > (old["ok"], -old["err"]):
                    best[k] = b
            n += 1
            if n == a.frames:
                img = draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), poses, np.asarray(K, np.float64))
                for k, b in found.items():
                    if "px" in b:
                        x, y, w, h = b["px"]
                        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                        cv2.putText(img, f"box {k} ({b['digit_score']})", (x, max(15, y - 5)), 0, 0.6, (0, 255, 0), 2)
                cv2.imwrite(str(out / f"{tag}.jpg"), img)
                np.savez_compressed(out / f"{tag}.npz", rgb=rgb, depth=depth, K=K, q=q)
            if tick:
                tick()
        for k in sorted(best):
            b = best[k]
            say(f"  box {k}: opening {b['xyz']}" + (f" (marker {b['marker']})" if "marker" in b else "") + (f" (card, front {b['front']}, digit {b['digit_score']})" if "front" in b else
                f", err {b['err']} px, ambiguity {b['ambiguity']}") + ("" if b["ok"] else "  NOT TRUSTED"))
        if a.box in best and best[a.box]["ok"]:
            return best, np.array(best[a.box]["xyz"]), f"box {a.box} seen"
        return best, None, f"box {a.box} marker not read (read: {sorted(best)}); boxes are not in number order: no prediction"

    def error(xyz):
        """-> (opening minus pads centre [x, y], pads height above the rim)."""
        tcp = hand_tcp()
        err, above = np.array([xyz[0] - tcp[0], xyz[1] - tcp[1]]), float(tcp[2] - xyz[2])
        say(f"opening {np.round(xyz, 3).tolist()}, pads centre {np.round(tcp, 3).tolist()}: error {err[0]:+.3f} forward, "
            f"{err[1]:+.3f} left; pads {above:.3f} m above the rim")
        return err, above

    if not a.go:
        q = q29()
        say(f"dry run, nothing sent. waist {np.round(q[12:15], 3).tolist()}, left arm {np.round(q[15:22], 3).tolist()}, "
            f"gripper {s.measured_hand()}")
        _, xyz, why = look("dry")
        say(why)
        if xyz is not None:
            err, above = error(xyz)
            if above < a.drop_clear:
                say(f"would refuse: pads only {above:.2f} m above the rim (needs {a.drop_clear:.2f})")
            elif np.hypot(*err) <= a.tol:
                say(f"within {a.tol} m: would not walk, would open")
            else:
                dx, dy, lim = plan_step(err, np.zeros(2), a.max_fwd, a.max_side)
                if near["front"] is not None and dx > 0 and near["front"] - dx < a.min_front:
                    dx = max(0.0, near["front"] - a.min_front)
                    lim = (lim + "; " if lim else "") + f"forward cut to keep the cards {a.min_front} m ahead"
                say(f"first step would be: {dx:+.3f} m forward, {dy:+.3f} m left at {a.speed:g} m/s"
                    f"{'; ' + lim if lim else ''}")
        say(f"pictures: {out}")
        return

    # ---------------- --go
    d = json.load(open(a.pre_path))
    pre = np.array(d["path"], float)[:, 15:29]
    if d.get("arms", "left") == "left":
        pre[:, 7:] = np.nan
    hp = json.load(open(a.init_pose))
    init_left = np.array(hp["left_arm_q_15_21"] if "left_arm_q_15_21" in hp else hp["q"][15:22], float)
    path_end = np.where(np.isnan(pre[-1]), 0.0, pre[-1])
    gap = float(np.abs(path_end[LEFT] - init_left).max())
    if gap > END_TOL:
        sys.exit(f"--init-pose is {gap:.2f} rad from the end of --pre-path (tolerance {END_TOL}): not sending")
    cur = s.measured_q(ARM_IDS)
    sel0 = ~np.isnan(pre[0])
    e_down = float(np.abs(cur[sel0] - pre[0][sel0]).max())
    e_init = min(float(np.abs(cur[LEFT] - init_left).max()), float(np.abs(cur[LEFT] - path_end[LEFT]).max()))
    at_init = e_init <= a.start_tol
    if not at_init and e_down > a.approach_max:
        sys.exit(f"arm is {e_down:.2f} rad from arms-down (at most {a.approach_max}) and {e_init:.2f} rad from init: not sending")
    say(f"arm {e_down:.2f} rad from arms-down, {e_init:.2f} rad from init")
    loco = real_walk.connect()
    why = real_walk.not_walking(loco)
    if why:
        sys.exit(why + ": not sending")
    say(f"walking service in FSM {loco.fsm_id}")

    last = {"q": cur.copy(), "h": s.measured_hand(), "t": 0.0}
    walked = np.zeros(2)   # commanded forward, left [m]
    stop = {"now": False}
    lock = threading.Lock()

    def send(q, h=None):
        if stop["now"]:
            raise KeyboardInterrupt
        with lock:
            last["q"] = np.asarray(q, float).copy()
            if h is not None:
                last["h"] = float(h)
            s.update(last["q"], last["h"])
            last["t"] = time.monotonic()

    def keeper():
        # Resend the held pose while the main thread waits on the camera or detection
        while True:
            time.sleep(PERIOD)
            with lock:
                if s.busy() and time.monotonic() - last["t"] > 2 * PERIOD:
                    s.update(last["q"], last["h"])
                    last["t"] = time.monotonic()
    threading.Thread(target=keeper, daemon=True).start()

    def hold(sec):
        t0 = time.monotonic()
        while time.monotonic() - t0 < sec:
            send(last["q"]); time.sleep(PERIOD)

    def along(points, h1=None):
        pts = [last["q"].copy()]
        for p in points:
            pts.append(np.where(np.isnan(p), pts[-1], p))
        pts = np.array(pts)
        seg = np.abs(np.diff(pts, axis=0)).max(1)
        h0 = last["h"]
        for k in range(len(seg)):
            n = max(1, int(np.ceil(seg[k] / (a.path_speed * PERIOD))))
            for j in range(1, n + 1):
                x = (k + j / n) / len(seg)
                send(pts[k] + (j / n) * (pts[k + 1] - pts[k]), None if h1 is None or h0 is None else h0 + x * (h1 - h0))
                time.sleep(PERIOD)

    def hand_to(h1, dur=1.0):
        h0 = last["h"] if last["h"] is not None else h1
        t0 = time.monotonic()
        while True:
            x = min(1.0, (time.monotonic() - t0) / dur)
            send(last["q"], h0 + x * (h1 - h0))
            if x >= 1.0:
                return
            time.sleep(PERIOD)

    def ask(text):
        """Hold until a line: Enter -> True, q -> Quit."""
        import select
        say(text)
        while True:
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if r:
                ln = sys.stdin.readline().strip().lower()
                if ln == "q":
                    raise Quit()
                return True
            send(last["q"]); time.sleep(PERIOD)

    def walk(dx, dy):
        say(f"  walk {dx:+.3f} m forward, {dy:+.3f} m left at {a.speed:g} m/s")
        t0 = time.monotonic()
        try:
            walk_xy(loco, dx, dy, a.speed, lambda: (send(last["q"]), time.sleep(PERIOD)))
        finally:
            T = max(abs(dx), abs(dy)) / a.speed
            walked[:] += np.array([dx, dy]) * min(1.0, (time.monotonic() - t0) / T)
        hold(a.settle)

    def walk_back():
        while np.hypot(*walked) > 0.005:
            v = -walked.copy()
            n = np.hypot(*v)
            if n > STEP_FAR:
                v *= STEP_FAR / n
            walk(*v)

    def on_sigint(sig, frame):
        stop["now"] = True
    signal.signal(signal.SIGINT, on_sigint)

    try:
        s.engage()
        hold(2.2)
        if not at_init:
            if e_down > 0.02:
                say(f"slow joint line to arms down ({e_down:.2f} rad at {a.approach_speed} rad/s)")
                sp, a.path_speed = a.path_speed, a.approach_speed
                along(pre[:1])
                a.path_speed = sp
                hold(0.5)
            say("arms down -> init"); along(pre, float(np.clip(d.get("dex1_left_q") or a.open_to, 0, HAND_MAX)))
        q = last["q"].copy(); q[LEFT] = init_left
        say(f"left arm to {Path(a.init_pose).name} ({float(np.abs(last['q'][LEFT] - init_left).max()):.2f} rad)"); along([q])
        if not a.no_load:
            hand_to(a.open_to)
            ask("load: put the item between the pads, Enter closes the gripper (q quits)")
            hand_to(HAND_CLOSED, 1.0); hold(1.0)
            say(f"gripper at {s.measured_hand()}")
        err = None
        for r in range(1, a.rounds + 1):
            say(f"round {r}: looking at the markers")
            _, xyz, why = look(f"round{r}", tick=lambda: send(last["q"]))
            say("  " + why)
            if xyz is None:
                raise Quit()
            err, above = error(xyz)
            if above < a.drop_clear:
                say(f"  refused: pads only {above:.2f} m above the rim (needs {a.drop_clear:.2f})")
                raise Quit()
            if np.hypot(*err) <= a.tol:
                say(f"  within {a.tol} m: aligned")
                break
            dx, dy, lim = plan_step(err, walked, a.max_fwd, a.max_side)
            if near["front"] is not None and dx > 0 and near["front"] - dx < a.min_front:
                dx = max(0.0, near["front"] - a.min_front)
                lim = (lim + "; " if lim else "") + f"forward cut to keep the cards {a.min_front} m ahead"
            if max(abs(dx), abs(dy)) < 0.005:
                say(f"  nothing left to walk within the limits ({lim})")
                break
            if r == 1 or a.confirm_each:
                ask(f"Enter: walk {dx:+.3f} m forward, {dy:+.3f} m left{'  (' + lim + ')' if lim else ''} (q quits)")
            elif lim:
                say("  " + lim)
            walk(dx, dy)
        else:
            _, xyz, why = look("final", tick=lambda: send(last["q"]))
            say("  " + why)
            err = None if xyz is None else error(xyz)[0]
        say(f"walked in all (commanded): {walked[0]:+.3f} m forward, {walked[1]:+.3f} m left")
        if err is None or np.hypot(*err) > a.drop_tol:
            ask(f"pads {'?' if err is None else f'{np.hypot(*err):.3f}'} m from the opening (over {a.drop_tol}): "
                "Enter opens anyway, q quits holding the item")
        hand_to(HAND_MAX, 1.0); hold(1.0)
        say(f"released, gripper at {s.measured_hand()}")
        for d in (0.25, 0.25):   # away from the table before the arms come down
            say(f"step back {d:.2f} m"); walk(-d, 0.0)
        say("arms back down along the init path")
        along(pre[::-1])   # the first point is the path end: a short joint line from --init-pose
        down["now"] = True
        if not a.no_return:
            ask("Enter walks back (q quits here)")
            walk_back()
    except (KeyboardInterrupt, Quit) as e:
        try:
            loco.StopMove()
        except Exception:
            pass
        if isinstance(e, KeyboardInterrupt):
            say("Ctrl-C: weight 1 -> 0 here")
        else:
            stop["now"] = False
            say("quit: holding; Enter: arm back down along the path (no walk back), weight 0; Ctrl-C: weight 0 here")
            try:
                import select
                while not select.select([sys.stdin], [], [], 0)[0]:
                    send(last["q"]); time.sleep(PERIOD)
                sys.stdin.readline()
                if np.hypot(*walked) > 0.005:
                    say(f"not walked back: {walked[0]:+.3f} m forward, {walked[1]:+.3f} m left")
                if not down["now"]:
                    along(pre[::-1])
            except KeyboardInterrupt:
                say("Ctrl-C: weight 1 -> 0 here")
    finally:
        with lock:
            s.release()
        while s.busy():
            with lock:
                s.update(last["q"], last["h"])
            time.sleep(PERIOD)
        say(f"weight 0. log and pictures: {out}")


if __name__ == "__main__":
    main()
