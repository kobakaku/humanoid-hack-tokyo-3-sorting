"""Send the display's order and the box map to the conductor (s6_integration on main, TASK_API.md).

    python send_task.py                       # on Thor: head camera, conductor at 127.0.0.1:8070, Sim only
    python send_task.py --url http://192.168.35.64:8070 --once --dry-run      # print what would be sent
    python send_task.py --frame f.npz --once --dry-run                        # a saved frame (rgb, depth, K, q)
    python send_task.py --boxes               # also POST /boxes
    python send_task.py --boxes-only          # only POST /boxes

Reads; never commands the robot. The order is sent every round. The conductor finds the boxes itself (its page's
"Scan boxes"); a POST /boxes overwrites what it found, so the box map is sent only when asked for. Each round:
  boxes    (--boxes, --boxes-only) find_boxes + read_box_numbers + number_in_row on one head frame (the same steps as sort_loop), then
           POST /boxes with the opening centre of each numbered box at the height of its flaps, pelvis frame.
           Boxes outside the range the conductor accepts are left out and named on the terminal.
  display  read_order on the display picture (head camera, a USB camera, or a file); the same (product, number)
           read --stable times in a row is the order. POST /task when no task is running and the order differs
           from the last one sent, or the display showed something else in between (the next order may repeat).
The waist angles for the head frame come from the conductor (GET /api/state); a frame taken while the waist moved
more than WAIST_STILL is thrown away. Without the conductor's angles (--frame, or no robot) the frame's own q is used.

By default POST /task is sent only while the conductor's page is in Sim (nothing moves). --allow-real lifts that;
switching the page to Real is the operator's decision on the page.
Reading the display needs the LLM (VLM_BASE_URL, VLM_MODEL, VLM_API_KEY: see s6_integration/perceive_vlm.py).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1] / "s6_integration")]   # code/ (real.*) and the perception
import perceive_geometry as geometry  # noqa: E402
import perceive_vlm as vlm  # noqa: E402
from kinematics import Arm  # noqa: E402
from scene_types import Frame  # noqa: E402

ITEM = {"can": "pringles", "bag": "chips", "caramel": "caramel"}   # sort_loop's kinds -> the conductor's item names
MARKER_SIZE = 0.075          # printed ArUco markers on the boxes (DICT_4X4_50, id = box number) [m], as sort_loop
PER_ROW = 3                  # boxes in one row on the table
ACCEPTED = ((-0.1, 0.9), (-0.8, 0.8), (-0.6, 0.9))   # pelvis x, y, z the conductor accepts for a box [m] (TASK_API.md)
WAIST_STILL = 0.01           # the waist may move this much while a frame is taken [rad]
SOURCE = "s1_read_number"


def call(url, path, body=None, timeout=3.0):
    """(HTTP status, JSON answer) of GET (body None) or POST; (None, error text) when the conductor does not answer."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return None, str(e)


def conductor_state(url):
    """(sim, waist [3] or None) from the conductor's page state; (None, None) when it does not answer."""
    code, s = call(url, "/api/state")
    if code != 200 or not isinstance(s, dict):
        return None, None
    ctl = s.get("ctl", s)
    low = s.get("low", ctl.get("low", {})) or {}
    waist = low.get("waist") if (low.get("age") is not None and low["age"] < 1.0) else None
    return ctl.get("sim"), (None if waist is None else np.asarray(waist, float))


class HeadFrames:
    """Head-camera frames with the joint angles that place the camera: the waist from the conductor, the rest at 0
    (the camera hangs on the torso, so only the waist moves it)."""

    def __init__(self, url, saved=None):
        self.url, self.arm, self.saved, self.cam = url, Arm(), saved, None

    def get(self):
        if self.saved is not None:
            d = np.load(self.saved)
            q = np.asarray(d["q"], float) if "q" in d.files else np.zeros(29)
            T = d["T_base_cam"] if "T_base_cam" in d.files else self.arm.T_base_cam(q)
            return Frame(rgb=d["rgb"], depth=d["depth"], K=np.asarray(d["K"], float), T_base_cam=T, q=q)
        if self.cam is None:
            from real.camera import Camera
            self.cam = Camera()
        _, w0 = conductor_state(self.url)
        rgb, depth, K, stamp = self.cam.read()
        _, w1 = conductor_state(self.url)
        if w0 is None or w1 is None:
            print("  no waist angles from the conductor (is the robot connected?): frame not used", flush=True)
            return None
        if np.abs(w1 - w0).max() > WAIST_STILL:
            print("  the waist moved while the frame was taken: frame not used", flush=True)
            return None
        q = np.zeros(29)
        q[12:15] = (w0 + w1) / 2
        return Frame(rgb=rgb, depth=depth, K=np.asarray(K, float), T_base_cam=self.arm.T_base_cam(q), q=q, stamp=stamp)


def box_map(frame):
    """{box number: [x, y, z]} of the opening centre at the top of the flaps, pelvis frame, for every numbered box
    the conductor accepts; boxes it would refuse are printed and left out."""
    boxes = geometry.find_boxes(frame, marker_size=MARKER_SIZE)
    for box, number in zip(boxes, vlm.read_box_numbers(frame, boxes)):
        box.number = number
    geometry.number_in_row(boxes)
    out = {}
    for b in boxes:
        if b.number is None:
            continue
        p = [round(float(b.center[0]), 3), round(float(b.center[1]), 3), round(float(b.rim_z), 3)]
        if all(lo <= v <= hi for v, (lo, hi) in zip(p, ACCEPTED)):
            out[str(b.number)] = p
        else:
            print(f"  box {b.number} at {p} is outside what the conductor accepts {ACCEPTED}: not sent", flush=True)
    return out


class Display:
    """The display picture: the head camera's frame, a USB camera (index) or an image file."""

    def __init__(self, source):
        self.source, self.cap = source, None

    def rgb(self, head_frame):
        if self.source == "head":
            return None if head_frame is None else head_frame.rgb
        if self.source.isdigit():
            if self.cap is None:
                self.cap = cv2.VideoCapture(int(self.source))
            ok, bgr = self.cap.read()
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if ok else None
        bgr = cv2.imread(self.source)
        return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class Orders:
    """Decides when a display reading becomes a task to send."""

    def __init__(self, stable):
        self.stable, self.reads, self.sent, self.changed = stable, [], None, True

    def see(self, order):
        """Add one reading; returns the order to send now, or None."""
        self.reads = (self.reads + [order])[-self.stable:]
        if order != self.sent:
            self.changed = True                        # the display showed something else since the last order sent
        if None in order or len(self.reads) < self.stable or any(r != order for r in self.reads):
            return None
        return order if self.changed else None

    def done(self, order):
        self.sent, self.changed = order, False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8070", help="the conductor's page")
    ap.add_argument("--display", default="head", help="where the display is seen: head, a USB camera index, or an image file")
    ap.add_argument("--frame", default=None, help="a saved head frame (npz with rgb, depth, K and q or T_base_cam) instead of the camera")
    ap.add_argument("--boxes", action="store_true", help="also send the box map (overwrites the conductor's own scan)")
    ap.add_argument("--boxes-only", action="store_true", help="send only the box map")
    ap.add_argument("--once", action="store_true", help="one round, then stop")
    ap.add_argument("--period", type=float, default=1.0, help="seconds between rounds")
    ap.add_argument("--boxes-every", type=float, default=10.0, help="seconds between box maps")
    ap.add_argument("--stable", type=int, default=2, help="the same reading this many times in a row is the order")
    ap.add_argument("--dry-run", action="store_true", help="print what would be sent, send nothing")
    ap.add_argument("--allow-real", action="store_true", help="also send tasks while the conductor's page is in Real")
    a = ap.parse_args()
    if not a.boxes_only and not vlm.vlm_ready():
        sys.exit("reading the display needs the LLM: set VLM_BASE_URL and VLM_MODEL (and VLM_API_KEY)")
    frames, display, orders = HeadFrames(a.url, a.frame), Display(a.display), Orders(1 if a.once else a.stable)
    last_boxes = 0.0
    while True:
        t0 = time.time()
        send_boxes = a.boxes or a.boxes_only
        frame = frames.get() if send_boxes or a.display == "head" else None
        if send_boxes and frame is not None and (a.once or t0 - last_boxes >= a.boxes_every):
            last_boxes = t0
            boxes = box_map(frame)
            body = {"frame": "pelvis", "boxes": boxes, "source": SOURCE}
            if not boxes:
                print("boxes: none numbered in view", flush=True)
            elif a.dry_run:
                print("boxes (dry run):", json.dumps(body), flush=True)
            else:
                print("POST /boxes", json.dumps(boxes), "->", *call(a.url, "/boxes", body), flush=True)
        if not a.boxes_only:
            rgb = display.rgb(frame)
            order = vlm.read_order(rgb) if rgb is not None else (None, None)
            send = orders.see(order)
            print(f"display: {order[0]} -> box {order[1]}", flush=True)
            if send is not None:
                body = {"item": ITEM[send[0]], "box": int(send[1]), "source": SOURCE}
                code, task = call(a.url, "/task") if not a.dry_run else (None, {})
                sim, _ = conductor_state(a.url) if not a.dry_run else (True, None)
                if a.dry_run:
                    print("task (dry run):", json.dumps(body), flush=True)
                    orders.done(send)
                elif code is None:
                    print("  the conductor does not answer:", task, flush=True)
                elif isinstance(task, dict) and task.get("state") == "running":
                    pass                                   # wait for done / failed, then send
                elif sim is not True and not a.allow_real:
                    print("  the conductor's page is not in Sim: task not sent (--allow-real to send anyway)", flush=True)
                else:
                    code, out = call(a.url, "/task", body)
                    print("POST /task", json.dumps(body, ensure_ascii=False), "->", code, json.dumps(out, ensure_ascii=False)[:200], flush=True)
                    if code == 200:
                        orders.done(send)
        if a.once:
            break
        time.sleep(max(0.0, a.period - (time.time() - t0)))


if __name__ == "__main__":
    main()
