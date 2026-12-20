"""Read the order on the display (a product name and a box number), about once a second, and serve it.

    display_reader.py [--port 8077] [--display <USB camera number | image file>] [--crop x0,y0,x1,y1]

  GET /order        -> {"item": "ポテトチップス"|"プリングルズ"|"ミルクキャラメル"|null, "box": 1..6|null,
                        "stable": how many reads in a row gave this (item, box) (with item null: reads in a row with no order,
                  i.e. the display is not in view), "t": time of the read,
                        "text": the line the VLM copied, "jpg": "/display.jpg", "src": where the picture came from,
                        "error": why the last read failed, or null}
  GET /display.jpg  -> the picture that was read (cropped)

The picture: --display, by default 0: the USB camera on Thor (EMEET SmartCam C960, /dev/video0, 640x480) that looks at the
display; or an image file, read again each time (copy another picture over it to change the order); or "head": the
page's head camera (http://127.0.0.1:8070/live.jpg). --crop keeps only the display.
Nothing is sent to the robot.

The reading itself (read_order, PRODUCT_NAMES, ask, ask_text) is copied from toba's branch origin/toba/auto-sort
(0e53a42, code/real/s6_integration/perceive_vlm.py), not on main yet; the product kinds are mapped to the page's
item names here, and one change: toba's prompt gave the example 'ポテトチップス → 4', which the 2B model copied back from
a picture with no display in it (head camera, 2026-12-20 10:35); the prompt now gives only the form, and that example
or the form itself, copied back, reads as no sign. The VLM is Thor's own ollama: VLM_BASE_URL (default http://127.0.0.1:11434/v1), VLM_MODEL (default
qwen3-vl:2b-instruct). About 0.75 s a picture, 7 s for the first.
"""
import argparse
import base64
import json
import os
import sys
import threading
import time
import unicodedata
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

BASE_URL = os.environ.get("VLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
MODEL = os.environ.get("VLM_MODEL", "qwen3-vl:2b-instruct")
TIMEOUT_S = float(os.environ.get("VLM_TIMEOUT", "20"))   # toba: 6 s; the first answer of the local model takes ~7 s
NUMBERS = (1, 2, 3, 4, 5, 6)
LIVE = "http://127.0.0.1:8070/live.jpg"

# ---------- copied from toba's perceive_vlm.py ----------

# Names the display may use for each product (Japanese and English), for the prompt and for matching the answer.
PRODUCT_NAMES = {
    "can": ("プリングルズ", "Pringles", "can"),
    "bag": ("ポテトチップス", "potato chips", "chips", "bag"),
    "caramel": ("ミルクキャラメル", "キャラメル", "milk caramel", "caramel"),
}
ITEM = {"can": "プリングルズ", "bag": "ポテトチップス", "caramel": "ミルクキャラメル"}   # kind -> the page's item name


def _jpeg_url(rgb, long_side=768):
    """The picture as a JPEG data URL, shrunk so that its long side is at most `long_side` pixels."""
    h, w = rgb.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def ask_text(images, prompt, max_tokens=200, timeout=None):
    """Send pictures and a question; return the answer's text, or None on any failure."""
    content = [{"type": "image_url", "image_url": {"url": _jpeg_url(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(BASE_URL + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "perceive-vlm",
                                  "Authorization": "Bearer " + os.environ.get("VLM_API_KEY", "none")})
    try:
        with urllib.request.urlopen(req, timeout=timeout or TIMEOUT_S) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""
    except Exception as e:
        print(f"display_reader: no answer ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return None


def ask(images, prompt, max_tokens=200):
    """Send pictures and a question; return the JSON object in the answer, or None on any failure."""
    text = ask_text(images, prompt + "\nAnswer with one JSON object and nothing else.", max_tokens)
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except (TypeError, ValueError) as e:
        if text is not None:
            print(f"display_reader: answer is not JSON ({e})", file=sys.stderr, flush=True)
        return None


def read_order(rgb):
    """(kind, number, text) shown on the display, each None when it cannot be read (toba's read_order, which returns
    (kind, number); the copied text is returned too, for the page).

    The model only copies the text of the display; the product and the number are taken from that text here,
    so that the items lying in view cannot stand in for a product name that is not written anywhere.
    """
    a = ask([rgb], "The picture is from a robot's head camera. Somewhere there may be a sign or a screen that shows one "
                   "line of text: a product name, an arrow and a box number, in the form '<product name> → <number>'. "
                   "Copy that line exactly as written. Do not use the number labels stuck on the cardboard boxes, "
                   "the print on the products, or what the products look like. "
                   'Give {"text": "<the line>"} or {"text": null} if there is no such sign.')
    if a is None:   # no answer, or not JSON: not the same as "no sign" (the page shows it as an error)
        raise RuntimeError("the VLM gave no answer")
    text = a.get("text")
    if isinstance(text, str) and ("<" in text or text.strip() in ("ポテトチップス → 4",)):   # the prompt's form (or toba's example) copied back: no sign
        return None, None, text
    if not isinstance(text, str):
        return None, None, None
    kinds = [k for k, names in PRODUCT_NAMES.items() if any(n.lower() in text.lower() for n in names[:-1])]
    digits = [int(c) for c in unicodedata.normalize("NFKC", text) if c.isdigit() and int(c) in NUMBERS]
    # a line that names no product, or more than one, is not the order
    if len(kinds) != 1:
        return None, None, text
    return kinds[0], (digits[-1] if digits else None), text

# ---------- end of the copy ----------


STATE = {"item": None, "box": None, "stable": 0, "t": None, "text": None, "jpg": "/display.jpg", "src": None,
         "error": None, "reads": 0}
JPG = {"bytes": None}
LOCK = threading.Lock()


def grab(display, cap):
    """-> (rgb, src). The head camera from the page, a USB camera, or an image file."""
    if display in (None, "", "head"):
        with urllib.request.urlopen(LIVE + "?" + str(time.time()), timeout=3) as r:
            b = r.read()
        bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("no head camera picture from the page")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "head camera"
    if display.isdigit():
        for _ in range(4):   # drop the frames buffered since the last read (one read a second)
            cap.grab()
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"USB camera {display}: no frame")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), f"USB camera {display}"
    bgr = cv2.imread(display)
    if bgr is None:
        raise RuntimeError(f"cannot read {display}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), Path(display).name


def loop(a):
    crop = [int(v) for v in a.crop.split(",")] if a.crop else None
    cap = None
    last = None
    while True:
        t0 = time.time()
        try:
            if a.display and a.display.isdigit() and (cap is None or not cap.isOpened()):
                cap = cv2.VideoCapture(int(a.display), cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            rgb, src = grab(a.display, cap)
            if crop:
                x0, y0, x1, y1 = crop
                rgb = rgb[y0:y1, x0:x1]
            JPG["bytes"] = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            kind, number, text = read_order(rgb)
            item = ITEM.get(kind)
            with LOCK:
                key = (item, number)
                STATE["stable"] = STATE["stable"] + 1 if key == last else 1
                last = key
                STATE.update(item=item, box=number, t=round(time.time(), 2), text=text, src=src, reads=STATE["reads"] + 1,
                             error=None)
        except Exception as e:
            if cap is not None and "USB camera" in str(e):   # unplugged or stuck: open it again next time
                cap.release()
                cap = None
            with LOCK:
                last = None
                STATE.update(item=None, box=None, stable=0, t=round(time.time(), 2), text=None, error=repr(e)[:200])
        time.sleep(max(0.0, a.every - (time.time() - t0)))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/order"):
            with LOCK:
                b, ct = json.dumps(STATE, ensure_ascii=False).encode(), "application/json; charset=utf-8"
        elif self.path.startswith("/display.jpg") and JPG["bytes"] is not None:
            b, ct = JPG["bytes"], "image/jpeg"
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", ct)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--display", default="0", help="USB camera number (default 0: Thor's EMEET C960 at /dev/video0), an image "
                    "file, or 'head' for the page's head camera")
    ap.add_argument("--crop", default=None, help="x0,y0,x1,y1: keep only the display")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between reads")
    a = ap.parse_args()
    print(time.strftime("%H:%M:%S"), "display_reader:", LIVE if a.display in (None, "", "head") else a.display, "crop", a.crop, "VLM", BASE_URL, MODEL, flush=True)
    threading.Thread(target=loop, args=(a,), daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
