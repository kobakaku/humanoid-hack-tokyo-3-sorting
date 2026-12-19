"""Read what only the picture tells: the order on the display, the numbers on the boxes and the product of each item.

Positions come from perceive_geometry.py; this module only puts names and numbers on what was found there.
Each reader asks a vision LLM behind an OpenAI-compatible endpoint when VLM_BASE_URL is set, and falls back to
a reader that needs no network (digit shapes for the box labels, colour and size for the items) when the endpoint
is not set, late or wrong. The display has no fallback: without the LLM `read_order` returns (None, None).

  VLM_BASE_URL   e.g. https://<pod>-8000.proxy.runpod.net/v1 (empty: no LLM)
  VLM_MODEL      model name served there
  VLM_API_KEY    key for the endpoint, if it wants one
  VLM_TIMEOUT    seconds to wait for one answer (default 6; locate_items waits at least 20)

  python code/real/s6_integration/perceive_vlm.py view_rgb.png     # labels and order read from one picture
"""
import base64
import json
import os
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from scene_types import KINDS

BASE_URL = os.environ.get("VLM_BASE_URL", "").rstrip("/")
MODEL = os.environ.get("VLM_MODEL", "")
TIMEOUT_S = float(os.environ.get("VLM_TIMEOUT", "6"))
LOCATE_TIMEOUT_S = 20.0    # listing boxes is a long answer: about 9 s on an A40
NUMBERS = (1, 2, 3, 4, 5, 6)
# The caramel box is more orange than the chips bag (OpenCV hue). Light and camera shift both, so the limit is taken
# from the bags in the same picture where one is seen for sure, and from the head camera's usual values otherwise.
CARAMEL_HUE_MAX = 20       # head camera: caramel box about 18, chips bag 22 to 29
CARAMEL_HUE_BELOW_BAG = 4
CARAMEL_PATCH_MAX = (0.115, 0.07)    # a patch longer or wider than this is not (only) a caramel box of 8.7 x 4.5 cm [m]
BOX_GRID = 1000.0          # Qwen3-VL gives box corners on a 0..1000 grid over the picture

# Names the display may use for each product (Japanese and English), for the prompt and for matching the answer.
PRODUCT_NAMES = {
    "can": ("プリングルズ", "Pringles", "can"),
    "bag": ("ポテトチップス", "potato chips", "chips", "bag"),
    "caramel": ("ミルクキャラメル", "キャラメル", "milk caramel", "caramel"),
}
PRODUCT_LOOKS = ("can = a Pringles potato-crisp tube: a cylinder about 12 cm long with a round plastic lid, "
                 "often green or red with a moustached face logo; "
                 "bag = a small pillow-shaped bag of potato chips: yellow, shiny, crinkled film with sealed ends, about 16 x 21 cm; "
                 "caramel = a small rigid flat cardboard box of Morinaga milk caramel: orange front and long sides, white back and white ends with small purple print, about 9 x 4.5 x 2 cm")


# ---------- vision LLM ----------

def vlm_ready():
    return bool(BASE_URL and MODEL)


def _jpeg_url(rgb, long_side=768):
    """The picture as a JPEG data URL, shrunk so that its long side is at most `long_side` pixels."""
    h, w = rgb.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def ask_text(images, prompt, max_tokens=200, timeout=None):
    """Send pictures and a question; return the answer's text, or None on any failure (also when it takes
    longer than `timeout` seconds, VLM_TIMEOUT if not given)."""
    if not vlm_ready():
        return None
    content = [{"type": "image_url", "image_url": {"url": _jpeg_url(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(BASE_URL + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "User-Agent": "perceive-vlm",   # some proxies refuse urllib's default agent
                                  "Authorization": "Bearer " + os.environ.get("VLM_API_KEY", "none")})
    try:
        with urllib.request.urlopen(req, timeout=timeout or TIMEOUT_S) as r:
            return json.load(r)["choices"][0]["message"]["content"] or ""
    except Exception as e:  # late or unreachable: the caller falls back
        print(f"perceive_vlm: no answer ({type(e).__name__}: {e})", file=sys.stderr)
        return None


def ask(images, prompt, max_tokens=200):
    """Send pictures and a question; return the JSON object in the answer, or None on any failure."""
    text = ask_text(images, prompt + "\nAnswer with one JSON object and nothing else.", max_tokens)
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except (TypeError, ValueError) as e:
        if text is not None:
            print(f"perceive_vlm: answer is not JSON ({e})", file=sys.stderr)
        return None


def _kind(value):
    """One of KINDS from a model's word for a product, or None."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    if v in KINDS:
        return v
    for kind, names in PRODUCT_NAMES.items():
        if any(n.lower() in v for n in names):
            return kind
    return None


def _number(value):
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n in NUMBERS else None


# ---------- the order on the display ----------

def read_order(rgb):
    """(kind, number) shown on the display, each None when it cannot be read.

    The model only copies the text of the display; the product and the number are taken from that text here,
    so that the items lying in view cannot stand in for a product name that is not written anywhere.
    """
    a = ask([rgb], "The picture is from a robot's head camera. Somewhere there may be a sign or a screen that shows one "
                   "line of text: a product name, an arrow and a box number, for example 'ポテトチップス → 4'. "
                   "Copy that line exactly as written. Do not use the number labels stuck on the cardboard boxes, "
                   "the print on the products, or what the products look like. "
                   'Give {"text": "<the line>"} or {"text": null} if there is no such sign.')
    text = a.get("text") if a else None
    if not isinstance(text, str):
        return None, None
    kinds = [k for k, names in PRODUCT_NAMES.items() if any(n.lower() in text.lower() for n in names[:-1])]
    digits = [int(c) for c in unicodedata.normalize("NFKC", text) if c.isdigit() and int(c) in NUMBERS]
    # a line that names no product, or more than one, is not the order
    if len(kinds) != 1:
        return None, None
    return kinds[0], digits[-1] if digits else None


# ---------- the numbers on the boxes ----------

# Digits 1-6 in three bold sans faces, each glyph stretched to 24 x 32 and packed one row per integer.
_DIGITS = {
    1: [
        (0x0001ff, 0x0003ff, 0x0007ff, 0x000fff, 0x003fff, 0x00ffff, 0x07ffff, 0x3fffff, 0xffffff, 0xffffff, 0xffc7ff, 0xff07ff, 0xf807ff, 0x8007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff),
        (0x03ffff, 0x07ffff, 0x0fffff, 0x3fffff, 0x7fffff, 0x7fffff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff, 0x0007ff),
        (0x007f80, 0x00ff80, 0x00ff80, 0x03ff80, 0xffff80, 0xffff80, 0xffff80, 0xffff80, 0xffff80, 0xffff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0x00ff80, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff),
    ],
    2: [
        (0x007f80, 0x03ffe0, 0x0ffff8, 0x1ffffc, 0x3ffffe, 0x3fc1fe, 0x7f80ff, 0x7f007f, 0x7f007f, 0x7f007f, 0x00007f, 0x00007f, 0x0000fe, 0x0001fe, 0x0003fc, 0x0007fc, 0x000ff8, 0x001ff0, 0x003fe0, 0x007fc0, 0x01ff80, 0x03ff00, 0x07fc00, 0x0ff800, 0x1ff000, 0x1fe000, 0x3fffff, 0x7fffff, 0x7fffff, 0x7fffff, 0xffffff, 0xffffff),
        (0x007f80, 0x01ffe0, 0x07fff0, 0x0ffff8, 0x1ffffc, 0x3ffffe, 0x3fc1fe, 0x3f80fe, 0x7f007f, 0x7f007f, 0x7e007f, 0x00007e, 0x0000fe, 0x0000fe, 0x0001fc, 0x0001fc, 0x0003f8, 0x0007f8, 0x000ff0, 0x001fe0, 0x007fc0, 0x00ff80, 0x01ff00, 0x03fe00, 0x07fc00, 0x0ff800, 0x1ff000, 0x3fffff, 0x7fffff, 0xffffff, 0xffffff, 0xffffff),
        (0x03fe00, 0x3fffc0, 0x7ffff0, 0x7ffff8, 0x7ffff8, 0x7ffffc, 0x7e1ffc, 0x7007fc, 0x4003fe, 0x0003fe, 0x0001fe, 0x0001fc, 0x0003fc, 0x0003fc, 0x0007f8, 0x0007f8, 0x000ff0, 0x001ff0, 0x003fe0, 0x007fc0, 0x00ff80, 0x01ff00, 0x03fe00, 0x0ff800, 0x1ff000, 0x3fe000, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff),
    ],
    3: [
        (0x00fe00, 0x07ffc0, 0x0fffe0, 0x1ffff0, 0x3ffff8, 0x7f87fc, 0x7f01fc, 0x7e01fc, 0x3e01fc, 0x0001fc, 0x0001fc, 0x0003f8, 0x003ff0, 0x007fe0, 0x007fc0, 0x007ff0, 0x007ff8, 0x0003fc, 0x0000fe, 0x0000fe, 0x00007f, 0x00007f, 0x1e007f, 0xfe007f, 0xfe00ff, 0x7f01fe, 0x7fc3fe, 0x3ffffc, 0x1ffff8, 0x0ffff0, 0x07ffc0, 0x00ff00),
        (0x00ff00, 0x03ffc0, 0x07ffe0, 0x0ffff0, 0x1ffff8, 0x3ffffc, 0x3f81fc, 0x3f01fc, 0x0000fc, 0x0001fc, 0x0001fc, 0x0007f8, 0x003ff0, 0x007fe0, 0x007fc0, 0x007ff0, 0x007ff8, 0x000ffc, 0x0001fe, 0x0000ff, 0x00007f, 0x00007f, 0xfe007f, 0xfe007f, 0xff007f, 0x7f80fe, 0x7ffffe, 0x3ffffc, 0x1ffff8, 0x0ffff0, 0x07ffc0, 0x00ff00),
        (0x03ff00, 0x3fffe0, 0x7ffff8, 0x7ffffc, 0x7ffffe, 0x7ffffe, 0x7e07fe, 0x7001fe, 0x4000fe, 0x0000fe, 0x0001fe, 0x0001fc, 0x001ff8, 0x01fff0, 0x01ffc0, 0x01fff0, 0x01fff8, 0x01fffe, 0x0003fe, 0x0000ff, 0x0000ff, 0x0000ff, 0x0000ff, 0x8000ff, 0xe001ff, 0xfe07fe, 0xfffffe, 0xfffffc, 0xfffff8, 0xfffff0, 0x7fffe0, 0x07ff00),
    ],
    4: [
        (0x0003f0, 0x0007f0, 0x0007f0, 0x000ff0, 0x001ff0, 0x003ff0, 0x003ff0, 0x007ff0, 0x00fff0, 0x00fff0, 0x01fff0, 0x03f3f0, 0x07e3f0, 0x07e3f0, 0x0fc3f0, 0x1f83f0, 0x1f83f0, 0x3f03f0, 0x7e03f0, 0xfc03f0, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0),
        (0x0003f8, 0x0007f8, 0x0007f8, 0x000ff8, 0x001ff8, 0x001ff8, 0x003ff8, 0x007ff8, 0x00fff8, 0x00fff8, 0x01fdf8, 0x03f9f8, 0x07f9f8, 0x07f1f8, 0x0fe1f8, 0x1fc1f8, 0x3fc1f8, 0x3f81f8, 0x7f01f8, 0xfe01f8, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0x0003fc, 0x0001f8, 0x0001f8, 0x0001f8, 0x0001f8, 0x0001f8, 0x0001f8),
        (0x0007f0, 0x000ff0, 0x001ff0, 0x001ff0, 0x003ff0, 0x007ff0, 0x00fff0, 0x00fff0, 0x01f3f0, 0x03f3f0, 0x03e3f0, 0x07c3f0, 0x0fc3f0, 0x1f83f0, 0x1f03f0, 0x3e03f0, 0x7e03f0, 0x7c03f0, 0xfc07f8, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0xffffff, 0x0007f8, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0, 0x0003f0),
    ],
    5: [
        (0x0ffffe, 0x0ffffc, 0x0ffffe, 0x0ffffc, 0x1ffffe, 0x1ffffc, 0x1f8000, 0x1f8000, 0x1f8000, 0x3f8000, 0x3f9e00, 0x3fffc0, 0x3ffff0, 0x7ffff8, 0x7ffffc, 0x7fe7fe, 0x7f01fe, 0x0600ff, 0x00007f, 0x00007f, 0x00007f, 0x00007f, 0x06007f, 0xfe007f, 0xff00fe, 0x7f01fe, 0x7fc3fc, 0x3ffffc, 0x1ffff8, 0x0ffff0, 0x07ffc0, 0x00ff00),
        (0x01ffff, 0x01ffff, 0x03ffff, 0x03ffff, 0x03ffff, 0x03f000, 0x07f000, 0x07e000, 0x07e000, 0x07e000, 0x0fe000, 0x0fff80, 0x0fffe0, 0x0ffff0, 0x1ffff8, 0x1ffffc, 0x1ffffe, 0x1f81fe, 0x0000ff, 0x00007f, 0x00007f, 0x00007f, 0x00007f, 0x00007f, 0xff00fe, 0x7f81fe, 0x7ffffc, 0x3ffffc, 0x1ffff8, 0x0ffff0, 0x07ffc0, 0x00fe00),
        (0x7ffffe, 0x7ffffe, 0x7ffffe, 0x7ffffe, 0x7ffffe, 0x7ffffe, 0x7f8000, 0x7f8000, 0x7f8000, 0x7f8000, 0x7f8000, 0x7fff00, 0x7fffe0, 0x7ffff8, 0x7ffffc, 0x7ffffe, 0x7ffffe, 0x6007ff, 0x0001ff, 0x0000ff, 0x0000ff, 0x0000ff, 0x0000ff, 0xc001ff, 0xf003fe, 0xfe0ffe, 0xfffffe, 0xfffffc, 0xfffff8, 0xfffff0, 0x7fffc0, 0x07fe00),
    ],
    6: [
        (0x007f80, 0x01ffe0, 0x07fff0, 0x0ffff8, 0x1ffffc, 0x3fe1fe, 0x3f80fe, 0x7f80fe, 0x7f0040, 0x7f0000, 0xff0000, 0xfe0600, 0xfe7fc0, 0xfefff0, 0xfffff8, 0xfffffc, 0xffc1fe, 0xff80fe, 0xff007f, 0xff007f, 0xff007f, 0xff007f, 0x7f007f, 0x7f007f, 0x7f807f, 0x3f80fe, 0x3fe1fe, 0x1ffffc, 0x0ffff8, 0x07fff0, 0x03ffe0, 0x007f00),
        (0x000c00, 0x000f80, 0x001fe0, 0x001fc0, 0x003fc0, 0x007f80, 0x007f00, 0x00ff00, 0x01fe00, 0x01fc00, 0x03fc00, 0x07f800, 0x07f800, 0x0fff80, 0x1fffe0, 0x1ffff8, 0x3ffffc, 0x3ffffc, 0x7fc7fe, 0x7f81fe, 0xff00ff, 0xfe007f, 0xfe007f, 0xfe007f, 0xff00ff, 0x7f81fe, 0x7ffffe, 0x3ffffc, 0x1ffff8, 0x0ffff0, 0x07ffe0, 0x00ff00),
        (0x001ff8, 0x00fffc, 0x01fffc, 0x07fffc, 0x0ffffc, 0x1ffffc, 0x1ff000, 0x3fc000, 0x3f8000, 0x7f8000, 0x7f0000, 0x7f1fc0, 0xfffff0, 0xfffff8, 0xfffffc, 0xfffffe, 0xff83fe, 0xff01ff, 0xff00ff, 0xff00ff, 0xff00ff, 0xff00ff, 0xff00ff, 0x7f00ff, 0x7f80fe, 0x7f81fe, 0x3fe7fe, 0x1ffffc, 0x1ffff8, 0x0ffff0, 0x03ffe0, 0x00ff00),
    ],
}
_TEMPLATES = {d: [np.array([[(row >> (23 - c)) & 1 for c in range(24)] for row in rows], bool) for rows in faces]
              for d, faces in _DIGITS.items()}


def _digit_shape(glyph):
    """(digit, score 0..1) of a binary glyph by overlap with the templates. The score is the overlap of the best
    digit, cut down when the second best digit is close."""
    v, u = np.nonzero(glyph)
    if len(v) < 30:
        return None, 0.0
    g = glyph[v.min():v.max() + 1, u.min():u.max() + 1]
    aspect = g.shape[1] / g.shape[0]
    g = cv2.resize(g.astype(np.uint8), (24, 32), interpolation=cv2.INTER_AREA) > 0
    iou = {d: max((g & t).sum() / (g | t).sum() for t in faces) for d, faces in _TEMPLATES.items()}
    if aspect < 0.42:                      # a bar: only "1" is this narrow, and stretching it hides its shape
        return 1, 0.8 if g.mean() > 0.5 else 0.4
    order = sorted(iou, key=iou.get, reverse=True)
    best, second = iou[order[0]], iou[order[1]]
    return order[0], float(best * min(1.0, (best - second) / 0.10))


def _square_frame(glyph):
    """True if the ink runs all around its own bounding box and the box is about square, as on a marker."""
    v, u = np.nonzero(glyph)
    g = glyph[v.min():v.max() + 1, u.min():u.max() + 1]
    h, w = g.shape
    if not 0.6 < w / h < 1.6:
        return False
    t = max(1, min(h, w) // 12)
    return min(g[:t].mean(), g[-t:].mean(), g[:, :t].mean(), g[:, -t:].mean()) > 0.6


def find_labels(rgb):
    """White paper labels with one dark digit: a list of dicts with `quad` (4 corners, pixels, clockwise from the
    top left), `center` (u, v), `number` and `score` from the digit shapes, and `patch` (the label, flattened)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 1] < 60) & (hsv[..., 2] > 170)).astype(np.uint8) * 255
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    h, w = white.shape
    labels = []
    for c in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if area < 0.002 * h * w or area > 0.2 * h * w:
            continue
        hull = cv2.convexHull(c)
        quad = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32)
        if len(quad) != 4 or cv2.contourArea(quad) > 1.6 * area:
            continue
        # corners clockwise from the top left, as seen in the picture (the labels hang upright)
        quad = quad[np.argsort(np.arctan2(*(quad - quad.mean(0)).T[::-1]))]
        quad = np.roll(quad, -int(np.argmin(quad.sum(1))), 0)
        side = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
        pw, ph = int(max(side[0], side[2])), int(max(side[1], side[3]))
        if min(pw, ph) < 24:
            continue
        M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]))
        patch = cv2.warpPerspective(rgb, M, (pw, ph))
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        m = max(2, min(pw, ph) // 12)                      # the paper's edge and its shadow are not part of the digit
        ink = np.zeros(gray.shape, bool)
        ink[m:-m, m:-m] = cv2.threshold(gray[m:-m, m:-m], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0
        n, cc, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
        if n < 2:
            continue
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fill = stats[big, cv2.CC_STAT_AREA] / (pw * ph)
        if not 0.04 < fill < 0.5 or stats[big, cv2.CC_STAT_HEIGHT] < 0.35 * ph:
            continue
        if _square_frame(cc == big):                       # an ArUco marker, not a digit
            continue
        number, score = _digit_shape(cc == big)
        labels.append({"quad": quad, "center": quad.mean(0), "number": number, "score": score, "patch": patch})
    return labels


def _label_pixel(frame, box):
    """Pixel of the middle of the box side that faces the camera, where the label hangs; None if out of view."""
    cam = frame.T_base_cam[:2, 3]
    normal = np.array([-np.sin(box.yaw), np.cos(box.yaw)])
    if np.dot(cam - box.center, normal) < 0:
        normal = -normal
    p = np.append(box.center + normal * box.size[1] / 2, (box.floor_z + box.rim_z) / 2)
    return frame.pixel(p)


def read_box_numbers(frame, boxes):
    """The number on each box's label, in the order of `boxes`; None where no label is read with confidence.

    A box that already has a number (from its marker) keeps it, and no other box gets that number. The labels are found in the picture, read by their digit shape and, when the LLM is up, read again by it;
    a label counts when the two agree or when only one of them has an answer it is sure of. Each label goes to
    the box whose camera-facing side is nearest to it in the picture.
    """
    out = [box.number for box in boxes]
    if all(n is not None for n in out):
        return out
    labels = find_labels(frame.rgb)
    if labels and vlm_ready():
        a = ask([lb["patch"] for lb in labels],
                f"Each of the {len(labels)} pictures is a paper label with one printed digit from 1 to 6. "
                'Give {"digits": [...]} with one integer per picture, in order; use null if a picture has no clear digit.')
        digits = a.get("digits") if a else None
        if isinstance(digits, list) and len(digits) == len(labels):
            for lb, d in zip(labels, digits):
                d = _number(d)
                if d is None:
                    continue
                if d == lb["number"]:
                    lb["score"] = max(lb["score"], 0.95)
                elif lb["score"] < 0.5:                    # the shapes were unsure: take the model's reading
                    lb["number"], lb["score"] = d, 0.7
                else:                                      # two confident readings that differ: trust neither
                    lb["score"] = 0.0
    labels = [lb for lb in labels if lb["number"] is not None and lb["score"] >= 0.5 and lb["number"] not in out]
    if not labels:
        return out
    # nearest label per box, each label used once; a label further than one label width from the box side is not its label
    pairs = []
    for i, box in enumerate(boxes):
        if out[i] is not None:
            continue
        px = _label_pixel(frame, box)
        if px is None:
            continue
        for j, lb in enumerate(labels):
            width = np.linalg.norm(lb["quad"][1] - lb["quad"][0])
            d = np.linalg.norm(lb["center"] - px)
            if d < 1.5 * width:
                pairs.append((d, i, j))
    used = set()
    for d, i, j in sorted(pairs):
        if out[i] is None and j not in used:
            out[i] = labels[j]["number"]
            used.add(j)
    return out


# ---------- the product of each item ----------

def _crop(rgb, mask, pad=0.6, side=256):
    """The picture around a mask with the mask's outline drawn in magenta, so that the model sees the item in its
    surroundings and still knows which one is meant."""
    v, u = np.nonzero(mask)
    h, w = mask.shape
    dv, du = (v.max() - v.min()) * pad + 12, (u.max() - u.min()) * pad + 12
    v0, v1 = int(max(0, v.min() - dv)), int(min(h, v.max() + dv + 1))
    u0, u1 = int(max(0, u.min() - du)), int(min(w, u.max() + du + 1))
    s = side / max(v1 - v0, u1 - u0)
    crop = cv2.resize(rgb[v0:v1, u0:u1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(mask[v0:v1, u0:u1].astype(np.uint8), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.drawContours(crop, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 0, 255), 2)
    return crop


def _extent(item):
    """About the full [long, short] side of a patch seen from above [m]."""
    xy = item.points[:, :2]
    if len(xy) <= 10:
        return 0.0, 0.0
    short, long = 4.0 * np.sqrt(np.clip(np.linalg.eigvalsh(np.cov(xy.T)), 0, None))
    return float(long), float(short)


def _yellow_hue(rgb, mask):
    """Median hue of the vivid yellow to orange pixels in a mask, or None if there are too few."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask]
    hue = hsv[(hsv[:, 1] > 80) & (hsv[:, 2] > 60) & (hsv[:, 0] >= 8) & (hsv[:, 0] <= 38), 0]
    return float(np.median(hue)) if len(hue) > 20 else None


def _caramel_hue_max(rgb, items):
    """The hue up to which a patch is a caramel box in this picture."""
    bags = [_yellow_hue(rgb, it.mask) for it in items if _kind_by_look(rgb, it) == ("bag", 0.8)]
    bags = [h for h in bags if h is not None]
    return float(np.median(bags)) - CARAMEL_HUE_BELOW_BAG if bags else CARAMEL_HUE_MAX


def _kind_by_look(rgb, item, caramel_hue_max=CARAMEL_HUE_MAX):
    """(kind, score) from colour and size alone. The can is the only product with a green body or a red lid.
    The caramel box is orange and the bag yellow, so the hue of the yellow-orange part tells them apart; a patch
    longer than the box can only be a bag. A short yellow patch is most likely a part of a bag, but a side of the
    box can look the same, so its score stays low."""
    if item.mask is None or not item.mask.any():
        return None, 0.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[item.mask]
    vivid = hsv[(hsv[:, 1] > 80) & (hsv[:, 2] > 60)]
    if len(vivid) < 0.2 * len(hsv):
        return None, 0.0
    hue = vivid[:, 0]                                             # OpenCV hue: red 0 / 180, yellow 30, green 60
    green, red = ((hue >= 40) & (hue <= 90)).mean(), ((hue <= 6) | (hue >= 172)).mean()
    blue = ((hue >= 91) & (hue <= 130)).mean()
    if blue > 0.15:                                               # the bag's front also has green and red print, but only it has blue
        return "bag", 0.8
    if green > 0.3 or red > 0.4:
        return "can", 0.85
    if _extent(item)[0] > 0.13:
        return "bag", 0.8
    warm = _yellow_hue(rgb, item.mask)
    if warm is not None and warm <= caramel_hue_max:
        return "caramel", 0.85
    return "bag", 0.5


_BOX = re.compile(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*"([a-z]+)"')


def locate_items(rgb, max_items=10):
    """[(kind, (u0, v0, u1, v1))] for the products the model sees in the picture, boxes in pixels of `rgb`;
    [] without the LLM. The boxes are rough: they say which patches of the picture belong to one product,
    not where its edges are, and the kind is a first reading (classify_items reads it again on the patch)."""
    h, w = rgb.shape[:2]
    text = ask_text([rgb], "The picture is from a robot's head camera looking down into a shopping basket. "
                           f"Find the products you can see in the basket, the ones on top first, at most {max_items}. "
                           f"Products: {PRODUCT_LOOKS}. "
                           'Answer with one line of JSON and nothing else: {"items": [[x1, y1, x2, y2, "bag"], ...]}, '
                           'one entry per product, the last element "can", "bag" or "caramel".',
                    max_tokens=40 + 22 * max_items, timeout=max(TIMEOUT_S, LOCATE_TIMEOUT_S))
    out, last = [], None
    # read entry by entry, so that an answer cut off at the token limit still gives its complete entries
    for x0, y0, x1, y1, label in _BOX.findall(text or ""):
        kind = _kind(label)
        # the model answers on a 0..1000 grid over the picture, whatever its size
        u0, u1 = sorted((float(x0) * w / BOX_GRID, float(x1) * w / BOX_GRID))
        v0, v1 = sorted((float(y0) * h / BOX_GRID, float(y1) * h / BOX_GRID))
        box = (round(max(0.0, u0)), round(max(0.0, v0)), round(min(w - 1.0, u1)), round(min(h - 1.0, v1)))
        # a model that has run out of products keeps writing the last box again, moved by a step: same size, same column or row
        step = last is not None and abs((box[2] - box[0]) - (last[2] - last[0])) <= 3 and abs((box[3] - box[1]) - (last[3] - last[1])) <= 3 \
            and (abs(box[0] - last[0]) <= 3 or abs(box[1] - last[1]) <= 3)
        last = box
        if step or kind is None or box[2] - box[0] < 8 or box[3] - box[1] < 8 or (box[2] - box[0]) * (box[3] - box[1]) > 0.5 * w * h:
            continue
        if any(_overlap(box, b) > 0.8 for _, b in out):          # the same product listed again
            continue
        out.append((kind, box))
        if len(out) >= max_items:
            break
    return out


def _overlap(a, b):
    """Intersection over union of two boxes (u0, v0, u1, v1)."""
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


MODEL_SURE = 0.9           # the trained classifier decides with this probability or more
PRODUCT_MODEL = os.environ.get("PRODUCT_MODEL", str(Path(__file__).resolve().parents[3] / "records" / "products" / "model.npz"))
_MODEL = {}


def _product_model():
    """The classifier trained by product_classifier.py (PRODUCT_MODEL, default records/products/model.npz); None
    when there is none or it learned from no head-camera pieces."""
    if "m" not in _MODEL:
        _MODEL["m"] = None
        if Path(PRODUCT_MODEL).exists():
            from product_classifier import ProductModel
            m = ProductModel.load(PRODUCT_MODEL)
            _MODEL["m"] = m if m.head else None     # hand shots alone: another camera's colours, not relied on
    return _MODEL["m"]


PRODUCT_REFS = os.environ.get("PRODUCT_REFS", "")   # folder of example shots; unset: the LLM gets no examples


def _refs():
    """[(kind, picture)] of the example shots (shoot_products.py label), at most two per product; [] if none.
    Only with PRODUCT_REFS set: on head-camera pictures the LLM named more pieces wrongly with hand-shot examples
    than without."""
    if "refs" not in _MODEL:
        _MODEL["refs"] = []
        for kind in KINDS if PRODUCT_REFS else ():
            for f in sorted(Path(PRODUCT_REFS).glob(f"{kind}_*.png"))[:2]:
                img = cv2.imread(str(f))
                if img is not None:
                    _MODEL["refs"].append((kind, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return _MODEL["refs"]


def classify_items(rgb, items, batch=12):
    """[(kind, score)] for each item, in order. A score of 0.8 or more means the kind can be relied on.

    Colour decides the can and the orange caramel box, and a long yellow patch is a bag; the LLM cannot overrule
    these (it misnames them more often than the rule does). The LLM decides the short yellow patches, where the
    rule is not sure: its answer counts as sure only where it agrees with the rule. When a classifier trained on
    head-camera pieces is there (product_classifier.py), it comes before the LLM: where it is sure it decides, where
    it agrees with the rule the kind is sure, and where the two disagree without it being sure the kind is not. With PRODUCT_REFS set, example shots of the
    products (shoot_products.py label) are shown to the LLM before the pieces.
    """
    limit = _caramel_hue_max(rgb, items)
    out = [_kind_by_look(rgb, it, limit) for it in items]
    model = _product_model()
    if model is not None:   # trained on head-camera pieces: on those it is wrong less often than the rule
        for i, (kind, p) in enumerate(model.predict(rgb, items)):
            rule_kind, rule_score = out[i]
            if kind is None:
                continue
            if p >= MODEL_SURE:                      # a sure model decides, also against a sure rule
                out[i] = (kind, 0.9 if kind == rule_kind else 0.85)
            elif kind == rule_kind:
                out[i] = (kind, max(rule_score, 0.8))
            elif rule_kind is not None:              # they disagree and neither is sure: left to the LLM
                out[i] = (rule_kind, min(rule_score, 0.5))
    open_ = [i for i, (kind, score) in enumerate(out) if kind is not None and score < 0.8]
    if not vlm_ready():
        return out
    refs = _refs()
    if refs:   # the examples go first; fewer items per request keep it in time
        batch = max(1, batch - len(refs))
        shown = "The first {} pictures are examples of the products, outlined in magenta: {}. Then come ".format(
            len(refs), ", ".join(f"picture {j + 1} is {kind}" for j, (kind, _) in enumerate(refs)))
    for k in range(0, len(open_), batch):
        part = open_[k:k + batch]
        lead = shown + f"{len(part)} pictures, each" if refs else f"Each of the {len(part)} pictures"
        a = ask([im for _, im in refs] + [_crop(rgb, items[i].mask) for i in part],
                f"{lead} shows part of a shopping basket; one product, or a visible part of it, "
                f"is outlined in magenta. Name the outlined product. Products: {PRODUCT_LOOKS}. "
                'Give {"kinds": [...]} with "can", "bag", "caramel" or null per basket picture, in order'
                + (", not for the examples." if refs else "."), max_tokens=300)
        kinds = a.get("kinds") if a else None
        if not isinstance(kinds, list) or len(kinds) != len(part):
            continue
        for i, k_ in zip(part, kinds):
            kind = _kind(k_)
            if kind == out[i][0]:
                out[i] = (kind, 0.9)
            elif kind == "bag" or kind == "caramel" and all(a < b for a, b in zip(_extent(items[i]), CARAMEL_PATCH_MAX)):
                out[i] = (kind, 0.6)
    return out


if __name__ == "__main__":
    picture = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    for lb in sorted(find_labels(picture), key=lambda q: q["center"][0]):
        print(f"label at u={lb['center'][0]:.0f} v={lb['center'][1]:.0f}: {lb['number']} (shape score {lb['score']:.2f})")
    print("order:", read_order(picture) if vlm_ready() else "no LLM (set VLM_BASE_URL and VLM_MODEL)")
