"""Read the order on the display: which product to take and which box it goes in.

The display is a laptop or tablet at the end of the box table showing one pair per slide, e.g. 「ポテトチップス → 4番」;
if the device fails, a printed card with the same pair is shown by hand. The text names the product, the number is the box.

Each reading tries, in order, until one gives both a product and a number:
  1. the vision LLM on the whole head-camera picture: it copies all the text on the screen and says where the screen is
  2. the LLM again on the screen alone, cut out and enlarged (at 640x480 the text on a laptop 1.5 m away is ~10 px high)
  3. EasyOCR (Japanese + English) on Thor, when the LLM is not set or does not answer (DISPLAY_OCR=0 turns it off)
The product and the number are always taken from the copied text here (order_from_text), never from what the model
thinks it sees, so that the items in view and the digits on the boxes cannot stand in for the order.

  python code/real/s6_integration/perceive_display.py view_rgb.png        # read one picture (or a frame.npz from camera.py --save)
  python code/real/s6_integration/perceive_display.py --text "ポテトチップス → 4番"   # only the text rules
"""
import difflib
import os
import re
import sys
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

import perceive_vlm as vlm

NUMBERS = (1, 2, 3, 4, 5, 6)
BOX_GRID = 1000.0            # Qwen3-VL gives boxes on a 0..1000 grid over the picture
CROP_PAD = 0.15              # the cut-out screen is this share larger than the box the model gave, on each side
CROP_LONG_SIDE = 1024        # the cut-out screen is enlarged to this long side [px]
OCR_NAME_CONF = 0.1          # an EasyOCR piece needs this confidence to be taken for the product name
OCR_NEAR_CONF = 0.02         # ... and this much to count as text near it (the digit of a small slide often reads at 0.1 to 0.3)
OCR_ZOOM = 2                 # the picture is enlarged this much before OCR
OCR_CROP_ZOOM = 4            # ... and the part around the product name this much, when the number was not found on the first pass
NEAR_TEXT = 4.0              # in the OCR fallback, a digit belongs to the order if it is within this many text heights of the product name
USE_OCR = os.environ.get("DISPLAY_OCR", "1") != "0"

# Words that name each product, checked in this order: a Pringles slide may also say ポテトチップス, a chips slide never says
# プリングルズ or キャラメル. Parts of words are listed so that a reading with one wrong kana still matches
# (プ/ブ, ズ/ス and small kana are the usual OCR slips).
PRODUCT_WORDS = (
    ("can", ("リングル", "pringle", "サワークリーム", "オニオン", "筒", "缶")),
    ("caramel", ("キャラメル", "ャラメル", "キャラメ", "caramel", "森永", "morinaga", "小箱")),
    ("bag", ("ポテトチップ", "テトチップ", "チップス", "ポテト", "potato", "chip", "湖池屋", "コイケヤ", "koikeya",
             "のり塩", "のりしお", "小袋")),
)
# Whole names, for a reading too far off for any part above to match (OCR at small sizes drops the voicing marks:
# ポテトチップス -> ホテトチッフス, プリングルズ -> フリンクルス). Short English words are what a team-made display shows.
PRODUCT_NAMES = {
    "can": ("プリングルズ", "pringles"),
    "caramel": ("ミルクキャラメル", "キャラメル", "caramel"),
    "bag": ("ポテトチップス", "chips", "potato chips"),
}
FUZZY_MIN = 0.6              # a piece of text this similar to a name, and clearly more than to any other product, names it
FUZZY_MARGIN = 0.1
# A digit right after one of these, or right before 番 / 号 / 箱, is the box number for sure.
_LEADS = r"(?:→|⇒|➡|->|=>|>|:|：|box|no\.?|#|番号|箱)"
_SURE = re.compile(_LEADS + r"\s*([1-6])(?!\d)|(?<!\d)([1-6])\s*(?:番|号|箱)")
_LONE = re.compile(r"(?<![\d.,])([1-6])(?![\d.,]|\s*(?:g|個|粒|枚|ml|%))")


@dataclass
class Reading:
    kind: object = None          # one of scene_types.KINDS, or None
    number: object = None        # 1..6, or None
    text: str = ""               # the text the number and product were taken from
    screen: object = None        # (u0, v0, u1, v1) of the screen in the picture's pixels, or None
    source: str = ""             # "llm", "llm crop", "ocr" or "" when nothing was read

    @property
    def ok(self):
        return self.kind is not None and self.number is not None


def _norm(text):
    """Full-width digits and letters to plain ones, ④ to 4, lower case."""
    return unicodedata.normalize("NFKC", text or "").lower()


_SMALL = str.maketrans("ァィゥェォッャュョ", "アイウエオツヤユヨ")


def _plain(text):
    """_norm without voicing marks and small kana, for comparing what OCR made of a word: プ ブ フ are all フ."""
    t = unicodedata.normalize("NFKD", _norm(text))
    t = "".join(c for c in t if c not in "\u3099\u309a")
    return unicodedata.normalize("NFKC", t).translate(_SMALL)


def kind_from_text(text):
    t = _norm(text)
    for kind, words in PRODUCT_WORDS:
        if any(_norm(w) in t for w in words):
            return kind
    # no word matches as written: the product whose name is most like one piece of the text
    pieces = [p for p in re.split(r"[\s/|・:：→>\-]+|\d+", _plain(text)) if len(p) >= 3]
    best = {kind: max((difflib.SequenceMatcher(None, p, _plain(n)).ratio() for p in pieces for n in names), default=0.0)
            for kind, names in PRODUCT_NAMES.items()}
    order = sorted(best, key=best.get, reverse=True)
    if best[order[0]] >= FUZZY_MIN and best[order[0]] - best[order[1]] >= FUZZY_MARGIN:
        return order[0]
    return None


def number_from_text(text, hint=None):
    """The box number in the text, or None. A digit marked as the box (→ 4, 4番) wins; otherwise the only single digit
    1..6 that is not part of a weight or count (53g, 12粒). Two different candidates of the same kind: None, unless
    `hint` (the model's own reading of the number) is one of them."""
    t = _norm(text)
    for found in ({int(a or b) for a, b in _SURE.findall(t)}, {int(d) for d in _LONE.findall(t)}):
        if len(found) == 1:
            return found.pop()
        if len(found) > 1:
            return hint if hint in found else None
    return None


def order_from_text(text, hint=None):
    """(kind, number) from the text of a slide, each None when it is not there."""
    return kind_from_text(text), number_from_text(text, hint)


def _number(value):
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return n if n in NUMBERS else None


def _screen_box(value, w, h):
    """Pixel box (u0, v0, u1, v1) from the model's [x1, y1, x2, y2] on the 0..1000 grid, or None."""
    try:
        x0, y0, x1, y1 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    u0, u1 = sorted((x0 * w / BOX_GRID, x1 * w / BOX_GRID))
    v0, v1 = sorted((y0 * h / BOX_GRID, y1 * h / BOX_GRID))
    u0, v0, u1, v1 = max(0, round(u0)), max(0, round(v0)), min(w - 1, round(u1)), min(h - 1, round(v1))
    if u1 - u0 < 8 or v1 - v0 < 6:
        return None
    return u0, v0, u1, v1


def _cut(rgb, box, pad=CROP_PAD, long_side=CROP_LONG_SIDE):
    """The screen cut out with a margin and enlarged, and the pixel box it was cut from."""
    h, w = rgb.shape[:2]
    u0, v0, u1, v1 = box
    du, dv = (u1 - u0) * pad + 4, (v1 - v0) * pad + 4
    u0, v0 = int(max(0, u0 - du)), int(max(0, v0 - dv))
    u1, v1 = int(min(w, u1 + du + 1)), int(min(h, v1 + dv + 1))
    crop = rgb[v0:v1, u0:u1]
    s = long_side / max(crop.shape[:2])
    return cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), (u0, v0, u1, v1)


_WHOLE = ("The picture is from a robot's head camera. Somewhere in it there is a laptop screen, a tablet or a printed card "
          "that shows a product name and a box number, for example 'ポテトチップス → 4番'. "
          "Copy all the text on that screen or card exactly as written, line by line, joined with ' / '. "
          "Do not copy the numbers or letters on the cardboard boxes, the print on the products, or anything else in the room. "
          'Give {"text": "<the text>", "number": <the box number on the screen>, "screen": [x1, y1, x2, y2]} '
          "with the screen's corners on a 0..1000 grid over the picture, "
          'or {"text": null, "number": null, "screen": null} if no such screen or card is in view.')
_CROP = ("The picture shows a laptop screen, a tablet or a printed card that names a product and a box number, "
         "for example 'ポテトチップス → 4番'. Copy all the text on it exactly as written, line by line, joined with ' / '. "
         'Give {"text": "<the text>", "number": <the box number>}, or {"text": null, "number": null} if there is no text.')


def _ask_llm(rgb, prompt, long_side):
    a = vlm.ask([rgb], prompt, max_tokens=160, long_side=long_side)
    if not isinstance(a, dict):
        return None, None, None
    text = a.get("text") if isinstance(a.get("text"), str) else ""
    return text, _number(a.get("number")), a.get("screen")


def read_llm(rgb):
    """Reading from the vision LLM: whole picture first, then the screen alone if the first answer lacks a part."""
    h, w = rgb.shape[:2]
    text, hint, screen = _ask_llm(rgb, _WHOLE, long_side=max(h, w))
    if text is None:
        return Reading()
    box = _screen_box(screen, w, h)
    kind, number = order_from_text(text, hint)
    r = Reading(kind, number, text, box, "llm")
    if r.ok or box is None:
        return r
    crop, cut = _cut(rgb, box)
    text2, hint2, _ = _ask_llm(crop, _CROP, long_side=CROP_LONG_SIDE)
    if text2 is None:
        return r
    kind2, number2 = order_from_text(text2, hint2)
    # the enlarged screen is the better reading; what it misses may still come from the first one
    return Reading(kind2 or kind, number2 if number2 is not None else number, text2 or text, box, "llm crop")


_OCR = {}


def _ocr_reader():
    """EasyOCR reader for Japanese and English, built once; None when EasyOCR or its models are not there."""
    if "r" not in _OCR:
        _OCR["r"] = None
        if USE_OCR:
            try:
                import easyocr
                _OCR["r"] = easyocr.Reader(["ja", "en"], gpu=True, verbose=False)
            except Exception as e:          # not installed, no model and no network to fetch it, no GPU
                print(f"perceive_display: no OCR ({type(e).__name__}: {e})", file=sys.stderr)
    return _OCR["r"]


def warm_up():
    """Load the OCR models now, not in the middle of the first order (the first load takes seconds)."""
    return _ocr_reader() is not None


def _ocr(reader, rgb, zoom):
    """[(corners in rgb's pixels, text, confidence)] read on rgb enlarged by zoom; [] on failure."""
    try:
        out = reader.readtext(cv2.resize(rgb, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC))
    except Exception as e:
        print(f"perceive_display: OCR failed ({type(e).__name__}: {e})", file=sys.stderr)
        return []
    return [(np.asarray(q, float) / zoom, t, c) for q, t, c in out if t.strip()]


def _near_text(pieces, q0):
    """The pieces near the product name q0, in reading order, joined; and the pixel box around them."""
    c0, h0 = q0.mean(0), max(np.ptp(q0[:, 1]), 4.0)
    near = [(q, t) for q, t, c in pieces if c >= OCR_NEAR_CONF and
            np.linalg.norm(q.mean(0) - c0) <= NEAR_TEXT * max(h0, np.ptp(q[:, 1]))]
    near.sort(key=lambda p: (round(p[0][:, 1].min() / h0), p[0][:, 0].min()))      # lines top to bottom, left to right
    pts = np.concatenate([q for q, _ in near])
    return " / ".join(t for _, t in near), tuple(int(v) for v in (*pts.min(0), *pts.max(0)))


def read_ocr(rgb):
    """Reading from EasyOCR. The product name is found first; only text near it counts, so that a digit on a
    cardboard box elsewhere in the picture is not taken for the order."""
    reader = _ocr_reader()
    if reader is None:
        return Reading()
    pieces = _ocr(reader, rgb, OCR_ZOOM)
    named = [(q, t) for q, t, c in pieces if c >= OCR_NAME_CONF and kind_from_text(t)]
    if not named:
        return Reading()
    # the slide's name has the box number next to it; print on a product in the basket does not. Of the names, the
    # first (largest first) with a number near it counts, else the largest
    named.sort(key=lambda p: -np.ptp(p[0][:, 1]))
    q0, t0 = named[0]
    text, box = _near_text(pieces, q0)
    for q, t in named:
        near, near_box = _near_text(pieces, q)
        if number_from_text(near) is not None:
            q0, t0, text, box = q, t, near, near_box
            break
    kind, number = kind_from_text(t0), number_from_text(text)
    if number is None:      # read the part around the name again, larger
        h, w = rgb.shape[:2]
        h0 = max(np.ptp(q0[:, 1]), 4.0)
        u0, v0 = (q0.min(0) - NEAR_TEXT * h0).clip(0).astype(int)
        u1, v1 = np.minimum(q0.max(0) + NEAR_TEXT * h0, [w, h]).astype(int)
        crop = _ocr(reader, rgb[v0:v1, u0:u1], OCR_CROP_ZOOM)
        if crop:
            text2 = " / ".join(t for q, t, c in sorted(crop, key=lambda p: (p[0][:, 1].min(), p[0][:, 0].min())) if c >= OCR_NEAR_CONF)
            if number_from_text(text2) is not None:
                text, number = text2, number_from_text(text2)
    return Reading(kind, number, text, box, "ocr")


def read(rgb):
    """The order on the display in one head-camera picture (RGB); see the module text for the steps."""
    r = read_llm(rgb) if vlm.vlm_ready() else Reading()
    if r.ok:
        return r
    o = read_ocr(rgb)
    if o.ok:
        return o
    # neither has both parts: keep what one of them has, the LLM first
    return Reading(r.kind or o.kind, r.number if r.number is not None else o.number, r.text or o.text,
                   r.screen or o.screen, r.source or o.source)


def read_order(rgb):
    """(kind, number) on the display, each None when it cannot be read."""
    r = read(rgb)
    return r.kind, r.number


def screen_point(frame, box):
    """Base-frame point [x, y, z] of the middle of the screen box (pixels) in this frame, from the depth inside it;
    when the screen gives no depth (glass), the point 1.2 m along the ray through its middle."""
    u0, v0, u1, v1 = box
    mask = np.zeros(frame.depth.shape, bool)
    mask[v0:v1 + 1, u0:u1 + 1] = True
    pts, _ = frame.points(mask)
    if len(pts) >= 20:
        return np.median(pts, axis=0)
    u, v = (u0 + u1) / 2, (v0 + v1) / 2
    ray = np.array([(u - frame.K[0, 2]) / frame.K[0, 0], (v - frame.K[1, 2]) / frame.K[1, 1], 1.0])
    ray = 1.2 * ray / np.linalg.norm(ray)
    return (frame.T_base_cam @ np.append(ray, 1.0))[:3]


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--text":
        print(order_from_text(" ".join(sys.argv[2:])))
        sys.exit()
    if sys.argv[1].endswith(".npz"):          # a frame saved by camera.py --save
        picture = np.load(sys.argv[1])["rgb"]
    else:
        picture = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)
    print(read(picture))
