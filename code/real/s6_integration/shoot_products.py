"""Pictures of the three products from every side, shot by hand, cut out with the LLM's help.

    python shoot_products.py shoot caramel                 # PC camera 0: turn the product slowly in front of it
    python shoot_products.py shoot caramel --video f.mp4   # a phone video
    python shoot_products.py shoot caramel --dir photos/   # phone photos
    python shoot_products.py label records/products_hand   # the LLM finds the product in each shot and names it
    python shoot_products.py sheet records/products_hand   # one contact sheet per product, to look over

shoot  keeps up to --fps frames a second, leaving out blurred ones and ones that hardly differ from the last kept
       (records/products_hand/<kind>/shot_<n>.png). With the PC camera: Space starts and pauses, q ends.
label  asks the LLM (VLM_BASE_URL, VLM_MODEL, VLM_API_KEY) for the box around the product and its name. A shot is
       kept only when the name is the folder's; the product is cut out of its box with GrabCut (mask_<n>.png). Two
       shots per product, far apart in look, go to refs/<kind>_<i>.png: classify_items shows them to the LLM.
Then: python product_classifier.py train records/products --hand records/products_hand
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perceive_vlm as vlm  # noqa: E402
from scene_types import KINDS  # noqa: E402

LONG_SIDE = 960            # shots are stored with their long side at most this [px]
SHARP = 40.0               # variance of the Laplacian below this: blurred
NEW = 6.0                  # mean grey difference to the last kept shot (on 64 x 48) below this: the same view again
REFS_PER_KIND = 2


def _small(bgr):
    s = min(1.0, LONG_SIDE / max(bgr.shape[:2]))
    return bgr if s >= 1.0 else cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


class Keeper:
    def __init__(self, folder):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.n = 1 + max([int(p.stem.split("_")[1]) for p in folder.glob("shot_*.png")] or [0])
        self.last, self.kept, self.blurred = None, 0, 0

    def offer(self, bgr):
        """Keep the shot unless it is blurred or the same view as the last one kept; True when kept."""
        bgr = _small(bgr)
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(grey, cv2.CV_64F).var() < SHARP:
            self.blurred += 1
            return False
        thumb = cv2.resize(grey, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.last is not None and np.abs(thumb - self.last).mean() < NEW:
            return False
        self.last = thumb
        cv2.imwrite(str(self.folder / f"shot_{self.n:05d}.png"), bgr)
        self.n += 1
        self.kept += 1
        return True


def shoot(a):
    keep = Keeper(Path(a.out) / a.kind)
    if a.dir:
        for p in sorted(Path(a.dir).iterdir()):
            img = cv2.imread(str(p))
            if img is not None:
                keep.offer(img)
    elif a.video:
        cap = cv2.VideoCapture(a.video)
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / a.fps))
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % step == 0:
                keep.offer(img)
            i += 1
    else:
        cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(a.camera)
        on, t_last = False, 0.0
        while True:
            ok, img = cap.read()
            if not ok:
                sys.exit(f"camera {a.camera} gives no picture")
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if on and now - t_last >= 1.0 / a.fps:
                t_last = now
                keep.offer(img)
            view = img.copy()
            text = f"{a.kind}: {keep.kept} kept  " + ("SHOOTING - turn it slowly, show every side" if on else "Space: start")
            cv2.putText(view, text, (10, 28), 0, 0.7, (0, 0, 0), 4)
            cv2.putText(view, text, (10, 28), 0, 0.7, (0, 255, 0) if on else (255, 255, 255), 2)
            cv2.imshow("shoot_products", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                on = not on
            elif k in (ord("q"), 27):
                break
        cv2.destroyAllWindows()
    print(f"{a.kind}: {keep.kept} shots kept in {keep.folder}, {keep.blurred} blurred left out")


def _find(rgb):
    """(kind, (u0, v0, u1, v1)) of the product held up in the shot, from the LLM; (None, None) if it gives none."""
    h, w = rgb.shape[:2]
    a = vlm.ask([rgb], "One product is held up in front of the camera, maybe in a hand. "
                       f"Products: {vlm.PRODUCT_LOOKS}. Give the box around the product (not the hand) on a 0..1000 "
                       'grid over the picture and its name: {"box": [x1, y1, x2, y2], "kind": "can", "bag" or "caramel"}. '
                       'If no product or more than one is seen, give {"kind": null}.', max_tokens=80)
    if not a or not isinstance(a.get("box"), list) or len(a["box"]) != 4:
        return None, None
    try:
        x0, y0, x1, y1 = (float(v) for v in a["box"])
    except (TypeError, ValueError):
        return None, None
    u0, u1 = sorted((x0 * w / vlm.BOX_GRID, x1 * w / vlm.BOX_GRID))
    v0, v1 = sorted((y0 * h / vlm.BOX_GRID, y1 * h / vlm.BOX_GRID))
    box = (int(max(0, u0)), int(max(0, v0)), int(min(w - 1, u1)), int(min(h - 1, v1)))
    if box[2] - box[0] < 16 or box[3] - box[1] < 16:
        return None, None
    return vlm._kind(a.get("kind")), box


def _cut_out(bgr, box):
    """The product's mask inside its box, by GrabCut; the box alone when GrabCut keeps too little of it."""
    mask = np.zeros(bgr.shape[:2], np.uint8)
    u0, v0, u1, v1 = box
    try:
        cv2.grabCut(bgr, mask, (u0, v0, u1 - u0, v1 - v0), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        m = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    except cv2.error:
        m = np.zeros(bgr.shape[:2], bool)
    if m.sum() < 0.3 * (u1 - u0) * (v1 - v0):
        m = np.zeros(bgr.shape[:2], bool)
        m[v0:v1, u0:u1] = True
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n > 2:                                       # keep the largest piece
        m = lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return m


def label(a):
    if not vlm.vlm_ready():
        sys.exit("label needs the LLM: set VLM_BASE_URL and VLM_MODEL (and VLM_API_KEY)")
    root = Path(a.root)
    (root / "refs").mkdir(exist_ok=True)
    for kind in KINDS:
        shots = sorted((root / kind).glob("shot_*.png"))
        if not shots:
            continue
        def one(p):
            n = p.stem.split("_")[1]
            tag = p.with_name(f"label_{n}.json")
            if tag.exists() and not a.again:
                return json.loads(tag.read_text())
            bgr = cv2.imread(str(p))
            seen, box = _find(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            j = {"seen": seen, "box": box, "kept": seen == kind}
            if j["kept"]:
                cv2.imwrite(str(p.with_name(f"mask_{n}.png")), _cut_out(bgr, box).astype(np.uint8) * 255)
            tag.write_text(json.dumps(j))
            return j

        with ThreadPoolExecutor(a.workers) as pool:          # the LLM server answers several requests at once
            labels = list(pool.map(one, shots))
        kept, other, missed, looks = 0, 0, 0, []
        for p, j in zip(shots, labels):
            n = p.stem.split("_")[1]
            if j["kept"]:
                kept += 1
                m = cv2.imread(str(p.with_name(f"mask_{n}.png")), cv2.IMREAD_GRAYSCALE) > 127
                bgr = cv2.imread(str(p))
                hist = cv2.calcHist([cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)], [0, 1], m.astype(np.uint8), [18, 4], [0, 180, 0, 256]).ravel()
                looks.append((p, hist / max(hist.sum(), 1)))
            elif j["seen"] is None:
                missed += 1
            else:
                other += 1
        print(f"{kind}: {kept} kept, {other} named as another product, {missed} without a product, of {len(shots)}")
        # references: the shots whose colours are farthest apart
        if looks:
            pick = [0]
            while len(pick) < min(REFS_PER_KIND, len(looks)):
                d = [min(np.abs(looks[i][1] - looks[j][1]).sum() for j in pick) for i in range(len(looks))]
                pick.append(int(np.argmax(d)))
            for i, k in enumerate(pick):
                p = looks[k][0]
                m = cv2.imread(str(p.with_name("mask_" + p.stem.split("_")[1] + ".png")), cv2.IMREAD_GRAYSCALE) > 127
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                cv2.imwrite(str(root / "refs" / f"{kind}_{i}.png"), cv2.cvtColor(vlm._crop(rgb, m), cv2.COLOR_RGB2BGR))


def sheet(a):
    root = Path(a.root)
    for kind in KINDS:
        tiles = []
        for p in sorted((root / kind).glob("shot_*.png")):
            n = p.stem.split("_")[1]
            tag = p.with_name(f"label_{n}.json")
            j = json.loads(tag.read_text()) if tag.exists() else {"kept": None}
            shot = cv2.imread(str(p))
            mp = p.with_name(f"mask_{n}.png")
            if mp.exists():
                m = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
                cv2.drawContours(shot, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 0, 255), 3)
            s = min(160 / shot.shape[1], 120 / shot.shape[0])   # whole shot, sides kept in proportion
            small = cv2.resize(shot, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            img = np.zeros((120, 160, 3), np.uint8)
            img[:small.shape[0], :small.shape[1]] = small
            colour = (0, 200, 0) if j["kept"] else (0, 0, 255) if j["kept"] is False else (200, 200, 200)
            cv2.rectangle(img, (0, 0), (159, 119), colour, 3)
            cv2.putText(img, n, (4, 114), 0, 0.4, (255, 255, 255), 1)
            tiles.append(img)
        if not tiles:
            continue
        cols = 10
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(root / f"sheet_{kind}.png"), grid)
        print("wrote", root / f"sheet_{kind}.png", f"({len(tiles)} tiles; green kept, red named otherwise)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shoot")
    s.add_argument("kind", choices=KINDS)
    s.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "records" / "products_hand"))
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--video")
    s.add_argument("--dir")
    s.add_argument("--fps", type=float, default=5.0)
    for name in ("label", "sheet"):
        p = sub.add_parser(name)
        p.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parents[3] / "records" / "products_hand"))
        p.add_argument("--again", action="store_true", help="ask the LLM again for shots labelled before")
        p.add_argument("--workers", type=int, default=8, help="questions to the LLM at once")
    a = ap.parse_args()
    {"shoot": shoot, "label": label, "sheet": sheet}[a.cmd](a)


if __name__ == "__main__":
    main()
