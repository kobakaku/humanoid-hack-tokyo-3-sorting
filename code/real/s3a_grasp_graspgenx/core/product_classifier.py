"""Tell the three products apart from pictures of them: a linear classifier over colour, texture and shape features.

    python product_classifier.py train records/products            # -> records/products/model.npz, with a held-out check
    python product_classifier.py check records/products [model.npz] # accuracy and confusion on all recorded pieces
    python product_classifier.py train records/products --hand records/products_hand   # also the hand shots
    ... --masks          # learn from the recorded masks instead of the pieces find_items cuts

Hand shots (shoot_products.py) have no depth, so a model that learns from them uses colour and texture only. The PC
or phone camera sees colours otherwise than the head camera: a model from hand shots alone read parts of bags in
head-camera pictures as cans, so classify_items uses a model only when it learned from head-camera pieces too. With
head-camera pieces present, train prints how a model from the hand shots alone reads them.

    model = ProductModel.load("records/products/model.npz")
    kinds = model.predict(frame.rgb, items)       # [(kind or None, probability)] per Item (mask, points)

Training data (record_products.py): records/products/<kind>/frame_<n>.npz (rgb, depth, K, T_base_cam ...) and
mask_<n>_<i>.png (0/255, full picture), <kind> one of can, bag, caramel, other ("other": rim, floor and chair pieces).
By default the pieces are cut from each frame by find_basket and find_items, as at run time, so a piece merged with
its neighbour or seen only in part looks to the classifier as it will on the robot; whole-product masks do not show it
the parts and joined pieces it gets there. Pieces of one frame are kept together in the held-out part, so the check does not
see the same moment twice.

Needs numpy and OpenCV only. The features:
  colour   hue x saturation histogram of the piece (18 x 4) and a brightness histogram (8)
  texture  histogram of gradient directions, weighted by strength, over a 4 x 4 grid of the square cut (8 each)
  shape    from the 3D points when there are any: the three spreads of the piece, its flatness and its size in pixels
"""
import sys
from pathlib import Path

import cv2
import numpy as np

KINDS = ("can", "bag", "caramel")
CLASSES = KINDS + ("other",)
CUT = 224                 # side of the square cut [px]
PAD = 0.15                # the cut reaches this much past the piece's bounding box on each side
FILL = 128                # grey outside the piece
HELD_OUT = 0.2            # share of the frames kept for the check
L2 = 1e-3                 # weight decay of the logistic regression


def cut(rgb, mask, size=CUT, pad=PAD, fill=FILL):
    """Square cut around the piece, grey outside its mask, resized to size x size."""
    v, u = np.nonzero(mask)
    if not len(u):
        return None
    cx, cy = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    half = max(u.max() - u.min(), v.max() - v.min()) * (0.5 + pad) + 1
    x0, y0, x1, y1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    h, w = mask.shape
    img = np.full((y1 - y0, x1 - x0, 3), fill, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    m = mask[sy0:sy1, sx0:sx1].astype(bool)
    img[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0][m] = rgb[sy0:sy1, sx0:sx1][m]
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _colour(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask.astype(bool)]
    hs = np.histogram2d(hsv[:, 0], hsv[:, 1], bins=(18, 4), range=((0, 180), (0, 256)))[0].ravel()
    val = np.histogram(hsv[:, 2], bins=8, range=(0, 256))[0]
    return np.r_[hs / max(hs.sum(), 1), val / max(val.sum(), 1)]


def _texture(square):
    g = cv2.cvtColor(square, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    out = []
    c = square.shape[0] // 4
    for i in range(4):
        for j in range(4):
            a, m = ang[i * c:(i + 1) * c, j * c:(j + 1) * c].ravel(), mag[i * c:(i + 1) * c, j * c:(j + 1) * c].ravel()
            h = np.histogram(a, bins=8, range=(0, np.pi), weights=m)[0]
            out.append(h / (np.linalg.norm(h) + 1e-6))
    return np.concatenate(out)


def _shape(points, mask):
    if points is None or len(points) < 30:
        return np.r_[np.zeros(4), 0.0, np.log1p(mask.sum())]
    p = points - points.mean(0)
    s = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(p.T))[::-1], 0))        # spreads, largest first [m]
    return np.r_[s * 10, s[2] / (s[0] + 1e-6), 1.0, np.log1p(mask.sum())][:6]


LOOK_COLS = 18 * 4 + 8 + 16 * 8   # colour and texture features; the shape ones follow


def features(rgb, mask, points=None):
    square = cut(rgb, mask)
    if square is None:
        return None
    return np.r_[_colour(rgb, mask), _texture(square), _shape(points, mask)].astype(np.float32)


def _points(frame_npz, mask):
    """Base-frame points under the mask, or None when the frame has no depth or camera pose."""
    if "depth" not in frame_npz.files or "K" not in frame_npz.files:
        return None
    v, u = np.nonzero(mask)
    z = frame_npz["depth"][v, u]
    ok = (z > 0.1) & (z < 2.0)
    if ok.sum() < 30:
        return None
    K = frame_npz["K"]
    cam = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok], np.ones(ok.sum())], 1)
    T = frame_npz["T_base_cam"] if "T_base_cam" in frame_npz.files else np.eye(4)
    return (T @ cam.T).T[:, :3]


def _item_pieces(d):
    """The pieces find_items cuts from a recorded frame, as on the robot; [] without a camera pose or a basket."""
    if "T_base_cam" not in d.files:
        return []
    import perceive_geometry as geometry
    from scene_types import Frame
    frame = Frame(rgb=d["rgb"], depth=d["depth"], K=np.asarray(d["K"], float), T_base_cam=d["T_base_cam"],
                  q=d["q"] if "q" in d.files else np.zeros(29))
    basket = geometry.find_basket(frame)
    return [] if basket is None else [(it.mask, it.points) for it in geometry.find_items(frame, basket)]


def load_pieces(root, cut="items"):
    """(features [N, F], class index [N], frame key [N]) of the recorded pieces under root/<class>/.

    cut "items": the pieces find_items cuts from each frame, all named after the folder (the basket held only that
    product). These match what classify_items gets on the robot: parts of a product, two products joined.
    cut "masks": the recorded masks (mask_<n>_<i>.png), whole products; the only source for "other"."""
    X, y, key = [], [], []
    for c, name in enumerate(CLASSES):
        for f in sorted((Path(root) / name).glob("frame_*.npz")):
            n = f.stem[len("frame_"):]
            d = np.load(f)
            if cut == "items" and name in KINDS:
                pieces = _item_pieces(d)
            else:
                pieces = []
                for mf in sorted(f.parent.glob(f"mask_{n}_*.png")):
                    mask = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE) > 127
                    pieces.append((mask, _points(d, mask)))
            for mask, points in pieces:
                x = features(d["rgb"], mask, points)
                if x is not None:
                    X.append(x), y.append(c), key.append(f"{name}/{n}")
    return np.array(X), np.array(y), np.array(key)


HAND_RUN = 20             # shots in a row of a hand shoot that see about the same view: kept together in the check


def load_hand(root):
    """(features, class index, key) of the hand shots under root/<kind>/ (shoot_products.py) that the LLM named as
    the folder's product."""
    X, y, key = [], [], []
    for c, name in enumerate(KINDS):
        for mf in sorted((Path(root) / name).glob("mask_*.png")):
            n = mf.stem.split("_")[1]
            bgr = cv2.imread(str(mf.with_name(f"shot_{n}.png")))
            if bgr is None:
                continue
            x = features(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE) > 127)
            if x is not None:
                X.append(x), y.append(c), key.append(f"hand/{name}/{int(n) // HAND_RUN}")
    return np.array(X), np.array(y), np.array(key)


class ProductModel:
    def __init__(self, mean, std, W, b, classes=CLASSES, cols=None, head=0):
        self.mean, self.std, self.W, self.b, self.classes = mean, std, W, b, tuple(classes)
        self.cols = len(mean) if cols is None else int(cols)
        self.head = int(head)      # head-camera pieces it learned from; 0: hand shots only, another camera's colours

    @staticmethod
    def fit(X, y, steps=600, lr=0.5, cols=None):
        """Multinomial logistic regression by gradient descent on standardised features; classes weighted equally.
        cols: use only the first cols features (LOOK_COLS: colour and texture, for pieces without 3D points)."""
        X = X[:, :cols]
        mean, std = X.mean(0), X.std(0) + 1e-6
        Z = (X - mean) / std
        k = len(CLASSES)
        W, b = np.zeros((Z.shape[1], k)), np.zeros(k)
        Y = np.eye(k)[y]
        w = 1.0 / np.maximum(np.bincount(y, minlength=k), 1)[y]
        w = w / w.sum()
        for _ in range(steps):
            P = _softmax(Z @ W + b)
            G = (P - Y) * w[:, None]
            W -= lr * (Z.T @ G + L2 * W)
            b -= lr * G.sum(0)
        return ProductModel(mean, std, W, b, cols=X.shape[1])

    def proba(self, X):
        return _softmax(((np.atleast_2d(X)[:, :self.cols] - self.mean) / self.std) @ self.W + self.b)

    def predict(self, rgb, items):
        """[(kind or None, probability)] for each Item; None when the piece looks like none of the products."""
        out = []
        for it in items:
            x = None if it.mask is None or not it.mask.any() else features(rgb, it.mask, it.points)
            if x is None:
                out.append((None, 0.0))
                continue
            p = self.proba(x)[0]
            c = int(np.argmax(p))
            out.append((self.classes[c] if self.classes[c] in KINDS else None, float(p[c])))
        return out

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std, W=self.W, b=self.b, classes=np.array(self.classes), cols=self.cols,
                 head=self.head)

    @staticmethod
    def load(path):
        d = np.load(path)
        return ProductModel(d["mean"], d["std"], d["W"], d["b"], [str(c) for c in d["classes"]],
                            int(d["cols"]) if "cols" in d.files else None,
                            int(d["head"]) if "head" in d.files else len(d["mean"]) > LOOK_COLS)


def _softmax(a):
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


def report(model, X, y, title):
    P = model.proba(X)
    pred = P.argmax(1)
    conf = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(conf, (y, pred), 1)
    sure = P.max(1) >= 0.8
    print(f"{title}: {int((pred == y).sum())}/{len(y)} right; with p >= 0.8: {int((pred[sure] == y[sure]).sum())}/{int(sure.sum())}")
    print("  rows: true, columns: read as " + " ".join(f"{c:>7s}" for c in CLASSES))
    for c, row in zip(CLASSES, conf):
        print(f"  {c:>7s}" + "".join(f"{v:8d}" for v in row))


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("train", "check"))
    ap.add_argument("root", help="head-camera recordings (record_products.py); the model is saved here")
    ap.add_argument("model", nargs="?", help="check: the model (default <root>/model.npz)")
    ap.add_argument("--hand", help="hand shots (shoot_products.py): learn from colour and texture only")
    ap.add_argument("--masks", action="store_true", help="learn from the recorded masks, not the pieces find_items cuts")
    a = ap.parse_args()
    root = Path(a.root)
    X, y, key = load_pieces(root, "masks" if a.masks else "items") if root.exists() else (np.zeros((0, 1)), np.zeros(0, int), np.zeros(0))
    print("head-camera pieces:", {c: int((y == i).sum()) for i, c in enumerate(CLASSES)})
    if a.cmd == "check":
        report(ProductModel.load(a.model or root / "model.npz"), X, y, "all pieces")
        return
    cols, n_head = None, int(np.isin(y, [CLASSES.index(k) for k in KINDS]).sum())
    if a.hand:
        Xh, yh, kh = load_hand(a.hand)
        print("hand shots:", {c: int((yh == i).sum()) for i, c in enumerate(KINDS)})
        if len(y) and len(yh) and len(np.unique(yh)) > 1:
            report(ProductModel.fit(Xh, yh, cols=LOOK_COLS), X, y, "hand shots only, read on the head-camera pieces")
        X, y, key = (np.vstack([X, Xh]) if len(y) else Xh), np.r_[y, yh].astype(int), np.r_[key, kh]
        cols = LOOK_COLS
    if not len(y):
        sys.exit(f"no pieces under {root}/<{'|'.join(CLASSES)}>/" + (f" or {a.hand}/<kind>/" if a.hand else ""))
    rng, held = np.random.default_rng(0), set()
    for c in np.unique(y):                                  # every class gives its share of frames to the check
        frames = np.unique(key[y == c])
        if len(frames) > 1:
            held |= set(rng.choice(frames, max(1, int(len(frames) * HELD_OUT)), replace=False))
    test = np.array([k in held for k in key])
    if test.any() and (~test).any():
        report(ProductModel.fit(X[~test], y[~test], cols=cols), X[test], y[test], f"held-out frames ({len(held)} of {len(np.unique(key))})")
    model = ProductModel.fit(X, y, cols=cols)
    model.head = n_head
    root.mkdir(parents=True, exist_ok=True)
    model.save(root / "model.npz")
    print("saved", root / "model.npz", "(colour and texture only)" if cols else "")


if __name__ == "__main__":
    main()
