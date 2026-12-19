"""Find the basket, the boxes and the items in one head-camera frame from their shape.

The depth picture is turned into base-frame points (Frame.points) and looked at from above. Colour is used
only as plain thresholds (white label, cardboard, the product colours); there is no learned model here.
Numbers on the labels and the final product of each item are read in perceive_vlm.py.

  find_basket(frame)        -> Basket or None
  find_boxes(frame)         -> list of Box (number is None), one per white label that is seen on a box side
  find_items(frame, basket) -> list of Item, highest first

  python code/real/s6_integration/perceive_geometry.py frames/basket_near [waist yaw, deg] [--draw out.png]
      reads <prefix>_rgb.png and <prefix>_depth.npz (depth [H, W] in metres, K) and prints what was found
"""
import sys

import cv2
import numpy as np

from scene_types import PELVIS_Z, Basket, Box, Frame, Item

# ---- the basket ----
BASKET_HEIGHT = (0.50, 1.10)     # the basket rim is between these heights above the floor [m]
BASKET_AHEAD = (0.05, 1.00)      # and this far in front of the pelvis [m]
BASKET_SIDE = 0.60               # and within this distance to the left or right [m]
BASKET_LONG = (0.30, 0.75)       # outer long side of a shopping basket [m]
BASKET_SHORT = (0.20, 0.55)      # outer short side [m]
RIM_WIDTH = 0.025                # width of the rim lip: the opening is this much smaller on each side [m]
BASKET_DEPTH = 0.22              # inside depth used when the bottom is hidden under the items [m]
WALL_LEAN = 0.20                 # the walls come in by this much per metre below the rim

# ---- the items ----
ITEM_INSET = 0.02                # points closer than this to the opening edge belong to the wall [m]
ITEM_ABOVE_RIM = 0.20            # items do not stick out above the rim more than this [m]
DEPTH_STEP = 0.012               # a depth range this large within 5 pixels separates two items [m]
SMOOTH_JOIN = 0.004              # two parts that meet with less depth difference than this are one surface [m]
MIN_CORE_PX = 120                # smallest patch of one colour that starts an item [pixels]
MIN_ITEM_PX = 300                # smallest item that is reported [pixels]
GROW_STEPS = 12                  # how far a colour patch grows over print and labels [pixels]

# ---- the boxes ----
BOX_MIN_HEIGHT = 0.50            # boxes stand on a table: ignore white and brown things below this height [m]
LABEL_AREA = (0.002, 0.20)       # a label covers this share of the picture
BOX_RIM_BAND = 0.10              # the walls are looked for in this band below the top of the box [m]
BOX_HALF_SEARCH = 0.45           # side walls are looked for this far to each side of the label [m]
BOX_MAX_DEPTH = 0.60             # the back wall is looked for up to this far behind the label [m]
BOX_WALL = 0.005                 # cardboard thickness taken off the opening on each side [m]
BOX_DEPTH_GUESS = 0.24           # opening depth used when the back wall is not seen [m]

RES = 0.01                       # cell of the top-down map [m]


def camera_pose(height=1.28, pitch_deg=48.9, waist_yaw_deg=0.0, forward=0.05):
    """T_base_cam of a head camera `height` above the floor that looks down by `pitch_deg`, turned with the waist.
    A stand-in for kinematics.Arm.T_base_cam when the joint angles of a recorded frame are not known."""
    p, w = np.radians(pitch_deg), np.radians(waist_yaw_deg)
    z = np.array([np.cos(p), 0.0, -np.sin(p)])            # optical axis
    x = np.array([0.0, -1.0, 0.0])                        # picture right
    Rz = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = Rz @ np.stack([x, np.cross(z, x), z], 1)
    T[:3, 3] = Rz @ np.array([forward, 0.0, height - PELVIS_Z])
    return T


def _point_image(frame):
    """Base-frame point of every pixel, [H, W, 3]; NaN where there is no depth."""
    P, vu = frame.points()
    img = np.full(frame.depth.shape + (3,), np.nan, np.float32)
    img[vu[:, 0], vu[:, 1]] = P
    return img


def _rect(xy):
    """Smallest rectangle around 2D points: centre, direction of the long side (rad, in (-pi/2, pi/2]), [long, short]."""
    (cx, cy), _, _ = rect = cv2.minAreaRect(xy.astype(np.float32))
    c = cv2.boxPoints(rect)
    a, b = c[1] - c[0], c[2] - c[1]
    if np.linalg.norm(a) < np.linalg.norm(b):
        a, b = b, a
    yaw = np.arctan2(a[1], a[0])
    yaw = yaw - np.pi if yaw > np.pi / 2 else yaw + np.pi if yaw <= -np.pi / 2 else yaw
    return np.array([cx, cy]), float(yaw), np.array([np.linalg.norm(a), np.linalg.norm(b)])


def _local(xy, center, yaw):
    """Coordinates along and across a rectangle's long side."""
    d = xy - center
    c, s = np.cos(yaw), np.sin(yaw)
    return d @ np.array([c, s]), d @ np.array([-s, c])


def _blobs(xy):
    """Group 2D points that touch on the top-down map. Returns the group number of each point (0 = none) and the group areas [m2]."""
    lo = xy.min(0) - RES
    ij = np.floor((xy - lo) / RES).astype(int)
    grid = np.zeros(ij.max(0) + 2, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
    return lab[ij[:, 0], ij[:, 1]], stats[:, cv2.CC_STAT_AREA] * RES * RES


# ---------- the basket ----------

def find_basket(frame):
    """The basket in front of the robot, or None. It is the largest thing of basket size at basket height;
    its outline is the rectangle around its upper part. A basket that stands tilted gets the height of its higher side."""
    P, _ = frame.points()
    h = P[:, 2] + PELVIS_Z
    P = P[(h > BASKET_HEIGHT[0]) & (h < BASKET_HEIGHT[1]) & (P[:, 0] > BASKET_AHEAD[0]) & (P[:, 0] < BASKET_AHEAD[1])
          & (np.abs(P[:, 1]) < BASKET_SIDE)]
    if len(P) < 500:
        return None
    group, area = _blobs(P[:, :2])
    best = None
    for k in np.argsort(area[1:])[::-1] + 1:
        if area[k] < 0.5 * BASKET_LONG[0] * BASKET_SHORT[0]:
            break
        pts = P[group == k]
        _, _, size = _rect(pts[:, :2])
        if BASKET_LONG[0] < size[0] < BASKET_LONG[1] and BASKET_SHORT[0] < size[1] < BASKET_SHORT[1]:
            best = pts
            break
    if best is None:
        return None
    # the rim is the highest part of the outer ring
    center, yaw, size = _rect(best[:, :2])
    lx, ly = _local(best[:, :2], center, yaw)
    ring = np.minimum(size[0] / 2 - np.abs(lx), size[1] / 2 - np.abs(ly)) < 0.03
    rim_z = float(np.percentile(best[ring, 2], 90))
    # the walls lean out towards the top, so the outline of the upper part is the outline of the rim
    center, yaw, size = _rect(best[best[:, 2] > rim_z - 0.06, :2])
    inner = size - 2 * RIM_WIDTH
    # the bottom: the lowest point seen well inside the opening, if any item-free spot shows it
    lx, ly = _local(best[:, :2], center, yaw)
    inside = (np.abs(lx) < inner[0] / 2 - 0.06) & (np.abs(ly) < inner[1] / 2 - 0.06)
    floor_z = rim_z - BASKET_DEPTH
    if inside.sum() > 200:
        floor_z = float(np.clip(np.percentile(best[inside, 2], 1), rim_z - 0.30, floor_z))
    return Basket(center=center, yaw=yaw, size=inner, rim_z=rim_z, floor_z=floor_z)


# ---------- the items ----------

def _colour_classes(rgb):
    """Per pixel: 1 yellow, 2 green, 3 red, 0 anything else (white print, shadow, the basket)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cls = np.zeros(hue.shape, np.uint8)
    cls[(hue >= 12) & (hue <= 38) & (sat > 80) & (val > 80)] = 1
    cls[(hue > 38) & (hue <= 95) & (sat > 60) & (val > 40)] = 2
    cls[((hue < 12) | (hue >= 165)) & (sat > 90) & (val > 60)] = 3
    return cls


def _depth_edges(depth):
    """Pixels where the depth jumps, or where there is no depth."""
    d = depth.astype(np.float32)
    hole = d <= 0.1
    k = np.ones((5, 5), np.uint8)
    hi = cv2.dilate(d, k)
    lo = cv2.erode(np.where(hole, 1e3, d).astype(np.float32), k)
    return hole | (hi - lo > DEPTH_STEP)


def _join(a, b, parent):
    while parent[a] != a:
        a = parent[a]
    while parent[b] != b:
        b = parent[b]
    parent[max(a, b)] = min(a, b)


def _segments(frame, roi):
    """Split the pixels of `roi` into items: patches of one colour bounded by depth jumps, grown over print and
    white labels, then joined again where two patches meet on one smooth surface. Returns a label picture."""
    cls = _colour_classes(frame.rgb)
    free = roi & ~_depth_edges(frame.depth)
    k = np.ones((3, 3), np.uint8)
    lab = np.zeros(roi.shape, np.uint16)
    kind_of = [0]
    for c in (1, 2, 3):
        core = cv2.erode((free & (cls == c)).astype(np.uint8), k)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_CORE_PX:
                lab[cc == i] = len(kind_of)
                kind_of.append(c)
    for _ in range(GROW_STEPS):
        grown = cv2.dilate(lab, k)
        lab = np.where((lab == 0) & free, grown, lab)
    # join neighbours that share a smooth border
    n = len(kind_of)
    area = np.bincount(lab.ravel(), minlength=n)
    parent = list(range(n))
    d = frame.depth
    pairs = {}
    for a, b, da, db in ((lab[:, :-1], lab[:, 1:], d[:, :-1], d[:, 1:]), (lab[:-1], lab[1:], d[:-1], d[1:])):
        m = (a != b) & (a > 0) & (b > 0)
        for i, j, step in zip(a[m], b[m], np.abs(da[m] - db[m])):
            pairs.setdefault((min(i, j), max(i, j)), []).append(step)
    for (i, j), steps in pairs.items():
        if len(steps) < 15 or np.median(steps) > SMOOTH_JOIN:
            continue
        small, big = sorted((area[i], area[j]))
        if small < 0.35 * big:                             # a lid on a can, a logo on a bag
            _join(i, j, parent)
    for i in range(n):
        j = i
        while parent[j] != j:
            j = parent[j]
        parent[i] = j
    return np.asarray(parent, np.uint16)[lab]


def _guess_kind(rgb, mask, points):
    """(kind, score) from colour and size: the can is the only product that is not yellow, and the caramel box is
    the only yellow thing with a short long side. A first guess; perceive_vlm.classify_items reads the product."""
    cls = _colour_classes(rgb)[mask]
    vivid = cls > 0
    if vivid.mean() < 0.2:
        return None, 0.0
    yellow = (cls[vivid] == 1).mean()
    if yellow < 0.35:
        return "can", 0.6
    spread = np.linalg.eigvalsh(np.cov((points - points.mean(0)).T))[-1]
    length = 4.0 * np.sqrt(spread)                         # about the full length of the long side
    if length < 0.11:
        return "caramel", 0.5
    return "bag", 0.6 if length > 0.13 else 0.4


def find_items(frame, basket):
    """The items seen inside the basket, highest first. Each is one patch of the picture; two items that lie flush
    against each other with the same colour come out as one."""
    if basket is None:
        return []
    P = _point_image(frame)
    xy = np.nan_to_num(P[..., :2].reshape(-1, 2), nan=1e3)
    lx, ly = _local(xy, basket.center, basket.yaw)
    z = np.nan_to_num(P[..., 2].ravel(), nan=-1e3)
    inset = ITEM_INSET + WALL_LEAN * np.clip(basket.rim_z - z, 0, None)
    roi = ((np.abs(lx) < basket.size[0] / 2 - inset) & (np.abs(ly) < basket.size[1] / 2 - inset)
           & (z > basket.floor_z - 0.02) & (z < basket.rim_z + ITEM_ABOVE_RIM)).reshape(frame.depth.shape)
    lab = _segments(frame, roi)
    items = []
    for i in np.unique(lab)[1:]:
        mask = lab == i
        if mask.sum() < MIN_ITEM_PX:
            continue
        pts = P[mask].astype(np.float64)
        kind, score = _guess_kind(frame.rgb, mask, pts)
        items.append(Item(kind=kind, points=pts, mask=mask, score=score))
    return sorted(items, key=lambda it: -it.top_z)


# ---------- the boxes ----------

def _peaks(values, lo, hi, step=0.005):
    """Positions where many values pile up (walls seen from above), strongest first: [(position, count)]."""
    hist, edges = np.histogram(values, bins=np.arange(lo, hi + step, step))
    hist = np.convolve(hist, [1, 2, 1], "same") / 4.0
    if hist.max() < 8:
        return []
    out = []
    for i in range(len(hist)):
        left = hist[i - 1] if i else 0
        right = hist[i + 1] if i + 1 < len(hist) else 0
        if hist[i] >= max(8, 0.25 * hist.max()) and hist[i] >= left and hist[i] > right:
            out.append((float(edges[i] + step / 2), float(hist[i])))
    return sorted(out, key=lambda p: -p[1])


def _box_from_label(label, card, cam_xy):
    """The box behind one label. `label`: points on the label; `card`: all cardboard points.
    The label hangs on a standing side, so its plane gives the direction of the box; the walls are then found as
    lines in the view from above, in a band just below the top of the box."""
    c = np.median(label, 0)
    n = np.linalg.svd(label - label.mean(0), full_matrices=False)[2][-1]
    if abs(n[2]) > 0.5:                                    # lying flat: not a label on a box side
        return None
    n_in = -n[:2] / np.linalg.norm(n[:2])
    if n_in @ (cam_xy - c[:2]) > 0:                        # into the box is away from the camera
        n_in = -n_in
    along = np.array([n_in[1], -n_in[0]])                  # the box is on the left of this direction
    s = (card[:, :2] - c[:2]) @ along
    t = (card[:, :2] - c[:2]) @ n_in
    z = card[:, 2]
    ls = (label[:, :2] - c[:2]) @ along
    s0, s1 = np.percentile(ls, [2, 98])
    front = np.abs(t) < 0.02
    above = front & (s > s0 - 0.02) & (s < s1 + 0.02)
    if above.sum() < 50:
        return None
    rim_z = float(np.percentile(z[above], 98))
    if rim_z - c[2] < 0.03:                                # the side above the label is hidden
        return None
    floor_z = float(np.percentile(z[front & (np.abs(s) < 0.20)], 2))
    band = (z > rim_z - BOX_RIM_BAND) & (z < rim_z + 0.03)
    # side walls: the nearest wall line on each side of the label
    side = band & (t > 0.03) & (t < 0.22)
    walls = [p for p, _ in _peaks(s[side], -BOX_HALF_SEARCH, BOX_HALF_SEARCH)]
    lefts = [p for p in walls if p < s0 + 0.02]
    rights = [p for p in walls if p > s1 - 0.02]
    edge = np.sort(s[front])                               # where no wall line is seen: the end of the front side
    if lefts:
        left = max(lefts)
    else:
        run = edge[edge < s0][::-1]
        gap = np.nonzero(np.diff(run) < -0.02)[0]
        left = float(run[gap[0]] if len(gap) else run[-1]) if len(run) else float(s0)
    if rights:
        right = min(rights)
    else:
        run = edge[edge > s1]
        gap = np.nonzero(np.diff(run) > 0.02)[0]
        right = float(run[gap[0]] if len(gap) else run[-1]) if len(run) else float(s1)
    if right - left < 0.08:
        return None
    # back wall: the strongest wall line across the box behind the label
    inner = band & (s > left + 0.03) & (s < right - 0.03) & (t > 0.08)
    backs = _peaks(t[inner], 0.08, BOX_MAX_DEPTH)
    depth = backs[0][0] if backs else BOX_DEPTH_GUESS
    center = c[:2] + along * (left + right) / 2 + n_in * depth / 2
    return Box(number=None, center=center, yaw=float(np.arctan2(along[1], along[0])),
               size=np.array([right - left, depth]) - 2 * BOX_WALL, rim_z=rim_z, floor_z=floor_z)


def find_boxes(frame):
    """The boxes whose label is in view, nearest first. `yaw` is the direction along the side with the label,
    with the box on its left; `center` and `size` describe the opening at the top."""
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    P = _point_image(frame)
    up = np.nan_to_num(P[..., 2], nan=-1e3) + PELVIS_Z > BOX_MIN_HEIGHT
    card_mask = up & (hue >= 8) & (hue <= 28) & (sat > 50) & (sat < 200) & (val > 90)
    card = P[card_mask].astype(np.float64)
    if len(card) < 500:
        return []
    white = ((sat < 60) & (val > 170)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    h, w = white.shape
    cam_xy = frame.T_base_cam[:2, 3]
    boxes = []
    for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if not LABEL_AREA[0] * h * w < cv2.contourArea(contour) < LABEL_AREA[1] * h * w:
            continue
        x0, y0, bw, bh = cv2.boundingRect(contour)
        if x0 <= 1 or y0 <= 1 or x0 + bw >= w - 1 or y0 + bh >= h - 1:   # cut off by the picture edge: not readable
            continue
        paper = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(paper, cv2.convexHull(contour), 1)
        around = cv2.dilate(paper, np.ones((21, 21), np.uint8)) - cv2.dilate(paper, np.ones((5, 5), np.uint8))
        ink = (val[paper > 0] < 100).mean()
        if card_mask[around > 0].mean() < 0.3 or not 0.03 < ink < 0.6:   # paper with a dark digit, on cardboard
            continue
        label = P[(paper > 0) & (white > 0) & up].astype(np.float64)
        if len(label) < 100:
            continue
        box = _box_from_label(label, card, cam_xy)
        if box is not None and all(np.linalg.norm(box.center - b.center) > 0.05 for b in boxes):
            boxes.append(box)
    if boxes:                                              # the boxes stand on one table: a side cut off by the
        floor_z = min(b.floor_z for b in boxes)            # picture edge shows a bottom that is too high
        for b in boxes:
            if b.floor_z - floor_z < 0.10:
                b.floor_z = floor_z
    return sorted(boxes, key=lambda b: np.linalg.norm(b.center - cam_xy))


# ---------- try it on a recorded frame ----------

def _corners(center, yaw, size, z):
    c, s = np.cos(yaw), np.sin(yaw)
    along, across = np.array([c, s]), np.array([-s, c])
    return [np.append(center + a * along * size[0] / 2 + b * across * size[1] / 2, z)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _draw(frame, basket, boxes, items):
    img = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    for i, it in enumerate(items):
        colour = {"can": (0, 200, 0), "bag": (0, 200, 255), "caramel": (0, 0, 255)}.get(it.kind, (255, 255, 255))
        contours = cv2.findContours(it.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(img, contours, -1, colour, 2)
        px = frame.pixel(it.center)
        if px:
            cv2.putText(img, str(i), (int(px[0]) - 6, int(px[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(img, str(i), (int(px[0]) - 6, int(px[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    for thing, colour in [(basket, (255, 0, 255))] * (basket is not None) + [(b, (255, 128, 0)) for b in boxes]:
        px = [frame.pixel(p) for p in _corners(thing.center, thing.yaw, thing.size, thing.rim_z)]
        if all(px):
            cv2.polylines(img, [np.int32(px)], True, colour, 2)
    return img


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = np.load(args[0] + "_depth.npz")
    rgb = cv2.cvtColor(cv2.imread(args[0] + "_rgb.png"), cv2.COLOR_BGR2RGB)
    frame = Frame(rgb=rgb, depth=data["depth"], K=data["K"], q=np.zeros(29),
                  T_base_cam=camera_pose(waist_yaw_deg=float(args[1]) if len(args) > 1 else 0.0))
    basket = find_basket(frame)
    boxes = find_boxes(frame)
    items = find_items(frame, basket)
    np.set_printoptions(precision=3, suppress=True)
    if basket:
        print(f"basket: center {basket.center} yaw {np.degrees(basket.yaw):.1f} deg opening {basket.size} "
              f"rim {basket.rim_z + PELVIS_Z:.3f} m bottom {basket.floor_z + PELVIS_Z:.3f} m above the floor")
    for b in boxes:
        print(f"box: center {b.center} yaw {np.degrees(b.yaw):.1f} deg opening {b.size} "
              f"top {b.rim_z + PELVIS_Z:.3f} m bottom {b.floor_z + PELVIS_Z:.3f} m above the floor")
    for i, it in enumerate(items):
        print(f"item {i}: {it.kind} ({it.score:.1f}) center {it.center} top {it.top_z + PELVIS_Z:.3f} m, {len(it.points)} points")
    if "--draw" in sys.argv:
        cv2.imwrite(sys.argv[sys.argv.index("--draw") + 1], _draw(frame, basket, boxes, items))


if __name__ == "__main__":
    main()
