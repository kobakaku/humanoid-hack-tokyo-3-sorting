"""Find the basket, the boxes and the items in one head-camera frame from their shape.

The depth picture is turned into base-frame points (Frame.points) and looked at from above. Colour is used
only as plain thresholds (white label, cardboard, the product colours); there is no learned model here.
Numbers on the labels and the final product of each item are read in perceive_vlm.py.

  find_floor(frame)         -> Floor: where the floor is under the robot and how much it tilts in the base frame
  find_basket(frame)        -> Basket or None
  find_boxes(frame)         -> list of Box (number is None), one per white label that is seen on a box side
  find_items(frame, basket) -> list of Item, highest first

Sizes and heights are measured in every frame. Heights are taken from the floor seen in the same frame, and what
a frame hides (the basket bottom under the pile, a box wall outside the picture) comes from what the same frame or
an earlier measurement showed; a built-in value is used only when nothing has shown it yet.

  python code/real/s6_integration/perceive_geometry.py frames/basket_near [waist yaw, deg] [--draw out.png]
      reads <prefix>_rgb.png and <prefix>_depth.npz (depth [H, W] in metres, K, and T_base_cam if it was saved)
      and prints what was found
"""
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from scene_types import PELVIS_Z, Basket, Box, Frame, Item

# ---- the floor ----
FLOOR_NEAR_PELVIS = 0.15         # the floor is this close to the standing height below the pelvis, or it is not the floor [m]
FLOOR_MIN_SHARE = 0.03           # the floor covers at least this share of the pixels with depth

# ---- the basket ----
BASKET_HEIGHT = (0.30, 1.20)     # the basket stands on something: its points are between these heights above the floor [m]
BASKET_AHEAD = (0.05, 1.00)      # and this far in front of the pelvis [m]
BASKET_SIDE = 0.60               # and within this distance to the left or right [m]
BASKET_LONG = (0.30, 0.75)       # outer long side of a shopping basket [m]
BASKET_SHORT = (0.20, 0.55)      # outer short side [m]
RIM_WIDTH = (0.005, 0.035)       # the rim lip is between these widths; the opening is smaller by it on each side [m]
BASKET_DEPTH = 0.22              # inside depth used until a frame has shown the bottom [m]
BASKET_DEEPEST = 0.35            # no hand basket is deeper than this [m]
WALL_LEAN = 0.20                 # the walls come in by this much per metre below the rim

# ---- the items ----
ITEM_INSET = 0.02                # points closer than this to the opening edge belong to the wall [m]
ITEM_ABOVE_RIM = 0.20            # items do not stick out above the rim more than this [m]
DEPTH_STEP = 0.012               # a depth range this large within 5 pixels separates two items [m]
SMOOTH_JOIN = 0.004              # two parts that meet with less depth difference than this are one surface [m]
MIN_CORE_PX = 120                # smallest patch of one colour that starts an item [pixels]
MIN_ITEM_PX = 300                # smallest item that is reported [pixels]
GROW_STEPS = 30                  # how far a colour patch grows over print and labels [pixels]
FLAT_RMS = 0.003                 # two patches whose points stay this close to one plane are one flat side [m]

# ---- the boxes ----
BOX_MIN_HEIGHT = 0.30            # boxes stand on a table: ignore white and brown things below this height above the floor [m]
LABEL_AREA = (0.002, 0.20)       # a label covers this share of the picture
BOX_RIM_BAND = 0.10              # the walls are looked for in this band below the top of the box [m]
BOX_HALF_SEARCH = 0.45           # side walls are looked for this far to each side of the label [m]
BOX_MAX_DEPTH = 0.60             # the back wall is looked for up to this far behind the label [m]
BOX_WALL = 0.005                 # cardboard thickness taken off the opening on each side [m]
BOX_DEPTH_GUESS = 0.24           # opening depth used when no box in view shows its back wall [m]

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


# ---------- the floor ----------

@dataclass
class Floor:
    """The floor as one frame shows it, in the base frame."""
    normal: np.ndarray               # unit normal, pointing up
    offset: float                    # normal . p for a point p on the floor
    count: int = 0                   # pixels it was fitted to; 0: the floor was not in view and the standing height is assumed

    @property
    def z(self):
        """Height of the floor under the pelvis (minus this is how high the pelvis stands)."""
        return float(self.offset / self.normal[2])

    @property
    def tilt(self):
        """Angle between the floor normal and the base z axis [rad]: the lean of the pelvis plus the error of T_base_cam."""
        return float(np.arccos(np.clip(self.normal[2], -1, 1)))

    def height(self, points):
        """Height of base-frame points [..., 3] above the floor."""
        return points @ self.normal - self.offset


def find_floor(frame):
    """The floor in this frame: the lowest level that covers a good share of the picture, fitted as a plane.
    When it is not in view (or what was found is too far from the standing height to be the floor), the floor
    is assumed level at the standing height and `count` is 0."""
    assumed = Floor(np.array([0.0, 0.0, 1.0]), -PELVIS_Z)
    P, _ = frame.points()
    if len(P) < 2000:
        return assumed
    z = P[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(np.percentile(z, 0.5) - 0.04, z.max() + 0.04, 0.02))
    level = np.nonzero(hist[:-1] + hist[1:] >= FLOOR_MIN_SHARE * len(z))[0]
    if not len(level):
        return assumed
    plane = np.array([0.0, 0.0, edges[level[0] + 1]])      # z = a x + b y + c
    for band in (0.04, 0.02, 0.012):
        on = np.abs(z - (P[:, :2] @ plane[:2] + plane[2])) < band
        if on.sum() < 500:
            return assumed
        plane = np.linalg.lstsq(np.c_[P[on, :2], np.ones(on.sum())], z[on], rcond=None)[0]
    n = np.array([-plane[0], -plane[1], 1.0])
    scale = np.linalg.norm(n)
    floor = Floor(n / scale, float(plane[2] / scale), int(on.sum()))
    return floor if abs(floor.z + PELVIS_Z) < FLOOR_NEAR_PELVIS else assumed


def level(frame, floor=None):
    """The same frame with T_base_cam turned so that the floor it shows is level (the floor height is kept).
    For a frame whose camera pose is only roughly known; with a pelvis that really leans this would be wrong."""
    floor = floor or find_floor(frame)
    if not floor.count:
        return frame
    axis = np.cross(floor.normal, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(axis), floor.normal[2]
    if s < 1e-9:
        return frame
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + s * K + (1 - c) * K @ K        # turns the floor normal onto z
    return Frame(rgb=frame.rgb, depth=frame.depth, K=frame.K, T_base_cam=T @ frame.T_base_cam, q=frame.q, stamp=frame.stamp)


# ---------- the basket ----------

def _lip_width(points, center, yaw, outer):
    """Width of the rim lip: how far in from the outline the top of the rim goes on. The top is taken piece by
    piece along the outline, so that a tilted basket and a heap that reaches the rim do not count as rim."""
    lx, ly = _local(points[:, :2], center, yaw)
    to_end, to_side = outer[0] / 2 - np.abs(lx), outer[1] / 2 - np.abs(ly)
    inward = np.minimum(to_end, to_side)
    near = (inward > -0.01) & (inward < 0.06)
    z, lx, ly, inward, end = points[near, 2], lx[near], ly[near], inward[near], (to_end < to_side)[near]
    piece = (np.where(end, np.where(lx > 0, 0, 1), np.where(ly > 0, 2, 3)) * 1000
             + np.floor(np.where(end, ly, lx) / 0.04).astype(int) + 500)       # 4 cm pieces of each of the four sides
    top = np.full(piece.max() + 1, -np.inf)
    np.maximum.at(top, piece, z)
    hist = np.histogram(inward[z > top[piece] - 0.012], bins=np.arange(0, 0.0601, 0.005))[0]
    k = int(np.argmax(hist[:4]))
    drop = np.nonzero(hist[k:] < 0.35 * hist[k])[0]
    return float(np.clip((k + drop[0]) * 0.005 if len(drop) else RIM_WIDTH[1], *RIM_WIDTH))


def _through_opening(points, cam, center, yaw, size, rim_z, inset=0.0):
    """True for the points the camera sees through the basket opening: the line of sight crosses the rim height
    inside the opening. What shows through the wall, or under the basket from the side, is left out."""
    z = points[..., 2]
    t = np.where(z < rim_z, (rim_z - cam[2]) / np.minimum(z - cam[2], -1e-6), 1.0)
    cross = cam[:2] + t[..., None] * (points[..., :2] - cam[:2])
    lx, ly = _local(cross, center, yaw)
    return (np.abs(lx) < size[0] / 2 - inset) & (np.abs(ly) < size[1] / 2 - inset)


def find_basket(frame, previous=None, floor=None):
    """The basket in front of the robot, or None. It is the largest thing of basket size that stands above the
    floor; its outline is the rectangle around its upper part. A basket that stands tilted gets the height of its
    higher side. `previous` is the basket of an earlier look: its depth is kept while the pile hides the bottom."""
    P, _ = frame.points()
    h = (floor or find_floor(frame)).height(P)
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
    inner = size - 2 * _lip_width(best, center, yaw, size)
    # the bottom: the lowest point seen well inside the opening, if any item-free spot shows it
    lx, ly = _local(best[:, :2], center, yaw)
    inside = ((np.abs(lx) < inner[0] / 2 - 0.06) & (np.abs(ly) < inner[1] / 2 - 0.06)
              & _through_opening(best, frame.T_base_cam[:3, 3], center, yaw, inner, rim_z))
    depth = previous.rim_z - previous.floor_z if previous is not None else BASKET_DEPTH
    if inside.sum() > 200:                                 # deeper than known so far: the bottom shows now
        depth = float(np.clip(rim_z - np.percentile(best[inside, 2], 1), depth, BASKET_DEEPEST))
    return Basket(center=center, yaw=yaw, size=inner, rim_z=rim_z, floor_z=rim_z - depth)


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


def _flat(points):
    """True when the points lie on one plane to within FLAT_RMS."""
    return np.linalg.svd(points - points.mean(0), compute_uv=False)[-1] / np.sqrt(len(points)) < FLAT_RMS


def _segments(frame, roi, points):
    """Split the pixels of `roi` into items: patches of one colour bounded by depth jumps, grown over print and
    white labels, then joined again where two patches meet on one smooth surface. `points` is the base-frame
    point of each pixel. Returns a label picture."""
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
        if small < 0.35 * big or _flat(np.concatenate([points[lab == i][::7], points[lab == j][::7]])):
            _join(i, j, parent)                            # a lid on a can, a logo on a bag, two prints on one flat side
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


def _apply_hints(lab, hints):
    """Join the patches that lie inside one outlined item. A patch goes to the smallest outline that holds most
    of it. Returns the label picture and the kind of each joined label."""
    area = np.bincount(lab.ravel())
    owner = {}
    for h, (_, (u0, v0, u1, v1)) in enumerate(hints):
        inside = np.bincount(lab[max(0, int(v0)):int(v1) + 1, max(0, int(u0)):int(u1) + 1].ravel(), minlength=len(area))
        size = (u1 - u0) * (v1 - v0)
        for i in np.nonzero(inside[1:] >= 0.7 * np.maximum(area[1:], 1))[0] + 1:
            if area[i] and (i not in owner or size < owner[i][1]):
                owner[i] = (h, size)
    lab, kinds = lab.copy(), {}
    for h, (kind, _) in enumerate(hints):
        members = [i for i, (o, _) in owner.items() if o == h]
        if members:
            lab[np.isin(lab, members)] = min(members)
            kinds[min(members)] = kind
    return lab, kinds


def find_items(frame, basket, hints=None):
    """The items seen inside the basket, highest first. Each is one patch of the picture; two items that lie flush
    against each other with the same colour come out as one.
    `hints`: items a vision model outlined in the picture, [(kind, (u0, v0, u1, v1)), ...]. The patches inside one
    outline become one item of that kind; where and how high it is still comes from the depth."""
    if basket is None:
        return []
    P = _point_image(frame)
    xy = np.nan_to_num(P[..., :2].reshape(-1, 2), nan=1e3)
    lx, ly = _local(xy, basket.center, basket.yaw)
    z = np.nan_to_num(P[..., 2].ravel(), nan=-1e3)
    inset = ITEM_INSET + WALL_LEAN * np.clip(basket.rim_z - z, 0, None)
    seen_from_above = _through_opening(np.nan_to_num(P, nan=1e3).reshape(-1, 3), frame.T_base_cam[:3, 3],
                                       basket.center, basket.yaw, basket.size, basket.rim_z)
    roi = (seen_from_above & (np.abs(lx) < basket.size[0] / 2 - inset) & (np.abs(ly) < basket.size[1] / 2 - inset)
           & (z > basket.floor_z - 0.02) & (z < basket.rim_z + ITEM_ABOVE_RIM)).reshape(frame.depth.shape)
    lab, hinted = _apply_hints(_segments(frame, roi, P), hints or [])
    items = []
    for i in np.unique(lab)[1:]:
        mask = lab == i
        if mask.sum() < MIN_ITEM_PX:
            continue
        pts = P[mask].astype(np.float64)
        kind, score = (hinted[i], 0.8) if i in hinted else _guess_kind(frame.rgb, mask, pts)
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
        if hist[i] >= max(8, 0.08 * hist.max()) and hist[i] >= left and hist[i] > right:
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
    # the depth is None when the back wall is hidden: find_boxes fills it in from the boxes that show theirs
    return dict(front=c[:2] + along * (left + right) / 2, n_in=n_in, along=along, width=right - left,
                depth=backs[0][0] if backs else None, rim_z=rim_z, floor_z=floor_z)


def find_boxes(frame, floor=None):
    """The boxes whose label is in view, nearest first. `yaw` is the direction along the side with the label,
    with the box on its left; `center` and `size` describe the opening at the top. A box whose back wall is
    hidden gets the depth of the boxes beside it."""
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    P = _point_image(frame)
    up = np.nan_to_num((floor or find_floor(frame)).height(P), nan=-1e3) > BOX_MIN_HEIGHT
    card_mask = up & (hue >= 8) & (hue <= 28) & (sat > 50) & (sat < 200) & (val > 90)
    card = P[card_mask].astype(np.float64)
    if len(card) < 500:
        return []
    white = ((sat < 60) & (val > 170)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    h, w = white.shape
    cam_xy = frame.T_base_cam[:2, 3]
    seen = []
    for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if not LABEL_AREA[0] * h * w < cv2.contourArea(contour) < LABEL_AREA[1] * h * w:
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
        found = _box_from_label(label, card, cam_xy)
        if found is not None and all(np.linalg.norm(found["front"] - f["front"]) > 0.05 for f in seen):
            seen.append(found)
    depths = [f["depth"] for f in seen if f["depth"] is not None]
    boxes = []
    for f in seen:
        depth = f["depth"] if f["depth"] is not None else float(np.median(depths)) if depths else BOX_DEPTH_GUESS
        boxes.append(Box(number=None, center=f["front"] + f["n_in"] * depth / 2,
                         yaw=float(np.arctan2(f["along"][1], f["along"][0])),
                         size=np.array([f["width"], depth]) - 2 * BOX_WALL, rim_z=f["rim_z"], floor_z=f["floor_z"]))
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
    pose = data["T_base_cam"] if "T_base_cam" in data else camera_pose(waist_yaw_deg=float(args[1]) if len(args) > 1 else 0.0)
    frame = Frame(rgb=rgb, depth=data["depth"], K=data["K"], T_base_cam=pose, q=data["q"] if "q" in data else np.zeros(29))
    floor = find_floor(frame)
    basket = find_basket(frame, floor=floor)
    boxes = find_boxes(frame, floor=floor)
    items = find_items(frame, basket)
    np.set_printoptions(precision=3, suppress=True)
    above = lambda xy, z: floor.height(np.append(xy, z))   # height above the floor that this frame shows
    print(f"floor: {-floor.z:.3f} m below the pelvis, tilt {np.degrees(floor.tilt):.1f} deg, "
          + (f"{floor.count} pixels" if floor.count else "not in view: standing height assumed"))
    if basket:
        print(f"basket: center {basket.center} yaw {np.degrees(basket.yaw):.1f} deg opening {basket.size} "
              f"rim {above(basket.center, basket.rim_z):.3f} m bottom {above(basket.center, basket.floor_z):.3f} m above the floor")
    for b in boxes:
        print(f"box: center {b.center} yaw {np.degrees(b.yaw):.1f} deg opening {b.size} "
              f"top {above(b.center, b.rim_z):.3f} m bottom {above(b.center, b.floor_z):.3f} m above the floor")
    for i, it in enumerate(items):
        print(f"item {i}: {it.kind} ({it.score:.1f}) center {it.center} top {above(it.center[:2], it.top_z):.3f} m, {len(it.points)} points")
    if "--draw" in sys.argv:
        cv2.imwrite(sys.argv[sys.argv.index("--draw") + 1], _draw(frame, basket, boxes, items))


if __name__ == "__main__":
    main()
