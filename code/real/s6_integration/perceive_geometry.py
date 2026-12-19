"""Find the basket, the boxes and the items in one head-camera frame from their shape.

The depth picture is turned into base-frame points (Frame.points) and looked at from above. Colour is used
only as plain thresholds (white label, cardboard, the product colours); there is no learned model here.
Numbers on the labels and the final product of each item are read in perceive_vlm.py.

  find_floor(frame)         -> Floor: where the floor is under the robot and how much it tilts in the base frame
  find_basket(frame)        -> Basket or None
  find_boxes(frame)         -> list of Box, one per marker (number = marker ID) or white label (number is None) seen on a box
  find_items(frame, basket) -> list of Item, highest first
  shape_known(frame, item, items) -> whether that item's outline and depth are good enough to grasp by
  number_in_row(boxes)      -> fills in the number of a box whose label was not read, when only one number is left
  expect_box(boxes, number) -> where a box that was not seen should stand, when the boxes stand in number order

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
BASKET_OPENING = (0.470, 0.328)  # inner opening of the shopping basket of the event [m]
BASKET_LONG = (0.15, 0.75)       # long side of what the items come in: a small carton up to a shopping basket [m]
BASKET_SHORT = (0.10, 0.55)      # short side [m]
WALL_UPRIGHT = 0.30              # a surface whose normal has less than this along z is a standing wall
WALL_MIN_PX = 80                 # a wall is seen on at least this many pixels
RIM_COLOUR = 12                  # points this close to the rim's colour (Lab a, b) belong to the container
RIM_CLEAR = 0.05                 # outside a rim, this far, there is nothing at its height [m]
RIM_FIT_BAND = 0.03              # points this close to a height are tried as the rim at that height [m]
RIM_TRIES = 6                    # this many of the best places are looked at closely
RIM_COVERED = 0.60               # a container of known size is found when this share of its rim in view has points
RIM_SURE = 0.76                  # with this share it is the shopping basket, whatever else it looks like
JUMP = 0.05                      # a container further than this from where it was last seen is doubted [m]
DOUBTED_LOOKS = 2                # after this many doubted looks in a row the new place is believed
FLAP_AREA = 0.01                 # this much cardboard seen from above around an opening is a flap [m2]
CARTON_PX = 35000                # a carton with open flaps shows at least this much cardboard [pixels]
WALL_MEET = 0.04                 # two walls whose ends are this close meet in a corner [m]
RIM_WIDTH = (0.005, 0.035)       # the rim lip is between these widths; the opening is smaller by it on each side [m]
BASKET_DEPTH = 0.23              # inside depth used until a frame has shown the bottom [m] (measured on the real basket)
BASKET_DEEPEST = 0.35            # no hand basket is deeper than this [m]
WALL_LEAN = 0.20                 # the walls come in by this much per metre below the rim

# ---- the items ----
ITEM_INSET = 0.02                # points closer than this to the opening edge belong to the wall [m]
ITEM_ABOVE_RIM = 0.20            # items do not stick out above the rim more than this [m]
DEPTH_STEP = 0.012               # a depth range this large within 5 pixels separates two items [m]
SMOOTH_JOIN = 0.004              # two parts that meet with less depth difference than this are one surface [m]
BOX_FACE_FLAT = 0.004            # a face of a caramel box is this flat as the camera sees it [m]
BOX_FACES = (((0.065, 0.11), (0.035, 0.06)), ((0.065, 0.11), (0.016, 0.032)), ((0.035, 0.06), (0.016, 0.032)))   # its faces seen whole or nearly, with the depth's spill [m]
BOX_FACE_STEP = 0.8              # and at least this share of its outline is a step of 1 cm or more
BOX_FACE_RMS = 0.003             # and its points lie this close to one plane (the depth's own noise at 0.5 m is 1 to 2 mm) [m]
CARAMEL_FLAT = 0.004             # the top of a caramel box is this flat as the camera sees it [m]
PRINTED_VAL = 235                # printed card (the caramel box) is brighter than this; no cardboard is
JOIN_SHARE = 0.25                # two patches of one colour are one item when they share this much of the smaller one's border
MIN_CORE_PX = 120                # smallest patch of one colour that starts an item [pixels]
MIN_ITEM_PX = 300                # smallest item that is reported [pixels]
GROW_STEPS = 30                  # how far a colour patch grows over print and labels [pixels]
FILL_STEP = 0.006                # an item goes on to the next pixel while the depth changes less than this [m]
FILL_PX = 40                     # and at most this far from its patch [pixels]
OVERHANG = 0.08                  # an item that leans over the rim is followed this far outside the opening [m]
FLAT_RMS = 0.003                 # two patches whose points stay this close to one plane are one flat side [m]

KNOWN_PX = 2000                  # shape_known: an item seen on fewer pixels is taken for a piece [pixels]
KNOWN_DEPTH = 0.80               # shape_known: at least this share of the item has depth
KNOWN_OUTLINE = 0.80             # shape_known: at least this share of its border is a real edge

# ---- the boxes ----
BOX_NUMBERS = range(1, 7)         # marker numbers that are boxes
BOX_MIN_HEIGHT = 0.30            # boxes stand on a table: ignore white and brown things below this height above the floor [m]
LABEL_AREA = (0.002, 0.20)       # a label covers this share of the picture
BOX_RIM_BAND = 0.10              # the walls are looked for in this band below the top of the box [m]
BOX_HALF_SEARCH = 0.45           # side walls are looked for this far to each side of the label [m]
BOX_MAX_DEPTH = 0.60             # the back wall is looked for up to this far behind the label [m]
BOX_WALL = 0.005                 # cardboard thickness taken off the opening on each side [m]
BOX_WALL_PX = 20                 # a wall line seen from above holds at least this many points per 5 mm
                                 # (a partition seen edge-on is far weaker than a side seen broadside)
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


def white_balance(frame, floor=None):
    """The same frame with the colour cast of the light (or of the camera's own balance) taken out, using the grey
    floor it shows. The colour thresholds in this module and the product colours hold only after this.
    Returns the frame unchanged when the floor is not in view or too dark or bright to tell."""
    floor = floor or find_floor(frame)
    if not floor.count:
        return frame
    P, vu = frame.points()
    on = np.abs(floor.height(P)) < 0.02
    if on.sum() < 500:
        return frame
    grey = np.median(frame.rgb[vu[on, 0], vu[on, 1]], 0).astype(float)
    if grey.min() < 25 or grey.max() > 235:
        return frame
    table = np.clip(np.arange(256)[:, None] * np.clip(grey[1] / grey, 0.6, 1.7), 0, 255).astype(np.uint8)
    rgb = np.stack([table[frame.rgb[..., c], c] for c in range(3)], -1)
    return Frame(rgb=rgb, depth=frame.depth, K=frame.K, T_base_cam=frame.T_base_cam, q=frame.q, stamp=frame.stamp)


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


def _normals(frame, window=5, step=3):
    """Base-frame point and unit surface normal (turned towards the camera) of every pixel, from the depth
    smoothed over `window` pixels. NaN at holes and where the surface breaks within `step` pixels."""
    d = frame.depth.astype(np.float32)
    ok = (d > 0.1).astype(np.float32)
    share = cv2.blur(ok, (window, window))
    smooth = Frame(rgb=frame.rgb, depth=np.where(share > 0.99, cv2.blur(d * ok, (window, window)) / np.maximum(share, 1e-6), 0),
                   K=frame.K, T_base_cam=frame.T_base_cam, q=frame.q)
    P = _point_image(smooth)
    du, dv = np.full_like(P, np.nan), np.full_like(P, np.nan)
    du[:, step:-step] = P[:, 2 * step:] - P[:, :-2 * step]
    dv[step:-step] = P[2 * step:] - P[:-2 * step]
    n = np.cross(du, dv)
    length = np.linalg.norm(n, axis=2, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = n / length
        n[(np.linalg.norm(du, axis=2) > 0.03) | (np.linalg.norm(dv, axis=2) > 0.03)] = np.nan
        n[((P - frame.T_base_cam[:3, 3]) * n).sum(2) > 0] *= -1
    return P, n


def _walls(along, across, z, facing):
    """Standing planes among points whose normal is along one axis: where each plane is on that axis, which way
    it faces (+1 or -1), how far it reaches across (`lo`, `hi`) and in height (`bottom`, `top`), and its points."""
    out = []
    for sign in (1, -1):
        m = facing == sign
        if m.sum() < WALL_MIN_PX:
            continue
        hist, edges = np.histogram(along[m], bins=np.arange(along[m].min() - 0.02, along[m].max() + 0.03, 0.01))
        hist = np.convolve(hist, [1, 2, 1], "same") / 4.0
        for i in range(len(hist)):
            left = hist[i - 1] if i else 0
            right = hist[i + 1] if i + 1 < len(hist) else 0
            if hist[i] < max(WALL_MIN_PX / 2, 0.15 * hist.max()) or hist[i] < left or hist[i] <= right:
                continue
            k = m & (np.abs(along - (edges[i] + 0.005)) < 0.015)
            if k.sum() >= WALL_MIN_PX:
                lo, hi = np.percentile(across[k], [3, 97])
                out.append(dict(at=float(np.median(along[k])), facing=sign, lo=float(lo), hi=float(hi),
                                bottom=float(np.percentile(z[k], 3)), top=float(np.percentile(z[k], 97)),
                                n=int(k.sum()), across=across[k], z=z[k]))
    return out


def _side(walls, guess, outward, lo, hi, top, confirmed=False):
    """Refine one side of the opening: the wall on this side, seen from inside or outside, that runs between `lo`
    and `hi` up to about `top`. `guess` is where the walls across it end; the real wall is there or further out
    (a wall is not seen where the one in front of it hides it). With `confirmed`, returns (side, whether a wall
    was found there); a side that no wall confirms is only as far as the walls across it were seen to reach."""
    best, found = guess, False
    for w in walls:
        part = (w["across"] > lo) & (w["across"] < hi) & (w["z"] < top + 0.03) & (w["z"] > top - 0.25)
        if part.sum() < WALL_MIN_PX or np.ptp(w["across"][part]) < 0.6 * (hi - lo):
            continue
        if (w["at"] - guess) * outward > -0.03:
            found = True
            if (w["at"] - best) * outward > 0:
                best = w["at"]
    return (best, found) if confirmed else best


def _flap_reach(along, across, z, sides, top):
    """How far the cardboard just outside two opposite sides reaches along them, (lo, hi), or None. A flap is as
    wide as the side it hangs on, so it shows where a side ends that the items hide. Of two flaps the narrower
    counts: what makes one look wider is a neighbouring flap, and an opening taken too wide lets the hand hit a wall."""
    reach = []
    for side, outward in zip(sides, (-1, 1)):
        off = (across - side) * outward
        m = (off > 0.005) & (off < 0.05) & (z > top - 0.05) & (z < top + 0.15)
        if m.sum() > 300:
            reach.append(np.percentile(along[m], [1, 99]))
    return (max(r[0] for r in reach), min(r[1] for r in reach)) if reach else None


def _hidden_side(guess, outward, along, across, z, sides, top):
    """Where a side of the opening is that the items hide. `guess` is how far the walls next to it were seen to
    reach, so it is there or further out: as far as the flaps of the two neighbouring sides go, but not past the
    point where the flap of this side itself begins."""
    reach = _flap_reach(along, across, z, sides, top)
    if reach is None:
        return guess
    end = reach[1] if outward == 1 else reach[0]
    own = ((across > sides[0] + 0.03) & (across < sides[1] - 0.03) & (z > top - 0.03) & (z < top + 0.15)
           & ((along - guess) * outward > 0))
    if own.sum() > 200:
        begin = np.percentile(along[own] * outward, 2) * outward
        end = min(end, begin) if outward == 1 else max(end, begin)
    return max(guess, end) if outward == 1 else min(guess, end)


def _opening_from_walls(frame, floor):
    """The opening of a box from the inside faces of its walls: two standing planes that face inwards and meet in
    a corner give two sides, the far ends of those planes (or a wall found there) give the other two. This works
    with flaps hanging, lying or standing around the opening, and with an arm over part of the box.
    Returns (centre, yaw, [long, short], rim_z, clear_z) or None. `clear_z` is the top of the highest standing flap."""
    P, n = _normals(frame)
    h = floor.height(np.nan_to_num(P, nan=-9.0))
    m = (np.isfinite(n[..., 0]) & (h > BASKET_HEIGHT[0]) & (h < BASKET_HEIGHT[1]) & (P[..., 0] > BASKET_AHEAD[0])
         & (P[..., 0] < BASKET_AHEAD[1]) & (np.abs(P[..., 1]) < BASKET_SIDE) & (np.abs(n[..., 2]) < WALL_UPRIGHT))
    if m.sum() < 4 * WALL_MIN_PX:
        return None
    p, n = P[m].astype(np.float64), n[m].astype(np.float64)
    az = np.arctan2(n[:, 1], n[:, 0])
    turn = np.arctan2(np.sin(4 * az).sum(), np.cos(4 * az).sum()) / 4      # the walls stand square to each other
    u, v = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
    a, b, nu, nv = p[:, :2] @ u, p[:, :2] @ v, n[:, :2] @ u, n[:, :2] @ v
    mu, mv = np.abs(nu) > 0.8, np.abs(nv) > 0.8
    Wu = _walls(a[mu], b[mu], p[mu, 2], np.sign(nu[mu]))
    Wv = _walls(b[mv], a[mv], p[mv, 2], np.sign(nv[mv]))
    best = None
    for wu in Wu:
        for wv in Wv:
            if min(wu["top"], wv["top"]) - max(wu["bottom"], wv["bottom"]) < 0.03:      # not at one height: not one box
                continue
            for end_a, face_a in ((wv["lo"], 1), (wv["hi"], -1)):
                for end_b, face_b in ((wu["lo"], 1), (wu["hi"], -1)):
                    if (abs(wu["at"] - end_a) > WALL_MEET or abs(wv["at"] - end_b) > WALL_MEET
                            or wu["facing"] != face_a or wv["facing"] != face_b):
                        continue
                    if best is None or wu["n"] + wv["n"] > best[0]:
                        best = (wu["n"] + wv["n"], wu, wv, face_a, face_b)
    product = cv2.dilate((_colour_classes(frame.rgb) > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    card = np.isfinite(P[..., 0]) & _cardboard(frame.rgb) & ~product & (h > BASKET_HEIGHT[0]) & (h < BASKET_HEIGHT[1])
    ca, cb, cz = P[card][:, :2] @ u, P[card][:, :2] @ v, P[card][:, 2]
    if best is not None:
        _, wu, wv, face_a, face_b = best
        top = min(wu["top"], wv["top"])
        # the far ends: the longest reach of the walls on this axis that belong to the box, or a wall found there
        reach_b = [w for w in Wu if abs(w["at"] - wu["at"]) < 0.05] + [wu]
        reach_a = [w for w in Wv if abs(w["at"] - wv["at"]) < 0.05] + [wv]
        a0, a1 = (wu["at"], max(w["hi"] for w in reach_a)) if face_a == 1 else (min(w["lo"] for w in reach_a), wu["at"])
        b0, b1 = (wv["at"], max(w["hi"] for w in reach_b)) if face_b == 1 else (min(w["lo"] for w in reach_b), wv["at"])
        a_end, a_seen = _side(Wu, a1 if face_a == 1 else a0, face_a, b0, b1, top, confirmed=True)
        b_end, b_seen = _side(Wv, b1 if face_b == 1 else b0, face_b, a0, a1, top, confirmed=True)
        if not a_seen:                                     # hidden: take the end of the flaps on the other two sides
            a_end = _hidden_side(a_end, face_a, ca, cb, cz, (b0, b1), top)
        a0, a1 = (a0, a_end) if face_a == 1 else (a_end, a1)
        if not b_seen:
            b_end = _hidden_side(b_end, face_b, cb, ca, cz, (a0, a1), top)
        b0, b1 = (b0, b_end) if face_b == 1 else (b_end, b1)
    else:
        # no corner in view (items leaning on the walls hide them): two walls that face each other give two
        # sides, and how far they reach (or a wall found at their ends) the other two
        pairs = []
        for same, other, swap in ((Wu, Wv, False), (Wv, Wu, True)):
            for w0 in same:
                for w1 in same:
                    gap = w1["at"] - w0["at"]
                    if (w0["facing"] != 1 or w1["facing"] != -1 or not BASKET_SHORT[0] < gap < BASKET_LONG[1]
                            or min(w0["top"], w1["top"]) - max(w0["bottom"], w1["bottom"]) < 0.03
                            or min(w0["hi"], w1["hi"]) - max(w0["lo"], w1["lo"]) < 0.02):
                        continue
                    pairs.append((w0["n"] + w1["n"], w0, w1, other, swap))
        if not pairs:
            return None
        _, w0, w1, other, swap = max(pairs, key=lambda t: t[0])
        top = min(w0["top"], w1["top"])
        lo, near = _side(other, min(w0["lo"], w1["lo"]), -1, w0["at"], w1["at"], top, confirmed=True)
        hi, far = _side(other, max(w0["hi"], w1["hi"]), 1, w0["at"], w1["at"], top, confirmed=True)
        # an end that only the reach of the walls gives can be short by what hides it: the flaps of a carton tell
        # where it is, and without flaps the outline is measured instead
        along, across = (cb, ca) if not swap else (ca, cb)
        for outward, seen in ((-1, near), (1, far)):
            if seen:
                continue
            if card.sum() < CARTON_PX or _flap_reach(along, across, cz, (w0["at"], w1["at"]), top) is None:
                return None
            end = _hidden_side(lo if outward == -1 else hi, outward, along, across, cz, (w0["at"], w1["at"]), top)
            lo, hi = (end, hi) if outward == -1 else (lo, end)
        (a0, a1), (b0, b1) = ((w0["at"], w1["at"]), (lo, hi)) if not swap else ((lo, hi), (w0["at"], w1["at"]))
    size = np.array([a1 - a0, b1 - b0])
    if not (BASKET_SHORT[0] < size.min() < BASKET_SHORT[1] and BASKET_LONG[0] < size.max() < BASKET_LONG[1]):
        return None
    # standing flaps go on above a wall: the highest plane that stands on one of the four sides
    # (followed upwards from the rim without a gap, so that an arm held over the box is not taken for a flap)
    clear = top
    for walls, sides, lo, hi in ((Wu, (a0, a1), b0, b1), (Wv, (b0, b1), a0, a1)):
        for w in walls:
            if min(abs(w["at"] - s) for s in sides) > 0.05:
                continue
            z = np.sort(w["z"][(w["across"] > lo - 0.02) & (w["across"] < hi + 0.02) & (w["z"] > top - 0.03)])
            if len(z) >= WALL_MIN_PX:
                gap = np.nonzero(np.diff(z) > 0.03)[0]
                clear = max(clear, float(z[gap[0]] if len(gap) else z[-1]))
    yaw = turn if size[0] >= size[1] else turn + np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    return u * (a0 + a1) / 2 + v * (b0 + b1) / 2, float(yaw), np.sort(size)[::-1], float(top), float(clear)


def _opening_from_outline(P, colour):
    """The opening of a basket from its outline seen from above: the largest thing of basket size, the rectangle
    around its upper part, less the rim lip. `colour` is the Lab colour of each point. What stands against the
    basket at rim height (a chair back, a person, an arm) joins its outline seen from above, so only the upper
    part that has the colour of the rim counts. Returns (centre, yaw, [long, short], rim_z) or None."""
    group, area = _blobs(P[:, :2])
    best = None
    for k in np.argsort(area[1:])[::-1] + 1:
        if area[k] < 0.5 * BASKET_LONG[0] * BASKET_SHORT[0]:
            break
        _, _, size = _rect(P[group == k, :2])
        if BASKET_LONG[0] < size[0] < BASKET_LONG[1] and BASKET_SHORT[0] < size[1] < BASKET_SHORT[1]:
            best = group == k
            break
    if best is None:
        return None
    best, colour = P[best], colour[best]
    center, yaw, size = _rect(best[:, :2])
    for _ in range(2):
        # the rim is the highest part of the outer ring, and the colour most of that ring has
        lx, ly = _local(best[:, :2], center, yaw)
        ring = np.minimum(size[0] / 2 - np.abs(lx), size[1] / 2 - np.abs(ly)) < 0.03
        rim_z = float(np.percentile(best[ring, 2], 90))
        ring &= np.abs(best[:, 2] - rim_z) < 0.04
        if ring.sum() < 200:
            return None
        off = colour - np.median(colour[ring], 0)
        same = (np.hypot(off[:, 1], off[:, 2]) < RIM_COLOUR) & (np.abs(off[:, 0]) < 5 * RIM_COLOUR)
        # the walls lean out towards the top, so the outline of the upper part is the outline of the rim
        upper = best[(best[:, 2] > rim_z - 0.06) & same]
        if len(upper) < 200:
            return None
        group, area = _blobs(upper[:, :2])
        center, yaw, size = _rect(upper[group == 1 + int(np.argmax(area[1:])), :2])
    return center, yaw, size - 2 * _lip_width(best[same], center, yaw, size), rim_z


def _has_flaps(frame, center, yaw, size, rim_z):
    """True when cardboard lies spread out around an opening: 6 to 12 cm outside its sides, about rim height."""
    P = _point_image(frame)
    card = np.isfinite(P[..., 0]) & _cardboard(frame.rgb)
    p = P[card]
    lx, ly = _local(p[:, :2], center, yaw)
    out = np.maximum(np.abs(lx) - size[0] / 2, np.abs(ly) - size[1] / 2)
    m = (out > 0.06) & (out < 0.12) & (p[:, 2] > rim_z - 0.08) & (p[:, 2] < rim_z + 0.15)
    return bool(m.any()) and len(np.unique(np.floor(p[m, :2] / RES).astype(int), axis=0)) * RES * RES > FLAP_AREA


def _rim_share(points, center, yaw, inner, rim_z):
    """Share of the border of an opening, in 4 cm pieces, that has something at rim height."""
    lx, ly = _local(points[:, :2], center, yaw)
    hl, hs = inner[0] / 2, inner[1] / 2
    near = (np.abs(np.maximum(np.abs(lx) - hl, np.abs(ly) - hs)) < 0.04) & (np.abs(points[:, 2] - rim_z) < 0.035)
    lx, ly = lx[near], ly[near]
    end = np.abs(lx) - hl > np.abs(ly) - hs
    piece = np.where(end, np.where(lx > 0, 0, 1), np.where(ly > 0, 2, 3)) * 100 + np.floor(np.where(end, ly + hs, lx + hl) / 0.04).astype(int)
    along = np.where(end, np.abs(ly) < hs, np.abs(lx) < hl)
    pieces, count = np.unique(piece[along], return_counts=True)
    total = 2 * (np.ceil(inner[0] / 0.04) + np.ceil(inner[1] / 0.04))
    return float((count >= 5).sum() / total)


def _rim_template(inner, turn, res):
    """Cells of the rim of an opening of this size, seen from above and turned by `turn`: the band from its inner
    edge to RIM_WIDTH[1] outside it counts for, and the band beyond that against: around a rim there is nothing
    at its height, while a heap or a table top goes on. Returns the picture (float32) and the cell of the centre."""
    half = int(np.ceil((np.hypot(*inner) / 2 + RIM_WIDTH[1] + RIM_CLEAR + res) / res))
    i, j = np.mgrid[-half:half + 1, -half:half + 1] * res
    c, s = np.cos(turn), np.sin(turn)
    out = np.maximum(np.abs(i * c + j * s) - inner[0] / 2, np.abs(j * c - i * s) - inner[1] / 2)
    rim, beyond = (out > -res / 2) & (out < RIM_WIDTH[1]), (out > RIM_WIDTH[1] + 0.01) & (out < RIM_WIDTH[1] + RIM_CLEAR)
    return rim.astype(np.float32) - beyond.astype(np.float32), half


def _rim_scores(P, lo, inner, res, z0, turns):
    """For each turn, the best place of the rim template over the points near height z0: [(score, turn, centre)]."""
    band = P[np.abs(P[:, 2] - z0) < RIM_FIT_BAND, :2]
    if len(band) < 300:
        return []
    ij = np.floor((band - lo) / res).astype(int)
    grid = np.zeros(ij.max(0) + 1, np.float32)
    grid[ij[:, 0], ij[:, 1]] = 1
    out = []
    for turn in turns:
        tpl, half = _rim_template(inner, turn, res)
        wide = cv2.copyMakeBorder(grid, half, half, half, half, cv2.BORDER_CONSTANT, value=0)
        _, top, _, (j, i) = cv2.minMaxLoc(cv2.matchTemplate(wide, tpl, cv2.TM_CCORR))   # (i, j): cell of the template's centre
        out.append((top * res * res, turn, lo + (np.array([i, j]) + 0.5) * res))
    return out


def _rim_cover(P, colour, inner, frame, z0, turn, center):
    """Settle a placed rim on the points and say how well they bear it out:
    (samples of the rim covered, share of those in view, share in view, sides borne out, centre, rim_z)."""
    u, v = np.array([np.cos(turn), np.sin(turn)]), np.array([-np.sin(turn), np.cos(turn)])
    pick = np.abs(P[:, 2] - z0) < RIM_FIT_BAND + 0.01
    band, tint = P[pick], colour[pick]
    a, b = (band[:, :2] - center) @ u, (band[:, :2] - center) @ v
    out = np.maximum(np.abs(a) - inner[0] / 2, np.abs(b) - inner[1] / 2)
    on = (out > -0.005) & (out < RIM_WIDTH[1])
    if on.sum() < 200:
        return None
    # a rim has one colour: a chair back or a bag that lies along one side does not stand in for that side
    off = tint - np.median(tint[on], 0)
    band = band[(np.hypot(off[:, 1], off[:, 2]) < RIM_COLOUR) & (np.abs(off[:, 0]) < 5 * RIM_COLOUR)]
    # the rim may be narrower than the band it was looked for in, which leaves the place loose by the difference:
    # centre it between the outer edges of two opposite sides, or put it by one side and the lip of the other pair
    for _ in range(2):
        a, b = (band[:, :2] - center) @ u, (band[:, :2] - center) @ v
        out = np.maximum(np.abs(a) - inner[0] / 2, np.abs(b) - inner[1] / 2)
        on = (out > -0.01) & (out < RIM_WIDTH[1] + 0.01)
        edges = []
        for along, across, half, reach in ((a, b, inner[0] / 2, inner[1] / 2), (b, a, inner[1] / 2, inner[0] / 2)):
            side = on & (np.abs(across) < reach - 0.03) & (np.abs(along) > half - 0.02)
            hi, low = along[side & (along > 0)], along[side & (along < 0)]
            edges.append((np.percentile(hi, 97) if len(hi) > 60 else None, np.percentile(low, 3) if len(low) > 60 else None, half))
        lips = [(hi - low) / 2 - half for hi, low, half in edges if hi is not None and low is not None]
        lip = float(np.clip(np.median(lips), 0.0, RIM_WIDTH[1])) if lips else 0.01
        shift = [0.0 if hi is None and low is None else (hi + low) / 2 if None not in (hi, low) else
                 hi - half - lip if hi is not None else low + half + lip for hi, low, half in edges]
        center = center + np.clip(shift[0], -RIM_WIDTH[1], RIM_WIDTH[1]) * u + np.clip(shift[1], -RIM_WIDTH[1], RIM_WIDTH[1]) * v
    # walk along the inner edge: which centimetres of the rim that the camera can see have points on them
    a, b = (band[:, :2] - center) @ u, (band[:, :2] - center) @ v
    out = np.maximum(np.abs(a) - inner[0] / 2, np.abs(b) - inner[1] / 2)
    on = (out > -0.005) & (out < RIM_WIDTH[1])
    if on.sum() < 200:
        return None
    side = np.where(np.abs(a) - inner[0] / 2 > np.abs(b) - inner[1] / 2, np.where(a > 0, 0, 1), np.where(b > 0, 2, 3))
    along = np.where(side < 2, b, a)
    h, w = frame.depth.shape
    seen = covered = total = sides = 0
    for k, (length, fixed) in enumerate(((inner[1], inner[0] / 2), (inner[1], -inner[0] / 2), (inner[0], inner[1] / 2), (inner[0], -inner[1] / 2))):
        cells = set(np.unique(np.floor(along[on & (side == k)] / 0.01).astype(int)).tolist())
        side_seen = side_covered = 0
        for t in np.arange(-length / 2 + 0.005, length / 2, 0.01):
            px = frame.pixel(np.append(center + (fixed * u + t * v if k < 2 else t * u + fixed * v), z0))
            total += 1
            if px is not None and 4 <= px[0] < w - 4 and 4 <= px[1] < h - 4:
                side_seen += 1
                side_covered += int(np.floor(t / 0.01)) in cells
        seen, covered = seen + side_seen, covered + side_covered
        sides += side_seen >= 10 and side_covered >= 0.5 * side_seen
    if seen < 20:
        return None
    return covered, covered / seen, seen / total, sides, center, float(np.percentile(band[on, 2], 90))


def _place_opening(P, colour, inner, frame):
    """Where an opening of known size is: the place, turn and height at which its rim lies on the points.
    `colour` is the Lab colour of each point. Only the rim counts, and nothing just outside it, so a chair back or a person at the same height, a heap that
    reaches the rim and a side that is out of the picture do not move it. Of the places where most points fall
    under the rim, the one whose rim is borne out over the greatest length is taken.
    Returns (centre, yaw, rim_z, share of the rim in view that is covered, share of the rim in view, sides borne
    out), or None."""
    inner = np.asarray(inner, float)
    lo = P[:, :2].min(0) - 0.02
    turns = np.radians(np.arange(0.0, 180.0, 4.0))
    coarse = [(score, z0, turn, at) for z0 in np.arange(np.percentile(P[:, 2], 40), np.percentile(P[:, 2], 99.5) + 0.01, 0.02)
              for score, turn, at in _rim_scores(P, lo, inner, 0.01, z0, turns)]
    best = None
    taken = []
    for score, z0, turn, at in sorted(coarse, key=lambda c: -c[0]):
        if any(abs(z0 - z1) < 0.03 and abs(np.sin(turn - t1)) < 0.15 and np.linalg.norm(at - a1) < 0.05 for z1, t1, a1 in taken):
            continue                                       # the same place again, one step of height or turn away
        taken.append((z0, turn, at))
        near = P[(np.abs(P[:, 0] - at[0]) < 0.6) & (np.abs(P[:, 1] - at[1]) < 0.6)]
        fine = max(_rim_scores(near, lo, inner, 0.005, z0, turn + np.radians(np.arange(-3.0, 3.1, 1.5))), default=None, key=lambda c: c[0])
        if fine is not None and np.linalg.norm(fine[2] - at) < 0.04:
            turn, at = fine[1], fine[2]
        cover = _rim_cover(P, colour, inner, frame, z0, turn, at)
        if cover is not None and (best is None or cover[0] > best[0][0]):
            best = (cover, turn)
        if len(taken) >= RIM_TRIES:
            break
    if best is None:
        return None
    (_, share, in_view, sides, center, rim_z), turn = best
    return center, float((turn + np.pi / 2) % np.pi - np.pi / 2), rim_z, share, in_view, sides


def without_robot(frame, robot, margin=0.02):
    """The same frame with no depth where the robot's own arm is: `robot` = (centres [N, 3], radii [N]), the spheres
    that model the arm in the base frame (motion.spheres). An arm in the picture is otherwise taken for part of
    whatever it is held over."""
    if robot is None:
        return frame
    centres, radii = np.asarray(robot[0], float), np.asarray(robot[1], float)
    P = _point_image(frame)
    own = np.zeros(frame.depth.shape, bool)
    for c, r in zip(centres, radii):
        own |= np.nan_to_num(((P - c) ** 2).sum(2), nan=1e9) < (r + margin) ** 2
    own = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return Frame(rgb=frame.rgb, depth=np.where(own, 0, frame.depth).astype(frame.depth.dtype), K=frame.K,
                 T_base_cam=frame.T_base_cam, q=frame.q, stamp=frame.stamp)


def _cut_sides(frame, center, yaw, size, rim_z, margin=8):
    """Which sides of an opening lie at or beyond the picture edge, so that their place is not seen:
    [low end, high end] of the long axis and [low, high] of the short axis, as booleans."""
    h, w = frame.depth.shape
    c, s = np.cos(yaw), np.sin(yaw)
    axes = (np.array([c, s]) * size[0] / 2, np.array([-s, c]) * size[1] / 2)
    cut = []
    for k in (0, 1):
        for sign in (-1, 1):
            hidden = 0
            for t in (-0.6, 0.0, 0.6):
                px = frame.pixel(np.append(center + sign * axes[k] + t * axes[1 - k], rim_z))
                hidden += px is None or not (margin <= px[0] < w - margin and margin <= px[1] < h - margin)
            cut.append(hidden >= 2)
    return [cut[0:2], cut[2:4]]


def _marker_points(frame):
    """Where the box markers in the picture are: [n, 3] base-frame points of their centres (those with depth)."""
    out = []
    for quad in _markers(frame.rgb).values():
        u, v = np.int32(np.round(quad.mean(0)))
        z = frame.depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
        z = z[np.isfinite(z) & (z > 0)]
        if len(z):
            d = float(np.median(z))
            cam = np.array([(u - frame.K[0, 2]) * d / frame.K[0, 0], (v - frame.K[1, 2]) * d / frame.K[1, 1], d, 1.0])
            out.append((frame.T_base_cam @ cam)[:3])
    return np.array(out).reshape(-1, 3)


def _holds_box_marker(markers, center, yaw, size, around=0.06):
    """True when a box marker is on or inside this opening: boxes carry markers, the basket does not."""
    if not len(markers):
        return False
    lx, ly = _local(markers[:, :2], center, yaw)
    return bool(((np.abs(lx) < size[0] / 2 + around) & (np.abs(ly) < size[1] / 2 + around)).any())


def find_basket(frame, previous=None, floor=None, robot=None, size=None):
    """What the items come in, in front of the robot: a shopping basket or an open carton. None if there is none.
    In this order: the shopping basket of the event, by laying a rim of its known opening (BASKET_OPENING) over the
    points, which holds with a side out of the picture and with a chair, a person or a heap against the rim; a carton
    with its flaps spread out, from the inside faces of its walls; anything else from its outline seen from above.
    `size`: the inner opening [long, short] when the container is known (BASKET_OPENING in the event); then only
    that is looked for, and None is returned when less than RIM_COVERED of its rim in view is found.
    `previous` is the result of an earlier look: its depth is kept while the pile hides the bottom. An outline that
    jumps away from it gives None (look again) until DOUBTED_LOOKS looks in a row said so.
    `robot` (see without_robot) takes the arm out of the picture first. A basket that stands tilted gets the height
    of its higher side. The result also carries
      clear_z   the top of standing flaps: the height to stay above when crossing the sides (else rim_z)
      fit       "walls", "size" or "outline": how it was found, the last being the least sure
      partial   True when a side was out of the picture
    Something that carries the marker of a box is the row of boxes, not the basket: None."""
    floor = floor or find_floor(frame)
    markers_in = _marker_points(frame)
    frame = without_robot(white_balance(frame, floor), robot)
    P, vu = frame.points()
    h = floor.height(P)
    gate = ((h > BASKET_HEIGHT[0]) & (h < BASKET_HEIGHT[1]) & (P[:, 0] > BASKET_AHEAD[0]) & (P[:, 0] < BASKET_AHEAD[1])
            & (np.abs(P[:, 1]) < BASKET_SIDE))
    P, vu = P[gate], vu[gate]
    if len(P) < 500:
        return None
    colour = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2LAB)[vu[:, 0], vu[:, 1]].astype(np.float32)
    known = BASKET_OPENING if size is None else size
    placed = _place_opening(P, colour, known, frame)
    share, sides = (placed[3], placed[5]) if placed is not None else (0.0, 0)
    found = None
    if size is None and (share < RIM_SURE or sides < 3):
        # not clearly the basket: a carton with its flaps spread out? (A basket's lattice walls can look like one, so
        # this is asked second.)
        found = _opening_from_walls(frame, floor)
        if found is not None and not _has_flaps(frame, *found[:4]):
            found = None
        if found is None and _cardboard(frame.rgb)[vu[:, 0], vu[:, 1]].sum() > CARTON_PX:
            return None     # a carton whose walls do not show well enough this time: better no answer than a basket's
    if found is None:
        if share >= RIM_COVERED and sides >= 2:
            center, yaw, rim_z, _, in_view, _ = placed
            depth = previous.rim_z - previous.floor_z if previous is not None else BASKET_DEPTH
            lx, ly = _local(P[:, :2], center, yaw)
            inside = ((np.abs(lx) < known[0] / 2 - 0.06) & (np.abs(ly) < known[1] / 2 - 0.06) & (P[:, 2] < rim_z)
                      & _through_opening(P, frame.T_base_cam[:3, 3], center, yaw, known, rim_z))
            if inside.sum() > 200:
                depth = float(np.clip(rim_z - np.percentile(P[inside, 2], 1), depth, BASKET_DEEPEST))
            if _holds_box_marker(markers_in, center, yaw, known):
                return None
            basket = Basket(center=center, yaw=yaw, size=np.array(known, float), rim_z=rim_z, floor_z=rim_z - depth)
            basket.clear_z, basket.fit, basket.partial, basket.doubted = rim_z, "size", in_view < 0.9, 0
            return basket
        if size is not None:
            return None
    fit = "walls"
    if found is None:
        # the outline of the largest thing of basket size. An arm held over it joins its outline: look again
        # without what is higher, and keep the outline with something at rim height on most of its border
        fit = "outline"
        best = 0.5
        h = floor.height(P)
        for ceiling in (BASKET_HEIGHT[1], 1.1, 1.0, 0.95, 0.9, 0.85):
            low = h < ceiling
            outline = _opening_from_outline(P[low], colour[low]) if low.sum() >= 500 else None
            if outline is None or not (outline[2][1] > BASKET_SHORT[0] and outline[2][0] > BASKET_LONG[0]):
                continue
            share = _rim_share(P[low], *outline)
            if share > best + 0.05:
                found, best = outline + (outline[3],), share
        if found is None:
            return None
    center, yaw, inner, rim_z, clear_z = found
    if _holds_box_marker(markers_in, center, yaw, inner):
        return None
    # the bottom: the lowest point seen through the opening well inside it, if any item-free spot shows it
    lx, ly = _local(P[:, :2], center, yaw)
    inside = ((np.abs(lx) < inner[0] / 2 - 0.06) & (np.abs(ly) < inner[1] / 2 - 0.06) & (P[:, 2] < rim_z)
              & _through_opening(P, frame.T_base_cam[:3, 3], center, yaw, inner, rim_z))
    depth = previous.rim_z - previous.floor_z if previous is not None else BASKET_DEPTH
    if inside.sum() > 200:                                 # deeper than known so far: the bottom shows now
        depth = float(np.clip(rim_z - np.percentile(P[inside, 2], 1), depth, BASKET_DEEPEST))
    # a side at the picture edge is not seen: the side opposite to it and the size measured before place it
    cut = _cut_sides(frame, center, yaw, inner, rim_z)
    partial = any(cut[0]) or any(cut[1])
    if partial and previous is not None:
        turned = abs(np.sin(yaw - previous.yaw)) > 0.5      # long and short axis swapped between the two looks
        c, s = np.cos(yaw), np.sin(yaw)
        axes = (np.array([c, s]), np.array([-s, c]))
        inner, old = np.array(inner, float), np.asarray(previous.size, float)
        for k in (0, 1):
            known = old[1 - k] if turned else old[k]
            if cut[k][0] != cut[k][1] and known > inner[k]:
                shift = (known - inner[k]) / 2 * (-1 if cut[k][0] else 1)     # grow towards the cut side
                center, inner[k] = center + shift * axes[k], known
            elif cut[k][0] and cut[k][1]:
                inner[k] = max(inner[k], known)
        if inner[1] > inner[0]:
            inner, yaw = inner[::-1], (yaw + np.pi) % np.pi - np.pi / 2
    basket = Basket(center=center, yaw=yaw, size=inner, rim_z=rim_z, floor_z=rim_z - depth)
    basket.clear_z, basket.fit, basket.partial, basket.doubted = clear_z, fit, partial, 0
    # a container does not jump between two looks: an answer far from the last one is not given out. The last place
    # is not given out in its stead either: after a walk it is only an estimate, and the hand would go by it.
    if previous is not None and getattr(previous, "doubted", 0) < DOUBTED_LOOKS and (
            np.linalg.norm(basket.center - previous.center) > JUMP or abs(basket.rim_z - previous.rim_z) > JUMP
            or np.abs(np.sort(basket.size) - np.sort(previous.size)).max() > JUMP):
        previous.doubted = getattr(previous, "doubted", 0) + 1
        return None
    return basket


# ---------- the items ----------

def _colour_classes(rgb):
    """Per pixel: 1 yellow (also the orange of the caramel box), 2 green, 3 red, 0 anything else (white print,
    shadow, the basket, cardboard)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cls = np.zeros(hue.shape, np.uint8)
    cls[(hue >= 12) & (hue <= 38) & (sat > 80) & (val > 80)] = 1
    cls[(hue > 38) & (hue <= 95) & (sat > 60) & (val > 40)] = 2
    cls[((hue < 12) | (hue >= 165)) & (sat > 150) & (val > 60)] = 3    # printed red; cardboard in a cold light is paler
    cls[_cardboard(rgb)] = 0
    return cls


def _cardboard(rgb):
    """Pixels with the colour of plain cardboard (the walls of a carton): a dull orange, or a dark one in shadow.
    Printed card (the caramel box) is brighter than any cardboard."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (hue >= 4) & (hue < 20) & (sat > 60) & ((sat < 200) | (val < 150)) & (val < PRINTED_VAL)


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


def _fill(lab, depth, reach, steps=None):
    """Give the pixels of `reach` that belong to no patch (creases, steep sides, print) to the patch they are
    connected to without a jump in depth. Patches do not grow into each other."""
    w = lab.shape[1]
    lab = np.pad(lab, 1).ravel()                           # a closed border, so that steps need no bounds check
    d = np.pad(depth, 1).ravel()
    free = np.pad(reach & (depth > 0.1), 1).ravel() & (lab == 0)
    front = np.nonzero(lab)[0]
    for _ in range(steps or FILL_PX):
        new = []
        for step in (1, -1, w + 2, -w - 2):
            to = front + step if len(front) else front
            inside = (to >= 0) & (to < len(lab))
            src, to = front[inside], to[inside]
            ok = free[to] & (np.abs(d[to] - d[src]) < FILL_STEP)
            lab[to[ok]] = lab[src[ok]]
            free[to[ok]] = False
            new.append(to[ok])
        front = np.concatenate(new)
        if not len(front):
            break
    return lab.reshape(-1, w + 2)[1:-1, 1:-1]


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
        mixed = (kind_of[i] == 1) != (kind_of[j] == 1)     # yellow against green or red: a logo, or a can beside a bag
        if small < (0.12 if mixed else 0.35) * big or _flat(np.concatenate([points[lab == i][::7], points[lab == j][::7]])):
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


def _join_smooth(lab, depth, kinds):
    """Join patches of one product colour that meet along a long border without a step: one bag that its print has
    cut up. `kinds` is the colour class picture."""
    n = int(lab.max()) + 1
    area = np.bincount(lab.ravel(), minlength=n)
    yellow = np.bincount(lab.ravel(), (kinds == 1).ravel(), n) > np.bincount(lab.ravel(), (kinds > 1).ravel(), n)
    pairs, perimeter = {}, np.zeros(n)
    for a, b, da, db in ((lab[:, :-1], lab[:, 1:], depth[:, :-1], depth[:, 1:]), (lab[:-1], lab[1:], depth[:-1], depth[1:])):
        m = a != b
        perimeter += np.bincount(a[m], minlength=n) + np.bincount(b[m], minlength=n)
        m &= (a > 0) & (b > 0)
        lo, hi = np.minimum(a[m], b[m]).astype(int), np.maximum(a[m], b[m]).astype(int)
        for key in np.unique(lo * n + hi):
            pairs.setdefault(int(key), []).append(np.abs(da[m] - db[m])[lo * n + hi == key])
    parent = list(range(n))
    for key, steps in pairs.items():
        i, j = divmod(key, n)
        steps = np.concatenate(steps)
        shared = len(steps) / min(perimeter[i], perimeter[j])
        if yellow[i] == yellow[j] and shared > JOIN_SHARE and np.percentile(steps, 80) < SMOOTH_JOIN and min(area[i], area[j]) > 0:
            _join(i, j, parent)
    for i in range(n):
        j = i
        while parent[j] != j:
            j = parent[j]
        parent[i] = j
    return np.asarray(parent, lab.dtype)[lab]


def _cut_box_faces(lab, points, rgb):
    """Cut the flat faces of caramel boxes out of the patches they were joined to. A face of a box is flat to a
    few millimetres, has the size of one of the box's faces and ends in a step on most of its outline; a bag
    lying next to it is crumpled, larger, or goes on without a step. A face that lies level with what is around
    it is not cut out: a bag taken for a caramel box is worse than a box that is missed. Returns the label picture
    and the labels that are such faces."""
    lab = lab.copy()
    rng = np.random.default_rng(0)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    d = np.nan_to_num(points[..., 2], nan=-9.0).astype(np.float32)          # height of each pixel's point
    k7 = np.ones((7, 7), np.uint8)
    jump = cv2.dilate(d, k7) - cv2.erode(np.where(d > -9.0, d, 9.0).astype(np.float32), k7) > 0.010
    faces = set()
    for i in np.unique(lab)[1:]:
        mask = (lab == i) & np.isfinite(points[..., 2])
        n = int(mask.sum())
        if n < 2 * MIN_ITEM_PX:
            continue
        v, u = np.nonzero(mask)
        p = points[v, u].astype(np.float64)
        free = np.ones(n, bool)
        for _ in range(3):                                 # up to three faces in one patch
            idx = np.nonzero(free)[0]
            if len(idx) < MIN_ITEM_PX:
                break
            best = None
            for _ in range(60):
                a, b, c = p[rng.choice(idx, 3, replace=False)]
                nrm = np.cross(b - a, c - a)
                if np.linalg.norm(nrm) < 1e-6:
                    continue
                nrm /= np.linalg.norm(nrm)
                on = free & (np.abs((p - a) @ nrm) < BOX_FACE_FLAT)
                if best is None or on.sum() > best[0].sum():
                    best = (on, nrm, a)
            if best is None or best[0].sum() < MIN_ITEM_PX // 2:
                break
            on, nrm, a = best
            pic = np.zeros(mask.shape, np.uint8)
            pic[v[on], u[on]] = 1
            pic = cv2.morphologyEx(pic, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            k, cc, stats, _ = cv2.connectedComponentsWithStats(pic)
            if k < 2:
                break
            j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            part = cc == j
            free &= ~part[v, u]
            q = points[part].astype(np.float64)
            e1 = np.cross(nrm, [0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.9 else np.cross(nrm, [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nrm, e1)
            flat = np.stack([(q - a) @ e1, (q - a) @ e2], 1)
            (_, (w, h), _) = cv2.minAreaRect(flat.astype(np.float32))
            long, short = max(w, h), min(w, h)
            fill = len(q) * 1.0 / max(1.0, cv2.contourArea(cv2.convexHull((flat / 0.002).astype(np.float32))))
            rms = float(np.sqrt(np.mean(((q - q.mean(0)) @ nrm) ** 2)))
            bright = np.median(hsv[..., 2][part]) > 200
            fits = any(lo_l <= long <= hi_l and lo_s <= short <= hi_s for (lo_l, hi_l), (lo_s, hi_s) in BOX_FACES)
            # a box is 22 mm thick, so its top face ends in a step on most of its outline; the panels of a bag go
            # on into each other without one
            ring = (cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~part
            stepped = jump[ring].mean() if ring.any() else 0.0
            if fits and rms < BOX_FACE_RMS and bright and stepped >= BOX_FACE_STEP and part.sum() < 0.85 * (lab == i).sum():
                new = int(lab.max()) + 1
                lab[part] = new
                faces.add(new)
    return lab, faces


def _cut_caramels(lab, hints, points):
    """Give each caramel box that the vision model outlined a patch of its own, whatever patches its print and the
    items around it had joined it to. Its top is flat: the plane through the middle of the outline that holds the
    most pixels there says which pixels are the box."""
    lab = lab.copy()
    rng = np.random.default_rng(0)
    for kind, (u0, v0, u1, v1) in hints:
        if kind != "caramel":
            continue
        top, left = max(0, int(v0)), max(0, int(u0))
        box = slice(top, int(v1) + 1), slice(left, int(u1) + 1)
        v, u = np.nonzero(np.isfinite(points[box][..., 2]) & (lab[box] > 0))
        h, w = lab[box].shape
        middle = np.nonzero((np.abs(v - h / 2) < h / 4) & (np.abs(u - w / 2) < w / 4))[0]
        if len(middle) < 50:
            continue
        p = points[box][v, u].astype(np.float64)
        best = None
        for _ in range(120):
            a, b, c = p[rng.choice(middle, 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-5:
                continue
            on = np.abs((p - a) @ (n / np.linalg.norm(n))) < CARAMEL_FLAT
            if best is None or on.sum() > best.sum():
                best = on
        if best is None:
            continue
        face = np.zeros((h, w), np.uint8)
        face[v[best], u[best]] = 1
        face = cv2.morphologyEx(cv2.morphologyEx(face, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, cc, stats, _ = cv2.connectedComponentsWithStats(face)
        if n < 2:
            continue
        j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[j, cv2.CC_STAT_AREA] >= MIN_ITEM_PX:
            lab[box][(cc == j) & np.isfinite(points[box][..., 2])] = lab.max() + 1
    return lab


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


def _apply_outlines(lab, outlines, area):
    """Make each item that a segmentation model outlined pixel by pixel one patch, in place of the patches found
    here: the model's outline is the better one. `area` is where items can be. Returns the label picture and
    the kind of each new label."""
    lab, kinds = lab.copy(), {}
    covered = np.zeros(lab.shape, bool)
    for kind, mask in sorted(outlines, key=lambda h: -int(np.count_nonzero(h[1]))):     # small ones on top of large ones
        m = np.asarray(mask, bool) & area
        if m.sum() < MIN_ITEM_PX:
            continue
        new = int(lab.max()) + 1
        lab[m] = new
        kinds[new] = kind
        covered |= m
    if kinds:                                              # what is left of a patch that an outline took most of
        before = np.bincount(lab.ravel())
        for i in np.unique(lab[cv2.dilate(covered.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0]):
            if i and i not in kinds and before[i] < MIN_ITEM_PX * 4:
                lab[lab == i] = 0
    return lab, kinds


def find_items(frame, basket, hints=None, robot=None):
    """The items seen inside the basket, highest first. Each is one patch of the picture; two items that lie flush
    against each other with the same colour come out as one.
    `hints`: items a vision model found in the picture, [(kind, where), ...]; kind may be None.
    where = (u0, v0, u1, v1), a rough pixel box: the patches inside it become one item of that kind.
    where = a mask [H, W] bool, an outline pixel by pixel (SAM): it becomes the item as it is.
    Where and how high an item is always comes from the depth. `robot`: see without_robot."""
    if basket is None:
        return []
    frame = without_robot(white_balance(frame), robot)
    P = _point_image(frame)
    xy = np.nan_to_num(P[..., :2].reshape(-1, 2), nan=1e3)
    lx, ly = _local(xy, basket.center, basket.yaw)
    z = np.nan_to_num(P[..., 2].ravel(), nan=-1e3)
    inset = ITEM_INSET + WALL_LEAN * np.clip(basket.rim_z - z, 0, None)
    seen_from_above = _through_opening(np.nan_to_num(P, nan=1e3).reshape(-1, 3), frame.T_base_cam[:3, 3],
                                       basket.center, basket.yaw, basket.size, basket.rim_z)
    # the walls lean in further down, so plain surfaces count only away from them; what has a product colour is
    # an item right up to the wall
    printed = cv2.dilate((_colour_classes(frame.rgb) > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).ravel() > 0
    inset = np.where(printed, ITEM_INSET / 2, inset)
    roi = (seen_from_above & (np.abs(lx) < basket.size[0] / 2 - inset) & (np.abs(ly) < basket.size[1] / 2 - inset)
           & (z > basket.floor_z - 0.03) & (z < basket.rim_z + ITEM_ABOVE_RIM)).reshape(frame.depth.shape)
    # items may lie on the rim or lean over it: around the opening only product colours count, and an item is
    # started only where it is above the rim (what is lower is behind the wall or beside the container)
    shape = frame.depth.shape
    around = (np.abs(lx) < basket.size[0] / 2 + OVERHANG) & (np.abs(ly) < basket.size[1] / 2 + OVERHANG) & (z < basket.rim_z + ITEM_ABOVE_RIM)
    within = (np.abs(lx) < basket.size[0] / 2) & (np.abs(ly) < basket.size[1] / 2)
    classes = _colour_classes(frame.rgb) > 0
    vivid = cv2.dilate(classes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    near = cv2.dilate(classes.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0      # white print close to a product colour
    on_rim = (around & (z > basket.rim_z + 0.005)).reshape(shape)
    reach = ((seen_from_above & (z > basket.floor_z)) | (around & ~within & (z > basket.rim_z - OVERHANG))).reshape(shape) | on_rim
    lab = _fill(_segments(frame, roi | (on_rim & classes), P), frame.depth, ((roi & near) | (reach & vivid)) & ~_cardboard(frame.rgb))
    lab = _join_smooth(lab, frame.depth, _colour_classes(frame.rgb))
    lab, faces = _cut_box_faces(lab, P, frame.rgb)
    boxes = [h for h in hints or [] if not isinstance(h[1], np.ndarray)]
    lab, hinted = _apply_hints(_cut_caramels(lab, boxes, P), boxes)
    lab, outlined = _apply_outlines(lab, [h for h in hints or [] if isinstance(h[1], np.ndarray)], (roi | reach) & np.isfinite(P[..., 2]))
    hinted.update(outlined)
    items = []
    for i in np.unique(lab)[1:]:
        mask = lab == i
        if mask.sum() < MIN_ITEM_PX:
            continue
        pts = P[mask].astype(np.float64)
        kind, score = (hinted[i], 0.8) if hinted.get(i) else ("caramel", 0.6) if i in faces else _guess_kind(frame.rgb, mask, pts)
        cx, cy = _local(pts[:, :2].mean(0), basket.center, basket.yaw)
        outside = abs(cx) > basket.size[0] / 2 or abs(cy) > basket.size[1] / 2
        if outside and i not in hinted and kind != "bag" and kind != "caramel":
            continue                                       # print or a reflection on a flap
        items.append(Item(kind=kind, points=pts, mask=mask, score=score))
        items[-1].outlined = i in outlined
    return sorted(items, key=lambda it: -it.top_z)


def measured(frame, item, items):
    """How far the shape of one item can be trusted, (depth, outline), each 0..1.
    depth: share of the pixels inside its outline that have a depth reading.
    outline: share of its border where something in the depth or the colour ends it: a jump, a hole, or a surface
    that is no product. The rest of the border runs on into another item without a step, so the cut there is a guess."""
    mask = item.mask.astype(np.uint8)
    filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    depth = float((frame.depth[filled] > 0.1).mean())
    others = np.zeros(mask.shape, np.uint8)
    for it in items:
        if it is not item:
            others |= it.mask.astype(np.uint8)
    k = np.ones((7, 7), np.uint8)
    border = (cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0) & (mask == 0)
    near_other = cv2.dilate(others, k) > 0
    d = frame.depth.astype(np.float32)
    jump = cv2.dilate(d, k) - cv2.erode(np.where(d > 0.1, d, 1e3).astype(np.float32), k) > DEPTH_STEP
    open_border = border & near_other & ~jump
    return depth, float(1.0 - open_border.sum() / max(1, border.sum()))


def shape_known(frame, item, items):
    """True when the outline and depth of an item are measured well enough to plan a grasp from them. A caller with
    another way to grasp (a learned policy, a second look from another angle) uses it when this is False.
    The outline share alone does not tell; small patches are mostly pieces of something larger."""
    depth, outline = measured(frame, item, items)
    if getattr(item, "outlined", False):                   # the outline came from a segmentation model
        return depth >= KNOWN_DEPTH
    return len(item.points) >= KNOWN_PX and depth >= KNOWN_DEPTH and outline >= KNOWN_OUTLINE


# ---------- the boxes ----------

def _peaks(values, lo, hi, step=0.005):
    """Positions where many values pile up (walls seen from above), strongest first: [(position, count)]."""
    hist, edges = np.histogram(values, bins=np.arange(lo, hi + step, step))
    hist = np.convolve(hist, [1, 2, 1], "same") / 4.0
    if hist.max() < BOX_WALL_PX:
        return []
    out = []
    for i in range(len(hist)):
        left = hist[i - 1] if i else 0
        right = hist[i + 1] if i + 1 < len(hist) else 0
        if hist[i] >= BOX_WALL_PX and hist[i] >= left and hist[i] > right:
            out.append((float(edges[i] + step / 2), float(hist[i])))
    return sorted(out, key=lambda p: -p[1])


def _markers(rgb):
    """ArUco markers of the boxes in the picture: {box number: 4 corners [4, 2], pixels}. The marker number is the
    box number. The picture is also searched enlarged, where a small or slanted marker still reads."""
    if not hasattr(cv2, "aruco"):
        return {}
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    out = {}
    for scale in (1, 2):
        big = gray if scale == 1 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = detector.detectMarkers(big)
        for quad, n in zip(corners, [] if ids is None else ids.ravel()):
            if int(n) in BOX_NUMBERS and int(n) not in out:
                out[int(n)] = (quad.reshape(4, 2) + 0.5) / scale - 0.5
    return out


def _seen_over_a_wall(c, n_cam, card):
    """True when a marker at `c` (normal `n_cam` towards the camera) is on the far wall inside a box: the walls of
    that box then stand between the marker and the camera. On the outside of a box nothing stands there."""
    s = (card[:, :2] - c[:2]) @ np.array([n_cam[1], -n_cam[0]])
    t = (card[:, :2] - c[:2]) @ n_cam
    above = (np.abs(t) < 0.02) & (np.abs(s) < 0.06) & (card[:, 2] > c[2])
    if above.sum() < 20:
        return False
    rim_z = np.percentile(card[above, 2], 98)
    return bool(((t > 0.10) & (t < 0.22) & (np.abs(s) < 0.30) & (np.abs(card[:, 2] - rim_z) < 0.06)).sum() > 60)


def _box_from_label(label, card, cam_xy):
    """The box that a label or marker hangs on. `label`: points on it; `card`: all cardboard points. On the outside
    of the near wall the box is behind it, on the inner face of the far wall the box is in front of it.
    The label hangs on a standing side, so its plane gives the direction of the box; the walls are then found as
    lines in the view from above, in a band just below the top of the box."""
    c = np.median(label, 0)
    n = np.linalg.svd(label - label.mean(0), full_matrices=False)[2][-1]
    if abs(n[2]) > 0.5:                                    # lying flat: not a label on a box side
        return None
    n_cam = n[:2] / np.linalg.norm(n[:2])
    if n_cam @ (cam_xy - c[:2]) < 0:
        n_cam = -n_cam
    inside = _seen_over_a_wall(c, n_cam, card)
    n_in = n_cam if inside else -n_cam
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
    depth = (min(backs)[0] if inside else backs[0][0]) if backs else None
    return dict(front=c[:2] + along * (left + right) / 2, n_in=n_in, along=along, width=right - left,
                depth=depth, rim_z=rim_z, floor_z=floor_z, inside=inside, number=None)


def find_boxes(frame, floor=None, marker_size=None):
    """The boxes whose label or marker is in view, nearest first. `yaw` is the direction along the side that faces
    the camera, with the box on its left; `center` and `size` describe the opening at the top. A box whose other
    wall is hidden gets the depth of the boxes beside it. A marker gives the box its number; it may be of any size
    and hang on the outside of the near wall or on the inside of the far wall. Where a box is comes from the depth,
    not from the marker's size; with `marker_size` (edge of the black square [m]) a marker whose edge measures more
    than a fifth off is left out, as a misreading or a patch with wrong depth."""
    floor = floor or find_floor(frame)
    markers = _markers(frame.rgb)
    frame = white_balance(frame, floor)
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    P = _point_image(frame)
    up = np.nan_to_num(floor.height(P), nan=-1e3) > BOX_MIN_HEIGHT
    card_mask = up & (hue >= 8) & (hue <= 28) & (sat > 50) & (sat < 200) & (val > 90)
    h, w = hue.shape
    # the paper of a marker hides the cardboard it hangs on: it counts as wall, and not as a paper label
    paper_of_marker = np.zeros((h, w), np.uint8)
    for quad in markers.values():
        cv2.fillConvexPoly(paper_of_marker, np.int32(np.round(quad.mean(0) + 1.4 * (quad - quad.mean(0)))), 1)
    card = P[(card_mask | (paper_of_marker > 0)) & up].astype(np.float64)
    if len(card) < 500:
        return []
    white = ((sat < 60) & (val > 170)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cam_xy = frame.T_base_cam[:2, 3]
    seen = []
    for number, quad in markers.items():
        patch = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(patch, np.int32(np.round(quad)), 1)
        label = P[(patch > 0) & up].astype(np.float64)
        if len(label) < 50:
            continue
        if marker_size:
            corner = [np.nanmedian(P[max(0, int(v) - 1):int(v) + 2, max(0, int(u) - 1):int(u) + 2].reshape(-1, 3), 0) for u, v in quad]
            edge = np.nanmean([np.linalg.norm(corner[k] - corner[(k + 1) % 4]) for k in range(4)])
            if not abs(edge - marker_size) < 0.2 * marker_size:
                continue
        found = _box_from_label(label, card, cam_xy)
        if found is not None:
            seen.append(dict(found, number=number))
    for contour in cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if not LABEL_AREA[0] * h * w < cv2.contourArea(contour) < LABEL_AREA[1] * h * w:
            continue
        paper = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(paper, cv2.convexHull(contour), 1)
        around = cv2.dilate(paper, np.ones((21, 21), np.uint8)) - cv2.dilate(paper, np.ones((5, 5), np.uint8))
        ink = (val[paper > 0] < 100).mean()
        if paper_of_marker[paper > 0].mean() > 0.3:
            continue
        if card_mask[around > 0].mean() < 0.3 or not 0.03 < ink < 0.6:   # paper with a dark digit, on cardboard
            continue
        label = P[(paper > 0) & (white > 0) & up].astype(np.float64)
        if len(label) < 100:
            continue
        found = _box_from_label(label, card, cam_xy)
        if found is not None:
            seen.append(found)
    depths = [f["depth"] for f in seen if f["depth"] is not None]
    boxes = []
    for f in seen:
        depth = f["depth"] if f["depth"] is not None else float(np.median(depths)) if depths else BOX_DEPTH_GUESS
        center = f["front"] + f["n_in"] * depth / 2
        if any(np.linalg.norm(center - b.center) < 0.05 for b in boxes):     # its marker was read already
            continue
        along = -f["along"] if f["inside"] else f["along"]
        boxes.append(Box(number=f["number"], center=center, yaw=float(np.arctan2(along[1], along[0])),
                         size=np.array([f["width"], depth]) - 2 * BOX_WALL, rim_z=f["rim_z"], floor_z=f["floor_z"]))
    if boxes:                                              # the boxes stand on one table: a side cut off by the
        floor_z = min(b.floor_z for b in boxes)            # picture edge shows a bottom that is too high
        for b in boxes:
            if b.floor_z - floor_z < 0.10:
                b.floor_z = floor_z
    return sorted(boxes, key=lambda b: np.linalg.norm(b.center - cam_xy))


def _row_step(boxes):
    """One numbered box and the step from a box to the next number, from the two read boxes furthest apart in one
    row. None when fewer than two numbers are read or they do not stand one box apart per number along the row."""
    read = [b for b in boxes if b.number is not None]
    pairs = [(np.linalg.norm(q.center - p.center), p, q) for i, p in enumerate(read) for q in read[i + 1:] if q.number != p.number]
    for _, p, q in sorted(pairs, key=lambda t: -t[0]):
        step = (q.center - p.center) / (q.number - p.number)
        along = np.array([np.cos(p.yaw), np.sin(p.yaw)])
        pitch = np.linalg.norm(step)
        if 0.6 * p.size[0] < pitch < 1.8 * p.size[0] and abs(step @ along) > 0.94 * pitch:
            return p, step
    return None


def number_in_row(boxes, count=6, ordered=False):
    """Number the boxes whose label was not read; changes `boxes` in place and returns how many numbers it filled in.
    The boxes need not stand in the order of their numbers, so by default only what cannot be otherwise is filled in:
    when all `count` boxes are in `boxes` and a single one has no number, it gets the single number left over.
    `ordered`: the boxes of one row are known to stand in the order of their numbers, one step apart; then an unread
    box takes its number from two read ones in its row."""
    used = {b.number for b in boxes if b.number is not None}
    if not ordered:
        unread = [b for b in boxes if b.number is None]
        left = [n for n in range(1, count + 1) if n not in used]
        if len(boxes) == count and len(unread) == 1 and len(left) == 1:
            unread[0].number = left[0]
            return 1
        return 0
    row = _row_step(boxes)
    if row is None:
        return 0
    first, step = row
    filled = 0
    for b in boxes:
        if b.number is not None:
            continue
        k = (b.center - first.center) @ step / (step @ step)
        off_row = np.linalg.norm(b.center - first.center - k * step)
        n = first.number + int(round(k))
        if abs(k - round(k)) < 0.3 and off_row < 0.4 * first.size[1] and 1 <= n <= count and n not in used:
            b.number = n
            used.add(n)
            filled += 1
    return filled


def expect_box(boxes, number, per_row=None, ordered=False):
    """Where the box with this number should stand, worked out from the read boxes; None if it cannot be worked out.
    Only with `ordered` (the boxes are known to stand in the order of their numbers): the same row continued, and
    with `per_row` (boxes in one row) the rows behind it, each one box depth further back. Without it a box that was
    not read can stand anywhere among the others: None. This is not a measurement: turn there, look, and take the box
    from find_boxes."""
    row = _row_step(boxes) if ordered else None
    if row is None:
        return None
    first, step = row
    back = np.array([-np.sin(first.yaw), np.cos(first.yaw)]) * (first.size[1] + 2 * BOX_WALL)
    rows = 0
    if per_row:
        start = min(b.number for b in boxes if b.number is not None)
        start -= (start - 1) % per_row                     # first number of the row that was read
        rows = (number - start) // per_row
        number -= rows * per_row
    return Box(number=number + rows * (per_row or 0), center=first.center + (number - first.number) * step + rows * back,
               yaw=first.yaw, size=first.size.copy(), rim_z=first.rim_z, floor_z=first.floor_z)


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
              f"rim {above(basket.center, basket.rim_z):.3f} m (flaps up to {above(basket.center, basket.clear_z):.3f} m) "
              f"bottom {above(basket.center, basket.floor_z):.3f} m above the floor")
    for b in boxes:
        print(f"box: center {b.center} yaw {np.degrees(b.yaw):.1f} deg opening {b.size} "
              f"top {above(b.center, b.rim_z):.3f} m bottom {above(b.center, b.floor_z):.3f} m above the floor")
    for i, it in enumerate(items):
        print(f"item {i}: {it.kind} ({it.score:.1f}) center {it.center} top {above(it.center[:2], it.top_z):.3f} m, {len(it.points)} points")
    if "--draw" in sys.argv:
        cv2.imwrite(sys.argv[sys.argv.index("--draw") + 1], _draw(frame, basket, boxes, items))


if __name__ == "__main__":
    main()
