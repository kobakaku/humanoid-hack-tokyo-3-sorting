"""Grasp candidates from one item's point cloud (SAM3 mask + depth), without GraspGenX.

    g, gaps, info = shape_grasps(pc, rest=None, basket=None, n_max=96)

Idea: segmentation and depth give the shape; the gripper is placed to fit it.
  a two-finger pinch works where the item is narrower than the opening AND both fingers can go down beside it.
  For each candidate (a point on the item's top, an approach direction the left arm can reach, a turn of the closing
  axis about that approach) the point cloud is looked at in the gripper's own frame:
    zt   where the approach first meets the item between the pads
    zf   where each finger (a column at +-opening/2) first meets anything (the item's own shoulder, a neighbour)
    e    = min(zf) - zt: how far the pads can go down past the item's top ("engagement"); a pinch needs >= 12 mm
    w    width of the item between the pads over that depth; the candidate is re-centred on it
  Candidates are scored (engagement, width, centred on the item, basket-wall margin, arm reach prior) and returned best
  first. A soft bag also gets press-in candidates (TCP pushed into the bag's top, as ikpick.direct_grasps) after the
  pinches; an item with no pinchable width gets only those.

Frames: pelvis (x forward, y left, z up). A grasp is the gripper ROOT pose: z = approach, x = closing direction,
TCP = root + 0.111 * approach (core/gripper.py). Approach directions: leaning AWAY from the robot (toward +x, turned by
az) by `tilt` from straight down -- on the real basket the left arm with the waist upright solved only tilt 25-65,
az about -45..0, never straight down.
"""
import time

import numpy as np

from core import gripper as grip

TCP = float(grip.G["tcp_in_base"][0])              # root -> point between the pads, along the approach [m]
PAD_HALF = float(grip.G["pad_z"][1]) - TCP          # the pads reach this far beyond the TCP (0.032)
PAD_HALF_Y = float(grip.G["pad_half_y"])            # pad half width (0.0145)
GAP_REAL = float(grip.G["gap_max"])                 # the real Dex1-1 opens to 85 mm (the URDF's 94.9 mm is not reached)
GAP_CMD = float(grip.G["gap_open"])                 # what the planner/exec use as "open"
FINGER_T = 0.014        # finger thickness outside the pad [m]  [guess from the URDF mesh; not measured]
SLAB_Y = PAD_HALF_Y + 0.006
E_MIN = 0.012           # least engagement that counts as a pinch [m]
E_MAX = 0.052           # deepest: the palm stays >= 1 cm above the item's top
BAG_LONG_SEEN = 0.172   # a bag seen longer than this along one side shows its long (21 cm) side there; its short side is 16 cm [m]
CAN_R, CAN_H = 0.0365, 0.117           # the Pringles can [m]
CARAMEL = np.array([0.087, 0.045, 0.022])   # the caramel box [m]
HEAD_CAM = np.array([0.05, 0.03, 0.47])  # about where the head camera is in the pelvis frame: the seen side of an item faces it [m]
FIT_ON, FIT_SHARE, FIT_ERR = 0.006, 0.55, 0.004   # a point this near the fitted surface is on it; a fit needs this share of the points on it, this near [m]
FIT_OFF = 35.0          # a grip on a fitted shape comes in within this of a direction the arm reaches [deg]
FIT_PUSH = 0.04         # ... and at most this far, ranked after the grips with free fingers [m]
FIT_MIN_POINTS = 1500   # with fewer points seen on it a can or a box is fitted wrong too often (simulated piles: 20 of 26 cans)
FIT_END = 0.012         # a grip on a can stays this far inside the stretch of it that is seen, along its axis [m]
FIT_BOX_LONG = 0.055    # the long side of a caramel box must be seen over at least this length for its fit to be used [m]
FIT_CAN_TILT = 45       # fitted grips on a can that come in this far from straight down, or further, come after the steeper ones [deg]
BAG_TILT_FLAT = 55      # pinches on a bag that come in this far from straight down, or further, come a little later [deg]
BAG_END = 0.025         # a pinch this near the end of what is seen of a bag, along its long side, comes later [m]
PALM_CLEAR = 0.050      # free length between the pads behind their middle, up to the palm [m]
FIT_SINK = 0.02         # a fingertip may have to push this far into a neighbour beside a fitted can or box [m]
FIT_SIDE = 0.004        # free space wanted on each side of a fitted can or box between the open pads [m]
PINCH_MIN_SOFT = 0.018  # least depth of a pinch on a bag or a small box [m]
BAG_PINCH_DEEP = 0.025  # pinches on a bag that go less deep than this come after the deeper ones [m] (held in simulated piles: 38 % at 18-25 mm,
#                         70 % at 25-35 mm; on the robot 17, 18 and 20 mm came up empty, 28 and 43 mm held)
BOX_DEPTH = 0.030       # the fingertips go at most this far past the top of a small box (the caramel box is 22 to 45 mm thick) [m]
EDGE_LEAN = 25.0        # a film counts as raised when its normal is at least this far from straight up [deg]
EDGE_OFF = 25.0         # ... and a reachable approach direction lies within this of the film [deg]
EDGE_NEAR = 0.035        # ... and its upper edge is within this of the place, along the approach [m]
EDGE_ROOM = 0.03         # ... and what is seen just past that edge lies at least this far behind the film (room for the other pad) [m]
EDGE_BITE = 0.040        # how far the pad tips go past the edge [m]
EDGE_LOCAL = 0.10        # only points this near a place are looked at [m]
EDGE_BUDGET = 2.0        # the search stops after this long, with what it has [s]
EDGE_SEEDS = 100         # places on the bag where a raised film is looked for
SIDE_MARGIN = 0.005     # free space wanted on each side of the item between the open pads [m]
BASKET_WALL = 0.016     # as pick_target.BASKET_WALL
WALL_NEED = 0.024       # hand points this far inside the wall's inner face: planner wall box +5 mm, sphere radius up to 15 mm, clearance 5 mm
TILTS = (25, 35, 45, 55, 65)
AZS = (-45, -30, -15, 0, 15)
ROLLS = (0.0, 22.5, -22.5, 45.0, -45.0, 67.5, -67.5, 90.0)   # turn of the closing axis about the approach; 0 = horizontal closing


def frame(tilt, az, roll):
    """Rotation [x closing, y, z approach]. roll 0: the closing axis is horizontal, across the lean direction."""
    t, a, r = np.radians(tilt), np.radians(az), np.radians(roll)
    z = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), -np.cos(t)])
    h = np.array([-np.sin(a), np.cos(a), 0.0])
    x = np.cos(r) * h + np.sin(r) * np.cross(z, h)
    return np.column_stack([x, np.cross(z, x), z])


def describe(pc, basket=None, hint=None):
    """Top centre, horizontal principal axes and extents, height, and a kind: cylinder / box / long / bag."""
    xy = pc[:, :2]
    c = np.median(xy, 0)
    w, v = np.linalg.eigh(np.cov((xy - c).T))
    u_long, u_short = v[:, 1], v[:, 0]
    ext = lambda u: float(np.percentile((xy - c) @ u, 98) - np.percentile((xy - c) @ u, 2))
    long_, short_ = ext(u_long), ext(u_short)
    z_top = float(np.percentile(pc[:, 2], 90))
    floor = float(basket["floor"]) if basket else float(pc[:, 2].min())
    top = pc[pc[:, 2] > z_top - 0.025]
    fill = None
    try:   # how round the top face is: hull area / bounding rectangle (disc 0.785, rectangle 1.0)
        import cv2
        hull = cv2.convexHull(top[:, :2].astype(np.float32))
        (_, _), (rw, rh), _ = cv2.minAreaRect(top[:, :2].astype(np.float32))
        fill = float(cv2.contourArea(hull) / max(rw * rh, 1e-6))
    except Exception:
        pass
    if short_ <= 0.092 and long_ <= 0.115:
        kind = "cylinder" if (fill is not None and fill < 0.88) else "box"
    elif short_ <= 0.092:
        kind = "long"
    else:
        kind = "bag"
    if hint:
        kind = hint
    return {"kind": kind, "center": [float(c[0]), float(c[1])], "top_center": np.median(top[:, :2], 0).tolist(), "top_z": z_top,
            "long": long_, "short": short_, "height": z_top - floor, "long_axis_deg": float(np.degrees(np.arctan2(u_long[1], u_long[0])) % 180),
            "top_fill": fill, "u_long": u_long, "u_short": u_short}


def _surface(pc, xy, r=0.015):
    """Point on the item's surface over xy: median of the nearest points."""
    d = np.linalg.norm(pc[:, :2] - xy, axis=1)
    k = d < r
    if k.sum() < 10:
        k = np.argsort(d)[:30]
    return np.array([xy[0], xy[1], float(np.percentile(pc[k, 2], 80))])


def _anchors(pc, D):
    c_top, c_all = np.array(D["top_center"]), np.array(D["center"])
    A = [c_top]
    if np.linalg.norm(c_all - c_top) > 0.015:
        A.append(c_all)
    peak = np.median(pc[pc[:, 2] >= np.percentile(pc[:, 2], 97), :2], 0)
    if min(np.linalg.norm(peak - a) for a in A) > 0.015:
        A.append(peak)
    if D["long"] > 0.12:
        A += [c_all + s * 0.25 * D["long"] * D["u_long"] for s in (1, -1)]
    if D["kind"] == "bag" and D["short"] > 0.12:
        A += [c_all + s * 0.30 * D["short"] * D["u_short"] for s in (1, -1)]
    return [_surface(pc, a) for a in A]


def _measure(s, R, pc, rest, sink):
    """The cloud in the gripper frame at surface point s. -> dict(zt, e, w, off, unknown) or None if s is not on the item.
    rest: the other scene points (neighbours included); a finger may sink `sink` m into them (neighbours give way a little)."""
    L = (pc - s) @ R
    in_y = np.abs(L[:, 1]) < SLAB_Y
    cen = in_y & (np.abs(L[:, 0]) < 0.015)
    if cen.sum() < 8:
        return None
    zt = float(np.percentile(L[cen, 2], 10))
    B = None if rest is None else (rest - s) @ R
    g2 = GAP_REAL / 2
    zf, unknown = [], 0
    for sgn in (-1, 1):
        z_ = []
        col = in_y & (sgn * L[:, 0] > g2 - 0.004) & (sgn * L[:, 0] < g2 + FINGER_T)
        if col.sum() >= 4:
            z_.append(float(np.percentile(L[col, 2], 3)))
        if B is not None:
            col = (np.abs(B[:, 1]) < SLAB_Y) & (sgn * B[:, 0] > g2 - 0.004) & (sgn * B[:, 0] < g2 + FINGER_T)
            if col.sum() >= 4:
                z_.append(float(np.percentile(B[col, 2], 3)) + sink)
        if not z_:
            zf.append(zt + 0.06); unknown += 1      # nothing seen there: free, or hidden behind the item
        else:
            zf.append(min(z_))
    e = float(np.clip(min(zf) - zt - 0.004, 0.0, E_MAX))
    rng = in_y & (L[:, 2] > zt - 0.006) & (L[:, 2] < zt + max(e, E_MIN)) & (np.abs(L[:, 0]) < g2 - 0.004)
    if rng.sum() < 8:
        return None
    xl, xr = np.percentile(L[rng, 0], [2, 98])
    return {"zt": zt, "e": e, "w": float(xr - xl), "off": float((xl + xr) / 2), "unknown": unknown, "zf": zf}


def _face(s, pc):
    """Points of the top face around s (within 12 mm of the highest points there)."""
    near = pc[np.linalg.norm(pc[:, :2] - s[:2], axis=1) < 0.06]
    if len(near) < 20:
        return None
    return near[near[:, 2] > np.percentile(near[:, 2], 95) - 0.012]


def _recentre_y(s, R, face):
    """Compact top face (a can's lid, a small box): put the pads over its middle along the pad-width direction."""
    if face is None:
        return s
    L = (face - s) @ R
    L = L[np.abs(L[:, 0]) < 0.03]
    if len(L) < 10:
        return s
    yl, yr = np.percentile(L[:, 1], [2, 98])
    if yr - yl > 0.10:
        return s
    return s + R[:, 1] * float((yl + yr) / 2)


def _wall_margin(P, basket, normal=False):
    """Smallest distance [m] of points P (below the rim, or just above it: the planner's wall box ends 5 mm over the rim and
    the hand's spheres have a radius) to the inside of the basket walls; +inf if none is that low.
    normal=True: also the horizontal unit vector pointing away from that wall, into the basket."""
    if not basket:
        return (np.inf, np.zeros(3)) if normal else np.inf
    a = np.radians(basket["deg"])
    c, s = np.cos(a), np.sin(a)
    d = P[:, :2] - np.asarray(basket["center"], float)
    u, v = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    mu, mv = basket["size"][0] / 2 - np.abs(u), basket["size"][1] / 2 - np.abs(v)
    m = np.minimum(mu, mv) - BASKET_WALL
    low = P[:, 2] < basket["rim"] + 0.03
    if not low.any():
        return (np.inf, np.zeros(3)) if normal else np.inf
    i = int(np.nonzero(low)[0][m[low].argmin()])
    if not normal:
        return float(m[i])
    n = np.array([-np.sign(u[i]) * c, -np.sign(u[i]) * s, 0.0]) if mu[i] < mv[i] else np.array([np.sign(v[i]) * s, -np.sign(v[i]) * c, 0.0])
    return float(m[i]), n


def _hand_points(p, R):
    """Fingertips, pad starts and palm of the open hand at TCP p."""
    x, z = R[:, 0], R[:, 2]
    g2 = GAP_REAL / 2 + FINGER_T / 2
    return np.array([p + g2 * x + PAD_HALF * z, p - g2 * x + PAD_HALF * z, p + g2 * x - PAD_HALF * z, p - g2 * x - PAD_HALF * z, p - 0.06 * z])


def _arm_prior(tilt, az):
    return float(np.clip(1.0 - abs(tilt - 42) / 45.0 - abs(az + 12) / 110.0, 0.0, 1.0))


def _pose(p, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - TCP * R[:, 2]
    return T


def _sd_can(p):
    q0 = np.hypot(p[..., 0], p[..., 1]) - CAN_R
    q1 = np.abs(p[..., 2]) - CAN_H / 2
    return np.hypot(np.maximum(q0, 0), np.maximum(q1, 0)) + np.minimum(np.maximum(q0, q1), 0)


def _sd_caramel(p):
    q = np.abs(p) - CARAMEL / 2
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def fit_known(pc, kind, starts=40, iters=18):
    """Pose of a can ("cylinder", axis = z) or a caramel box ("box", axes = 87, 45, 22 mm) of known size from the points
    seen on it. Points that do not belong to it are allowed. -> (R [3,3], centre [3], mean distance of the points on it [m],
    share of the points on it) or None. The seen points are one side of the item: the centre is looked for behind them,
    seen from the head camera."""
    sd = _sd_can if kind == "cylinder" else _sd_caramel
    rng = np.random.default_rng(0)
    pc = np.asarray(pc, float)
    pts = pc[rng.choice(len(pc), min(150, len(pc)), replace=False)]
    q = rng.normal(size=(starts, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    seeds = pts[rng.choice(len(pts), starts)]
    seeds[::2] = np.median(pts, 0)
    look = (seeds - HEAD_CAM) / np.linalg.norm(seeds - HEAD_CAM, axis=1, keepdims=True)
    c = seeds + look * rng.uniform(*((0.02, 0.058) if kind == "cylinder" else (0.005, 0.025)), starts)[:, None]
    eps, eye = 1e-5, np.eye(3)
    for it in range(iters):
        ql = (pts[None] - c[:, None]) @ R                                  # points in the item frame [starts, N, 3]
        r = sd(ql)
        g = np.stack([sd(ql + eps * e) - r for e in eye], -1) / eps        # slope of the distance in the item frame
        J = np.concatenate([-np.cross(ql, g), -g @ np.swapaxes(R, 1, 2)], -1)
        wt = 1 / (1 + (r / 0.006) ** 2) ** (1 if it < iters // 2 else 2)   # points far off the shape count less, later hardly at all
        JW = np.swapaxes(J * wt[..., None], 1, 2)
        step = -np.linalg.solve(JW @ J + np.diag([2e-3] * 3 + [1.0] * 3), JW @ r[..., None])[..., 0]
        rot, mov = np.clip(step[:, :3], -0.4, 0.4), np.clip(step[:, 3:], -0.015, 0.015)
        a = np.maximum(np.linalg.norm(rot, axis=1), 1e-9)[:, None, None]
        K = np.zeros((starts, 3, 3))
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -rot[:, 2], rot[:, 1], -rot[:, 0]
        K = K - np.swapaxes(K, 1, 2)
        R, c = R @ (eye + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * (K @ K)), c + mov
    d = np.abs(sd((pts[None] - c[:, None]) @ R))
    on = d < FIT_ON
    share = on.mean(1)
    err = (d * on).sum(1) / np.maximum(on.sum(1), 1)
    mid = np.median(pts, 0)
    behind = (c - mid) @ ((mid - HEAD_CAM) / np.linalg.norm(mid - HEAD_CAM)) > 0   # the centre lies behind the seen side
    cost = -share + err / 0.02 + np.where(behind, 0.0, 1.0)
    k = int(np.argmin(cost))
    if share[k] < FIT_SHARE or err[k] > FIT_ERR or not behind[k]:
        return None
    return R[k], c[k], float(err[k]), float(share[k])


def _fitted_rows(kind, R, c, pcs, rest, basket, c_all):
    """Grasps on a can or a caramel box whose pose was fitted: the pads square to it, their middle on its middle.
    A can is held across its axis anywhere round it; a box across its 45 mm or its 22 mm side. The hand comes in along
    the directions the left arm reaches (TILTS x AZS), each turned square to the closing direction. Where a neighbour
    is in a finger's way the pads stop higher (they still hold the can at its widest line), or the finger pushes into
    it a little (a bag gives way): such grips come after the free ones. -> rows ("fit": True)."""
    rows = []
    g2 = GAP_REAL / 2
    if rest is not None:   # only the neighbours near the item matter, and small arrays keep this quick beside the planner's other work
        dr = rest - c
        rest = rest[(dr * dr).sum(1) < 0.14 ** 2]
    if kind == "cylinder":
        u = R[:, 2]
        e1 = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.95 else np.cross(u, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        closings = [np.cos(a) * e1 + np.sin(a) * e2 for a in np.linspace(0, np.pi, 12, endpoint=False)]
        # Along its axis a fitted can may sit wrong when only part of its side or an end is seen (it slides along the axis
        # in the fit): the grip goes where the can is seen, at the middle of the seen stretch and a little to either side.
        t_seen = (pcs - c) @ u
        lo, hi = float(np.percentile(t_seen, 5)), float(np.percentile(t_seen, 95))
        mid = (lo + hi) / 2
        slides = [(u, mid + t) for t in (0.0, -0.013, 0.013, -0.026, 0.026) if lo + FIT_END <= mid + t <= hi - FIT_END or t == 0.0]
        slides += [(u, sgn * t) for sgn in (1, -1) for t in (0.012, 0.026) if all(abs(sgn * t - v) > 0.005 for _, v in slides)]
        # The can's widest line must lie well inside the pads: stopped 28 mm higher the pad tips reach only 4 mm past it,
        # and on the robot the can slid out of them as they closed (fingers ended at 0.7 and 0.04 rad, twice out of two).
        width, lifts = 2 * CAN_R, (0.0, 0.012)
    else:
        closings = [R[:, 1], R[:, 2]]
        slides = [(R[:, 0], t) for t in (0.0, -0.025, 0.025)]
        width, lifts = None, (0.0, 0.008)                                       # a box lying flat is 22 mm high: the pads may stop a little higher (at 16 mm it slipped out in the lift)
    dirs = [(tilt, az, frame(tilt, az, 0.0)[:, 2]) for tilt in TILTS for az in AZS]
    for close in closings:
        w_ = width if width is not None else float(CARAMEL[1] if abs(close @ R[:, 1]) > 0.9 else CARAMEL[2])
        if w_ > GAP_REAL - 2 * FIT_SIDE:
            continue
        seen = set()
        for tilt, az, z in dirs:
            a = z - (z @ close) * close                                         # a direction the arm reaches, turned square to the closing
            la = float(np.sqrt((a * a).sum()))
            if la < 0.5:
                continue
            a = a / la
            if float((a * z).sum()) < np.cos(np.radians(FIT_OFF)) or a[2] > -0.3:
                continue
            key = tuple(np.round(a / 0.2).astype(int))
            if key in seen:
                continue
            seen.add(key)
            Rg = np.column_stack([close, np.cross(a, close), a])
            cols = None
            if rest is not None and len(rest):                                  # the neighbours in each finger's column, measured from the item's middle
                C = rest - c
                cx, cy, cz = (C * Rg[:, 0]).sum(1), (C * Rg[:, 1]).sum(1), (C * Rg[:, 2]).sum(1)
                cols = (cx, cy, cz)
            for d, sl in slides:
                off = np.array([float((d * Rg[:, 0]).sum()), float((d * Rg[:, 1]).sum()), float((d * Rg[:, 2]).sum())]) * sl
                for lift in lifts:
                    p = c + d * sl - a * lift
                    if kind == "cylinder":   # how far the can reaches from the point between the pads back towards the palm
                        au = float((a * u).sum())
                        if abs(au) * CAN_H / 2 + np.sqrt(max(0.0, 1 - au * au)) * CAN_R + au * sl - lift > PALM_CLEAR:
                            continue         # the palm would land on the can (a standing can gripped at its middle from above)
                    short = 0.0                                                 # how far a neighbour stops a fingertip short of its place [m]
                    if cols is not None:
                        x_, y_, z_ = cols[0] - off[0], cols[1] - off[1], cols[2] - off[2] + lift
                        for sgn in (-1, 1):                                     # where each finger first meets a neighbour, as _measure does
                            col = (np.abs(y_) < SLAB_Y) & (sgn * x_ > g2 - 0.004) & (sgn * x_ < g2 + FINGER_T) & (z_ > -0.08)
                            if col.sum() >= 4:
                                short = max(short, PAD_HALF - float(np.percentile(z_[col], 3)))
                    if short > FIT_PUSH:
                        continue
                    if _wall_margin(_hand_points(p, Rg), basket) < WALL_NEED:
                        continue
                    free = short <= FIT_SINK
                    sc = (1.5 if free else 1.2) - 3.0 * short - 2.0 * (abs(sl - slides[0][1]) + lift)
                    if kind == "cylinder" and tilt >= FIT_CAN_TILT:             # held in simulated piles: 30 of 47 at 25-35 deg, 4 of 19 at 45 and more
                        sc -= 0.25 + 0.15 * _arm_prior(tilt, az) + 0.05 * (1.0 - abs(close[2])) + 0.05 * float((a * z).sum())
                    rows.append({"score": float(sc), "tilt": tilt, "az": az, "roll": 0.0, "e": float(PAD_HALF - lift), "w": float(w_), "tcp": p, "R": Rg,
                                 "soft": False, "unknown": 0, "tier": 1 if free else 2, "fit": True})
    return rows


def bag_pose(pc, rest=None):
    """How a chips bag lies, from the points seen of it: the plane of its face, the rectangle of the bag in that plane,
    and its four edges. The two short edges are the sealed seams (the bag is 21 x 16 cm, 4 cm thick).

    -> {"center" [3], "normal" [3] (out of the seen face), "tilt_deg" (0: the face looks straight up), "lies" ("flat" /
        "leaning" / "standing"), "long" [3] and "short" [3] (unit, in the face), "seen_mm" [along long, along short],
        "long_sure" (False: what is seen is too square or too small to tell the long side),
        "heading_deg" (of the long axis in the pelvis frame: 0 = away from the robot, 90 = to its left),
        "edges": 4 x {"kind": "seam" / "side" / "?", "mid" [3], "out" [3] (unit, away from the bag), "len_mm",
                      "rise_mm" (height of the edge over the bag's middle), "room_mm" (how far what is seen just past the
                      edge lies under the face; None if nothing is seen there), "free" (room for a finger under it)}}"""
    import cv2
    pc = np.asarray(pc, float)
    c = np.median(pc, 0)
    Q = pc - c
    _, V = np.linalg.eigh(np.cov(Q.T))
    n = V[:, 0] * (np.sign(V[2, 0]) or 1.0)
    e1 = V[:, 2]
    e2 = np.cross(n, e1)
    uv = np.stack([Q @ e1, Q @ e2], 1)
    keep = (np.abs(uv - np.median(uv, 0)) < np.percentile(np.abs(uv - np.median(uv, 0)), 99, axis=0) + 1e-6).all(1)   # a few stray points move the rectangle
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(uv[keep].astype(np.float32))
    a = np.radians(ang)
    ax, ay = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    if rw < rh:
        rw, rh, ax, ay = rh, rw, ay, -ax
    long3, short3 = ax[0] * e1 + ax[1] * e2, ay[0] * e1 + ay[1] * e2
    mid = c + cx * e1 + cy * e2
    sure = bool(rw > BAG_LONG_SEEN)   # longer than the bag's short side can look: this is its long side. A shorter piece may be either side, half hidden
    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    out = {"center": mid, "normal": n, "tilt_deg": tilt, "lies": "flat" if tilt < 25 else "leaning" if tilt < 60 else "standing",
           "long": long3, "short": short3, "seen_mm": [round(rw * 1000), round(rh * 1000)], "long_sure": sure,
           "heading_deg": float(np.degrees(np.arctan2(long3[1], long3[0]))) % 180.0, "edges": []}
    others = None if rest is None or len(rest) == 0 else np.asarray(rest, float)
    for d, half, across, length, kind in ((long3, rw / 2, short3, rh, "seam"), (-long3, rw / 2, short3, rh, "seam"),
                                          (short3, rh / 2, long3, rw, "side"), (-short3, rh / 2, long3, rw, "side")):
        m = mid + d * half
        room = None
        if others is not None:   # what is seen just past the edge: under the face (room for a finger) or level with it (a neighbour)
            r = others - m
            k = (r @ d > 0.005) & (r @ d < 0.035) & (np.abs(r @ across) < 0.03) & (np.abs(r @ n) < 0.12)
            if k.sum() >= 6:
                room = float(np.median(r[k] @ -n))
        out["edges"].append({"kind": kind if sure else "?", "mid": m, "out": d, "len_mm": round(length * 1000), "rise_mm": round(float(d[2] * half) * 1000),
                             "room_mm": None if room is None else round(room * 1000), "free": bool(room is not None and room >= EDGE_ROOM)})
    return out


def _edge_bites(pcs, rest, basket, c_all, long_, pose=None):
    """Bites on a raised edge of a bag: one pad over the film, the other behind it, coming down along the film.

    A chips bag is wider than the opening everywhere but where its film stands up (the bag leans on something, or a
    corner sticks up). There the fingers close across the film (along its normal) and the hand comes in along the film,
    in one of the directions the arm reaches. -> rows as shape_grasps makes them ("edge": True).
    Only the points within EDGE_LOCAL of a place are looked at, in plain arithmetic on small arrays: this runs beside the
    planner's other work and must stay well under a second."""
    rows = []
    rng = np.random.default_rng(1)
    g2 = GAP_REAL / 2
    dirs = [(tilt, az, frame(tilt, az, 0.0)[:, 2]) for tilt in TILTS for az in AZS]
    t_end = time.time() + EDGE_BUDGET
    for q in pcs[rng.choice(len(pcs), min(EDGE_SEEDS, len(pcs)), replace=False)]:
        if time.time() > t_end:
            break
        d_own = pcs - q
        own = pcs[(d_own * d_own).sum(1) < EDGE_LOCAL ** 2]
        near = own[((own - q) ** 2).sum(1) < 0.022 ** 2]
        if len(near) < 12:
            continue
        m = near.mean(0)
        _, sv, vt = np.linalg.svd(near - m, full_matrices=False)
        n = vt[2] * (np.sign(vt[2][2]) or 1.0)            # the film's normal, on the side that is seen
        if sv[2] > 0.45 * sv[1] or n[2] > np.cos(np.radians(EDGE_LEAN)):
            continue                                      # not a film, or lying flat: nothing to bite
        if rest is None:
            other = np.zeros((0, 3))
        else:
            d_o = rest - q
            other = rest[(d_o * d_o).sum(1) < EDGE_LOCAL ** 2]
        r_own, r_oth = own - m, other - m
        seen = set()
        for tilt, az, z in dirs:
            a = z - (z @ n) * n                           # a direction the arm reaches, laid into the film
            la = float(np.sqrt((a * a).sum()))
            if la < 0.5:
                continue
            a = a / la
            if float((a * z).sum()) < np.cos(np.radians(EDGE_OFF)):
                continue
            key = tuple(np.round(a / 0.15).astype(int))   # several reachable directions give nearly the same one in the film
            if key in seen:
                continue
            seen.add(key)
            side = np.cross(n, a)
            t_own, s_own, n_own = (r_own * -a).sum(1), (r_own * side).sum(1), (r_own * n).sum(1)   # towards the palm, across, off the film
            strip = (np.abs(n_own) < 0.015) & (np.abs(s_own) < SLAB_Y)
            if strip.sum() < 8:
                continue
            above = float(np.percentile(t_own[strip], 95))
            if above > EDGE_NEAR:
                continue                                  # too far down the face: the other pad would have to go through the bag
            # just past the film's upper edge: what the camera sees there must lie well behind the film (room for the other
            # pad), and it must not be the bag itself going on (a fold or a step in its face is not an edge)
            def past(t, s_, n_):
                return (t > above + 0.003) & (t < above + 0.03) & (np.abs(s_) < SLAB_Y) & (np.abs(n_) < 0.12)
            p_own = past(t_own, s_own, n_own)
            t_oth, s_oth, n_oth = (r_oth * -a).sum(1), (r_oth * side).sum(1), (r_oth * n).sum(1)
            p_oth = past(t_oth, s_oth, n_oth)
            n_past = int(p_own.sum() + p_oth.sum())
            if n_past < 6 or p_own.sum() > 0.5 * n_past:
                continue
            room = float(np.median(np.concatenate([-n_own[p_own], -n_oth[p_oth]])))
            if room < EDGE_ROOM:
                continue
            E = m - a * above                             # the film's upper edge
            p = E - n * 0.008 + a * (EDGE_BITE - PAD_HALF)   # the pad tips EDGE_BITE past the edge
            for x in (n, -n):
                R = np.column_stack([x, np.cross(a, x), a])
                blocked = 0
                for C in (own - p, other - p):            # what is seen where each finger goes
                    cx, cy, cz = (C * R[:, 0]).sum(1), (C * R[:, 1]).sum(1), (C * R[:, 2]).sum(1)
                    blocked += int(((np.abs(cy) < SLAB_Y) & (np.abs(cx) > g2 - 0.004) & (np.abs(cx) < g2 + FINGER_T)
                                    & (cz > -PAD_HALF) & (cz < PAD_HALF - 0.012)).sum())
                if blocked > 6:
                    continue
                wall = _wall_margin(_hand_points(p, R), basket)
                if wall < WALL_NEED:
                    continue
                s_hold = float(np.clip(room / 0.08, 0, 1))                  # the more room behind the edge, the surer
                s_lean = float(np.clip((np.degrees(np.arccos(np.clip(n[2], -1, 1))) - EDGE_LEAN) / 40.0, 0, 1))
                s_cen = float(np.exp(-(np.linalg.norm(p[:2] - c_all) / max(0.35 * long_, 0.03)) ** 2))
                # above every pinch (1.0 at most): a pinch across a bag's face holds only a bulge of it
                sc = 1.0 + 0.20 * s_hold + 0.10 * s_lean + 0.05 * s_cen + 0.15 * _arm_prior(tilt, az) + 0.05 * float((a * z).sum())
                at = None
                if pose is not None:   # which edge of the bag this is: a bite on a sealed seam, coming in from outside, holds the fin
                    k = int(np.argmin([np.linalg.norm(E - e["mid"]) for e in pose["edges"]]))
                    e = pose["edges"][k]
                    if float(((E - e["mid"]) * e["out"]).sum()) > -0.03 and float((a * -e["out"]).sum()) > 0.3:
                        at = e["kind"]
                        sc += 0.10 if at == "seam" else 0.0
                rows.append({"score": float(sc), "tilt": tilt, "az": az, "roll": 0.0, "e": float(EDGE_BITE), "w": 0.0, "tcp": p, "R": R,
                             "soft": True, "unknown": 1, "tier": 1, "edge": True, "at": at})
    return rows


def shape_grasps(pc, rest=None, basket=None, n_max=96, hint=None, push=0.02, sink=0.012):
    """-> g [K,4,4] gripper root poses (best first), gaps [K], info. See the module text.
    rest: the other scene points near the item. Give the NEIGHBOURING ITEMS too (not ik_pick's `rest`, which has them cut
    out): they decide whether a finger can go down beside the item. Without them every edge of the mask looks free.
    hint: "bag" / "cylinder" / "box" / "long" overrides the kind guessed from the shape (the caller knows the product).
    push: depth of the press-in candidates. sink: how far a finger may press into `rest` points [m]."""
    pc = np.asarray(pc, float)
    D = describe(pc, basket, hint)
    rest = None if rest is None or len(rest) == 0 else np.asarray(rest, float)
    if rest is not None:   # only what is near the item matters
        rest = rest[np.linalg.norm(rest[:, :2] - np.array(D["center"]), axis=1) < 0.5 * D["long"] + 0.12]
    c_all = np.array(D["center"])
    rng = np.random.default_rng(0)
    pcs = pc if len(pc) <= 1500 else pc[rng.choice(len(pc), 1500, replace=False)]     # enough for widths and depths; keeps it under 1 s
    if rest is not None and len(rest) > 4000:
        rest = rest[rng.choice(len(rest), 4000, replace=False)]
    anchors = [(s0, _face(s0, pcs)) for s0 in _anchors(pc, D)]
    pose = bag_pose(pcs, rest) if D["kind"] == "bag" else None   # how the bag lies: its pinches are ranked by it

    def scan(sink_, e_min, weight):
        rows = []
        if D["kind"] in ("bag", "box"):   # less deep than this nearly never holds a bag or a small box (simulated piles: 1 of 37)
            e_min = max(e_min, PINCH_MIN_SOFT)
        for s0, face in anchors:
            for tilt in TILTS:
                for az in AZS:
                    for roll in ROLLS:
                        R = frame(tilt, az, roll)
                        s = _recentre_y(s0, R, face)
                        m = _measure(s, R, pcs, rest, sink_)
                        if m is None:
                            continue
                        if abs(m["off"]) > 0.003:           # centre the item between the pads, then look again
                            s = s + R[:, 0] * m["off"]
                            m = _measure(s, R, pcs, rest, sink_)
                            if m is None:
                                continue
                        if D["kind"] == "box":           # only the top of a small box is seen: the fingers stop at its thickness, not deep in the pile
                            m["e"] = min(m["e"], BOX_DEPTH)
                        if m["e"] < e_min or m["w"] < 0.004 or m["w"] > GAP_REAL - 2 * SIDE_MARGIN or abs(m["off"]) > 0.012:
                            continue
                        p = s + (m["zt"] + m["e"] - PAD_HALF) * R[:, 2]     # fingertips end `e` past the item's top
                        wall, wn = _wall_margin(_hand_points(p, R), basket, normal=True)
                        if wall < WALL_NEED:   # an item leaning on the wall: take it a little further inside, where the hand has room
                            s2 = s + wn * min(WALL_NEED - wall + 0.003, 0.045)
                            m2 = _measure(s2, R, pcs, rest, sink_)
                            if m2 is None or m2["e"] < e_min or m2["w"] < 0.004 or m2["w"] > GAP_REAL - 2 * SIDE_MARGIN:
                                continue
                            s, m = s2, m2
                            p = s + (m["zt"] + m["e"] - PAD_HALF) * R[:, 2]
                            wall = _wall_margin(_hand_points(p, R), basket)
                            if wall < WALL_NEED - 0.002:
                                continue
                        s_dep = min(m["e"], 0.03) / 0.03      # deeper than 3 cm holds no better
                        s_w = 1.0 if 0.015 <= m["w"] <= GAP_REAL - 0.02 else 0.6
                        s_cen = float(np.exp(-(np.linalg.norm(p[:2] - c_all) / max(0.35 * D["long"], 0.03)) ** 2))
                        s_wall = float(np.clip(wall / 0.05, 0, 1)) if np.isfinite(wall) else 1.0
                        s_flat = 1.0 - abs(R[2, 0])        # closing axis horizontal: both pads at the same height
                        sc = 0.40 * s_dep + 0.15 * s_w + 0.10 * s_cen + 0.10 * s_wall + 0.10 * s_flat + 0.15 * _arm_prior(tilt, az)
                        sc *= weight * 0.9 ** m["unknown"]
                        if D["kind"] == "bag" and m["e"] < BAG_PINCH_DEEP:   # a shallow pinch holds only the skin of a bag
                            sc *= 0.15
                        if D["kind"] == "bag" and tilt >= 45:                # the flatter the hand comes in, the worse it held: 75 % at 25 deg, 47 % at 55
                            sc *= 0.7 if tilt >= BAG_TILT_FLAT else 0.85
                        if pose is not None:   # held in simulated piles: both faces between the pads 68 %, the film pinched in its own plane 48 %
                            if pose["tilt_deg"] >= EDGE_LEAN:      # a bag lying flat offers no such grip: leave its pinches as they are
                                if abs(float(R[:, 0] @ pose["normal"])) < 0.7:
                                    sc *= 0.7                      # the closing direction lies in the face: only the film is pinched
                                if abs(float(R[:, 2] @ pose["normal"])) >= 0.7:
                                    sc *= 0.4                      # coming down onto the face, not in along it (held 38 %, in along it 76 %)
                            t_long = float((p - pose["center"]) @ pose["long"])
                            if abs(t_long) > pose["seen_mm"][0] / 2000.0 - BAG_END:
                                sc *= 0.7                          # at the very end of what is seen of the bag: it pulls out in the lift
                            if roll == 0.0:
                                sc *= 0.85
                        rows.append({"score": float(sc), "tilt": tilt, "az": az, "roll": roll, "e": m["e"], "w": m["w"], "tcp": p, "R": R,
                                     "soft": False, "unknown": m["unknown"], "tier": 1 if weight == 1.0 else 2})
        return rows
    rows = scan(sink, E_MIN, 1.0)
    n_tier1 = len(rows)
    if n_tier1 < 24 and rest is not None:   # crowded: also the pinches that need the neighbours pushed 3 cm aside, ranked after the clean ones
        rows += scan(0.03, 0.010, 0.7)
    n_edge, n_give, fit = 0, len(rows) - n_tier1, None
    if hint in ("cylinder", "box") and len(pc) >= FIT_MIN_POINTS:   # the product is known: fit its shape and grip it square, in its middle
        fit = fit_known(pcs, hint)
        if fit is not None and hint == "box":   # a box whose long side is not seen over most of its length is fitted the wrong way round too often
            t_long = (pcs - fit[1]) @ fit[0][:, 0]
            if float(np.percentile(t_long, 97) - np.percentile(t_long, 3)) < FIT_BOX_LONG:
                fit = None
        if fit is not None:
            rows += _fitted_rows(hint, fit[0], fit[1], pcs, rest, basket, c_all)
    if D["kind"] == "bag":   # a bag is wider than the opening: bite a raised edge of its film before pressing into its face
        edge = _edge_bites(pcs, rest, basket, c_all, D["long"], pose)
        n_edge = len(edge)
        rows += edge
    if hint == "cylinder":   # a can is held only by a grip on its fitted shape (59 % in simulated piles; pinches by its seen width 2 of 61)
        rows = [r for r in rows if r.get("fit")]
    if D["kind"] == "bag" and any(r["e"] >= BAG_PINCH_DEEP for r in rows):   # a deep pinch is there: the shallow ones (1 of 16 held) are not tried
        rows = [r for r in rows if r["e"] >= BAG_PINCH_DEEP]
    rows.sort(key=lambda r: -r["score"])
    # best first, but no more than a few per approach direction (IK decides which directions the arm reaches) and no twins
    out, per, seen = [], {}, set()
    cap = max(2, int(np.ceil(n_max / (len(TILTS) * len(AZS)))))
    for r in rows:
        k = (r["tilt"], r["az"])
        key = (k, r["roll"], tuple(np.round(r["tcp"] / 0.006).astype(int)))
        if per.get(k, 0) >= cap or key in seen:
            continue
        per[k] = per.get(k, 0) + 1
        seen.add(key)
        out.append(r)
        if len(out) >= n_max:
            break
    n_pinch = len(out)
    soft = D["kind"] == "bag" or n_pinch == 0
    # A grip on a fitted can or box has the open fingers on both sides of the item, down to its middle: the planner's box
    # around the item would block the pre-grasp of every such grip (on the robot: 47 of 48 "pre: no IK"), so the item is
    # no obstacle for the hand then, as for a bag.
    soft = soft or any(r.get("fit") for r in out)
    # press the open gripper into the top and close (ikpick.direct_grasps), reachable directions first. Only when nothing
    # else was found on the item: pressed into a bag's face the pads held it in 9 % of the simulated tries, and another
    # item is the better next try.
    if soft and n_pinch == 0 and D["kind"] != "bag" and hint != "cylinder" and len(out) < n_max:   # never on a bag (0 of 38 held, 7 of 82 before) nor on a can
        c = np.array([*D["top_center"], D["top_z"] - push])
        press = [(tilt, az, roll) for tilt in (35, 45, 55, 25) for az in (-15, 0, -30, -45, 15) for roll in (0.0, 45.0, 90.0, -45.0)]
        press.sort(key=lambda t: -_arm_prior(t[0], t[1]))
        for tilt, az, roll in press:
            if len(out) >= n_max:
                break
            R = frame(tilt, az, roll)
            cc = c
            wall, wn = _wall_margin(_hand_points(cc, R), basket, normal=True)
            if wall < WALL_NEED:   # near a wall: press in a little further inside
                cc = c + wn * min(WALL_NEED - wall + 0.003, 0.045)
                if _wall_margin(_hand_points(cc, R), basket) < WALL_NEED - 0.002:
                    continue
            out.append({"score": 0.2 * _arm_prior(tilt, az), "tilt": tilt, "az": az, "roll": roll, "e": push + PAD_HALF, "w": float("nan"), "tcp": cc,
                        "R": R, "soft": True, "unknown": 0})
    g = np.array([_pose(r["tcp"], r["R"]) for r in out]).reshape(-1, 4, 4)
    n_fit = sum(1 for r in out if r.get("fit"))
    lie = (f"fitted ({fit[3] * 100:.0f} % of the points on it, {fit[2] * 1000:.1f} mm off), {n_fit} grips on the fitted shape; " if fit is not None else
           "shape not fitted; " if hint in ("cylinder", "box") else "") if pose is None else (f"{pose['lies']} (face {pose['tilt_deg']:.0f} deg), long side "
                                   + (f"heading {pose['heading_deg']:.0f} deg" if pose["long_sure"] else "not told") + ", free edges: "
                                   + (", ".join(f"{e['kind']} {'up' if e['rise_mm'] > 15 else 'down' if e['rise_mm'] < -15 else 'level'}" for e in pose["edges"] if e["free"]) or "none") + "; ")
    why = (f"{D['kind']}: {D['long'] * 100:.0f} x {D['short'] * 100:.0f} cm, top {D['top_z']:+.3f}; " + lie + 
           f"{n_tier1} pinchable of {len(anchors) * len(TILTS) * len(AZS) * len(ROLLS)} tried"
           + (f" (+{n_give} if neighbours give 3 cm)" if n_give else "") + (f", {n_edge} edge bites" if n_edge else "") + f", {n_pinch} kept"
           + (f", {len(out) - n_pinch} press-in" if len(out) > n_pinch else "") + ("" if n_pinch else "; no pinchable width"))
    info = {"kind": D["kind"], "size": {k: D[k] for k in ("long", "short", "height", "top_z", "long_axis_deg", "top_fill")},
            "center": D["center"], "top_center": D["top_center"], "scores": [r["score"] for r in out], "soft": bool(soft),
            "soft_each": [bool(r["soft"]) for r in out], "n_pinch": n_pinch, "n_edge": n_edge, "why": why,
            "pose": None if pose is None else {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else
                                                  [{kk: (np.round(vv, 3).tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in e.items()} for e in v] if k == "edges" else
                                                  round(v, 1) if isinstance(v, float) else v) for k, v in pose.items()},
            "cand": [{k: (np.round(r[k], 4).tolist() if k == "tcp" else r.get(k)) for k in ("tilt", "az", "roll", "e", "w", "tcp", "score", "soft", "tier", "edge", "at", "fit")} for r in out]}
    return g, np.full(len(g), GAP_CMD), info
