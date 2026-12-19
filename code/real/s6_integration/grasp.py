"""Where the two-finger gripper can take something out of the basket, from the height of the pile seen from above.

No item model is used. A grasp is a place where something narrow enough stands up between two free slots:
the fingers go down on both sides of it and close. That is how a chips bag is taken (a fold, an edge or the
part that sticks up; the flat face is wider than the gripper opens), and it also fits a can lying or
standing and a small box.

A place is accepted only if, at the level the fingertips reach,
  - what is gripped is no wider than the gripper opens, and its width has stopped growing with depth
    (pads above the widest part of a round thing squeeze it out),
  - both of its sides run straight across the pad (pads on a slanted or curved side push it away),
  - there is free room for a finger on each side, for the gripper body above, and to the basket walls.

  find_grasps(frame, basket, items=None, kind=None) -> list of Grasp, best first
"""
import numpy as np

from kinematics import tool_pose
from scene_types import Grasp

CELL = 0.004            # cell of the height map [m]
OPENING = 0.090         # widest opening used (the Dex1-1 pads are 95 mm apart fully open) [m]
PAD_HALF = 0.0145       # half width of a finger pad, across the closing direction [m]
FINGER_THICK = 0.016    # thickness of a finger along the closing direction [m]
FINGER_REACH = 0.032    # the pads reach this far beyond the tool point [m]
BODY_UP = 0.072         # the gripper body starts this far above the fingertips [m]
BODY_HALF = (0.033, 0.035)   # half sizes of the gripper body: along the closing direction, across it [m]
DEPTHS = (0.016, 0.024, 0.034, 0.044, 0.054)   # how far the fingertips may go below the top of what is taken [m]
GROWTH = 0.006          # gripped width may grow this much from one depth to the next; more means the widest part is still below [m]
SLOT_MARGIN = 0.006     # free space on each side of what is taken, before the finger [m]
MIN_WIDTH, MAX_WIDTH = 0.008, OPENING - 2 * SLOT_MARGIN   # the closed pads are still 6 mm apart
SKEW = 0.009            # a gripped side may run this far out of square over the width of a pad [m]
WALL_GAP = 0.008        # free space between the open gripper and a basket wall [m]
WALL_LEAN = 0.20        # the basket walls come in by this much per metre below the rim
ANGLES = 12             # closing directions tried, over 180 degrees
TILTS = (0.0, 0.45)     # approach straight down, and leaning away from the robot [rad]
SHARE = 0.5             # with kind given: this much of what is between the fingers must belong to an item of that kind
PAYLOAD = {"can": (0.12, 0.045), "bag": (0.21, 0.06), "caramel": (0.09, 0.03), None: (0.21, 0.06)}   # (hangs this far, radius)


def height_map(points, basket):
    """Highest point per cell over the basket opening, in the basket's own axes. NaN where nothing was seen."""
    c, s = np.cos(basket.yaw), np.sin(basket.yaw)
    d = points[:, :2] - basket.center
    u, v = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    hu, hv = basket.size[0] / 2, basket.size[1] / 2
    ok = (np.abs(u) < hu) & (np.abs(v) < hv) & (points[:, 2] > basket.floor_z - 0.02) & (points[:, 2] < basket.rim_z + 0.25)
    nu, nv = int(np.ceil(2 * hu / CELL)), int(np.ceil(2 * hv / CELL))
    iu = np.clip(((u[ok] + hu) / CELL).astype(int), 0, nu - 1)
    iv = np.clip(((v[ok] + hv) / CELL).astype(int), 0, nv - 1)
    H = np.full((nu, nv), -np.inf)
    np.maximum.at(H, (iu, iv), points[ok, 2])
    H[np.isinf(H)] = np.nan
    return H, np.nonzero(ok)[0], iu, iv


def _fill(H, floor):
    """Unseen cells take the height of the nearest seen cell in their row or column (walls of items hide what is behind them)."""
    F = H.copy()
    for axis in (0, 1):
        for _ in range(6):
            nan = np.isnan(F)
            if not nan.any():
                break
            for shift in (1, -1):
                rolled = np.roll(F, shift, axis)
                take = nan & ~np.isnan(rolled)
                F[take] = rolled[take]
                nan = np.isnan(F)
    F[np.isnan(F)] = floor
    return F


def _extent(solid, mid):
    """Cells of the unbroken solid run to the left and to the right of column mid, per row."""
    n = len(solid)
    left, right = np.zeros(n, int), np.zeros(n, int)
    alive_l, alive_r = solid[:, mid].copy(), solid[:, mid].copy()
    for k in range(1, mid + 1):
        alive_l &= solid[:, mid - k]
        alive_r &= solid[:, mid + k]
        left += alive_l
        right += alive_r
    return left, right


def _profile(F, u, v, du, dv, steps, pad):
    """Heights [steps, pad] around cell (u, v): along the closing direction (du, dv), and across it. Outside the map is wall."""
    nu, nv = F.shape
    U = np.rint(u + steps[:, None] * du - pad[None, :] * dv).astype(int)
    V = np.rint(v + steps[:, None] * dv + pad[None, :] * du).astype(int)
    inside = (U >= 0) & (U < nu) & (V >= 0) & (V < nv)
    return np.where(inside, F[np.clip(U, 0, nu - 1), np.clip(V, 0, nv - 1)], np.inf)


def _centre(F, u, v, du, dv, level, steps, pad):
    """Move (u, v) to the middle of what is gripped: across the closing direction first, then along it.

    Across: a can lying down or standing up is taken at its middle; where the thing goes on further than can be
    told (the edge of a bag), the place stays. Returns (u, v, left, right) in cells, or None if the thing is lost.
    """
    mid = len(steps) // 2

    def run(k):
        solid = _profile(F, u - k * dv, v + k * du, du, dv, steps, pad).max(1) > level
        if not solid[mid]:
            return None
        l, r = _extent(solid[None], mid)
        return int(l[0]), int(r[0])

    here = run(0)
    if here is None:
        return None
    width = here[0] + here[1]
    span = int(0.064 / CELL)

    def same(k):
        r = run(k)
        return r is not None and abs(r[0] + r[1] - width) <= 3 and abs((r[1] - r[0]) - (here[1] - here[0])) <= 4

    lo = hi = 0
    while lo > -span and same(lo - 1):
        lo -= 1
    while hi < span and same(hi + 1):
        hi += 1
    need = int(np.ceil(PAD_HALF / CELL))
    if lo > -span and hi < span:                  # both ends found: the middle
        k = (lo + hi) / 2.0
    elif lo > -span:                              # one end found: keep the whole pad on the thing
        k = max(0.0, lo + need)
    elif hi < span:
        k = min(0.0, hi - need)
    else:
        k = 0.0
    k = int(round(k))
    if hi - lo < 2 * need - 2:                    # shorter than a pad is wide: the pads would overhang on both sides
        return None
    u, v = u - k * dv, v + k * du
    r = _profile(F, u, v, du, dv, steps, pad).max(1) > level
    if not r[mid]:
        return None
    l, rr = _extent(r[None], mid)
    off = (int(rr[0]) - int(l[0])) / 2.0
    return u + off * du, v + off * dv, (int(l[0]) + int(rr[0])) / 2.0


def find_grasps(frame, basket, items=None, kind=None, limit=40):
    """Grasps in the basket, best first. kind: only grasps on items of that kind (needs items with a mask)."""
    pts, pix = frame.points()
    H, idx, iu, iv = height_map(pts, basket)
    if not len(idx):
        return []
    F = _fill(H, basket.floor_z)
    nu, nv = F.shape
    owner = np.full((nu, nv), -1)                     # which item is on top in each cell
    if items:
        label = np.full(frame.depth.shape, -1)
        for k, it in enumerate(items):
            if it.mask is not None:
                label[it.mask] = k
        own = label[pix[idx, 0], pix[idx, 1]]
        top = pts[idx, 2] >= H[iu, iv] - 0.01
        owner[iu[top], iv[top]] = own[top]
    c, s = np.cos(basket.yaw), np.sin(basket.yaw)
    hu, hv = basket.size[0] / 2, basket.size[1] / 2
    cand = np.argwhere(~np.isnan(H))
    edge = int(0.03 / CELL)
    cand = cand[(cand[:, 0] >= edge) & (cand[:, 0] < nu - edge) & (cand[:, 1] >= edge) & (cand[:, 1] < nv - edge)]
    if not len(cand):
        return []
    cand = cand[np.argsort(-F[cand[:, 0], cand[:, 1]])][:: max(1, len(cand) // 1200)]   # spread over the pile, highest first
    reach = int(np.ceil((OPENING / 2 + FINGER_THICK + SLOT_MARGIN) / CELL))
    steps = np.arange(-reach, reach + 1)
    mid = reach
    half = int(PAD_HALF / CELL)
    pad = np.arange(-half, half + 1)
    need = int(np.ceil((SLOT_MARGIN + FINGER_THICK) / CELL))
    skew = int(np.ceil(SKEW / CELL))
    n = len(cand)
    rows = np.arange(n)
    out = []
    for a in range(ANGLES):
        th = np.pi * a / ANGLES
        du, dv = np.cos(th), np.sin(th)                # closing direction in map axes
        U = cand[:, 0, None, None] + np.rint(steps[None, :, None] * du - pad[None, None, :] * dv).astype(int)
        V = cand[:, 1, None, None] + np.rint(steps[None, :, None] * dv + pad[None, None, :] * du).astype(int)
        inside = (U >= 0) & (U < nu) & (V >= 0) & (V < nv)
        full = np.where(inside, F[np.clip(U, 0, nu - 1), np.clip(V, 0, nv - 1)], np.inf)   # outside the opening is wall
        prof = full.max(2)                              # the highest across the pad width: what the fingers meet
        side_a, side_b = full[:, :, :half].max(2), full[:, :, half + 1:].max(2)   # the two halves of the pad width
        top = prof[:, mid]
        best = np.full(n, -1)
        W = np.zeros((len(DEPTHS), n))
        ROOM = np.zeros((len(DEPTHS), n))
        for d_i, depth in enumerate(DEPTHS):
            level = (top - depth)[:, None]
            left, right = _extent(prof > level, mid)
            width = (left + right + 1) * CELL
            free = np.ones(n, bool)
            room = np.full(n, np.inf)
            for k in range(1, need + 1):                # the finger slots just outside the run must be below the fingertips
                li, ri = mid - left - k, mid + right + k
                free &= (li >= 0) & (ri < len(steps))
                hl, hr = prof[rows, np.clip(li, 0, len(steps) - 1)], prof[rows, np.clip(ri, 0, len(steps) - 1)]
                room = np.minimum(room, np.minimum(level[:, 0] - hl, level[:, 0] - hr))
            # both sides must run straight across the pad: compare where each half of the pad meets them
            la, ra = _extent(side_a > level, mid)
            lb, rb = _extent(side_b > level, mid)
            square = (side_a[:, mid] > level[:, 0]) & (side_b[:, mid] > level[:, 0]) & (np.abs(la - lb) <= skew) & (np.abs(ra - rb) <= skew)
            ok = free & (room > 0.002) & (width >= MIN_WIDTH) & (width <= MAX_WIDTH) & square
            W[d_i], ROOM[d_i] = width, room
            best[ok] = d_i                              # the deepest level that works
        for i in np.nonzero(best >= 0)[0]:
            k = int(best[i])
            if k > 0 and W[k, i] - W[k - 1, i] > GROWTH:
                continue                                # still getting wider: the widest part is further down
            depth = DEPTHS[k]
            level = float(top[i]) - depth
            placed = _centre(F, float(cand[i, 0]), float(cand[i, 1]), du, dv, level, steps, pad)
            if placed is None:
                continue
            uc, vc, half_run = placed
            width = (2 * half_run + 1) * CELL
            if not MIN_WIDTH <= width <= MAX_WIDTH:
                continue
            around = _profile(F, uc, vc, du, dv, steps, pad).max(1)
            edge_l, edge_r = mid - int(np.ceil(half_run)), mid + int(np.ceil(half_run))
            if edge_l - need < 0 or edge_r + need >= len(steps):
                continue
            slots = np.r_[around[edge_l - need:edge_l], around[edge_r + 1:edge_r + 1 + need]]
            if not (slots < level - 0.002).all():
                continue
            room = float(level - slots.max())
            # room for the gripper body above the fingers
            bu, bv = int(np.ceil(BODY_HALF[0] / CELL)), int(np.ceil(BODY_HALF[1] / CELL))
            body = _profile(F, uc, vc, du, dv, np.arange(-bu, bu + 1), np.arange(-bv, bv + 1))
            if np.isfinite(body).all() and body.max() > level + BODY_UP - 0.004:
                continue
            um, vm = (uc + 0.5) * CELL - hu, (vc + 0.5) * CELL - hv
            opening = min(OPENING, width + 2 * SLOT_MARGIN + CELL)
            lean = WALL_LEAN * max(0.0, basket.rim_z - level)           # the walls lean inwards further down
            fa, fb = opening / 2 + FINGER_THICK + WALL_GAP, BODY_HALF[1] + WALL_GAP
            if abs(um) > hu - lean - (abs(du) * fa + abs(dv) * fb) or abs(vm) > hv - lean - (abs(dv) * fa + abs(du) * fb):
                continue
            # what is between the fingers belongs to whom
            span = np.arange(-int(half_run), int(half_run) + 1)
            Uo = np.clip(np.rint(uc + span[:, None] * du - pad[None, :] * dv).astype(int), 0, nu - 1)
            Vo = np.clip(np.rint(vc + span[:, None] * dv + pad[None, :] * du).astype(int), 0, nv - 1)
            high = F[Uo, Vo] > level
            owners = owner[Uo, Vo][high]
            item, share = None, 0.0
            if items and len(owners):
                ids, counts = np.unique(owners[owners >= 0], return_counts=True)
                if len(ids):
                    j = int(np.argmax(counts))
                    item, share = items[int(ids[j])], float(counts[j]) / len(owners)
            if kind is not None and (item is None or item.kind != kind or share < SHARE):
                continue
            x, y = basket.center + np.array([c * um - s * vm, s * um + c * vm])
            close = np.array([c * du - s * dv, s * du + c * dv, 0.0])
            score = float(top[i] - basket.floor_z) + 1.5 * depth + min(room, 0.03) + 0.03 * share - 0.3 * max(0.0, width - 0.07)
            out.append((score, x, y, float(top[i]), depth, close, opening, item))
    out.sort(key=lambda g: -g[0])
    grasps, taken = [], []
    for score, x, y, top, depth, close, opening, item in out:
        if any(np.hypot(x - px, y - py) < 0.03 and abs(close @ pc) > 0.85 for px, py, pc in taken):
            continue                                    # the same place and direction as a better one
        taken.append((x, y, close))
        ahead = np.array([x, y, 0.0]) / max(np.hypot(x, y), 1e-6)
        for tilt in TILTS:
            approach = np.sin(tilt) * ahead + np.array([0, 0, -np.cos(tilt)])
            tip = np.array([x, y, top - depth])        # where the fingertips end
            T = tool_pose(tip - approach * FINGER_REACH, approach, close)
            grasps.append(Grasp(T_base_tcp=T, width=opening, style="pinch", item=item, score=score - 0.02 * tilt))
        if len(grasps) >= limit:
            break
    return grasps
