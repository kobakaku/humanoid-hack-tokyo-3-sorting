"""Where the two-finger gripper can take something out of the basket, from the height of the pile seen from above.

No item model is used. A grasp is a place where something narrow enough stands up between two free slots:
the fingers go down on both sides of it and close. That is how a chips bag is taken (a fold, an edge or the
sealed end that sticks up; the flat face is wider than the gripper opens), and it also fits a can lying or
standing and a small box.

  find_grasps(frame, basket, items=None, kind=None) -> list of Grasp, best first
"""
import numpy as np

from kinematics import tool_pose
from scene_types import Grasp

CELL = 0.004            # cell of the height map [m]
OPENING = 0.085         # the Dex1-1 opens this far [m]
PAD_HALF = 0.0145       # half width of a finger pad, across the closing direction [m]
FINGER_THICK = 0.016    # thickness of a finger along the closing direction [m]
FINGER_REACH = 0.032    # the pads reach this far beyond the tool point [m]
DEPTHS = (0.018, 0.025, 0.035, 0.045, 0.055)   # how far the fingertips may go below the top of what is taken [m]
GROWTH = 0.006          # gripped width may grow this much from one depth to the next; more means the widest part is still below [m]
SLOT_MARGIN = 0.006     # free space on each side of what is taken, before the finger [m]
MIN_WIDTH, MAX_WIDTH = 0.004, OPENING - 0.012
EDGE = 0.045            # at the rim, the tool point stays this far inside the basket opening [m]
WALL_LEAN = 0.20        # the basket walls come in by this much per metre below the rim
ANGLES = 12             # closing directions tried, over 180 degrees
TILTS = (0.0, 0.45)     # approach straight down, and leaning away from the robot [rad]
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


def _run(F, u, v, du, dv, depth, top=None):
    """Solid run through cell (u, v) along (du, dv): cells to the left and right that reach above top - depth."""
    nu, nv = F.shape
    reach = int(np.ceil((OPENING / 2 + FINGER_THICK) / CELL))
    pad = np.arange(-int(PAD_HALF / CELL), int(PAD_HALF / CELL) + 1)
    def h(k):
        uu = np.rint(u + k * du - pad * dv).astype(int)
        vv = np.rint(v + k * dv + pad * du).astype(int)
        ok = (uu >= 0) & (uu < nu) & (vv >= 0) & (vv < nv)
        return np.inf if not ok.all() else float(F[uu, vv].max())
    top = h(0) if top is None else top
    if h(0) <= top - depth:
        return None
    left = right = 0
    while left < reach and h(-(left + 1)) > top - depth:
        left += 1
    while right < reach and h(right + 1) > top - depth:
        right += 1
    return left, right, top


def _centre_sideways(F, u, v, du, dv, depth, top):
    """Shift (in cells, across the closing direction) to the middle of what is gripped.

    A can is round: off its axis the pads meet a slope and squeeze it out. Where the gripped width is the same all
    along (an edge of a bag, the side of a box) nothing changes.
    """
    span = int(0.024 / CELL)
    widths = {}
    for k in range(-span, span + 1):
        r = _run(F, u - k * dv, v + k * du, du, dv, depth, top)
        widths[k] = 0 if r is None else r[0] + r[1] + 1
    if widths[0] == 0:
        return 0.0
    lo = hi = 0
    while lo - 1 >= -span and widths[lo - 1] > 0:
        lo -= 1
    while hi + 1 <= span and widths[hi + 1] > 0:
        hi += 1
    if lo == -span and hi == span:      # the same thing goes on to both sides: an edge, not a round thing
        return 0.0
    return (lo + hi) / 2.0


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
    seen = ~np.isnan(H)
    cand = np.argwhere(seen)
    edge = int(EDGE / CELL)
    cand = cand[(cand[:, 0] >= edge) & (cand[:, 0] < nu - edge) & (cand[:, 1] >= edge) & (cand[:, 1] < nv - edge)]
    if not len(cand):
        return []
    cand = cand[np.argsort(-F[cand[:, 0], cand[:, 1]])][:: max(1, len(cand) // 900)]   # spread over the pile, highest first
    reach = int(np.ceil((OPENING / 2 + FINGER_THICK) / CELL))
    steps = np.arange(-reach, reach + 1)
    pad = np.arange(-int(PAD_HALF / CELL), int(PAD_HALF / CELL) + 1)
    out = []
    for a in range(ANGLES):
        th = np.pi * a / ANGLES
        du, dv = np.cos(th), np.sin(th)                # closing direction in map axes
        # heights along the closing direction for every candidate, taking the highest across the pad width
        U = cand[:, 0, None, None] + np.rint(steps[None, :, None] * du - pad[None, None, :] * dv).astype(int)
        V = cand[:, 1, None, None] + np.rint(steps[None, :, None] * dv + pad[None, None, :] * du).astype(int)
        inside = (U >= 0) & (U < nu) & (V >= 0) & (V < nv)
        prof = np.where(inside, F[np.clip(U, 0, nu - 1), np.clip(V, 0, nv - 1)], np.inf).max(2)   # outside the opening is wall
        mid = len(steps) // 2
        top = prof[:, mid]
        n = len(cand)
        W = np.zeros((len(DEPTHS), n))
        OK = np.zeros((len(DEPTHS), n), bool)
        ROOM = np.zeros((len(DEPTHS), n))
        LR = np.zeros((len(DEPTHS), 2, n), int)
        for d_i, depth in enumerate(DEPTHS):
            solid = prof > (top - depth)[:, None]      # cells that reach above the fingertip level
            # extent of the solid run through the centre
            left = np.zeros(n, int)
            right = np.zeros(n, int)
            alive_l = np.ones(n, bool)
            alive_r = np.ones(n, bool)
            for k in range(1, mid + 1):
                alive_l &= solid[:, mid - k]
                alive_r &= solid[:, mid + k]
                left += alive_l
                right += alive_r
            width = (left + right + 1) * CELL
            # finger slots: the cells just outside the run, one finger thick, must be below the fingertip level
            need = int(np.ceil((SLOT_MARGIN + FINGER_THICK) / CELL))
            free = np.ones(n, bool)
            room = np.full(n, np.inf)
            for k in range(1, need + 1):
                li = np.clip(mid - left - k, 0, len(steps) - 1)
                ri = np.clip(mid + right + k, 0, len(steps) - 1)
                hl, hr = prof[np.arange(n), li], prof[np.arange(n), ri]
                free &= (mid - left - k >= 0) & (mid + right + k < len(steps))
                room = np.minimum(room, np.minimum(top - depth - hl, top - depth - hr))
            W[d_i], ROOM[d_i], LR[d_i, 0], LR[d_i, 1] = width, room, left, right
            OK[d_i] = free & (room > 0.002) & (width >= MIN_WIDTH) & (width <= MAX_WIDTH)
        # The fingers go as deep as they can. A grip is refused where the width is still growing at that depth:
        # the widest part of a round thing is further down, and pads above it squeeze the thing out.
        for i in range(n):
            ks = np.nonzero(OK[:, i])[0]
            if not len(ks):
                continue
            k = int(ks[-1])
            if k > 0 and W[k, i] - W[k - 1, i] > GROWTH:
                continue
            depth, left, right = DEPTHS[k], LR[k, 0], LR[k, 1]
            width, room = W[k], ROOM[k]
            if True:
                # centre the tool on the run
                off = (right[i] - left[i]) / 2 * CELL
                side = _centre_sideways(F, cand[i, 0], cand[i, 1], du, dv, depth, float(top[i])) * CELL
                um = (cand[i, 0] + 0.5) * CELL - hu + off * du - side * dv
                vm = (cand[i, 1] + 0.5) * CELL - hv + off * dv + side * du
                inset = EDGE + WALL_LEAN * max(0.0, basket.rim_z - (float(top[i]) - depth))   # the walls lean inwards further down
                if abs(um) > hu - inset or abs(vm) > hv - inset:
                    continue
                x, y = basket.center + np.array([c * um - s * vm, s * um + c * vm])
                close = np.array([c * du - s * dv, s * du + c * dv, 0.0])
                k_item = int(owner[cand[i, 0], cand[i, 1]])
                item = items[k_item] if items and k_item >= 0 else None
                if kind is not None and (item is None or item.kind != kind):
                    continue
                score = float(top[i] - basket.floor_z) + 2.0 * min(float(room[i]), 0.03) + 0.5 * depth - 0.3 * abs(float(width[i]) - 0.04)
                out.append((score, x, y, float(top[i]), depth, close, float(width[i]), item))
    out.sort(key=lambda g: -g[0])
    grasps, taken = [], []
    for score, x, y, top, depth, close, width, item in out:
        if any(np.hypot(x - px, y - py) < 0.03 and abs(close @ pc) > 0.85 for px, py, pc in taken):
            continue                                    # the same place and direction as a better one
        taken.append((x, y, close))
        ahead = np.array([x, y, 0.0]) / max(np.hypot(x, y), 1e-6)
        for tilt in TILTS:
            approach = np.sin(tilt) * ahead + np.array([0, 0, -np.cos(tilt)])
            tip = np.array([x, y, top - depth])        # where the fingertips end
            T = tool_pose(tip - approach * FINGER_REACH, approach, close)
            grasps.append(Grasp(T_base_tcp=T, width=min(OPENING, width + 0.03), style="pinch", item=item, score=score - 0.02 * tilt))
        if len(grasps) >= limit:
            break
    return grasps
