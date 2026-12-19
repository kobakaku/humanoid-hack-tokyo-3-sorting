"""Where and how the two-finger gripper can take an item out of the basket.

Cans and caramel boxes are rigid and their sizes are known: the known shape is fitted to the points seen on the item,
and the fingers are aligned with the fitted axes, however the item leans. A chips bag has no fixed shape: the fingers
close along the normal of the surface that is seen, over the upper edge of a bag that leans, so that they pinch its
thickness. The flat face of a bag is wider than the gripper opens. A bag lying flat can only be squeezed from above
(the film folds up between the fingers); those grasps are marked style "squeeze" and come last.

Every grasp is checked as a set of points on the open gripper against the height of the pile and the basket walls,
also on the way in.

  find_grasps(frame, basket, items, kind=None) -> list of Grasp, best first
"""
import numpy as np

from scene_types import Grasp

CAN_R, CAN_H = 0.0365, 0.117                   # Pringles S [m]
CARAMEL = np.array([0.087, 0.045, 0.022])      # caramel box [m]
OPENING = 0.092                                # widest opening used (the pads are 95 mm apart fully open) [m]
FINGER_REACH = 0.032                           # the pads reach this far beyond the tool point [m]
PAD_MID = 0.0125                               # middle of the pads, beyond the tool point [m]
PAYLOAD = {"can": (0.12, 0.045), "bag": (0.21, 0.06), "caramel": (0.09, 0.03), None: (0.21, 0.06)}   # (hangs this far, radius)

CELL = 0.005                                   # cell of the height map [m]
TOUCH = 0.006                                  # the gripper may brush the pile this deep [m]
TOUCH_SOFT = 0.020                             # ... and press this deep into a chips bag, whose film gives way [m]
WALL_GAP = 0.006                               # gripper to basket wall [m]
WALL_LEAN = 0.20                               # the walls come in by this much per metre below the rim
MAX_TILT = 0.95                                # approach at most this far from straight down [rad]
TOWARDS_ROBOT = 0.25                           # the hand cannot come from beyond an item towards the robot more than this (cosine)
MAX_HITS = 0.09                                # share of the gripper points that may be inside the pile (loose items give way)
ON_SHAPE = 0.006                               # a point this close to the fitted surface belongs to it [m]
MIN_ON = 250                                   # fewest seen points a fitted shape must explain
FIT_ERROR, FIT_EMPTY = 0.005, 0.25             # accept a fitted shape up to this mean distance [m] and this share of it in seen-empty space


# ---------- the gripper as points in the tool frame (x approach, y closing) ----------

def _grid(x, y, z, step=0.014):
    ax = [np.linspace(a, b, max(2, int(np.ceil((b - a) / step)) + 1)) for a, b in (x, y, z)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def _gripper(opening):
    """Points on the fingers, the bars that carry them, and the gripper body, for this distance between the pads."""
    h = opening / 2
    parts = []
    for s in (-1, 1):
        pad = _grid((-0.007, 0.032), (h, h + 0.012), (-0.0145, 0.0145))
        bar = _grid((-0.055, -0.007), (h + 0.008, h + 0.016), (-0.008, 0.008))
        for p in (pad, bar):
            parts.append(p * [1, s, 1])
    body = _grid((-0.111, -0.042), (-0.030, 0.030), (-0.031, 0.031), 0.015)
    wrist = _grid((-0.17, -0.12), (-0.035, 0.035), (-0.035, 0.035), 0.025)
    return np.concatenate(parts + [body, wrist])


# ---------- fitting a known shape to the points seen ----------

def _sd_cylinder(p):
    q0 = np.hypot(p[..., 0], p[..., 1]) - CAN_R
    q1 = np.abs(p[..., 2]) - CAN_H / 2
    return np.hypot(np.maximum(q0, 0), np.maximum(q1, 0)) + np.minimum(np.maximum(q0, q1), 0)


def _sd_box(p):
    q = np.abs(p) - CARAMEL / 2
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def _surface(kind):
    """Points and outward normals on the surface of the shape."""
    P, N = [], []
    if kind == "can":
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        z = np.linspace(-CAN_H / 2, CAN_H / 2, 10)
        A, Z = [v.ravel() for v in np.meshgrid(a, z)]
        n = np.stack([np.cos(A), np.sin(A), 0 * A], 1)
        P.append(n * CAN_R + np.stack([0 * Z, 0 * Z, Z], 1))
        N.append(n)
        for s in (-1, 1):
            for r in (0.01, 0.022, 0.033):
                P.append(np.stack([r * np.cos(a), r * np.sin(a), np.full_like(a, s * CAN_H / 2)], 1))
                N.append(np.tile([0, 0, float(s)], (len(a), 1)))
    else:
        for k in range(3):
            i, j = [m for m in range(3) if m != k]
            u, v = [w.ravel() for w in np.meshgrid(np.linspace(-.48, .48, 9) * CARAMEL[i], np.linspace(-.48, .48, 9) * CARAMEL[j])]
            for s in (-1, 1):
                p, n = np.zeros((len(u), 3)), np.zeros((len(u), 3))
                p[:, i], p[:, j], p[:, k], n[:, k] = u, v, s * CARAMEL[k] / 2, s
                P.append(p)
                N.append(n)
    return np.concatenate(P), np.concatenate(N)


def _rotations(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def _turn(R, w):
    """R turned by the small rotation vectors w [K, 3] in the item frame."""
    a = np.maximum(np.linalg.norm(w, axis=1), 1e-9)[:, None, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    K = K - np.swapaxes(K, 1, 2)
    return R @ (np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * (K @ K))


def fit_shape(frame, points, kind, iters=18):
    """Pose of a can or a caramel box from the points seen on it.

    Points that do not belong to it are allowed (two cans seen as one item): the pose that explains the most points wins.
    Returns (R, centre, mean distance of the points on it, empty, covered, on) or None. on: which of `points` lie on it. empty: share of the visible side of the shape that
    lies where the camera sees past it. covered: share of it hidden behind something nearer (the item is buried).
    """
    sd = _sd_cylinder if kind == "can" else _sd_box
    rng = np.random.default_rng(0)
    pts = points[rng.choice(len(points), min(150, len(points)), replace=False)]
    starts = 40 + 20 * min(3, len(points) // 4000)               # more for a large patch: it may hold several
    cam = frame.T_base_cam[:3, 3]
    R = _rotations(starts)
    seeds = pts[rng.choice(len(pts), starts)]
    seeds[::2] = np.median(pts, 0)
    look = (seeds - cam) / np.linalg.norm(seeds - cam, axis=1, keepdims=True)
    c = seeds + look * rng.uniform(*((0.02, 0.058) if kind == "can" else (0.005, 0.025)), starts)[:, None]

    eps = 1e-5
    for it in range(iters):
        q = (pts[None] - c[:, None]) @ R                                  # points in the item frame [starts, N, 3]
        r = sd(q)
        g = np.stack([sd(q + eps * e) - r for e in np.eye(3)], -1) / eps   # slope of the distance in the item frame
        J = np.concatenate([-np.cross(q, g), -g @ np.swapaxes(R, 1, 2)], -1)
        w = 1 / (1 + (r / 0.006) ** 2) ** (1 if it < iters // 2 else 2)    # points far off the shape count less, later hardly at all
        JW = np.swapaxes(J * w[..., None], 1, 2)
        step = -np.linalg.solve(JW @ J + np.diag([2e-3] * 3 + [1.0] * 3), JW @ r[..., None])[..., 0]
        step[:, :3] = np.clip(step[:, :3], -0.4, 0.4)
        step[:, 3:] = np.clip(step[:, 3:], -0.015, 0.015)
        R, c = _turn(R, step[:, :3]), c + step[:, 3:]
    d = np.abs(sd((pts[None] - c[:, None]) @ R))
    on = d < ON_SHAPE
    share = on.mean(1)
    err = (d * on).sum(1) / np.maximum(on.sum(1), 1)
    sp, sn = _surface(kind)
    Tc = np.linalg.inv(frame.T_base_cam)
    best = None
    for k in np.argsort(-share):
        if share[k] < 0.3 * share.max() or share[k] * len(points) < MIN_ON:
            break
        p = sp @ R[k].T + c[k]
        facing = np.einsum("ni,ni->n", sn @ R[k].T, cam - p) > 0
        q = p[facing] @ Tc[:3, :3].T + Tc[:3, 3]
        u = np.rint(q[:, 0] / q[:, 2] * frame.K[0, 0] + frame.K[0, 2]).astype(int)
        v = np.rint(q[:, 1] / q[:, 2] * frame.K[1, 1] + frame.K[1, 2]).astype(int)
        ok = (u >= 0) & (u < frame.depth.shape[1]) & (v >= 0) & (v < frame.depth.shape[0])
        seen = frame.depth[v[ok], u[ok]]
        valid = seen > 0.1
        if valid.sum() < 20:
            continue
        gap = seen[valid] - q[ok, 2][valid]
        empty, covered = float((gap > 0.010).mean()), float((gap < -0.012).mean())
        cost = -share[k] + 1.5 * empty + err[k] / 0.02
        if best is None or cost < best[0]:
            best = (cost, R[k], c[k], float(err[k]), empty, covered)
    if best is None or best[3] > FIT_ERROR or best[4] > FIT_EMPTY:
        return None
    R, c, err, empty, covered = best[1:]
    return R, c, err, empty, covered, np.abs(sd((points - c) @ R)) < 2 * ON_SHAPE


def fit_all(frame, item):
    """Every can or caramel box in an item (things of one colour that touch are often seen as one item): list of fit_shape results."""
    out, pts = [], item.points
    while len(pts) >= MIN_ON and len(out) < 4:
        fit = fit_shape(frame, pts, item.kind)
        if fit is None:
            break
        out.append(fit)
        pts = pts[~fit[5]]
    return out


def looks_like_caramel(frame, item):
    """True if what is seen of the item is one whole flat face of the caramel box.

    Its back and ends are white, like the back of a chips bag, so colour alone does not tell them apart.
    """
    if len(item.points) < 150 or item.mask is None:
        return False
    mid = np.median(item.points, 0)
    if np.percentile(np.linalg.norm(item.points - mid, axis=1), 95) > 0.056:
        return False                                        # longer than the box
    fit = fit_shape(frame, item.points, "caramel")
    if fit is None:
        return False
    R, c, err, empty, covered, on = fit
    if on.mean() < 0.85 or err > 0.0025 or empty > 0.15 or covered > 0.45:
        return False
    q = (item.points - c) @ R                               # share of the two larger kinds of face that was seen
    for k in (2, 1):
        i, j = [m for m in range(3) if m != k]
        for side in (-1, 1):
            on = np.abs(q[:, k] - side * CARAMEL[k] / 2) < 0.004
            cells = {(int(a), int(b)) for a, b in zip((q[on, i] / CARAMEL[i] + 0.5) * 8, (q[on, j] / CARAMEL[j] + 0.5) * 5) if 0 <= a < 8 and 0 <= b < 5}
            if len(cells) >= 30:                            # 3/4 of the 40 cells of that face
                return True
    return False


# ---------- candidates: (middle of the pads, approach, closing, distance from the best place to hold it) ----------

def _rigid_candidates(kind, R, c):
    """Grips aligned with a fitted can or caramel box."""
    out = []
    if kind == "can":
        u = R[:, 2]
        e1 = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.95 else np.cross(u, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        closings = [np.cos(a) * e1 + np.sin(a) * e2 for a in np.linspace(0, np.pi, 12, endpoint=False)]
        slides = [(u, s) for s in (-0.035, -0.015, 0.0, 0.015, 0.035)]
    else:
        closings = [R[:, 1], R[:, 2]]
        slides = [(R[:, 0], s) for s in (-0.025, 0.0, 0.025)]
        # a box lying flat is only 22 mm high: the pads may hold its upper part only
    for close in closings:
        f1 = np.array([0, 0, -1.0]) + close[2] * close      # the most downward direction square to the closing one
        if np.linalg.norm(f1) < 0.3:
            continue
        f1 /= np.linalg.norm(f1)
        f2 = np.cross(close, f1)
        for t in np.radians([0, -15, 15, -30, 30, -45, 45]):
            a = np.cos(t) * f1 + np.sin(t) * f2
            if a[2] > -np.cos(MAX_TILT):
                continue
            for d, s in slides:
                for lift in ((0.0, 0.012) if kind == "can" else (0.0, 0.008, 0.016)):   # the pads may stop this much short of the middle
                    out.append((c + d * s - a * lift, a, close, abs(s) + lift))
    return out


def _bag_candidates(points, rng):
    """Pinches over the edge of a leaning bag: the fingers close along the normal of the surface that is seen."""
    out = []
    pts = points[rng.choice(len(points), min(1500, len(points)), replace=False)]
    centre = np.median(pts, 0)
    for q in pts[rng.choice(len(pts), min(70, len(pts)), replace=False)]:
        near = pts[np.linalg.norm(pts - q, axis=1) < 0.022]
        if len(near) < 12:
            continue
        m = near.mean(0)
        _, s, vt = np.linalg.svd(near - m, full_matrices=False)
        n = vt[2] * (np.sign(vt[2][2]) or 1.0)
        if s[2] > 0.45 * s[1] or n[2] > np.cos(np.radians(22)):
            continue                                        # not a surface, or lying flat
        down = np.array([0, 0, -1.0]) + n[2] * n
        down /= np.linalg.norm(down)
        across = np.cross(n, down)
        for t in np.radians([0, -25, 25]):
            a = np.cos(t) * down + np.sin(t) * across
            if a[2] > -np.cos(MAX_TILT):
                continue
            for half in (0.006, 0.016):                     # half the thickness is not known: the seen side to the middle
                out.append((m - n * half, a, n, 0.4 * float(np.linalg.norm([(q - centre) @ across, (q - centre) @ down]))))
    return out


def _squeeze_candidates(points):
    """Last resort for a bag lying flat: press the open fingers down on both sides of a bulge and close."""
    out = []
    centre = np.median(points, 0)
    top = np.percentile(points[:, 2], 90)
    ring = [np.zeros(3)] + [0.03 * np.array([np.cos(a), np.sin(a), 0]) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    for deg in range(0, 180, 30):
        close = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
        for off in ring:
            p = centre + off
            near = points[np.hypot(points[:, 0] - p[0], points[:, 1] - p[1]) < 0.02]
            if len(near) < 20:
                continue
            z = float(np.median(near[:, 2]))
            out.append((np.array([p[0], p[1], z - 0.004]), np.array([0, 0, -1.0]), close, max(0.0, top - z) + float(np.linalg.norm(off))))
    return out


# ---------- checking against the pile ----------

class Pile:
    """Height of everything seen, on a grid, and which item is on top in each cell."""

    def __init__(self, frame, basket, items):
        pts, pix = frame.points()
        r = float(np.linalg.norm(basket.size)) / 2 + 0.12
        self.lo = np.asarray(basket.center) - r
        n = int(np.ceil(2 * r / CELL))
        ij = np.floor((pts[:, :2] - self.lo) / CELL).astype(int)
        ok = ((ij >= 0) & (ij < n)).all(1) & (pts[:, 2] < basket.rim_z + 0.22)
        ij, z, pix = ij[ok], pts[ok, 2], pix[ok]
        H = np.full((n, n), -np.inf)
        np.maximum.at(H, (ij[:, 0], ij[:, 1]), z)
        label = np.full(frame.depth.shape, -1)
        for k, it in enumerate(items or []):
            if it.mask is not None:
                label[it.mask] = k
        self.owner = np.full((n, n), -1)
        top = z >= H[ij[:, 0], ij[:, 1]] - 0.008
        self.owner[ij[top, 0], ij[top, 1]] = label[pix[top, 0], pix[top, 1]]
        for _ in range(14):                     # cells nobody saw lie behind something: they take the lowest seen neighbour
            empty = np.isinf(H)
            if not empty.any():
                break
            best = np.full_like(H, np.inf)
            for ax in (0, 1):
                for sh in (1, -1):
                    nb = np.roll(H, sh, ax)
                    best = np.where(np.isinf(nb), best, np.minimum(best, nb))
            fill = empty & ~np.isinf(best)
            H[fill] = best[fill]
        H[np.isinf(H)] = basket.floor_z
        self.H, self.n, self.basket = H, n, basket
        kinds = np.array([it.kind == "bag" for it in (items or [])] + [False])
        self.soft = kinds[self.owner]                # cells where a bag is on top (owner -1 takes the last entry: not soft)

    def cells_on(self, sd, R, c):
        """Cells whose top lies on a fitted shape."""
        g = self.lo[None, None] + (np.stack(np.meshgrid(np.arange(self.n), np.arange(self.n), indexing="ij"), -1) + 0.5) * CELL
        return np.abs(sd((np.concatenate([g, self.H[..., None]], -1) - c) @ R)) < 0.012

    def check(self, P, mine, inside):
        """For gripper points P [G, M, 3]: share inside other things, share under the item itself, and touching a wall.

        mine: cells where the item being taken is on top. inside(P, depth below the seen surface) -> True where a point is inside that item.
        """
        ij = np.clip(np.floor((P[..., :2] - self.lo) / CELL).astype(int), 0, self.n - 1)
        below = self.H[ij[..., 0], ij[..., 1]] - P[..., 2]
        own = mine[ij[..., 0], ij[..., 1]]
        soft = self.soft[ij[..., 0], ij[..., 1]]
        hits = np.where(own, inside(P, below), below > np.where(soft, TOUCH_SOFT, TOUCH))
        under = (below > TOUCH) & own & ~hits
        b = self.basket
        c, s = np.cos(b.yaw), np.sin(b.yaw)
        d = P[..., :2] - b.center
        u, v = np.abs(c * d[..., 0] + s * d[..., 1]), np.abs(-s * d[..., 0] + c * d[..., 1])
        room = WALL_GAP + WALL_LEAN * np.maximum(0, b.rim_z - P[..., 2])
        low = P[..., 2] < (b.clear_z or b.rim_z) + 0.01
        wall = (low & ((u > b.size[0] / 2 - room) | (v > b.size[1] / 2 - room))).any(-1)
        return hits.mean(-1), under.mean(-1), wall


def find_grasps(frame, basket, items=None, kind=None, limit=40):
    """Grasps in the basket, best first. kind: only grasps on items of that kind."""
    pile = Pile(frame, basket, items)
    rng = np.random.default_rng(0)
    found = []
    for index, item in enumerate(items or []):
        if len(item.points) < 60 or item.kind is None or (kind is not None and item.kind != kind):
            continue
        jobs = []                                           # (style, candidates, inside, cells, covered, sure)
        if item.kind in ("can", "caramel"):
            sd = _sd_cylinder if item.kind == "can" else _sd_box
            for R, c, err, empty, covered, _ in fit_all(frame, item):
                if basket.floor_z - 0.05 < c[2] < basket.rim_z + 0.12:
                    jobs.append(("body", _rigid_candidates(item.kind, R, c), lambda P, below, R=R, c=c, sd=sd: sd((P - c) @ R) < -0.002,
                                 pile.cells_on(sd, R, c), covered, 1.0 - 0.3 * err / FIT_ERROR - empty))
        else:
            film = lambda P, below: (below > 0) & (below < 0.012)
            jobs = [("pinch", _bag_candidates(item.points, rng), film, pile.owner == index, 0.0, 1.0),
                    ("squeeze", _squeeze_candidates(item.points), film, pile.owner == index, 0.0, 1.0)]
        for style, cands, inside, mine, covered, sure in jobs:
            # the left arm reaches from the robot's side: an approach that points back at the robot cannot be reached
            cands = [k for k in cands if k[1][:2] @ k[0][:2] / max(np.linalg.norm(k[0][:2]), 1e-6) > -TOWARDS_ROBOT]
            if not cands:
                continue
            opening = OPENING if style != "squeeze" else 0.085
            tool = _gripper(opening)
            mid, A, C = (np.array([k[j] for k in cands]) for j in range(3))
            Ts = np.tile(np.eye(4), (len(cands), 1, 1))             # x approach, y closing (square to it), z
            Ts[:, :3, 0], Ts[:, :3, 1], Ts[:, :3, 2], Ts[:, :3, 3] = A, C, np.cross(A, C), mid - A * PAD_MID
            hits, under, wall = np.zeros(len(Ts)), np.zeros(len(Ts)), np.zeros(len(Ts), bool)
            for back in (0.0, 0.03, 0.06):                  # at the grasp and on the way in
                P = tool @ np.swapaxes(Ts[:, :3, :3], 1, 2) + (Ts[:, :3, 3] - Ts[:, :3, 0] * back)[:, None]
                h, un, wl = pile.check(P, mine, inside)
                hits, under, wall = np.maximum(hits, h), np.maximum(under, un), wall | wl
            ok = ~wall & (hits <= (MAX_HITS if style != "squeeze" else 0.10))
            for g in np.nonzero(ok)[0]:
                p, a, close, off = cands[g]
                tilt = float(np.arccos(np.clip(-a[2], -1, 1)))
                out_ = float(a[:2] @ p[:2] / max(np.linalg.norm(p[:2]), 1e-6))     # leaning away from the robot is easier to reach
                score = sure - 6 * hits[g] - 0.8 * under[g] - 5 * off - 0.25 * tilt - 0.8 * covered + 1.5 * (p[2] - basket.rim_z) + 0.2 * out_
                if style == "squeeze":
                    score -= 3.0
                found.append((float(score), Ts[g], opening, style, item))
    found.sort(key=lambda f: -f[0])
    out = []
    for score, T, opening, style, item in found:
        if any(o.item is item and np.linalg.norm(o.T_base_tcp[:3, 3] - T[:3, 3]) < 0.02 and o.T_base_tcp[:3, 0] @ T[:3, 0] > 0.97
               and abs(o.T_base_tcp[:3, 1] @ T[:3, 1]) > 0.95 for o in out):
            continue                                        # nearly the same as a better one
        out.append(Grasp(T_base_tcp=T, width=opening, style=style, item=item, score=score))
        if len(out) >= limit:
            break
    return out
