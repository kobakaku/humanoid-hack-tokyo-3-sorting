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
import cv2
import numpy as np

from scene_types import Grasp, Item

CAN_R, CAN_H = 0.0365, 0.117                   # Pringles S [m]
CARAMEL = np.array([0.087, 0.045, 0.022])      # caramel box [m]
OPENING = 0.085                                # widest opening used: the real Dex1-1 opens to 85 mm (the model says 95) [m]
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
BOX_MATCH, BOX_GOES_ON = 0.70, 0.35            # a caramel box: this much of its seen side fits, and at most this much of the surface goes on past its edges
BOX_SCORE = 0.55                               # fit minus what speaks against it: real boxes get 0.67 and more, flat bits of bags 0.5 and less
BOX_TOL = 0.008                                # depth agreement on the box surface (the real camera is noisier than the simulated one) [m]
NEAR = 110                                     # points used per place looked at
BAG_DEPTH = 0.025                              # a pinch on a bag holds this much bag above the point between the pads, or counts as shallow [m]
TOWARDS_LEFT = 0.45                            # largest leftward component of the approach, seen from the waist towards the item
BURIED_SOFT, BURIED_HITS = 0.045, 0.18           # an ordered item with things around it: the fingers may push this deep into bags, and this share may be in the pile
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


def _normals(frame, step=3):
    """Base-frame surface normal per pixel (towards the camera) from depth differences; NaN at depth edges."""
    h, w = frame.depth.shape
    v, u = np.mgrid[0:h, 0:w]
    z = np.where(frame.depth > 0.1, frame.depth, np.nan)
    P = np.stack([(u - frame.K[0, 2]) / frame.K[0, 0] * z, (v - frame.K[1, 2]) / frame.K[1, 1] * z, z], -1)
    du, dv = np.full_like(P, np.nan), np.full_like(P, np.nan)
    du[:, step:-step] = P[:, 2 * step:] - P[:, :-2 * step]
    dv[step:-step] = P[2 * step:] - P[:-2 * step]
    n = np.cross(dv, du)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    n[(np.abs(du[..., 2]) > 0.02) | (np.abs(dv[..., 2]) > 0.02)] = np.nan
    n *= -np.sign(np.sum(n * P, -1, keepdims=True))
    return n @ frame.T_base_cam[:3, :3].T


def find_caramels(frame, basket, items, spacing=12):
    """Caramel boxes found by their shape alone, whatever item they were counted to: list of (mask, R, centre, score).

    A pose counts if most of the side of the box that faces the camera is where the depth says a surface is, and the
    surface does not simply go on past the edges of the box (a flat patch of a bag would fit otherwise).
    """
    pts, pix = frame.points()
    c, s = np.cos(basket.yaw), np.sin(basket.yaw)
    d = pts[:, :2] - basket.center
    ok = (np.abs(c * d[:, 0] + s * d[:, 1]) < basket.size[0] / 2) & (np.abs(-s * d[:, 0] + c * d[:, 1]) < basket.size[1] / 2) \
        & (pts[:, 2] > basket.floor_z - 0.02) & (pts[:, 2] < basket.rim_z + 0.12)
    green = np.zeros(frame.depth.shape, bool)
    for it in items:                                        # a can is told by its colour: no need to look there
        if it.kind == "can" and it.mask is not None:
            green |= it.mask
    ok &= ~green[pix[:, 0], pix[:, 1]]
    pts, pix = pts[ok], pix[ok]
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    inb = hsv[pix[:, 0], pix[:, 1]]
    warm = inb[(inb[:, 1] > 110) & (inb[:, 2] > 60) & (inb[:, 0] >= 12) & (inb[:, 0] <= 34), 0]
    bag_hue = float(np.median(warm)) if len(warm) > 500 else 25.0
    hb = hsv.astype(np.int16)
    orange_px = (hb[..., 1] > 110) & (hb[..., 2] > 60) & (hb[..., 0] >= 8) & (hb[..., 0] <= bag_hue - 4)
    # the orange of the box, and the white of its label next to it (white alone is the basket and the backs of the bags)
    boxlike = orange_px | ((hb[..., 1] < 60) & (hb[..., 2] > 150) & (cv2.dilate(orange_px.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0))
    boxlike = cv2.dilate(boxlike.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    N = _normals(frame)
    grid = np.full(frame.depth.shape, -1)
    grid[pix[:, 0], pix[:, 1]] = np.arange(len(pix))
    cam = frame.T_base_cam[:3, 3]
    rng = np.random.default_rng(0)
    sp, sn = _surface("caramel")
    half = CARAMEL / 2
    turns = np.radians(np.arange(0, 180, 45))
    ring = np.concatenate([np.stack([k, v], 1) for k, v in ((np.linspace(-1, 1, 12), np.full(12, 1.0)), (np.linspace(-1, 1, 12), np.full(12, -1.0)),
                                                            (np.full(8, 1.0), np.linspace(-1, 1, 8)), (np.full(8, -1.0), np.linspace(-1, 1, 8)))])
    Rs, cs, near = [], [], []
    for i in grid[::spacing, ::spacing].ravel():
        if i < 0 or not boxlike[pix[i, 0], pix[i, 1]] or np.isnan(N[pix[i, 0], pix[i, 1]]).any():
            continue
        n, (v0, u0) = N[pix[i, 0], pix[i, 1]], pix[i]
        win = grid[max(0, v0 - 66):v0 + 67, max(0, u0 - 66):u0 + 67].ravel()
        win = pts[win[win >= 0]]
        win = win[np.linalg.norm(win - pts[i], axis=1) < 0.055]
        if len(win) < 60:
            continue
        near.append(win[rng.choice(len(win), NEAR, replace=len(win) < NEAR)])
        e = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
        e /= np.linalg.norm(e)
        g = np.cross(n, e)
        for k in (2, 1):                                    # which side of the box faces the camera here: 87x45 or 87x22
            for t in turns:
                x = np.cos(t) * e + np.sin(t) * g
                y = np.cross(n, x)
                Rs.append(np.stack([x, y, n], 1) if k == 2 else np.stack([x, n, -y], 1))
                cs.append(pts[i] - n * half[k])
    if not near:
        return []
    R, ct = np.array(Rs, np.float32), np.array(cs, np.float32)
    near = np.repeat(np.array(near, np.float32), 2 * len(turns), 0)
    for it in range(12):
        if it in (3, 7):                                         # go on only with what is coming to rest on enough points
            r = np.abs(_sd_box((near - ct[:, None]) @ R))
            keep = (r < 0.004).mean(1) > (0.2 if it == 3 else 0.3)
            R, ct, near = R[keep], ct[keep], near[keep]
            if not len(R):
                return []
        q = (near - ct[:, None]) @ R
        r = _sd_box(q)
        gr = np.stack([_sd_box(q + 1e-5 * a) - r for a in np.eye(3)], -1) / 1e-5
        J = np.concatenate([np.cross(gr, q), -gr @ np.swapaxes(R, 1, 2)], -1)
        JW = np.swapaxes(J * (1 / (1 + (r / 0.005) ** 2) ** 2)[..., None], 1, 2)
        st = -np.linalg.solve(JW @ J + np.diag([2e-3] * 3 + [0.3] * 3), JW @ r[..., None])[..., 0]
        R, ct = _turn(R, np.clip(st[:, :3], -0.3, 0.3)), ct + np.clip(st[:, 3:], -0.01, 0.01)
    # how much of the side that faces the camera is where the depth says a surface is
    depth = np.where(frame.depth > 0.1, frame.depth, 9.0)
    Tc = np.linalg.inv(frame.T_base_cam)
    fx, fy, cx, cy = frame.K[0, 0], frame.K[1, 1], frame.K[0, 2], frame.K[1, 2]
    hh, ww = depth.shape

    def gap(p):
        """Measured depth minus the depth of points p [..., 3]; far out of range outside the picture."""
        q = p @ Tc[:3, :3].T + Tc[:3, 3]
        u = np.rint(q[..., 0] / q[..., 2] * fx + cx).astype(int)
        v = np.rint(q[..., 1] / q[..., 2] * fy + cy).astype(int)
        inside = (u >= 0) & (u < ww) & (v >= 0) & (v < hh)
        return np.where(inside, depth[np.clip(v, 0, hh - 1), np.clip(u, 0, ww - 1)] - q[..., 2], -9.0)

    p = sp @ np.swapaxes(R, 1, 2) + ct[:, None]
    to = cam - p
    face = np.sum((sn @ np.swapaxes(R, 1, 2)) * to, -1) / np.linalg.norm(to, axis=-1) > 0.15
    gp = gap(p)
    seen_in = ((gp > -8) & face).sum(1) / np.maximum(face.sum(1), 1)     # share of the facing side inside the picture
    face &= gp > -8
    count = np.maximum(face.sum(1), 1)
    match, through = ((np.abs(gp) < BOX_TOL) & face).sum(1) / count, ((gp > BOX_TOL + 0.004) & face).sum(1) / count
    found = []
    for j in np.nonzero((match > BOX_MATCH) & (through < 0.15) & (seen_in > 0.9))[0]:
        R1, c1 = R[j], ct[j]
        go_on, total = 0, 0                                 # past the edges of every face that is seen: does the surface go on?
        look = (cam - c1) / np.linalg.norm(cam - c1)
        for k in range(3):
            side = np.sign(R1[:, k] @ look)
            if abs(R1[:, k] @ look) < 0.3:
                continue
            a1, a2 = [m for m in range(3) if m != k]
            q = np.zeros((len(ring), 3))
            q[:, a1], q[:, a2], q[:, k] = ring[:, 0] * (half[a1] + 0.008), ring[:, 1] * (half[a2] + 0.008), side * half[k]
            g = gap(q @ R1.T + c1)
            g = g[g > -8]                                   # outside the picture: unknown
            go_on, total = go_on + int((np.abs(g) < BOX_TOL - 0.001).sum()), total + len(g)
        if total and go_on / total <= BOX_GOES_ON:
            found.append((match[j] - go_on / total - through[j], R1, c1))
    found.sort(key=lambda f: -f[0])
    # colour as a second check: the box is orange in front and white behind; a bag is yellow. The hues are measured
    # against the bags in the same picture, since the camera and the light shift them.
    out = []
    for score, R1, c1 in found:
        if score < BOX_SCORE:
            break
        if any(np.linalg.norm(c1 - o[2]) < 0.05 for o in out):
            continue
        on = np.abs(_sd_box((pts - c1) @ R1)) < 0.005
        h = hsv[pix[on, 0], pix[on, 1]]
        vivid = (h[:, 1] > 110) & (h[:, 2] > 60)
        orange = float((vivid & (h[:, 0] >= 8) & (h[:, 0] <= bag_hue - 4)).mean()) if len(h) else 0.0     # not the red print
        yellow = float((vivid & (h[:, 0] >= bag_hue - 2) & (h[:, 0] <= bag_hue + 7)).mean()) if len(h) else 1.0
        white = float(((h[:, 1] < 60) & (h[:, 2] > 150)).mean()) if len(h) else 0.0
        by_colour = any(it.kind == "caramel" and it.score >= 0.8 and it.mask is not None and (it.mask[pix[on, 0], pix[on, 1]]).mean() > 0.5 for it in items)
        corners = (np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half) @ R1.T + c1
        d = corners[:, :2] - basket.center
        inside = (np.abs(c * d[:, 0] + s * d[:, 1]) < basket.size[0] / 2 - 0.005).all() and (np.abs(-s * d[:, 0] + c * d[:, 1]) < basket.size[1] / 2 - 0.005).all()
        if not inside:
            continue                                        # a box that would stick into the basket wall is the wall
        if not (by_colour or (orange >= 0.5 and yellow <= 0.3) or (orange >= 0.35 and yellow <= 0.12)):   # the box's label is partly white
            continue                                        # white parts (labels) and yellow-orange bag print are not enough
        mask = np.zeros(frame.depth.shape, bool)
        mask[pix[on, 0], pix[on, 1]] = True
        out.append((mask, R1, c1, float(score)))
    return out


def take_out_caramels(frame, basket, items):
    """items with every caramel box found by shape as an item of its own, cut out of what it was counted to.

    An item read as caramel by its colour alone, where no box shape is, becomes doubtful (it is often a piece of a bag).
    """
    boxes = find_caramels(frame, basket, items)
    out = []
    for it in items:
        if it.mask is not None and boxes:
            cut = it.mask.copy()
            for mask, *_ in boxes:
                cut &= ~mask
            if cut.sum() < it.mask.sum():
                if cut.sum() < max(300, 0.35 * it.mask.sum()):
                    continue                                # it was the box
                it.mask, it.points = cut, frame.points(cut)[0]
        if it.kind == "caramel":                            # read as a caramel box by colour, but no box shape is there
            it.score = min(it.score, 0.6)
        out.append(it)
    for mask, R, c, score in boxes:
        pts = frame.points(mask)[0]
        if len(pts) >= 100:
            out.append(Item(kind="caramel", points=pts, mask=mask, score=0.9))
    return out


# ---------- candidates: (middle of the pads, approach, closing, distance from the best place to hold it) ----------

def _leftward(a, p):
    """Component of the approach a that points to the left, in the frame that looks from the waist towards p."""
    f = np.asarray(p[:2], float) / max(np.linalg.norm(p[:2]), 1e-6)
    return float(-f[1] * a[0] + f[0] * a[1])


def _rigid_candidates(kind, R, c):
    """Grips aligned with a fitted can or caramel box."""
    out = []
    if kind == "can":
        u = R[:, 2]
        e1 = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.95 else np.cross(u, [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        closings = [np.cos(a) * e1 + np.sin(a) * e2 for a in np.linspace(0, np.pi, 12, endpoint=False)]
        slides = [(u, s) for s in (-0.026, -0.013, 0.0, 0.013, 0.026)]   # as far as the 64 mm pads stay on the 117 mm can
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
            # how far the bag goes on above this point, towards the palm: the pads (32 mm each way) should hold bag over most of their length
            r = pts - m
            strip = (np.abs(r @ n) < 0.015) & (np.abs(r @ np.cross(n, a)) < 0.015)
            above = float(np.percentile(r[strip] @ -a, 95)) if strip.sum() > 5 else 0.0
            shallow = max(0.0, BAG_DEPTH - above)
            for half in (0.006, 0.016):                     # half the thickness is not known: the seen side to the middle
                out.append((m - n * half, a, n, 0.4 * float(np.linalg.norm([(q - centre) @ across, (q - centre) @ down])) + 2.0 * shallow))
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

    def __init__(self, frame, basket, items, touch_soft=TOUCH_SOFT):
        self.touch_soft = touch_soft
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
        hits = np.where(own, inside(P, below), below > np.where(soft, self.touch_soft, TOUCH))
        under = (below > TOUCH) & own & ~hits
        b = self.basket
        c, s = np.cos(b.yaw), np.sin(b.yaw)
        d = P[..., :2] - b.center
        u, v = np.abs(c * d[..., 0] + s * d[..., 1]), np.abs(-s * d[..., 0] + c * d[..., 1])
        room = WALL_GAP + WALL_LEAN * np.maximum(0, b.rim_z - P[..., 2])
        low = P[..., 2] < (b.clear_z or b.rim_z) + 0.01
        wall = (low & ((u > b.size[0] / 2 - room) | (v > b.size[1] / 2 - room))).any(-1)
        return hits.mean(-1), under.mean(-1), wall


def find_grasps(frame, basket, items=None, kind=None, limit=40, buried=False):
    """Grasps in the basket, best first. kind: only grasps on items of that kind.

    buried: for an item that must be taken although bags lie around or on it: the fingers may push further into the bags
    (never into cans, caramel boxes or the basket), and smaller visible parts count.
    """
    pile = Pile(frame, basket, items, BURIED_SOFT if buried else TOUCH_SOFT)
    max_hits = BURIED_HITS if buried else MAX_HITS
    rng = np.random.default_rng(0)
    found = []
    for index, item in enumerate(items or []):
        if len(item.points) < (30 if buried else 60) or item.kind is None or (kind is not None and item.kind != kind):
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
            # nor can it come from the right and point to the left (the left hand would have to reach across)
            cands = [k for k in cands if _leftward(k[1], k[0]) < TOWARDS_LEFT]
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
            ok = ~wall & (hits <= (max_hits if style != "squeeze" else max(0.10, max_hits)))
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
