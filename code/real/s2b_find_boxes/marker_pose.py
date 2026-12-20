"""Pose of each box marker in the head camera optical frame, from one D435 frame.

Marker IDs, sizes and box numbers come from code/real/config/markers.yaml. Depth is only a check on the size, except
for an ID in two sections (a box marker and the basket marker, of different sizes): it is posed at both sizes and the
size whose pose z agrees with the measured depth is kept (neither, or no depth: dropped). Each pose has its kind.

  from real.s2b_find_boxes.marker_pose import MarkerPoser   # with code/ on sys.path
  poser = MarkerPoser()                       # reads config/markers.yaml
  poses = poser.detect(rgb, K, depth)         # list[real.types.MarkerPose]; depth optional

  basket_pose(rgb, K, depth, q)               # the basket marker in the pelvis frame (or None), for ik_pick

  python code/real/s2b_find_boxes/marker_pose.py --npz frame.npz [--out poses.png]   # saved frame (camera.py --save)
  python code/real/s2b_find_boxes/marker_pose.py [--host 192.168.123.164] [--n 0]   # live from camera_server.py
"""
import argparse
import itertools
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.s2b_find_boxes.marker_types import MarkerPose  # noqa: E402   (perception-base: real.types; the types.py on Thor lacks it)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "markers.yaml"


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a key given twice, so one ID cannot get two sizes."""


def _no_duplicates(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise ValueError(f"{node.start_mark}: key given more than once: {sorted(dup)}")
    return loader.construct_mapping(node, deep)


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _no_duplicates)


SECTIONS = ("boxes", "basket", "calibration")   # markers.yaml sections -> kind box / basket / calibration
KIND = {"boxes": "box", "basket": "basket", "calibration": "calibration"}
SIZE_APART = 1.25   # one ID in two sections only with sizes at least this far apart (depth must tell them apart)


def load_config(path=CONFIG):
    """Return (family, {id: [(kind, box or None, size), ...]}, depth_tolerance). Raises on a config that is ambiguous:
    an ID may be in two sections only when the sizes differ by SIZE_APART or more."""
    cfg = yaml.load(Path(path).read_text(), Loader=_UniqueKeyLoader)
    markers = {}
    for sec in SECTIONS:
        for i, m in (cfg.get(sec) or {}).items():
            box = int(m["box"]) if sec == "boxes" else None
            markers.setdefault(int(i), []).append((KIND[sec], box, float(m["size"])))
    for i, cands in markers.items():
        for _, _, s in cands:
            if not 0.005 < s < 1.0:
                raise ValueError(f"marker {i}: size {s} m is not plausible (meters, black square)")
        if len(cands) > 2:
            raise ValueError(f"marker {i} is in more than two sections: {[c[0] for c in cands]}")
        if len(cands) == 2:
            s1, s2 = sorted(c[2] for c in cands)
            if s2 / s1 < SIZE_APART:
                raise ValueError(f"marker {i} is in two sections with sizes {s1} and {s2} m: too close for depth to tell")
    return cfg["family"], markers, float(cfg.get("depth_tolerance", 0.10))


def _detector(family):
    """Return detect(gray) -> [(id, 4x2 corners TL, TR, BR, BL)]."""
    if family.startswith("DICT_"):
        ar = cv2.aruco
        params = ar.DetectorParameters()
        params.cornerRefinementMethod = ar.CORNER_REFINE_APRILTAG
        det = ar.ArucoDetector(ar.getPredefinedDictionary(getattr(ar, family)), params)
        params2 = ar.DetectorParameters()
        params2.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX   # the AprilTag refinement drops small tags at 2x
        det2 = ar.ArucoDetector(ar.getPredefinedDictionary(getattr(ar, family)), params2)

        def detect(gray):
            corners, ids, _ = det.detectMarkers(gray)
            out = [] if ids is None else [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]
            # small, far tags (the 50 mm basket tags at ~1 m) are often missed at full size: look again at 2x and
            # add what is new (an ID may be seen twice, e.g. box 1 and the basket tag 1: compare by place)
            big = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            corners2, ids2, _ = det2.detectMarkers(big)
            for i, c in ([] if ids2 is None else zip(ids2.ravel(), corners2)):
                c = (c.reshape(4, 2) + 0.5) / 2 - 0.5
                if all(j != int(i) or np.linalg.norm(c.mean(0) - cj.mean(0)) > 10 for j, cj in out):
                    out.append((int(i), c))
            return out
        return detect

    import pupil_apriltags
    det = pupil_apriltags.Detector(families=family)

    def detect(gray):
        # pupil-apriltags corners run TR, TL, BL, BR in the image; reorder to TL, TR, BR, BL
        return [(int(t.tag_id), t.corners[[1, 0, 3, 2]].astype(np.float64)) for t in det.detect(gray)]
    return detect


class MarkerPoser:
    def __init__(self, config=CONFIG, dist=None):
        self.family, self.markers, self.depth_tol = load_config(config)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
        self._detect = _detector(self.family)
        self._warned = set()
        self.last_choice = None   # the last two-size decision (_pick_by_depth), for reports

    def detect(self, rgb, K, depth=None):
        """rgb uint8 HxWx3, K 3x3, depth HxW [m] aligned to color (0 = no reading). Returns poses sorted by ID."""
        K = np.asarray(K, np.float64)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        out = []
        for mid, c in self._detect(gray):
            if mid not in self.markers:
                if mid not in self._warned:
                    warnings.warn(f"marker {mid} ({self.family}) is not in the config; ignored")
                    self._warned.add(mid)
                continue
            cands = self.markers[mid]
            if len(cands) == 1:
                kind, box, size = cands[0]
                p = self._pose(mid, box, size, c, K, kind)
                if p is not None:
                    if depth is not None:
                        self._check_depth(p, depth, K)
                    out.append(p)
                continue
            p = self._pick_by_depth(mid, cands, c, K, depth)   # one ID, two sizes: the depth decides
            if p is not None:
                out.append(p)
        return sorted(out, key=lambda p: p.id)

    def _pick_by_depth(self, mid, cands, corners, K, depth):
        """Pose the marker at each candidate size; keep the one whose depth ratio is within depth_tolerance (the
        nearer to 1 if both are). None if neither agrees or there is no depth reading there."""
        self.last_choice = {"id": mid, "candidates": []}
        best = None
        for kind, box, size in cands:
            p = self._pose(mid, box, size, corners, K, kind)
            if p is None:
                continue
            if depth is not None:
                self._check_depth(p, depth, K, warn=False)
            self.last_choice["candidates"].append({"kind": kind, "size": size, "z": round(float(p.t[2]), 4),
                                                   "depth_ratio": None if p.depth_ratio is None else round(p.depth_ratio, 3)})
            if p.depth_ok and (best is None or abs(p.depth_ratio - 1) < abs(best.depth_ratio - 1)):
                best = p
        self.last_choice["chosen"] = None if best is None else best.kind
        return best

    def _pose(self, mid, box, size, corners, K, kind="box"):
        h = size / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners, K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if n == 0:
            return None
        errs = np.ravel(errs)
        best = int(np.argmin(errs))
        amb = float(errs[best] / errs[1 - best]) if n > 1 and errs[1 - best] > 0 else 0.0
        R, _ = cv2.Rodrigues(rvecs[best])
        return MarkerPose(id=mid, box=box, size=size, R=R, t=tvecs[best].ravel(), corners=corners,
                          reproj_err=float(errs[best]), ambiguity=amb, kind=kind)

    def _check_depth(self, p, depth, K, warn=True):
        # Median depth around the projected center vs pose z. A wrong size scales z by the same factor.
        u, v = (K @ p.t)[:2] / p.t[2]
        r = max(2, int(0.25 * np.ptp(p.corners[:, 0])))
        H, W = depth.shape
        x0, x1, y0, y1 = max(0, int(u) - r), min(W, int(u) + r + 1), max(0, int(v) - r), min(H, int(v) + r + 1)
        win = depth[y0:y1, x0:x1]
        win = win[win > 0]
        if win.size < 5:
            return
        p.depth_ratio = float(np.median(win) / p.t[2])
        p.depth_ok = abs(p.depth_ratio - 1) <= self.depth_tol
        if not p.depth_ok and warn:
            warnings.warn(f"marker {p.id}: depth says {np.median(win):.3f} m, pose says {p.t[2]:.3f} m; "
                          f"is its size {p.size} m in markers.yaml right?")


def draw(img_bgr, poses, K, dist=None):
    dist = np.zeros(5) if dist is None else dist
    for p in poses:
        cv2.polylines(img_bgr, [p.corners.astype(np.int32)], True, (0, 220, 0), 2)
        rvec, _ = cv2.Rodrigues(p.R)
        cv2.drawFrameAxes(img_bgr, K, dist, rvec, p.t, p.size / 2)
        label = f"{p.id}" + (f" box {p.box}" if p.box is not None else " basket tag" if p.kind == "basket" else " calib")
        cv2.putText(img_bgr, label, tuple(p.corners[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img_bgr


def basket_pose(rgb, K, depth, q, poser=None, all_ids=False):
    """The basket marker in the pelvis frame (waist at 0, as the planner), or None if it is not seen (or its size
    cannot be told from the box marker with the same ID). q: the 29 rt/lowstate joints when the frame was taken.
    Returns {"id", "xyz": [m], "R": 3x3 marker -> pelvis (x right, y up, z out of the face), "normal": z axis,
    "yaw": atan2 of the face normal in the pelvis xy plane [rad], "reproj_err": px, "ambiguity", "depth_ratio"}."""
    from real.g1_head import joint_T, R_LINK_OPT
    poser = poser or MarkerPoser()
    qw = np.asarray(q, float)[12:15]
    Tc = (joint_T("waist_yaw_joint", qw[0]) @ joint_T("waist_roll_joint", qw[1]) @ joint_T("waist_pitch_joint", qw[2])
          @ joint_T("d435_joint") @ R_LINK_OPT)   # head camera optical frame -> pelvis
    found = [p for p in poser.detect(rgb, K, depth) if p.kind == "basket"]
    if not found:
        return None
    if all_ids:
        return {p.id: _basket_dict(Tc, p) for p in found}
    return _basket_dict(Tc, min(found, key=lambda p: p.reproj_err))


def _basket_dict(Tc, p):
    T = Tc @ p.T
    n = T[:3, 2]
    return {"id": p.id, "xyz": [round(float(v), 4) for v in T[:3, 3]], "R": T[:3, :3].round(4).tolist(),
            "normal": [round(float(v), 4) for v in n], "yaw": round(float(np.arctan2(n[1], n[0])), 4),
            "reproj_err": round(p.reproj_err, 2), "ambiguity": round(p.ambiguity, 3),
            "depth_ratio": None if p.depth_ratio is None else round(p.depth_ratio, 3)}


def report(poses):
    for p in poses:
        n = p.R[:, 2]   # marker face normal in camera frame
        d = "" if p.depth_ratio is None else f", depth/z {p.depth_ratio:.2f}{'' if p.depth_ok else ' CHECK SIZE'}"
        print(f"id {p.id} {p.kind} box {p.box}: t = [{p.t[0]:+.3f} {p.t[1]:+.3f} {p.t[2]:+.3f}] m, "
              f"normal [{n[0]:+.2f} {n[1]:+.2f} {n[2]:+.2f}], err {p.reproj_err:.2f} px, "
              f"ambiguity {p.ambiguity:.2f}{d}")
    print(f"{len(poses)} markers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", help="saved frame with rgb, depth [m], K (camera.py --save)")
    ap.add_argument("--host", default="192.168.123.164")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--n", type=int, default=1, help="frames to read live; 0 = until Ctrl-C")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out", help="save the last frame with markers drawn")
    a = ap.parse_args()
    poser = MarkerPoser(a.config)

    if a.npz:
        o = np.load(a.npz)
        frames = [(o["rgb"], o["depth"] if "depth" in o else None, o["K"])]
    else:
        from real.camera import ServerCamera
        cam = ServerCamera(a.host, a.port)
        live = iter(lambda: cam.read()[:3], None)
        frames = live if a.n == 0 else itertools.islice(live, a.n)

    rgb = K = poses = None
    for rgb, depth, K in frames:
        poses = poser.detect(rgb, K, depth)
        report(poses)
    if a.out and rgb is not None:
        cv2.imwrite(a.out, draw(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), poses, np.asarray(K, np.float64)))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
