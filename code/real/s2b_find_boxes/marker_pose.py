"""Pose of each box marker in the head camera optical frame, from one D435 frame.

Marker IDs, sizes and box numbers come from code/real/config/markers.yaml. Depth is only a check on the size.

  from real.s2b_find_boxes.marker_pose import MarkerPoser   # with code/ on sys.path
  poser = MarkerPoser()                       # reads config/markers.yaml
  poses = poser.detect(rgb, K, depth)         # list[real.types.MarkerPose]; depth optional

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


def load_config(path=CONFIG):
    """Return (family, {id: (box or None, size)}, depth_tolerance). Raises on a config that is ambiguous."""
    cfg = yaml.load(Path(path).read_text(), Loader=_UniqueKeyLoader)
    boxes, calib = cfg.get("boxes") or {}, cfg.get("calibration") or {}
    both = set(boxes) & set(calib)
    if both:
        raise ValueError(f"IDs in both boxes and calibration: {sorted(both)}")
    markers = {}
    for i, m in boxes.items():
        markers[int(i)] = (int(m["box"]), float(m["size"]))
    for i, m in calib.items():
        markers[int(i)] = (None, float(m["size"]))
    for i, (_, s) in markers.items():
        if not 0.005 < s < 1.0:
            raise ValueError(f"marker {i}: size {s} m is not plausible (meters, black square)")
    return cfg["family"], markers, float(cfg.get("depth_tolerance", 0.10))


def _detector(family):
    """Return detect(gray) -> [(id, 4x2 corners TL, TR, BR, BL)]."""
    if family.startswith("DICT_"):
        ar = cv2.aruco
        params = ar.DetectorParameters()
        params.cornerRefinementMethod = ar.CORNER_REFINE_APRILTAG
        det = ar.ArucoDetector(ar.getPredefinedDictionary(getattr(ar, family)), params)

        def detect(gray):
            corners, ids, _ = det.detectMarkers(gray)
            return [] if ids is None else [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]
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
            box, size = self.markers[mid]
            p = self._pose(mid, box, size, c, K)
            if p is not None:
                if depth is not None:
                    self._check_depth(p, depth, K)
                out.append(p)
        return sorted(out, key=lambda p: p.id)

    def _pose(self, mid, box, size, corners, K):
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
                          reproj_err=float(errs[best]), ambiguity=amb)

    def _check_depth(self, p, depth, K):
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
        if not p.depth_ok:
            warnings.warn(f"marker {p.id}: depth says {np.median(win):.3f} m, pose says {p.t[2]:.3f} m; "
                          f"is its size {p.size} m in markers.yaml right?")


def draw(img_bgr, poses, K, dist=None):
    dist = np.zeros(5) if dist is None else dist
    for p in poses:
        cv2.polylines(img_bgr, [p.corners.astype(np.int32)], True, (0, 220, 0), 2)
        rvec, _ = cv2.Rodrigues(p.R)
        cv2.drawFrameAxes(img_bgr, K, dist, rvec, p.t, p.size / 2)
        label = f"{p.id}" + (f" box {p.box}" if p.box is not None else " calib")
        cv2.putText(img_bgr, label, tuple(p.corners[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img_bgr


def report(poses):
    for p in poses:
        n = p.R[:, 2]   # marker face normal in camera frame
        d = "" if p.depth_ratio is None else f", depth/z {p.depth_ratio:.2f}{'' if p.depth_ok else ' CHECK SIZE'}"
        print(f"id {p.id} box {p.box}: t = [{p.t[0]:+.3f} {p.t[1]:+.3f} {p.t[2]:+.3f}] m, "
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
