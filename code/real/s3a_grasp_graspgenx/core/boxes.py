"""Goal boxes and the basket as obstacles. Box positions come from one AprilTag in front of each box."""
import cv2
import numpy as np

from core import config

S = config("scene.yaml")


def detect_boxes(obs) -> dict:
    """AprilTag (tag36h11, id = box number) -> {number: box bottom center in the base frame}."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    corners, ids, _ = cv2.aruco.ArucoDetector(d, prm).detectMarkers(cv2.cvtColor(obs["rgb"], cv2.COLOR_RGB2GRAY))
    out = {}
    if ids is None:
        return out
    h = S["boxes"]["tag_size"] / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
    for c, i in zip(corners, ids.ravel()):
        ok, _, tvec = cv2.solvePnP(obj, c.reshape(4, 2), obs["K"], None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            p = (obs["T_base_cam"] @ np.append(tvec.ravel(), 1))[:3]
            out[int(i)] = p + [*S["boxes"]["box_from_tag"], 0.0]
    return out


def table_z():
    return S["table_top"] - S["pelvis_z"]


def cuboid(center_xy, z0, dims) -> dict:
    """Axis-aligned box for the planner: center x, y, bottom z, size."""
    return {"dims": list(dims), "pose": [center_xy[0], center_xy[1], z0 + dims[2] / 2, 1, 0, 0, 0]}


def box_obstacle(center, margin=0.01) -> dict:
    b = S["boxes"]
    return cuboid(center[:2], center[2], [b["inner"][0] + 2 * margin, b["inner"][1] + 2 * margin, b["height"] + margin])


def basket_walls(margin=0.005) -> dict:
    """The four basket walls (the floor is part of the table)."""
    b, z = S["basket"], table_z()
    (cx, cy), (ix, iy), h, w = b["center"], b["inner"], b["height"] + margin, b["wall"] + 2 * margin
    hx, hy = ix / 2 + b["wall"] / 2, iy / 2 + b["wall"] / 2
    return {"wall_x-": cuboid((cx - hx, cy), z, [w, iy + 2 * w, h]), "wall_x+": cuboid((cx + hx, cy), z, [w, iy + 2 * w, h]),
            "wall_y-": cuboid((cx, cy - hy), z, [ix + 2 * w, w, h]), "wall_y+": cuboid((cx, cy + hy), z, [ix + 2 * w, w, h])}


def basket_region(pad=0.02):
    """Inside of the basket seen from above, (x0, x1, y0, y1)."""
    (cx, cy), (ix, iy) = S["basket"]["center"], S["basket"]["inner"]
    return cx - ix / 2 - pad, cx + ix / 2 + pad, cy - iy / 2 - pad, cy + iy / 2 + pad
