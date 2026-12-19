"""What the hand holds, seen by the head camera right after the lift, while the hand is still over the basket.

The fingers alone cannot tell: the sealed end of a bag or a thin box closes them almost fully, and they say nothing
about which product it is. Here the thing between and below the fingertips is cut out of the picture by its depth.

  held = look(frame, T_tcp)          # T_tcp: 4x4 base <- tool frame (kinematics.Arm.tcp(frame.q)), x = approach
  held.holding                       # True, False, or None when the place below the fingers is not in the picture
  held.kind, held.score              # first guess from colour and size; perceive_vlm.classify_items reads held.item
  held.item                          # scene_types.Item with the mask and points, or None

In the carry posture the hand is above the picture: look at the end of the lift.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import perceive_geometry as geometry
from scene_types import Item

AHEAD = (-0.03, 0.09)            # an item that is held has a part this far ahead of the point between the pads [m]
ASIDE = 0.05                     # and this close to the approach axis [m]
REACH = 0.24                     # nothing that is held goes on further than this from the fingertips [m]
MIN_SEED_PX = 60                 # this many product-coloured pixels at the fingertips are something
MIN_HELD_PX = 400                # and the whole of it covers at least this many
IN_VIEW = 0.5                    # share of the place below the fingertips that must be in the picture to say "empty"


@dataclass
class Held:
    holding: bool | None
    kind: str | None = None
    score: float = 0.0
    item: Item | None = None
    length: float = 0.0             # longest side of what is seen of it [m]
    below: float = 0.0              # how far it hangs below the fingertips [m]
    why: str = ""


def _zone_in_view(frame, T):
    """Share of the place where a held item would be that projects into the picture."""
    h, w = frame.depth.shape
    inside = total = 0
    for a in np.linspace(*AHEAD, 4):
        for y in (-ASIDE, 0.0, ASIDE):
            for z in (-ASIDE, 0.0, ASIDE):
                px = frame.pixel(T[:3, 3] + T[:3, :3] @ np.array([a, y, z]))
                total += 1
                inside += px is not None and 0 <= px[0] < w and 0 <= px[1] < h
    return inside / total


def look(frame, T_tcp):
    """What is in the hand, from one frame taken at the end of the lift. See the top of the file."""
    T = np.asarray(T_tcp, float)
    view = _zone_in_view(frame, T)
    frame = geometry.white_balance(frame)
    P = geometry._point_image(frame)
    local = (P - T[:3, 3]) @ T[:3, :3]                     # ahead, along the finger motion, across it
    near = np.nan_to_num(np.linalg.norm(local, axis=2), nan=9.0) < REACH
    ahead, aside = np.nan_to_num(local[..., 0], nan=-9.0), np.nan_to_num(np.hypot(local[..., 1], local[..., 2]), nan=9.0)
    colour = geometry._colour_classes(frame.rgb) > 0       # the gripper is black and grey, the products are not
    seed = colour & (ahead > AHEAD[0]) & (ahead < AHEAD[1]) & (aside < ASIDE)
    if seed.sum() < MIN_SEED_PX:
        if view < IN_VIEW:
            return Held(None, why=f"only {view:.0%} of the place below the fingers is in the picture")
        return Held(False, why="nothing of a product's colour at the fingertips")
    vivid = cv2.dilate(colour.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0      # with the white print on it
    mask = geometry._fill(seed.astype(np.uint16), frame.depth, near & vivid, steps=400) > 0
    mask &= np.isfinite(P[..., 2])
    if mask.sum() < MIN_HELD_PX:
        return Held(False if view >= IN_VIEW else None, why=f"only {int(mask.sum())} pixels at the fingertips")
    pts = P[mask].astype(np.float64)
    kind, score = geometry._guess_kind(frame.rgb, mask, pts)
    _, _, size = geometry._rect(pts[:, :2] if np.ptp(pts[:, 2]) < 0.02 else (pts - pts.mean(0)) @ np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][:2].T)
    item = Item(kind=kind, points=pts, mask=mask, score=score)
    return Held(True, kind, score, item, float(size[0]), float(T[2, 3] - np.percentile(pts[:, 2], 2)))
