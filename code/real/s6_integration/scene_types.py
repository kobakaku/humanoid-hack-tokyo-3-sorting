"""Data passed between the steps of the autonomous sort (perception -> planning -> motion).

All positions are in the robot base frame: origin at the pelvis, x forward, y left, z up, metres.
The base frame turns with the legs, not with the waist: a waist turn changes T_base_cam, not the scene.
"""
from dataclasses import dataclass, field

import numpy as np

KINDS = ("can", "bag", "caramel")          # Pringles can, chips bag, caramel box
PELVIS_Z = 0.793                            # pelvis height above the floor when standing [m] (URDF, legs straight)


@dataclass
class Frame:
    """One head-camera frame with the robot state it was taken at."""
    rgb: np.ndarray                 # [H, W, 3] uint8, RGB
    depth: np.ndarray               # [H, W] float32 metres, 0 = no reading, aligned to rgb
    K: np.ndarray                   # 3x3 intrinsics of rgb
    T_base_cam: np.ndarray          # 4x4, camera optical frame (z forward, x right, y down) in the base frame
    q: np.ndarray                   # 29 joint angles in motor order (rt/lowstate), rad
    stamp: float = 0.0              # time the color image arrived [s]

    def points(self, mask=None):
        """Base-frame points [N, 3] of the pixels with depth (inside mask if given), and their (v, u) pixels."""
        ok = self.depth > 0.1
        if mask is not None:
            ok &= mask
        v, u = np.nonzero(ok)
        z = self.depth[v, u]
        cam = np.stack([(u - self.K[0, 2]) / self.K[0, 0] * z, (v - self.K[1, 2]) / self.K[1, 1] * z, z, np.ones_like(z)])
        return (self.T_base_cam @ cam)[:3].T, np.stack([v, u], 1)

    def pixel(self, p):
        """Pixel (u, v) of a base-frame point, or None if it is behind the camera."""
        c = np.linalg.inv(self.T_base_cam) @ np.append(np.asarray(p, float), 1.0)
        if c[2] <= 0.05:
            return None
        return float(self.K[0, 0] * c[0] / c[2] + self.K[0, 2]), float(self.K[1, 1] * c[1] / c[2] + self.K[1, 2])


@dataclass
class Basket:
    center: np.ndarray              # [x, y] of the opening
    yaw: float                      # direction of the long side, rad
    size: np.ndarray                # inner opening [long, short] at the rim
    rim_z: float                    # height of the rim
    floor_z: float                  # height of the inside bottom
    clear_z: float | None = None    # top of anything standing above the rim (open flaps of a carton); None: the rim


@dataclass
class Box:
    number: int | None              # number on the label, None if not read
    center: np.ndarray              # [x, y] of the opening
    yaw: float                      # direction of the side that carries the label, rad
    size: np.ndarray                # inner opening [along the label side, depth]
    rim_z: float                    # top of the standing flaps: things must pass above this
    floor_z: float                  # inside bottom (top of the table)


@dataclass
class Item:
    kind: str | None                # one of KINDS, None if unknown
    points: np.ndarray              # [N, 3] surface points seen by the camera
    mask: np.ndarray | None = None  # [H, W] bool in the frame it was found in
    score: float = 0.0              # confidence of kind, 0..1

    @property
    def center(self):
        return self.points.mean(0)

    @property
    def top_z(self):
        return float(np.percentile(self.points[:, 2], 95))


@dataclass
class Grasp:
    """Where the gripper closes. The tool frame: x = approach (towards the item), y = finger closing direction."""
    T_base_tcp: np.ndarray          # 4x4 pose of the point between the finger pads
    width: float                    # opening before closing [m]
    style: str = "body"             # "body": fingers on both sides of the item; "seal": pinch the flat end of a bag
    item: Item | None = None
    score: float = 0.0


@dataclass
class Scene:
    basket: Basket | None = None
    boxes: list = field(default_factory=list)
    items: list = field(default_factory=list)
    order: tuple | None = None      # (kind, box number) read from the display
