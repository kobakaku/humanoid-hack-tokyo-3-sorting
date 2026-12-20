"""MarkerPose, copied from code/real/types.py on branch perception-base (669d000); `kind` added (one ID may be in two
sections of markers.yaml when the sizes differ).
The types.py on Thor is another file without it; marker_pose.py imports MarkerPose from here instead."""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class MarkerPose:
    """One detected marker, posed in the head camera optical frame (x right, y down, z forward).

    Marker frame: origin at the square's center, x right, y up, z out of the printed face.
    """
    id: int
    box: Optional[int]          # box number, None for calibration markers
    size: float                 # black-square side from config [m]
    R: np.ndarray               # 3x3, marker -> camera
    t: np.ndarray               # (3,), marker center in camera frame [m]
    corners: np.ndarray         # 4x2 pixels: top-left, top-right, bottom-right, bottom-left
    reproj_err: float           # RMS corner reprojection error [px]
    ambiguity: float            # best / second-best IPPE error; near 1 means the tilt may be flipped
    depth_ratio: Optional[float] = None  # measured depth / pose z; None without valid depth
    depth_ok: Optional[bool] = None      # False suggests a wrong size in config
    kind: str = "box"                    # "box", "basket" or "calibration": the markers.yaml section it was read as

    @property
    def T(self):
        """4x4 marker -> camera transform. Chain with camera -> torso_link to get torso poses."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.t
        return T
