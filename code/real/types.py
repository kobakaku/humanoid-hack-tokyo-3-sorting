"""Data passed between steps in code/real/."""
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

    @property
    def T(self):
        """4x4 marker -> camera transform. Chain with camera -> torso_link to get torso poses."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, self.t
        return T



@dataclass
class HandState:
    """Newest rt/dex1/left/state sample at or before a snapshot's time, fields as the hand server sends them."""
    q: float                    # 0 closed, about 5.4 open [rad]
    dq: float
    tau_est: float
    temperature: float
    reserve: list               # reserve[0] nonzero is a motor error
    t: float                    # Thor time the sample arrived


@dataclass
class PerceptionStatic:
    """What does not change between snapshots: from perception.py's control service ("static")."""
    K: np.ndarray               # head camera intrinsics
    T_torso_cam: np.ndarray     # camera optical frame -> torso_link, URDF d435_joint plus calibration correction
    tcp_offset: float           # left TCP along x of left_dex1_base_link [m]
    camera_latency_s: float
    urdf: str


@dataclass
class Snapshot:
    """One head-camera frame with the robot state at the same time. Frames: camera optical, torso_link, pelvis.

    Camera -> torso is fixed, so it is in PerceptionStatic, not here.
    rgb and depth are None when the snapshot came without pixels (the "snap" topic).
    """
    seq: int
    t: float                    # Thor time of the frame: color arrival minus the camera latency
    t_arrival: float
    skew_s: float               # color minus depth arrival time
    q: np.ndarray               # (29,) joints at t, rt/lowstate order
    dq: np.ndarray              # (29,)
    t_joints: Optional[float]   # Thor time of the nearest joint sample, None without joints
    T_pelvis_torso: np.ndarray
    T_torso_tcp: np.ndarray
    T_pelvis_tcp: np.ndarray
    T_pelvis_lfoot: np.ndarray
    T_pelvis_rfoot: np.ndarray
    markers_state: str          # "disabled", "skipped" (rate limit) or "detected" (ran; empty list = none seen)
    markers: list               # [MarkerPose], camera frame
    T_torso_markers: dict       # marker ID -> 4x4 marker -> torso
    tcp_px: Optional[np.ndarray]   # (2,) TCP in the image, None when behind the camera
    tcp_roi: Optional[tuple]       # (x0, y0, x1, y1) pixels around the fingers, None when out of view
    tcp_cloud: np.ndarray       # (N, 3) depth points near the TCP, TCP frame [m]
    between_fingers: int        # depth points between the fingers at the hand's q; -1 without hand or ROI
    roi_depth_valid: float      # share of ROI pixels with depth
    hand: Optional[HandState]
    flags: list                 # stale_joints, stale_hand, stale_camera, no_joints, no_hand, skew, moving, hand_error
    build_ms: float
    rgb: Optional[np.ndarray] = None
    depth: Optional[np.ndarray] = None

    def age(self, now):
        return now - self.t


@dataclass
class ObjectMask:
    """One SAM3 mask for a snapshot, with its depth points in the torso frame."""
    seq: int
    prompt: str                 # text prompt, or "box" for a box prompt
    score: float
    mask: np.ndarray            # HxW bool
    bbox: tuple                 # (x0, y0, x1, y1) pixels
    cloud_torso: np.ndarray     # (N, 3) [m]
