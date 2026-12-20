"""Data passed between steps in code/real/. Each type reads and writes plain JSON so steps can run in different
Python environments (perception in .venv, arm motion in .conda-teleop).

Frames:
  "ik" - the pelvis frame G1_29_ArmIK solves in, with the waist joints at 0 (x forward, y left, z up) [m].
         The head camera is fixed to the torso, so points measured with it are expressed in this frame
         independent of the actual waist angle; arm_sdk holds the waist still during a pick.
"""
import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class GraspTarget:
    item: str                     # requested item name (as read from the screen or given on the command line)
    side: str                     # "left" or "right" hand
    frame: str                    # always "ik" (see above)
    position: List[float]         # point between the finger pads at the grasp [m]
    closing_axis: List[float]     # unit vector the fingers close along (horizontal, across the item) in the ik frame
    approach_axis: List[float]    # unit vector the gripper moves along into the grasp (down for a top-down grasp)
    width: float                  # item extent along closing_axis [m]
    top_z: float                  # highest item point [m]
    n_points: int                 # depth points on the item
    pixel_box: List[float]        # [x0, y0, x1, y1] of the item in the color image
    image_time: float             # Thor time the color image arrived
    notes: List[str] = field(default_factory=list)
    image_path: Optional[str] = None   # annotated color image written by the perception step

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))
