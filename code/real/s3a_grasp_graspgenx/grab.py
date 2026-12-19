"""Save one head-camera frame (rgb, depth, K) and the joint angles. Read-only.
  python grab.py <name>   -> <name>.npz, <name>.png"""
import sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # code/: real.*
from real.g1_head import lowstate
from real.camera import Camera
q = lowstate()
rgb, depth, K, _ = Camera().read()
np.savez_compressed(sys.argv[1] + ".npz", rgb=rgb, depth=depth, K=K, q=q)
cv2.imwrite(sys.argv[1] + ".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
print("saved", sys.argv[1], "waist", q[12:15].round(3))
