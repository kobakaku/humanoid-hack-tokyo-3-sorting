"""Draw how each chips bag of an attempt lies: its rectangle, its long side (arrow), its edges (thick: the sealed seams; green: room
for a finger past the edge, red: none), and say it in words. Reads the attempt folder only.

  python bag_pose_view.py <attempt folder with obs.npz and masks.npz> <out.png>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import shape_grasp as SG
D = sys.argv[1]
obs = np.load(D + "/obs.npz"); mk = np.load(D + "/masks.npz", allow_pickle=True)
rgb, depth, K, T = obs["rgb"], obs["depth"], obs["K"], obs["T_base_cam"]; Ti = np.linalg.inv(T)
v, u = np.nonzero(depth > 0.1); z = depth[v, u]
P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
lab = np.full(depth.shape, -1); 
for i, m in enumerate(mk["masks"]): lab[m.astype(bool)] = i
L = lab[v, u]
img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
def px(p):
    c = Ti[:3, :3] @ np.asarray(p) + Ti[:3, 3]; return int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])
for i, pr in enumerate(mk["prompts"]):
    if "bag" not in str(pr): continue
    pc = P[L == i]
    if len(pc) < 300: continue
    rest = P[(L != i) & (np.linalg.norm(P[:, :2] - np.median(pc[:, :2], 0), axis=1) < 0.3) & (P[:, 2] < 0.12)]
    rng = np.random.default_rng(0); pcs = pc[rng.choice(len(pc), min(1500, len(pc)), replace=False)]; rs = rest[rng.choice(len(rest), min(4000, len(rest)), replace=False)]
    q = SG.bag_pose(pcs, rs)
    c, lg, sh = q["center"], q["long"], q["short"]; hl, hs = q["seen_mm"][0] / 2000, q["seen_mm"][1] / 2000
    corners = [c + a * hl * lg + b * hs * sh for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    for k in range(4): cv2.line(img, px(corners[k]), px(corners[(k + 1) % 4]), (255, 255, 255), 1)
    cv2.arrowedLine(img, px(c - 0.6 * hl * lg), px(c + 0.6 * hl * lg), (255, 0, 255), 2, tipLength=0.15)
    for e in q["edges"]:
        col = (0, 200, 0) if e["free"] else (0, 0, 255)
        a, b = e["mid"] - np.cross(q["normal"], e["out"]) * e["len_mm"] / 2000, e["mid"] + np.cross(q["normal"], e["out"]) * e["len_mm"] / 2000
        cv2.line(img, px(a), px(b), col, 3 if e["kind"] == "seam" else 1)
    cv2.putText(img, f"{i}:{q['lies']} {q['tilt_deg']:.0f}", px(c), 0, 0.45, (0, 0, 0), 3); cv2.putText(img, f"{i}:{q['lies']} {q['tilt_deg']:.0f}", px(c), 0, 0.45, (255, 255, 255), 1)
    print(f"bag {i}: {q['lies']}, face tilted {q['tilt_deg']:.0f} deg, seen {q['seen_mm'][0]} x {q['seen_mm'][1]} mm, long side " + (f"heading {q['heading_deg']:.0f} deg" if q["long_sure"] else "not told (too square)") +
          " | edges: " + "; ".join(f"{e['kind']} rise {e['rise_mm']:+d} room {e['room_mm']} {'FREE' if e['free'] else ''}".strip() for e in q["edges"]))
cv2.imwrite(sys.argv[2], img)
