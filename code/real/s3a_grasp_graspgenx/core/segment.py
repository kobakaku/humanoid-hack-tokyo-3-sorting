"""Find the items in the basket: SAM3 masks from text prompts -> point clouds in the base frame -> the item to pick."""
import cv2
import numpy as np

from core import config
from core.boxes import S, basket_region, table_z

PROMPTS = config("scene.yaml")["prompts"]
DUP_IOU = 0.5        # masks from different prompts that overlap more than this are the same item
MIN_POINTS = 150     # ignore masks with fewer depth points (items cut at the image edge)
MAX_AREA = 0.25      # masks larger than this fraction of the image are the basket or the table
ERODE_PX = 3         # mask edges mix in depth from behind the item
_proc = None


def _sam3():
    global _proc
    if _proc is None:
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        _proc = Sam3Processor(build_sam3_image_model())
    return _proc


def masks(rgb, prompt):
    """SAM3 masks [N, H, W] and scores [N] for one text prompt."""
    import torch
    from PIL import Image
    p = _sam3()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = p.set_text_prompt(prompt=prompt, state=p.set_image(Image.fromarray(rgb)))
    m = out["masks"].detach().float().cpu().numpy()
    return m.reshape(m.shape[0], m.shape[-2], m.shape[-1]) > 0.5, out["scores"].detach().float().cpu().numpy().reshape(-1)


def points(mask, obs):
    """Depth pixels under the mask -> points in the base frame."""
    v, u = np.nonzero(mask)
    z = obs["depth"][v, u]
    ok = (z > 0.1) & (z < 2.0)
    u, v, z = u[ok], v[ok], z[ok]
    K = obs["K"]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
    return (obs["T_base_cam"] @ p.T).T[:, :3]


def find_items(obs, prompts=PROMPTS, max_points=4000, seed=0):
    """Items in the basket, highest first. Each: {"pc": item points, "mask": mask, "rest": all other points}."""
    h, w = obs["depth"].shape
    kern = np.ones((2 * ERODE_PX + 1,) * 2, np.uint8)
    found = []
    for pr in prompts:
        for m, s in zip(*masks(obs["rgb"], pr)):
            if m.sum() > MAX_AREA * h * w or any((m & f["mask"]).sum() > DUP_IOU * (m | f["mask"]).sum() for f in found):
                continue
            found.append({"mask": m, "score": float(s), "prompt": pr})
    x0, x1, y0, y1 = basket_region()
    items = []
    for f in found:
        p = points(cv2.erode(f["mask"].astype(np.uint8), kern) > 0, obs)
        if len(p) < MIN_POINTS:
            continue
        cx, cy = np.median(p[:, :2], 0)
        # inside the basket footprint and not floating above its rim (that is the robot's own hand)
        if x0 < cx < x1 and y0 < cy < y1 and p[:, 2].min() < table_z() + S["basket"]["height"]:
            items.append({**f, "pc": p})
    items.sort(key=lambda it: -np.percentile(it["pc"][:, 2], 90))  # take what is on top first
    rng = np.random.default_rng(seed)
    for it in items:
        if len(it["pc"]) > max_points:
            it["pc"] = it["pc"][rng.choice(len(it["pc"]), max_points, replace=False)]
    for it in items:  # every other scene point near the basket, to reject grasps that would hit them
        keep = ~(cv2.dilate(it["mask"].astype(np.uint8), kern) > 0)
        keep[1::2, :] = False
        keep[:, 1::2] = False
        rest = points(keep, obs)
        rest = rest[(rest[:, 0] > x0 - 0.1) & (rest[:, 0] < x1 + 0.1) & (rest[:, 1] > y0 - 0.1) & (rest[:, 1] < y1 + 0.1)]
        if len(rest) > 8192:
            rest = rest[rng.choice(len(rest), 8192, replace=False)]
        it["rest"] = rest.astype(np.float32)
    return items

