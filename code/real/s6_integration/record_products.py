"""Collect pictures of the products, one kind at a time, to teach a classifier to tell the three apart.

Put items of one kind only in the basket, start this on Thor with the kind's name, and press Enter after each
time the items were stirred or turned over. Each shot takes a head-camera picture with depth and joint angles,
asks SAM3 (the segment server of the perception base) for every product in it, and keeps each outline:

  records/products/<kind>/frame_<n>.npz        rgb, depth [m], K, q (29 joints), T_base_cam of the shot
  records/products/<kind>/mask_<n>_<i>.png     one item's outline, 0/255, the size of the picture
  records/products/<kind>/cut_<n>_<i>.png      that item alone: the box around it widened by 15 %, square,
                                               224 px, grey (128) outside the outline
  records/products/other/...                   outlines that are not in the basket (its rim, the floor, a chair)
  records/products/<kind>/sheet.png            the last shot's cuts side by side, to check them by eye

Stir the items between shots, turn them over and stand them up (the white back and the ends of the caramel box,
cans standing and lying, both sides of the bags), and let some be partly hidden. Keep the waist where it is
when the robot looks into the basket. About 100 to 300 items of each kind are enough.

SAM3 cuts out what it sees in its own newest picture, so the robot, the basket and the items must stand still
from Enter until "kept" is printed: the camera picture is taken before and after the request, and a shot whose two
pictures differ is thrown away.

  python code/real/s6_integration/record_products.py bag               # Enter: one shot, q + Enter: quit
  python code/real/s6_integration/record_products.py can --every 3     # a shot every 3 s instead of Enter
  python code/real/s6_integration/record_products.py caramel --roi 120 150 560 470   # only inside this pixel box
  python code/real/s6_integration/record_products.py bag --no-robot   # without the joint angles: no basket check, and no
                                                                      # T_base_cam, which product_classifier.py needs

It only reads rt/lowstate and the camera: the arms stay with Unitree's controller.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
import perceive_geometry as geometry   # noqa: E402
import perceive_sam as sam   # noqa: E402
from scene_types import Frame   # noqa: E402

KINDS = ("bag", "can", "caramel")
PROMPTS = {"snack bag": "bag", "cylindrical can": "can", "small box": "caramel"}   # asked all at once: the kind is known
SIDE = 224                       # pictures for a classifier are this square [pixels]
MIN_PX = 600                     # smaller outlines are pieces too small to learn from [pixels]
MAX_SHARE = 0.25                 # an outline covering more of the picture than this is the basket or the floor
STILL = 6.0                      # mean grey-level change between the pictures before and after: above, it moved


def cut(rgb, mask, side=SIDE, widen=1.15):
    """The item alone on grey (128): the box around its outline widened by `widen`, made square, `side` pixels."""
    v, u = np.nonzero(mask)
    half = int(np.ceil(max(np.ptp(v), np.ptp(u)) * widen / 2)) + 1
    cv_, cu = (v.min() + v.max()) // 2, (u.min() + u.max()) // 2
    grey = np.where(mask[..., None], rgb, 128).astype(np.uint8)
    big = cv2.copyMakeBorder(grey, half, half, half, half, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    sq = big[cv_:cv_ + 2 * half, cu:cu + 2 * half]
    return cv2.resize(sq, (side, side), interpolation=cv2.INTER_AREA)


def in_basket(frame, masks):
    """For each outline, whether it lies in the basket: its points are inside the opening (or just above its rim)
    and not below its bottom. All True when the basket is not found or the frame has no camera pose."""
    if frame.T_base_cam is None:
        return [True] * len(masks)
    basket = geometry.find_basket(frame)
    if basket is None:
        return [True] * len(masks)
    P = geometry._point_image(frame)
    out = []
    for m in masks:
        p = P[m & np.isfinite(P[..., 2])]
        if len(p) < 50:
            out.append(False)
            continue
        lx, ly = geometry._local(p[:, :2], basket.center, basket.yaw)
        inside = (np.abs(lx) < basket.size[0] / 2 + 0.03) & (np.abs(ly) < basket.size[1] / 2 + 0.03)
        out.append(bool(inside.mean() > 0.6 and np.median(p[:, 2]) > basket.floor_z - 0.03))
    return out


def shot(camera, robot, roi, addr):
    """(Frame, masks) of one still scene, or (None, reason). `robot`: something with q() and arm, or None."""
    before, _, _, _ = camera.read()
    try:
        found = sam.ask(list(PROMPTS), roi=roi, addr=addr)
    except Exception as e:
        return None, f"no answer from SAM3: {e}"
    after, depth, K, stamp = camera.read()
    change = float(np.abs(cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(float) - cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)).mean())
    if change > STILL:
        return None, f"the picture changed while SAM3 was looking (mean change {change:.1f}): keep still and try again"
    h, w = after.shape[:2]
    masks = []
    for _, _, m in sorted(found, key=lambda f: -f[1]):          # the surest first; drop the same item found twice
        if MIN_PX <= m.sum() <= MAX_SHARE * h * w and all((m & k).sum() / (m | k).sum() < sam.SAME for k in masks):
            masks.append(m)
    q = robot.q() if robot is not None else np.zeros(29)
    frame = Frame(rgb=after, depth=depth, K=np.asarray(K, float), q=q, stamp=stamp,
                  T_base_cam=robot.arm.T_base_cam(q) if robot is not None else None)
    return (frame, masks), ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=KINDS, help="the only kind of product in the basket")
    ap.add_argument("--out", default=str(HERE.parents[3] / "records" / "products"))
    ap.add_argument("--every", type=float, default=0.0, help="take a shot every this many seconds instead of on Enter")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("U0", "V0", "U1", "V1"), help="look only inside this pixel box")
    ap.add_argument("--host", default="192.168.123.164", help="PC2, where teleimager sends the head camera")
    ap.add_argument("--sam", default=sam.ADDR, help="address of the segment server")
    ap.add_argument("--iface", default="enP2p1s0", help="network port on the G1 LAN, to read the joint angles")
    ap.add_argument("--no-robot", action="store_true", help="do not read the joint angles (no basket check)")
    a = ap.parse_args()
    robot = None
    if not a.no_robot:
        from kinematics import Arm
        from robot_io import RealG1
        robot = RealG1(Arm(), a.iface, camera_host=a.host)     # reads rt/lowstate only; never engages the arms
        camera = robot.camera
    else:
        from real.camera import Camera
        camera = Camera(a.host)
    folder, other = Path(a.out) / a.kind, Path(a.out) / "other"
    folder.mkdir(parents=True, exist_ok=True)
    other.mkdir(parents=True, exist_ok=True)
    total = len(list(folder.glob("cut_*.png")))
    n = 1 + max([int(p.stem.split("_")[1]) for p in list(folder.glob("frame_*.npz")) + list(other.glob("frame_*.npz"))] or [0])
    print(f"{a.kind}: {total} pictures so far in {folder}")
    while True:
        if a.every:
            time.sleep(a.every)
        elif input("stir the items, then Enter (q + Enter: quit) ").strip().lower() == "q":
            break
        got, why = shot(camera, robot, a.roi, a.sam)
        if got is None:
            print("  " + why)
            continue
        frame, masks = got
        keep = in_basket(frame, masks)
        extra = {} if frame.T_base_cam is None else {"T_base_cam": frame.T_base_cam}
        tiles = []
        for home, wanted in ((folder, True), (other, False)):
            chosen = [m for m, k in zip(masks, keep) if k == wanted]
            if not chosen:
                continue
            np.savez_compressed(home / f"frame_{n}.npz", rgb=frame.rgb, depth=frame.depth, K=frame.K, q=frame.q, **extra)
            for i, m in enumerate(chosen):
                cv2.imwrite(str(home / f"mask_{n}_{i}.png"), m.astype(np.uint8) * 255)
                c = cut(frame.rgb, m)
                cv2.imwrite(str(home / f"cut_{n}_{i}.png"), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
                if wanted:
                    tiles.append(c)
        if tiles:
            cv2.imwrite(str(folder / "sheet.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
        total += len(tiles)
        print(f"  shot {n}: kept {len(tiles)} {a.kind}, {len(masks) - len(tiles)} outside the basket "
              f"({total} {a.kind} so far, SAM3 {sam.last.get('latency_s', 0):.1f} s)")
        n += 1

if __name__ == "__main__":
    main()
