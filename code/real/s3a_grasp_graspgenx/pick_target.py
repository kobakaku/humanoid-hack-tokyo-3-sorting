"""Plan a LEFT-arm pick of one named product from the basket, from the head camera. Sends nothing to the robot.

  python pick_target.py --item プリングルズ            # live frame (teleimager on PC2) + rt/lowstate
  python pick_target.py --item chips --frame f.npz     # saved frame from grab.py (rgb, depth, K, q)

Products: プリングルズ / pringles, ポテトチップス / chips, ミルクキャラメル / caramel.
Steps: SAM3 on every product's prompts (each mask goes to the product with the best score, so a bag is not taken
for a box) -> the target's masks -> basket walls from a SAM3 "basket" mask -> GraspGenX on the top instance
(chips: side grasps first) -> cuRobo with a time budget. Output: out/pick_<item>.json, out/pick_<item>.png, plan npz.
"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))   # code/: real.*
from real.g1_head import joint_T, lowstate, R_LINK_OPT  # noqa: E402

PRODUCTS = {
    "pringles": {"names": ["プリングルズ", "pringles"], "prompts": ["Pringles can", "cylindrical can"], "min_down": 0.5, "prefer": "top"},
    "chips": {"names": ["ポテトチップス", "chips"], "prompts": ["potato chips bag", "snack bag"], "min_down": 0.0, "prefer": "side"},
    "caramel": {"names": ["ミルクキャラメル", "caramel"], "prompts": ["milk caramel box", "small box"], "min_down": 0.3, "prefer": "top"},
}
BASKET_H, BASKET_WALL = 0.253, 0.016
READY = np.array([-1.9223, 2.2, -1.7693, -0.9379, 1.7453, -0.05, -0.05])   # a ready pose of the right arm, mirrored to the left
RIGHT_TUCK = {"right_shoulder_pitch_joint": 0.3, "right_shoulder_roll_joint": -0.25, "right_shoulder_yaw_joint": 0.0,
              "right_elbow_joint": 0.9, "right_wrist_roll_joint": 0.0, "right_wrist_pitch_joint": 0.0, "right_wrist_yaw_joint": 0.0}
ARM_NAMES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]


# A classifier trained on head-camera pieces of the three products (core/product_classifier.py). SAM3 names a mask by
# the prompt that scores best on it and takes a part-hidden caramel box for a snack bag; where the classifier is sure,
# its product is taken instead. Without the model file the names stay SAM3's.
PRODUCT_MODEL = Path(os.environ.get("PRODUCT_MODEL", HERE.parents[2] / "records" / "products" / "model.npz"))
LOOK_SURE = 0.9
LOOK_MIN_PX = 1000        # smaller masks are slivers between products: the classifier reads them wrongly too often
STRIP_LOW, STRIP_LONG, STRIP_SHORT = 0.06, 0.11, 0.035   # a strip: its middle this near the basket floor, at least this long, at most this wide [m]
#   (measured on the robot's frames: the wall strips are 12-13 cm x 2-3 cm, 1 cm over the floor; a caramel box is 8.7 x 4.5 or 8.7 x 2.2 cm)
LOOK_ITEM = {"can": "pringles", "bag": "chips", "caramel": "caramel"}
_LOOK = {}


def name_by_look(rgb, obs, found, points, basket=None):
    """Rename the masks in `found` (dicts with mask, item, prompt) whose product the classifier reads otherwise with
    LOOK_SURE or more, slivers left as they are; `points(mask, obs)` gives a mask's points. Returns how many were renamed.
    A mask SAM3 called a caramel box keeps that name (the classifier has seen too few of them, and none from the white
    back). With `basket`: a long thin strip low in the basket is the far wall seen through the near one, not a product;
    it gets the item "other" and is no target."""
    if "model" not in _LOOK:
        _LOOK["model"] = None
        if PRODUCT_MODEL.exists():
            from core.product_classifier import ProductModel
            m = ProductModel.load(PRODUCT_MODEL)
            _LOOK["model"] = m if m.head else None     # only a model that learned from head-camera pieces
    if not found:
        return 0
    pieces = [SimpleNamespace(mask=f["mask"], points=points(f["mask"], obs)) for f in found]
    renamed = 0
    if basket is not None:
        for f, pc in zip(found, pieces):
            P = np.asarray(pc.points, float)
            if len(P) < 50 or float(np.median(P[:, 2])) > float(basket["floor"]) + STRIP_LOW:
                continue
            xy = P[:, :2] - np.median(P[:, :2], 0)
            _, V = np.linalg.eigh(np.cov(xy.T))
            ext = [float(np.percentile(xy @ V[:, k], 98) - np.percentile(xy @ V[:, k], 2)) for k in (1, 0)]   # long, short
            if ext[0] >= STRIP_LONG and ext[1] <= STRIP_SHORT:
                f.update(item="other", prompt=f"{f['prompt']} > not a product (a low strip)")
                renamed += 1
    if _LOOK["model"] is None:
        return renamed
    for f, (kind, p) in zip(found, _LOOK["model"].predict(rgb, pieces)):
        if kind == "other" and p >= LOOK_SURE and f["item"] != "other" and f["mask"].sum() >= LOOK_MIN_PX:
            f.update(item="other", prompt=f"{f['prompt']} > not a product")     # the basket's lattice, a carton, a glove: no target
            renamed += 1
            continue
        item = LOOK_ITEM.get(kind)
        if item is not None and p >= LOOK_SURE and item != f["item"] and f["item"] not in ("caramel", "other") and f["mask"].sum() >= LOOK_MIN_PX:
            f.update(item=item, prompt=f"{f['prompt']} > {item}")
            renamed += 1
    return renamed


# How likely the left arm reaches an item, from where the item lies in the pelvis frame: fitted to the targets the planner
# tried on the robot (which had an IK solution and which had none). The arm reaches best REACH_BEST ahead and left of the
# pelvis; the score falls per metre nearer, further, to the right and to the left of that.
REACH_BEST = (0.45, 0.03)                  # x, y [m]
REACH_FALL = (23.3, 40.1, 15.7, 17.8)      # nearer, further, right, left [1/m]
REACH_FEW, REACH_SMALL = 1500, 4.0         # an item with fewer points than this comes after the well-seen ones (as if 10 to 25 cm further off)


def reach_score(pc):
    """Higher = the left arm is more likely to reach the item with points `pc` [N, 3] (pelvis frame)."""
    x, y = np.median(pc[:, :2], 0)
    dx, dy = x - REACH_BEST[0], y - REACH_BEST[1]
    small = REACH_SMALL if len(pc) < REACH_FEW else 0.0     # a sliver of an item (seen through the basket's lattice, or half hidden) is a poor first try
    return float(-REACH_FALL[0] * max(-dx, 0) - REACH_FALL[1] * max(dx, 0) - REACH_FALL[2] * max(-dy, 0) - REACH_FALL[3] * max(dy, 0) - small)


# How far the held item reaches below the fingertips while it is carried: the carry and the place are made that much higher
# (plus CARRY_OVER / PLACE_OVER), so that it clears the basket rim and the rim of the box. A bag hangs straight down from
# where it is gripped; a can or a box keeps its place between the pads. Only part of an item may have been seen, so the
# reach is never taken shorter than HANG[key][0], nor longer than the product is (HANG[key][1]).
HANG = {"chips": (0.15, 0.21), "pringles": (0.08, 0.12), "caramel": (0.06, 0.09)}   # least, most [m]
HANG_HIDDEN = 0.06                      # a bag reaches this much further than its seen part (measured on the robot: seen 0.095, hanging 0.14) [m]
CARRY_OVER, PLACE_OVER = 0.17, 0.05     # free height over the basket rim / the box rim, under the hanging item [m]
TCP_X, TIP_X = 0.111, 0.143             # gripper root -> point between the pads / end of the pads, along the approach [m]


def hang_below(pc, T_root, key):
    """How far the item with points `pc` [N, 3] reaches from the fingertips when gripped at T_root (4x4 root pose, z the
    approach) and lifted [m]: the distance from the point between the pads to the item's farthest point, less the part of
    the pads past that point."""
    lo, hi = HANG.get(key, (0.15, 0.21))
    tcp = T_root[:3, 3] + TCP_X * T_root[:3, 2]
    far = float(np.percentile(np.linalg.norm(np.asarray(pc, float) - tcp, axis=1), 98)) if len(pc) else hi
    hidden = HANG_HIDDEN if key == "chips" else 0.0     # only the top of a bag in the pile is seen: it goes on under its neighbours
    return float(np.clip(far - (TIP_X - TCP_X) + hidden, lo, hi))


def clearances(hang):
    """(carry_clear, place_clear): how high over the basket rim / over the box rim the fingertips go for an item that hangs
    `hang` below them. 0.15 m gives the 0.23 / 0.20 used before; a can or a caramel box needs less, a bag held by its end more."""
    return float(hang + CARRY_OVER), float(hang + PLACE_OVER)


def product_key(name):
    for k, v in PRODUCTS.items():
        if name == k or name in v["names"]:
            return k
    raise SystemExit(f"unknown item {name}; one of {[n for v in PRODUCTS.values() for n in v['names']]}")


def basket_from_cloud(rgb, obs, segment):
    """Basket footprint, rim and floor from a SAM3 'shopping basket' mask. None if not found."""
    m, s = segment.masks(rgb, "shopping basket")
    if len(s) == 0:
        return None
    p = segment.points(m[int(np.argmax(s))], obs)
    p = p[np.linalg.norm(p[:, :2], axis=1) < 1.2]
    if len(p) < 500:
        return None
    rim = float(np.percentile(p[:, 2], 97))
    top = p[p[:, 2] > rim - 0.06]
    (cx, cy), (w, h), deg = cv2.minAreaRect(top[:, :2].astype(np.float32))
    return {"center": [float(cx), float(cy)], "size": [float(w), float(h)], "deg": float(deg), "rim": rim, "floor": rim - BASKET_H}


def basket_world(b):
    """Four walls (outer size from the rim points) and a floor block under the basket, rotated by deg about z."""
    a = np.deg2rad(b["deg"])
    q = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    c, s = np.cos(a), np.sin(a)
    (cx, cy), (w, h), z0 = b["center"], b["size"], b["floor"]
    H = b["rim"] - z0 + 0.005
    out = {}
    for name, (lx, ly, dx, dy) in {"wall_a-": (-w / 2 + BASKET_WALL / 2, 0, BASKET_WALL, h), "wall_a+": (w / 2 - BASKET_WALL / 2, 0, BASKET_WALL, h),
                                     "wall_b-": (0, -h / 2 + BASKET_WALL / 2, w, BASKET_WALL), "wall_b+": (0, h / 2 - BASKET_WALL / 2, w, BASKET_WALL)}.items():
        out[name] = {"dims": [dx + 0.01, dy + 0.01, H], "pose": [cx + c * lx - s * ly, cy + s * lx + c * ly, z0 + H / 2, *q]}
    table = {"dims": [w + 0.04, h + 0.04, 0.5], "pose": [cx, cy, z0 - 0.25, *q]}
    return out, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", nargs="+", required=True, help="one or more products; models load once, then each is planned in turn")
    ap.add_argument("--frame", help="npz from grab.py (rgb, depth, K, q); default: live camera + lowstate")
    ap.add_argument("--start", choices=["ready", "now"], default="ready")
    ap.add_argument("--right", choices=["tuck", "now"], default="tuck", help="right arm in the planner: tucked (move it there first) or as it is")
    ap.add_argument("--waist-pitch", type=float, default=None, help="plan with this waist pitch instead of the measured one (the robot must lean first)")
    ap.add_argument("--budget", type=float, default=10.0, help="cuRobo time budget per item instance [s]")
    ap.add_argument("--out", default=str(HERE / "out"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    if a.frame:
        f = np.load(a.frame)
        rgb, depth, K, q = f["rgb"], f["depth"], f["K"], f["q"]
        T_frame = f["T_base_cam"] if "T_base_cam" in f.files else None
    else:
        q = lowstate()
        from real.camera import Camera
        rgb, depth, K, _ = Camera().read()
        T_frame = None
    qw = q[12:15].copy()
    if a.waist_pitch is not None:
        qw[2] = a.waist_pitch
    T_base_cam = joint_T("waist_yaw_joint", qw[0]) @ joint_T("waist_roll_joint", qw[1]) @ joint_T("waist_pitch_joint", qw[2]) @ joint_T("d435_joint") @ R_LINK_OPT
    if T_frame is not None and a.waist_pitch is None:   # sim frames carry their own camera pose
        T_base_cam = T_frame
    if a.waist_pitch is not None and abs(a.waist_pitch - q[14]) > 0.02:
        print("note: --waist-pitch differs from the frame's; the camera pose is moved with it, but the image was taken at", round(float(q[14]), 3))
    obs = {"rgb": rgb, "depth": depth, "K": K, "T_base_cam": T_base_cam}
    from core import segment
    t = time.time()
    basket = basket_from_cloud(rgb, obs, segment)
    t_basket = time.time() - t
    models = {}
    for name in a.item:
        run_item(a, name, q, qw, rgb, K, obs, T_base_cam, basket, t_basket, segment, models, out)


def run_item(a, name, q, qw, rgb, K, obs, T_base_cam, basket, t_basket, segment, models, out):
    key = product_key(name)
    prod = PRODUCTS[key]
    tm, res = {"basket_s": t_basket}, {"item": key, "waist": qw.round(3).tolist()}
    t = time.time()
    found = []   # every product's masks; overlapping masks keep the best-scoring product
    for k, v in PRODUCTS.items():
        for pr in v["prompts"]:
            for m, s in zip(*segment.masks(rgb, pr)):
                if m.sum() > 0.25 * m.size:
                    continue
                dup = [f for f in found if (m & f["mask"]).sum() > 0.5 * (m | f["mask"]).sum()]
                if dup:
                    if s > dup[0]["score"]:
                        dup[0].update(mask=m, score=float(s), item=k, prompt=pr)
                    continue
                found.append({"mask": m, "score": float(s), "item": k, "prompt": pr})
    name_by_look(rgb, obs, found, segment.points)
    tm["sam3_s"] = time.time() - t
    res["basket"] = basket
    kern = np.ones((7, 7), np.uint8)
    cands = []
    for f in found:
        p = segment.points(cv2.erode(f["mask"].astype(np.uint8), kern) > 0, obs)
        if basket is not None:
            p = p[p[:, 2] > basket["floor"] + 0.005]
        if len(p) < 150:
            continue
        c = np.median(p, 0)
        if basket is not None:   # inside the basket footprint (rotated)
            d = c[:2] - basket["center"]
            a_ = np.deg2rad(basket["deg"])
            lx, ly = d @ [np.cos(a_), np.sin(a_)], d @ [-np.sin(a_), np.cos(a_)]
            if abs(lx) > basket["size"][0] / 2 or abs(ly) > basket["size"][1] / 2:
                continue
        cands.append({**f, "pc": p, "center": c, "top": float(np.percentile(p[:, 2], 90))})
    res["seen"] = [{"item": c["item"], "prompt": c["prompt"], "score": round(c["score"], 2), "center": c["center"].round(3).tolist(), "n": len(c["pc"])} for c in cands]
    targets = sorted([c for c in cands if c["item"] == key], key=lambda c: -c["top"])
    vis = rgb.copy()
    for c in cands:
        col = (0, 255, 0) if c["item"] == key else (120, 120, 120)
        cnt, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnt, -1, col, 2)
        v, u = np.nonzero(c["mask"])
        cv2.putText(vis, f"{c['item']} {c['score']:.2f}", (int(u.min()), max(12, int(v.min()) - 3)), 0, 0.45, col, 1)
    res["n_targets"] = len(targets)
    if not targets:
        cv2.imwrite(str(out / f"pick_{key}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        res["result"] = "item not seen"
        print(json.dumps(res, indent=1)); (out / f"pick_{key}.json").write_text(json.dumps(res, indent=1))
        return

    from core import plan
    if not models:
        from core.grasp import GraspGenerator
        t = time.time(); models["gen"] = GraspGenerator(); tm["graspgenx_load_s"] = time.time() - t
        right = RIGHT_TUCK if a.right == "tuck" else {f"right_{n}_joint": float(v) for n, v in zip(ARM_NAMES, q[22:29])}
        joints = {"waist_yaw_joint": qw[0], "waist_roll_joint": qw[1], "waist_pitch_joint": qw[2], **right}
        floor = basket["floor"] if basket else -0.3
        t = time.time(); P = plan.ArmPlanner(floor, joints, table_box=((0.15, 0.75), (-0.1, 0.5))); tm["curobo_load_s"] = time.time() - t
        if basket:
            world, P.table = basket_world(basket)
        else:
            world = {}
        P.set_world(world)
        models.update(P=P, world=world)
    gen, P, world = models["gen"], models["P"], models["world"]
    q0 = READY if a.start == "ready" else q[15:22]
    res["tries"] = []
    pick = None
    rng = np.random.default_rng(0)
    for it in targets[:3]:
        pc = it["pc"] if len(it["pc"]) <= 4000 else it["pc"][rng.choice(len(it["pc"]), 4000, replace=False)]
        keep = ~(cv2.dilate(it["mask"].astype(np.uint8), kern) > 0)
        rest = segment.points(keep, obs)
        rest = rest[np.linalg.norm(rest[:, :2] - np.median(pc[:, :2], 0), axis=1) < 0.3]
        rest = rest[rng.choice(len(rest), min(8192, len(rest)), replace=False)].astype(np.float32)
        t = time.time()
        g, gaps = gen.grasps(pc.astype(np.float32), rest, min_down=prod["min_down"], prefer=prod["prefer"])
        log = {"center": it["center"].round(3).tolist(), "n_grasps": len(g), "graspgenx_s": round(time.time() - t, 2)}
        if len(g):
            pick = plan.plan_pick_fast(P, q0, g, pc, world, budget_s=a.budget, log=log)
        res["tries"].append(log)
        for T in g[:15][::-1]:
            pts = np.array([T[:3, 3] - 0.1 * T[:3, 2], T[:3, 3]])
            Pc = (np.linalg.inv(T_base_cam) @ np.c_[pts, np.ones(2)].T)[:3]
            uv = (K @ Pc)[:2] / Pc[2]
            cv2.arrowedLine(vis, tuple(map(int, uv[:, 0])), tuple(map(int, uv[:, 1])), (255, 0, 255), 2, tipLength=0.25)
        if pick is not None:
            G = g[pick["grasp"]]
            res["plan"] = {"grasp_xyz": G[:3, 3].round(3).tolist(), "approach_down": round(float(-G[2, 2]), 2), "closing_vertical": round(float(abs(G[2, 0])), 2),
                           "gap_m": round(float(gaps[pick["grasp"]]), 3),
                           **{k: {"steps": len(pick[k][0]), "sec": round(len(pick[k][0]) * pick[k][1], 2)} for k in ("approach", "reach", "lift")}}
            np.savez(out / f"plan_{key}.npz", **{k: pick[k][0] for k in ("approach", "reach", "lift")}, dt=pick["approach"][1], grasp=G, gap=gaps[pick["grasp"]], start=q0)
            break
    res["result"] = "planned" if pick is not None else "no plan"
    res["time"] = {k: round(v, 1) for k, v in tm.items()}
    cv2.imwrite(str(out / f"pick_{key}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    (out / f"pick_{key}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
