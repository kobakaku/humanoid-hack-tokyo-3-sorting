"""What the pick would aim at in one recorded attempt, without the robot and without the IK: the SAM3 masks, the names
the product classifier gives them, the order the targets are tried in, and the best grasp candidates on each target.

  python pick_preview.py <attempt folder with obs.npz and masks.npz> <item: chips | pringles | caramel> <out.png> [--model model.npz]

Draws on the head picture: every target of the item in the order it would be tried (1 = first), its best grasp (red: the
closing line between the pads, green: the approach) and the kind of that grasp. Prints one line per target. Reads the
attempt folder only. The basket is taken from plan.json next to the attempt if there is one, else it is left out (then
the basket walls do not limit the grasps, and the wall strips are not removed).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import shape_grasp as SG   # noqa: E402

PROMPT_ITEM = (("can", "pringles"), ("bag", "chips"), ("box", "caramel"))
HINT = {"chips": "bag", "pringles": "cylinder", "caramel": "box"}
REACH_BEST, REACH_FALL = (0.45, 0.03), (23.3, 40.1, 15.7, 17.8)      # as pick_target.reach_score
LOOK_ITEM = {"can": "pringles", "bag": "chips", "caramel": "caramel"}


def reach_score(pc):
    x, y = np.median(pc[:, :2], 0)
    dx, dy = x - REACH_BEST[0], y - REACH_BEST[1]
    return float(-REACH_FALL[0] * max(-dx, 0) - REACH_FALL[1] * max(dx, 0) - REACH_FALL[2] * max(-dy, 0) - REACH_FALL[3] * max(dy, 0) - (4.0 if len(pc) < 1500 else 0.0))


def main():
    argv = sys.argv[1:]
    model = None
    if "--model" in argv:
        k = argv.index("--model")
        model = argv[k + 1]
        del argv[k:k + 2]
    if len(argv) != 3:
        sys.exit(__doc__)
    folder, item, out = Path(argv[0]), argv[1], argv[2]
    obs, mk = np.load(folder / "obs.npz"), np.load(folder / "masks.npz", allow_pickle=True)
    rgb, depth, K, T = obs["rgb"], obs["depth"], obs["K"], obs["T_base_cam"]
    Ti = np.linalg.inv(T)
    v, u = np.nonzero(depth > 0.1)
    z = depth[v, u]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
    lab = np.full(depth.shape, -1)
    found = []
    for i, (m, pr) in enumerate(zip(mk["masks"], mk["prompts"])):
        m = m.astype(bool)
        lab[m] = i
        name = next((it for key, it in PROMPT_ITEM if key in str(pr)), "other")
        found.append({"mask": m, "item": name, "prompt": str(pr), "i": i})
    L = lab[v, u]
    pts = {f["i"]: P[L == f["i"]] for f in found}
    if model:   # the names as pick_target.name_by_look gives them (without the basket: the wall strips stay)
        from core.product_classifier import ProductModel
        M = ProductModel.load(model)
        pieces = [SimpleNamespace(mask=f["mask"], points=pts[f["i"]]) for f in found]
        for f, (kind, p) in zip(found, M.predict(rgb, pieces)):
            if kind == "other" and p >= 0.9 and f["mask"].sum() >= 1000:
                f.update(item="other", prompt=f["prompt"] + " > not a product")
            elif LOOK_ITEM.get(kind) and p >= 0.9 and LOOK_ITEM[kind] != f["item"] and f["item"] not in ("caramel", "other") and f["mask"].sum() >= 1000:
                f.update(item=LOOK_ITEM[kind], prompt=f["prompt"] + " > " + LOOK_ITEM[kind])
    targets = [f for f in found if f["item"] == item and len(pts[f["i"]]) >= 150]
    targets.sort(key=lambda f: (float(np.median(pts[f["i"]][:, 1])) < -0.08, -reach_score(pts[f["i"]])))   # as ik_pick orders them
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def px(p):
        c = Ti[:3, :3] @ np.asarray(p, float) + Ti[:3, 3]
        return int(K[0, 0] * c[0] / c[2] + K[0, 2]), int(K[1, 1] * c[1] / c[2] + K[1, 2])

    rng = np.random.default_rng(0)
    for n, f in enumerate(targets, 1):
        pc = pts[f["i"]]
        pc = pc if len(pc) <= 4000 else pc[rng.choice(len(pc), 4000, replace=False)]
        near = (L != f["i"]) & (np.linalg.norm(P[:, :2] - np.median(pc[:, :2], 0), axis=1) < 0.3)
        nb = P[near]
        nb = nb[rng.choice(len(nb), min(20000, len(nb)), replace=False)]
        g, _, info = SG.shape_grasps(pc, nb, None, n_max=96, hint=HINT[item])
        kinds = ["fit" if c.get("fit") else "edge" if c.get("edge") else "press-in" if c["soft"] else "pinch" for c in info["cand"]]
        cs, _ = cv2.findContours(f["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        mid = px(np.median(pc, 0))
        if len(g):
            c0 = info["cand"][0]
            tcp, x, a = np.array(c0["tcp"]), g[0][:3, 0], g[0][:3, 2]
            cv2.line(img, px(tcp - 0.0425 * x), px(tcp + 0.0425 * x), (0, 0, 255), 2)
            cv2.line(img, px(tcp - 0.08 * a), px(tcp), (0, 255, 0), 2)
            text = f"{n}:{kinds[0]} {round(c0['e'] * 1000)}mm"
        else:
            text = f"{n}:none"
        cv2.putText(img, text, mid, 0, 0.45, (0, 0, 0), 3)
        cv2.putText(img, text, mid, 0, 0.45, (0, 255, 255), 1)
        print(f"{n}. mask {f['i']} ({f['prompt']}), {len(pts[f['i']])} points, middle {np.median(pc, 0).round(2).tolist()}, reach {reach_score(pc):.1f}: "
              + (f"{kinds[0]} first; " if kinds else "no candidate; ") + ", ".join(f"{k} {kinds.count(k)}" for k in ("fit", "edge", "pinch", "press-in") if kinds.count(k)) + " | " + info["why"][:140])
    others = [f for f in found if f["item"] != item]
    print(f"{len(targets)} target(s) for {item}; other masks: " + ", ".join(f"{it} {sum(o['item'] == it for o in others)}" for it in sorted({o['item'] for o in others})))
    cv2.imwrite(out, img)


if __name__ == "__main__":
    main()
