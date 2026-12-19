"""Local, robot-free MuJoCo layout preview. Dimensions in the input JSON are cm."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from products import basket_details, decorate, register

root = Path(__file__).resolve().parents[2]
config = json.loads((root / "code/sim/config/layout-estimate.json").read_text())
parser = argparse.ArgumentParser()
flaps = parser.add_mutually_exclusive_group()
flaps.add_argument(
    "--upright", action="store_true", help="25 cm rim, matching the basket (default)"
)
flaps.add_argument(
    "--folded", dest="upright", action="store_false", help="Alternative 17 cm rim"
)
parser.set_defaults(upright=True)
parser.add_argument("--view", action="store_true")
parser.add_argument(
    "--export-only",
    action="store_true",
    help="Write MJCF for the manipulation benchmark without stepping or rendering",
)
parser.add_argument("--output", type=Path, default=root / "results/venue")
parser.add_argument(
    "--seed",
    type=int,
    default=4,
    help="Repeatable package rotations and position jitter",
)
parser.add_argument(
    "--layout", choices=["venue", "practice", "line", "arc"], default="arc"
)
args = parser.parse_args()
output = args.output
output.mkdir(parents=True, exist_ok=True)
scene = ET.Element("mujoco", model="Pickers tabletop")
ET.SubElement(scene, "option", timestep="0.002", integrator="implicitfast")
visual = ET.SubElement(scene, "visual")
ET.SubElement(visual, "global", offwidth="1200", offheight="800")
world = ET.SubElement(scene, "worldbody")
ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", diffuse=".65 .65 .65")
ET.SubElement(
    world,
    "camera",
    name="overview",
    pos="0 -1.65 2.35",
    xyaxes="1 0 0 0 .707 .707",
    fovy="34",
)
ET.SubElement(
    world, "camera", name="top", pos="0 0 2.9", xyaxes="1 0 0 0 1 0", fovy="36"
)


def cm(values):
    return " ".join(str(x / 100) for x in values)


def block(name, pos, dims, color):
    ET.SubElement(
        world,
        "geom",
        name=name,
        type="box",
        pos=cm(pos),
        size=cm(np.array(dims) / 2),
        rgba=color + " 1",
    )


def container(name, x, y, width, depth, height, thick, bottom, color):
    block(name + "_floor", (x, y, h + bottom / 2), (width, depth, bottom), color)
    for sign in (-1, 1):
        block(
            f"{name}_side{sign}",
            (x + sign * (width - thick) / 2, y, h + height / 2),
            (thick, depth, height),
            color,
        )
        block(
            f"{name}_end{sign}",
            (x, y + sign * (depth - thick) / 2, h + height / 2),
            (width - 2 * thick, thick, height),
            color,
        )


table = config["table"]
w, d = table["measured_width_depth"]
h = table["measured_height"]
block("table", (0, 0, h - 2), (w, d, 4), ".34 .43 .29")
b = config["destination_boxes"]
bw, bd = b["reported_width"], b["assumed_depth"]
bh = b["reported_wall_height"] + (b["flap_length"] if args.upright else 0)
x0, y0 = b["estimated_first_center"]
basket = config["basket"]
ow, od, oh = basket["venue_dimensions"]
if args.layout != "venue":
    layout = config[args.layout + "_layout"]
    centers = layout["box_centers"]
    x, y = layout["basket_center"]
else:
    centers = [
        (x0 + i * (bw + b["assumed_gap"]), y0 + j * (bd + b["assumed_gap"]))
        for j in range(b["rows"])
        for i in range(b["columns"])
    ]
    x, y = basket["estimated_center"]
assert len(centers) == 6
footprints = [(x, y, ow, od)] + [(cx, cy, bw, bd) for cx, cy in centers]
for k, (cx, cy, width, depth) in enumerate(footprints):
    assert width / 2 <= cx <= w - width / 2 and depth / 2 <= cy <= d - depth / 2
    for px, py, pw, pd in footprints[:k]:
        assert abs(cx - px) >= (width + pw) / 2 or abs(cy - py) >= (depth + pd) / 2
# Rows sampled from docs/print/apriltag_36h11_1-10_80mm.pdf (IDs 1–6).
# Each byte is one 8-cell row, most significant bit at viewer left; 1 = white.
TAG_ROWS = (
    "00485a0c1e743600",
    "0038104802247600",
    "000c264a72704e00",
    "002202287a1e2e00",
    "001a386a36461e00",
    "0050205c4a344000",
)


def tag_panel(tag_id, x, y, z):
    # One 80 mm tag with a 10 mm white margin on the robot-facing (+Y) wall.
    def strip(suffix, dx, dz, width, height, layer, color):
        ET.SubElement(
            world,
            "geom",
            name=f"tag_{tag_id}_{suffix}",
            type="box",
            pos=cm((x + dx, y + 0.01 + layer * 0.02, z + dz)),
            size=cm((width / 2, 0.005, height / 2)),
            rgba=color,
            contype="0",
            conaffinity="0",
        )

    white = "1 1 1 1"
    strip("paper", 0, 0, 10, 10, 0, white)
    strip("black", 0, 0, 8, 8, 1, "0 0 0 1")
    for row, bits in enumerate(bytes.fromhex(TAG_ROWS[tag_id - 1])):
        for col in range(8):
            if bits & (128 >> col):
                strip(f"{row}_{col}", 3.5 - col, 3.5 - row, 1, 1, 2, white)


for k, (cx, cy) in enumerate(centers):
    container(f"bin_{k}", cx - w / 2, d / 2 - cy, bw, bd, bh, 0.35, 0.4, ".65 .41 .21")
    tag_panel(k + 1, cx - w / 2, d / 2 - cy + bd / 2, h + bh - 6)

ET.SubElement(
    world,
    "camera",
    name="tags",
    pos="0 1.5 2.65",
    xyaxes="-1 0 0 0 -.79 .61",
    fovy="34",
)
print(args.layout, "max center depth (cm):", max(cy for _, cy in centers))
x, y = x - w / 2, d / 2 - y
wall = basket["assumed_wall"]
iw, idp, ih = ow - 2 * wall, od - 2 * wall, oh - basket["assumed_floor"]
container("basket", x, y, ow, od, oh, wall, oh - ih, ".85 .79 .63")
basket_details(world, x, y, h, ow, od, oh, wall)
ET.SubElement(
    world,
    "camera",
    name="basket",
    pos=cm((x, y, h + 84)),
    xyaxes="1 0 0 0 1 0",
    fovy="43",
)
products = config["products_from_docs"]
files = register(scene, output, products)
rng = np.random.default_rng(args.seed)
diam, length = products["can_diameter_height"]
t, a, l = products["chips_bag"]
items = []
for j in range(2):
    for i in range(3):
        items.append(
            (
                "can",
                (i - 1) * 14,
                (j - 0.5) * 14,
                "cylinder",
                [diam / 2, length / 2],
                0.085,
                ".07 .45 .12",
            )
        )
for j in range(2):
    for i in range(3):
        items.append(
            (
                "caramel",
                (i - 1) * 13,
                (j - 0.5) * 12,
                "box",
                np.array(products["caramel_box"]) / 2,
                0.060,
                ".98 .55 .04",
            )
        )
for j in range(4):
    for i in range(2):
        items.append(
            (
                "chips",
                (i - 0.5) * 22,
                (-1) ** (i + j) * 4,
                "ellipsoid",
                [l / 2, a / 2, t / 2],
                0.027,
                "1 .83 .04",
            )
        )
assert len(items) == products["count_in_basket"]
# Alternate packets and rigid items instead of burying all the cans under a single layer.
items = [
    items[i]
    for i in (0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 10, 16, 17, 18, 19, 11, 4, 5)
]
# Start in non-overlapping layers so the upper items do not fall from a metre above the basket.
levels = (
    [6] * 4
    + [13.2] * 3
    + [15.6]
    + [19] * 2
    + [23.2] * 2
    + [26.5]
    + [29.8, 34, 34, 38.2, 41.5, 46.5, 46.5]
)
for k, (kind, dx, dy, shape, size, mass, color) in enumerate(items):
    roll = -90 if kind == "can" and k >= 18 else 0
    if roll:
        dx, dy = (k - 18.5) * 19, 0
    dx, dy = np.array([dx, dy]) + rng.uniform(-0.55, 0.55, 2)
    yaw = rng.uniform(-8, 8) if kind == "chips" else rng.uniform(-45, 45)
    body = ET.SubElement(
        world,
        "body",
        name=f"{kind}_{k}",
        pos=cm((x + dx, y + dy, h + oh - ih + levels[k])),
        euler=f"{roll} 0 {yaw}",
    )
    ET.SubElement(body, "freejoint")
    ET.SubElement(
        body,
        "geom",
        type=shape,
        size=cm(size),
        mass=str(mass),
        rgba=color + (" 0" if kind == "chips" else " 1"),
    )
    decorate(body, kind, products)
mode = args.layout + "-" + ("upright" if args.upright else "standard")
(output / (mode + ".xml")).write_text(ET.tostring(scene, encoding="unicode"))
(output / (mode + ".json")).write_text(
    json.dumps({"centers": centers, "rim_height_cm": h + bh})
)
if args.export_only:
    raise SystemExit(0)
model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
data = mj.MjData(model)
mj.mj_forward(model, data)
assert all(c.dist >= -1e-6 for c in data.contact), "Initial product overlap"
mj.mj_step(model, data, nstep=2500)
assert np.isfinite(data.qpos).all() and data.time > 4.99
inside = sum(
    abs(px * 100 - x) < iw / 2 and abs(py * 100 - y) < idp / 2 and pz * 100 > h
    for px, py, pz in data.xpos[1:]
)
print(f"{inside}/{len(items)} product centers over basket footprint; {bh} cm rim")
if args.view:
    import time

    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mj.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0, 0, 0.82]
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 90, -45, 2.15
        while viewer.is_running():
            start = time.monotonic()
            mj.mj_step(model, data, nstep=10)
            viewer.sync()
            time.sleep(max(0, 10 * model.opt.timestep - (time.monotonic() - start)))
else:
    with mj.Renderer(model, 800, 1200) as renderer:
        for camera in ("overview", "top", "basket", "tags"):
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(output / f"{mode}-{camera}.png")
