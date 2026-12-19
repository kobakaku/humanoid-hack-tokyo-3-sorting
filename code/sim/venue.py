"""Offline MuJoCo layout preview. Dimensions in the input JSON are cm."""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from products import basket_details, decorate, register
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[2]
config = json.loads((root / "code/sim/config/layout-estimate.json").read_text())
parser = argparse.ArgumentParser()
flaps = parser.add_mutually_exclusive_group()
flaps.add_argument(
    "--upright", action="store_true", help="Include upright flaps (default)"
)
flaps.add_argument(
    "--folded",
    dest="upright",
    action="store_false",
    help="Use the box body height without flaps",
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
    "--layout",
    choices=["venue", "practice", "line", "arc", "chair", "chair-boxes"],
    default="arc",
)
parser.add_argument(
    "--centered",
    action="store_true",
    help="Center the case in front of the G1 and move the chair back 18 cm",
)
parser.add_argument(
    "--riser",
    action="store_true",
    help="Put the white support box under the basket on the chair",
)
args = parser.parse_args()
on_chair = args.layout in ("chair", "chair-boxes")
if (args.centered or args.riser) and not on_chair:
    parser.error("--centered and --riser require --layout chair or chair-boxes")
output = args.output
output.mkdir(parents=True, exist_ok=True)
scene = ET.Element("mujoco", model="Pickers tabletop")
option = ET.SubElement(scene, "option", timestep="0.002", integrator="implicitfast")
if on_chair:
    option.attrib.update(cone="elliptic", impratio="30")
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


def container(name, x, y, h, width, depth, height, thick, bottom, color):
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


# Box centers use the near-right corner of the support; world XY uses its center.
b = config["destination_boxes"]
bw, bd = b["reported_width"], b["assumed_depth"]
bh = b["reported_wall_height"] + (b["flap_length"] if args.upright else 0)
basket = config["basket"]
ow, od, oh = basket["venue_dimensions"]
if on_chair:
    import chair

    layout = config["chair_layout"].copy()
    if args.centered:
        layout.update(config["chair_centered"])
    if args.riser:
        layout.update(config["chair_riser"])
    w, d, h = layout["case_width_depth_height"]
    centers = layout["box_centers"] if args.layout == "chair-boxes" else []
    bw, bd, body_height = layout["box_width_depth_body"]
    bh = body_height + (layout["estimated_flap"] if args.upright else 0)
    footprints = []
    x, y, support = chair.furniture(world, layout, (ow, od))
    ow, od = od, ow
    world.find("camera[@name='overview']").attrib.update(
        pos="1.6 -1.93 1.85", xyaxes=".85 .53 0 -.24 .39 .89", fovy="36"
    )
    world.find("camera[@name='top']").attrib.update(
        pos=".24 .2 2.9", xyaxes="-1 0 0 0 -1 0", fovy="38"
    )
else:
    table = config["table"]
    w, d = table["measured_width_depth"]
    h = table["measured_height"]
    block("table", (0, 0, h - 2), (w, d, 4), ".34 .43 .29")
    if args.layout != "venue":
        layout = config[args.layout + "_layout"]
        centers = layout["box_centers"]
        x, y = layout["basket_center"]
    else:
        x0, y0 = b["estimated_first_center"]
        centers = [
            (x0 + i * (bw + b["assumed_gap"]), y0 + j * (bd + b["assumed_gap"]))
            for j in range(b["rows"])
            for i in range(b["columns"])
        ]
        x, y = basket["estimated_center"]
    footprints = [(x, y, ow, od)]
    x, y, support = x - w / 2, d / 2 - y, h

assert len(centers) == (0 if args.layout == "chair" else 6)
footprints.extend((cx, cy, bw, bd) for cx, cy in centers)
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
    container(
        f"bin_{k}", cx - w / 2, d / 2 - cy, h, bw, bd, bh, 0.35, 0.4, ".65 .41 .21"
    )
    if on_chair:
        chair.number_panel(
            world, k + 1, cx - w / 2, d / 2 - cy, h + body_height / 2, bd
        )
    else:
        tag_panel(k + 1, cx - w / 2, d / 2 - cy + bd / 2, h + bh - 6)

if centers:
    ET.SubElement(
        world,
        "camera",
        name="tags",
        pos="0 1.5 2.65",
        xyaxes="-1 0 0 0 -.79 .61",
        fovy="34",
    )
    print(args.layout, "max center depth (cm):", max(cy for _, cy in centers))
wall = basket["assumed_wall"]
iw, idp, ih = ow - 2 * wall, od - 2 * wall, oh - basket["assumed_floor"]
container("basket", x, y, support, ow, od, oh, wall, oh - ih, ".85 .79 .63")
basket_details(world, x, y, support, ow, od, oh, wall)
ET.SubElement(
    world,
    "camera",
    name="basket",
    pos=cm((x, y, support + 84)),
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
if on_chair:
    pile = chair.mixed_pile(rng)
for k, (kind, dx, dy, shape, size, mass, color) in enumerate(items):
    if on_chair:
        (dx, dy, dz), angles = next(pile[kind])
        rot = Rotation.from_euler("xyz", angles, degrees=True)
        orientation = {"quat": " ".join(map(str, rot.as_quat(scalar_first=True)))}
        z = support + basket["assumed_floor"] + dz
    else:
        roll = -90 if kind == "can" and k >= 18 else 0
        if roll:
            dx, dy = (k - 18.5) * 19, 0
        dx, dy = np.array([dx, dy]) + rng.uniform(-0.55, 0.55, 2)
        yaw = rng.uniform(-8, 8) if kind == "chips" else rng.uniform(-45, 45)
        orientation = {"euler": f"{roll} 0 {yaw}"}
        z = support + oh - ih + levels[k]
    body = ET.SubElement(
        world,
        "body",
        name=f"{kind}_{k}",
        pos=cm((x + dx, y + dy, z)),
        **orientation,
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
mode = args.layout + ("-centered" if args.centered else "")
if args.riser:
    mode += "-riser"
metadata = {}
if centers:
    mode += "-upright" if args.upright else "-standard"
    metadata = {"centers": centers, "rim_height_cm": h + bh}
if on_chair:
    chair.robot(scene, layout, files)
    metadata.update(
        layout,
        box_centers=centers,
        box_labels=chair.LABELS if centers else [],
        seed=args.seed,
        basket_center_xy_cm=[x, y],
        basket_base_cm=support,
        basket_rim_cm=support + oh,
    )
(output / (mode + ".xml")).write_text(ET.tostring(scene, encoding="unicode"))
(output / (mode + ".json")).write_text(json.dumps(metadata))
if args.export_only:
    raise SystemExit(0)
model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
data = mj.MjData(model)
if on_chair:
    mj.mj_resetDataKeyframe(model, data, model.key("inspect").id)
mj.mj_forward(model, data)
assert all(c.dist >= -1e-6 for c in data.contact), "Initial scene overlap"
mj.mj_step(model, data, nstep=2500)
assert np.isfinite(data.qpos).all() and data.time > 4.99
inside = sum(
    abs(px * 100 - x) < iw / 2 and abs(py * 100 - y) < idp / 2 and pz * 100 > support
    for px, py, pz in data.xpos[
        model.jnt_bodyid[model.jnt_type == mj.mjtJoint.mjJNT_FREE]
    ]
)
print(
    f"{inside}/{len(items)} product centers over basket footprint; basket rim {support + oh:g} cm above floor"
)
if args.view:
    import time
    from threading import Event

    import mujoco.viewer

    toggle = Event()
    head = Event()
    turn = None

    def keypress(key):
        if on_chair and key == ord("Y"):
            toggle.set()
        if on_chair and key == ord("H"):
            head.set()

    with mujoco.viewer.launch_passive(model, data, key_callback=keypress) as viewer:
        viewer.cam.type = mj.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0, 0, 0.82]
        viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 90, -45, 2.15
        if on_chair:
            print(
                "Y: turn empty-handed between basket and case | H: head / free camera"
            )
            head_id = model.camera("head").id
            viewer.cam.lookat[:] = [0.24, 0.2, 0.6]
            viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = (
                121,
                -26,
                2.4,
            )
            yaw = data.actuator("waist_yaw").ctrl
            basket_yaw = np.radians(layout["basket_yaw_deg"])
        while viewer.is_running():
            start = time.monotonic()
            if on_chair:
                in_head = (
                    viewer.cam.type == mj.mjtCamera.mjCAMERA_FIXED
                    and viewer.cam.fixedcamid == head_id
                )
                if head.is_set():
                    head.clear()
                    in_head = not in_head
                    viewer.cam.type = (
                        mj.mjtCamera.mjCAMERA_FIXED
                        if in_head
                        else mj.mjtCamera.mjCAMERA_FREE
                    )
                    viewer.cam.fixedcamid = head_id if in_head else -1
                viewer.opt.geomgroup[3] = not in_head
                if toggle.is_set():
                    toggle.clear()
                    goal = 0 if yaw[0] > basket_yaw / 2 else basket_yaw
                    turn = chair.yaw_preview(yaw[0], goal, model.opt.timestep)
            if turn is None:
                mj.mj_step(model, data, nstep=10)
            else:
                for _ in range(10):
                    value = next(turn, None)
                    if value is None:
                        turn = None
                        break
                    yaw[0] = value
                    mj.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0, 10 * model.opt.timestep - (time.monotonic() - start)))
else:
    cameras = ["overview", "top", "basket"]
    options = mj.MjvOption()
    if on_chair:
        options.geomgroup[3] = 1
    if centers:
        cameras.append("tags")
    with mj.Renderer(model, 800, 1200) as renderer:
        for camera in cameras:
            renderer.update_scene(data, camera=camera, scene_option=options)
            Image.fromarray(renderer.render()).save(output / f"{mode}-{camera}.png")
    if on_chair:
        options.geomgroup[3] = 0  # Exclude the simplified head shell around the lens.
        with mj.Renderer(model, 480, 640) as renderer:
            renderer.update_scene(data, camera="head", scene_option=options)
            Image.fromarray(renderer.render()).save(output / f"{mode}-head.png")
