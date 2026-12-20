"""Simulated G1 with the inputs and outputs of the real robot, for running the autonomous sort unchanged.

    from sim_io import SimIO
    io = SimIO(seed=3)
    f = io.frame()                                   # scene_types.Frame: head camera rgb + depth, K, T_base_cam, q (29)
    io.command(left_arm_q7=q7, waist_yaw=-1.2, waist_pitch=0.2, hand_open01=1.0)
    io.step(0.02)
    io.contacts()                                    # what the robot touches right now, and self-penetration
    io.walk(0.10, 0.0, -0.5)                         # move the pelvis in its own frame, then turn (open loop, with error if asked)
    io.report()                                      # contacts and penetration accumulated over all steps so far
    robot = SimG1(io, Arm())                         # the same calls as robot_io.RealG1, for sort_loop.Sorter

World frame: x forward, y left, z up, origin on the floor under the pelvis at the start. walk() moves the pelvis over
the floor (no gait: the legs are carried along rigidly), so the base frame leaves the world frame.
Everything handed out through Frame and truth() is in the base frame (origin at the pelvis, turning with it).
The layout follows the measurements of the real scene; values marked "assumed" in LAYOUT were not measured.
Only this side may read simulation ground truth (truth(), where()).

    python code/sim/sim_io.py --seed 3 --out results/sim_io      # writes head-camera frames in the format of the recorded real ones
"""
import argparse
import io as _io
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "real/s6_integration")]

from g1 import ARM, add_robot, vec  # noqa: E402
from products import decorate, register, visual  # noqa: E402
from robot_io import HAND_GAP_PER_RAD, HAND_RAD, Robot  # noqa: E402
from scene_types import PELVIS_Z, Basket, Box, Frame, Item, Scene  # noqa: E402

# Metres. XY in the base frame, heights above the floor.
LAYOUT = {
    # Shopping basket on a chair, straight ahead (measured from the head camera depth at waist yaw 0).
    "basket_center": [0.50, 0.0],
    "basket_opening": [0.35, 0.47],        # inner opening at the rim: [along x, along y]
    "basket_bottom": [0.29, 0.40],         # inner size at the bottom (assumed: the basket narrows downwards)
    "basket_rim": 0.85,
    "basket_depth": 0.25,                  # assumed
    "seat_size": [0.42, 0.48],             # assumed
    # Black case carrying the six boxes. Its shape relative to the robot is measured (waist turned to face it);
    # how far the robot has to turn from the basket to face it is assumed.
    "case_depth_axis_deg": -101.5,         # direction from the near face of the case to the far one
    "box_corner": [0.117, -0.440],         # near-left bottom corner of the near-left box, seen from the robot
    "case_top": 0.70,
    "case_size": [0.91, 0.66],             # [along the box row, depth] (assumed)
    "case_inset": [0.08, 0.03],            # case edge to the near-left box: [along the row, depth] (assumed)
    "box_size": [0.166, 0.246],            # outer [along the row, depth]
    "box_body": 0.162,                     # height of the box body
    "box_flap": 0.083,                     # standing flaps above the body
    "box_numbers": [3, 2, 1, 6, 5, 4],     # near row left to right, then far row. 3 and 2 are seen; the rest is assumed
    "boxes_per_row": 3,                    # 6 = all boxes in one row along the table front
    "box_gap": 0.0,                        # free space between two boxes of a row
    "label_size": [0.11, 0.095],
    "label_height": 0.09,                  # label centre above the case top
    "marker_size": 0.0,                    # edge of the black square of an ArUco marker (DICT_4X4_50, ID = box number) on every box, 0 = none
    "marker_face": "far_inside",           # "far_inside": inner face of the wall away from the robot, "near_outside": outer face of the wall towards it
    "waist_pitch_deg": 0.0,                # forward lean at the start
    # Products in the basket: kind -> count (event list: 20 in total)
    "counts": {"can": 6, "bag": 8, "caramel": 6},
    "container": "basket",                 # what stands on the chair: "basket", or "carton" (the open cardboard box used for practice)
}
# Replaces the basket values above when "container" is "carton" (inner size seen in the practice frames; the rim height is assumed).
CARTON = {"basket_opening": [0.29, 0.24], "basket_bottom": [0.29, 0.24], "basket_depth": 0.22, "basket_rim": 0.82}
CARTON_FLAP = 0.11                                                   # length of the four flaps at the carton's rim
K = np.array([[606.4, 0, 324.3], [0, 606.0, 256.6], [0, 0, 1.0]])   # colour intrinsics of the real head camera
SIZE = (480, 640)                                                    # rows, columns
PRODUCTS = json.loads((HERE / "config/layout-estimate.json").read_text())["products_from_docs"]   # cm
MASS = {"can": 0.085, "bag": 0.027, "caramel": 0.060}
HAND_OPEN, HAND_CLOSED = 0.0245, -0.02                               # finger slide [m] for hand_open01 = 1 and 0 (the URDF limits)
# Finger shape measured on the URDF meshes, in left_dex1_base_link at slide 0: (x from, x to, inner face y, thickness, half height)
FINGER_BAR = (0.052, 0.108, 0.0309, 0.008, 0.008)                    # the bar that carries the pad
FINGER_PAD = (0.104, 0.1433, 0.0229, 0.012, 0.0145)                  # the pad: 39 mm long, 29 mm wide; pads 95 mm apart open, 6 mm closed
HAND_BASE = ((0.0347, 0.0, 0.0), (0.0347, 0.029, 0.031))             # centre and half sizes of the gripper body
READY = np.array([0.2, 0.25, 0.0, 1.4, 0.0, 0.0, 0.0])               # left arm at start: hanging beside the body
RIGHT_ELBOW = 1.4                                                    # the fixed right arm of g1.add_robot
MOTORS_WAIST_YAW, MOTORS_WAIST_PITCH, MOTORS_LEFT_ARM, MOTORS_RIGHT_ELBOW = 12, 14, slice(15, 22), 25   # indices in the 29 motor order
NEAR = 0.05                                                          # self-clearance below this is reported [m]
WALK_SPEED, TURN_SPEED = 0.12, 0.30                                  # walking as commanded on the real robot [m/s, rad/s]


def _rot(yaw=0.0, pitch=0.0, roll=0.0):
    return Rotation.from_euler("zyx", [yaw, pitch, roll])


def _quat(r):
    return vec(r.as_quat(scalar_first=True))


def _box(world, name, pos, size, rgba, rot=None, collide=True, **kw):
    a = {"type": "box", "pos": vec(pos), "size": vec(np.asarray(size) / 2), "rgba": rgba, **kw}
    if rot is not None:
        a["quat"] = _quat(rot)
    if collide:
        return ET.SubElement(world, "geom", name=name, **a)
    return visual(world, **a)


def _basket(world, L):
    """Open basket with outward-leaning walls. Solid invisible walls hold the products; the lattice is drawn only."""
    cx, cy = L["basket_center"]
    (tx, ty), (bx, by) = L["basket_opening"], L["basket_bottom"]
    h, rim, t = L["basket_depth"], L["basket_rim"], 0.004
    z0 = rim - h
    carton = L["container"] == "carton"
    beige = ".66 .49 .30 1" if carton else ".86 .80 .66 1"
    floor = 0.03                                         # thicker than the real plate: a thin one lets a dropped carton pass through
    _box(world, "basket_floor", (cx, cy, z0 - floor / 2), (bx + 2 * t, by + 2 * t, floor), beige)
    seat = L["seat_size"]
    _box(world, "chair_seat", (cx, cy, z0 - floor - 0.015), (seat[0], seat[1], 0.03), ".15 .205 .32 1")
    for sx in (-1, 1):
        for sy in (-1, 1):
            p = (cx + sx * (seat[0] / 2 - 0.03), cy + sy * (seat[1] / 2 - 0.03))
            ET.SubElement(world, "geom", name=f"chair_leg_{sx}_{sy}", type="capsule", size=".012",
                          fromto=vec((*p, z0 - floor - 0.03, *p, 0.012)), rgba=".105 .13 .18 1")
    if carton:
        # Straight cardboard walls, and the four flaps as they stand in practice: the far one upright,
        # the left and right ones lying flat outwards, the near one hanging down outside.
        f = CARTON_FLAP
        for k, (pos, size) in enumerate([((cx + tx / 2 + t / 2, cy, z0 + h / 2), (t, ty + 2 * t, h)), ((cx - tx / 2 - t / 2, cy, z0 + h / 2), (t, ty + 2 * t, h)),
                                         ((cx, cy + ty / 2 + t / 2, z0 + h / 2), (tx, t, h)), ((cx, cy - ty / 2 - t / 2, z0 + h / 2), (tx, t, h))]):
            _box(world, f"basket_wall{k}", pos, size, beige)
        for k, (pos, size) in enumerate([((cx + tx / 2 + t / 2, cy, rim + f / 2), (t, ty, f)), ((cx - tx / 2 - 1.5 * t, cy, rim - f / 2), (t, ty, f)),
                                         ((cx, cy + ty / 2 + t + f / 2, rim - t / 2), (tx, f, t)), ((cx, cy - ty / 2 - t - f / 2, rim - t / 2), (tx, f, t))]):
            _box(world, f"basket_flap{k}", pos, size, beige)
        return
    # wall k: outward direction n, half the opening across it at the top / bottom, length along the wall
    for k, (n, top, bot, length) in enumerate([((1, 0), tx / 2, bx / 2, ty), ((-1, 0), tx / 2, bx / 2, ty),
                                               ((0, 1), ty / 2, by / 2, tx), ((0, -1), ty / 2, by / 2, tx)]):
        lean = np.arctan2(top - bot, h)
        slant = np.hypot(top - bot, h)
        n = np.array([*n, 0.0])
        along = np.cross([0, 0, 1], n)
        up = np.cos(lean) * np.array([0, 0, 1.0]) + np.sin(lean) * n
        rot = Rotation.from_matrix(np.column_stack([np.cross(along, up), along, up]))   # local x = out, y = along, z = up the wall
        mid = np.array([cx, cy, z0 + h / 2]) + n * ((top + bot) / 2 + t / 2)
        _box(world, f"basket_wall{k}", mid, (t, length + 2 * t, slant), "0 0 0 0", rot)

        def rail(v, w, zl, zh, thick=t):
            _box(world, None, mid + rot.apply([0, v, (zl + zh) / 2]), (thick, w, zh - zl), beige, rot, collide=False)

        rail(0, length + 2 * t, slant / 2 - 0.045, slant / 2, 0.008)           # solid band under the rim
        rail(0, length + 2 * t, -slant / 2, -slant / 2 + 0.025)                # solid band at the bottom
        rail(0, length + 2 * t, -0.012, 0.0)
        for v in np.linspace(-length / 2, length / 2, round(length / 0.024) + 1):
            rail(v, 0.009, -slant / 2 + 0.025, slant / 2 - 0.045)


def _digit_png(number):
    img = Image.new("RGB", (200, 170), "white")
    draw = ImageDraw.Draw(img)
    font = None
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, 175)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default(175)
    draw.text((100, 85), str(number), fill="black", font=font, anchor="mm")
    buf = _io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _marker_png(number):
    import cv2                                          # only needed for scenes with markers
    cells = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), number, 6 * 40)
    img = Image.fromarray(np.pad(cells, 40, constant_values=255)).convert("RGB")      # one cell of white border: 8 cells in all
    buf = _io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _case_and_boxes(scene, world, L, files):
    """Case with the open boxes on it, in rows of `boxes_per_row`. Returns {number: (centre xy, yaw of the label side)}."""
    th = np.radians(L["case_depth_axis_deg"])
    ud, ur = np.array([np.cos(th), np.sin(th)]), np.array([np.sin(th), -np.cos(th)])   # depth axis, row axis (robot's left to right)
    c0 = np.array(L["box_corner"])
    rot = _rot(th)                                                                     # local x = depth, local y = robot's left
    top = L["case_top"]
    (cw, cd), (iw, idp) = L["case_size"], L["case_inset"]
    centre = c0 - ur * iw - ud * idp + ur * cw / 2 + ud * cd / 2
    _box(world, "case", (*centre, top / 2), (cd, cw, top), ".115 .113 .115 1", rot)
    _box(world, None, (*centre, top - 0.04), (cd + 0.004, cw + 0.004, 0.012), ".055 .054 .057 1", rot, collide=False)
    assets = scene.find("asset")
    # One slightly domed quad for all labels: MuJoCo rejects a mesh whose vertices lie in one plane.
    lw, lh = L["label_size"]
    lines = []
    for j in range(3):
        for i in range(3):
            lines += [f"v {(i / 2 - 0.5) * lw:.5f} {(j / 2 - 0.5) * lh:.5f} {0.0004 * (i == 1 and j == 1):.5f}", f"vt {i / 2} {j / 2}"]
    for j in range(2):
        for i in range(2):
            a = 1 + i + 3 * j
            lines += [f"f {a}/{a} {a + 1}/{a + 1} {a + 4}/{a + 4}", f"f {a}/{a} {a + 4}/{a + 4} {a + 3}/{a + 3}"]
    files["label.obj"] = ("\n".join(lines) + "\n").encode()
    ET.SubElement(assets, "mesh", name="label_quad", file="label.obj", inertia="shell")
    (w, dp), t = L["box_size"], 0.0035
    height = L["box_body"] + L["box_flap"]
    card = ".66 .49 .30 1"
    out = {}
    for k, number in enumerate(L["box_numbers"]):
        i, j = k % L["boxes_per_row"], k // L["boxes_per_row"]
        c = c0 + ur * ((i + 0.5) * w + i * L["box_gap"]) + ud * (j + 0.5) * dp
        name = f"box{number}"
        _box(world, name + "_floor", (*c, top + t / 2), (dp, w, t), card, rot, solref=".004 1", priority="1")
        for s in (-1, 1):
            _box(world, f"{name}_side{s}", (*(c - s * ur * (w - t) / 2), top + height / 2), (dp, t, height), card, rot)
            _box(world, f"{name}_end{s}", (*(c + s * ud * (dp - t) / 2), top + height / 2), (t, w - 2 * t, height), card, rot)
        # Printed number on the outward face of each row: towards the robot for the near row.
        s = -1 if j == 0 else 1
        files[f"digit{number}.png"] = _digit_png(number)
        ET.SubElement(assets, "texture", type="2d", name=f"digit{number}", file=f"digit{number}.png")
        ET.SubElement(assets, "material", name=f"digit{number}", texture=f"digit{number}", specular="0", shininess="0")
        face = np.array([*(c + s * ud * (dp / 2 + 0.0008)), top + L["label_height"]])
        normal = np.array([*(s * ud), 0.0])
        right = np.cross([0, 0, 1.0], normal)                                          # quad x = to the reader's right
        visual(world, type="mesh", mesh="label_quad", material=f"digit{number}", pos=vec(face),
               quat=_quat(Rotation.from_matrix(np.column_stack([right, [0, 0, 1.0], normal]))))
        if L["marker_size"]:
            paper = L["marker_size"] * 8 / 6
            if "marker.obj" not in files:
                rows = [ln.split() for ln in files["label.obj"].decode().splitlines()]
                files["marker.obj"] = ("\n".join(f"v {float(r[1]) / lw * paper:.5f} {float(r[2]) / lh * paper:.5f} {r[3]}" if r[0] == "v" else " ".join(r)
                                                 for r in rows) + "\n").encode()
                ET.SubElement(assets, "mesh", name="marker_quad", file="marker.obj", inertia="shell")
            files[f"marker{number}.png"] = _marker_png(number)
            ET.SubElement(assets, "texture", type="2d", name=f"marker{number}", file=f"marker{number}.png")
            ET.SubElement(assets, "material", name=f"marker{number}", texture=f"marker{number}", specular="0", shininess="0")
            offset = dp / 2 - t - 0.0012 if L["marker_face"] == "far_inside" else -(dp / 2 + 0.0012)
            normal = np.array([*(-ud), 0.0])                                              # both faces look back at the robot
            right = np.cross([0, 0, 1.0], normal)
            visual(world, type="mesh", mesh="marker_quad", material=f"marker{number}", pos=vec([*(c + ud * offset), top + height - paper / 2 - 0.01]),
                   quat=_quat(Rotation.from_matrix(np.column_stack([right, [0, 0, 1.0], normal]))))
        out[number] = (c, float(np.arctan2(ur[1], ur[0])))
    return out


def _products(world, L):
    """Free bodies parked beside the scene; drop() moves them into the basket."""
    names = []
    diam, length = np.array(PRODUCTS["can_diameter_height"]) / 100
    thick, wide, long = np.array(PRODUCTS["chips_bag"]) / 100
    carton = np.array(PRODUCTS["caramel_box"]) / 100
    k = 0
    for kind, count in L["counts"].items():
        for _ in range(count):
            body = ET.SubElement(world, "body", name=f"{kind}_{k}", pos=vec((-2.0 - 0.3 * (k // 5), -1.5 + 0.3 * (k % 5), 0.15)))
            ET.SubElement(body, "freejoint")
            if kind == "can":
                ET.SubElement(body, "geom", type="cylinder", size=vec((diam / 2, length / 2)), mass=str(MASS[kind]), rgba=".07 .45 .12 1")
            elif kind == "caramel":
                ET.SubElement(body, "geom", type="box", size=vec(carton / 2), mass=str(MASS[kind]), rgba=".98 .55 .04 1")
            else:
                # Rigid stand-in for the soft bag, built from boxes (a flat ellipsoid sinks into what it rests on).
                # Nested plates follow the drawn pouch: thin at the sealed edge all around, thickest in the middle.
                for inset, half_thick, share in ((0.0, 0.0012, 0.1), (0.008, 0.008, 0.2), (0.020, 0.014, 0.3), (0.042, 0.019, 0.4)):
                    ET.SubElement(body, "geom", type="box", size=vec((long / 2 - inset, wide / 2 * 0.97 - inset, half_thick)),
                                  mass=str(MASS[kind] * share), rgba="1 .83 .04 0")
            decorate(body, "chips" if kind == "bag" else kind, PRODUCTS)
            names.append(body.get("name"))
            k += 1
    return names


def build(layout=None):
    """MuJoCo model of the measured scene with the fixed-base G1. Returns (model, product names, {number: (xy, yaw)})."""
    L = {**LAYOUT, **(layout or {})}
    if L["container"] == "carton":
        L.update({k: v for k, v in CARTON.items() if k not in (layout or {})})
    scene = ET.Element("mujoco", model="G1 basket to boxes")
    ET.SubElement(scene, "option", timestep="0.002", integrator="implicitfast", cone="elliptic", impratio="30")
    ET.SubElement(ET.SubElement(scene, "visual"), "global", offwidth=str(SIZE[1]), offheight=str(SIZE[0]))
    world = ET.SubElement(scene, "worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .1", rgba=".44 .44 .46 1")
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", diffuse=".6 .6 .6")
    ET.SubElement(world, "light", type="directional", pos="-1 1 3", dir=".4 -.3 -1", diffuse=".45 .45 .43", ambient=".2 .2 .21",
                  specular="0 0 0", castshadow="false")
    with tempfile.TemporaryDirectory() as tmp:
        files = register(scene, Path(tmp), PRODUCTS)
    # The head camera sees the caramel box orange (hue 15-20), not as yellow as the bags; the shared texture is yellower.
    files["caramel.png"] = (HERE / "textures/caramel_orange.png").read_bytes()
    _basket(world, L)
    boxes = _case_and_boxes(scene, world, L, files)
    names = _products(world, L)
    add_robot(scene, (0, 0, PELVIS_Z), 0, waist_yaw=True)
    pelvis = scene.find(".//body[@name='pelvis']")
    # add_robot fixes the forward lean of the trunk; here it is a driven joint like the waist yaw.
    torso = scene.find(".//body[@name='torso_link']")
    torso.insert(0, ET.Element("joint", name="waist_pitch", type="hinge", axis="0 1 0", range="-6 30", armature=".1", damping="5"))
    ET.SubElement(scene.find("actuator"), "position", name="waist_pitch", joint="waist_pitch", kp="900", kv="40", forcerange="-35 35")
    # The link between the two waist joints has no shape of its own: give it the mass a moving body needs.
    ET.SubElement(scene.find(".//body[@name='waist_yaw_link']"), "inertial", pos="0 0 0", mass="2", diaginertia=".01 .01 .01")
    pelvis.set("euler", "0 0 0")                       # add_robot faces -Y; here the robot faces +X like the base frame
    # The pelvis slides and turns over the floor, driven to a target: walking without a gait.
    for k, (name, kind, axis) in enumerate((("base_x", "slide", "1 0 0"), ("base_y", "slide", "0 1 0"), ("base_yaw", "hinge", "0 0 1"))):
        pelvis.insert(k, ET.Element("joint", name=name, type=kind, axis=axis, armature="2", damping="50"))
        ET.SubElement(scene.find("actuator"), "position", name=name, joint=name, kp="30000" if kind == "slide" else "8000",
                      kv="3000" if kind == "slide" else "800")
    # add_robot draws short flat fingers; replace them and the gripper body by the measured shape.
    base = scene.find(".//body[@name='left_dex1_base_link']")
    for g in base.findall("geom"):
        g.attrib.update(pos=vec(HAND_BASE[0]), size=vec(HAND_BASE[1]))
    for i, sign in ((1, -1), (2, 1)):
        finger = base.find(f"body[@name='pad{i}']")
        for g in finger.findall("geom"):
            finger.remove(g)
        for x0, x1, inner, thick, half_h in (FINGER_PAD, FINGER_BAR):       # the pad first: it is the body's first geom
            ET.SubElement(finger, "geom", type="box", pos=vec(((x0 + x1) / 2, sign * (inner + thick / 2), 0)), size=vec(((x1 - x0) / 2, thick / 2, half_h)),
                          friction="1.2 .01 .001", rgba=".12 .13 .14 1", contype="2", conaffinity="1")
    # Lower body as obstacles for the arm (the legs do not move: no walking or balance here).
    solid = {"contype": "2", "conaffinity": "1"}
    ET.SubElement(pelvis, "geom", name="pelvis_box", type="box", pos="0 0 -.042", size=".067 .094 .058", rgba=".15 .17 .21 1", **solid)
    for s, side in ((1, "left"), (-1, "right")):
        y = 0.095 * s
        hip, knee, ankle = (0, y, -0.1), (0.025, y, -0.43), (0, y, 0.072 - PELVIS_Z)
        for a, b, r, part in [(hip, knee, ".052", "thigh"), (knee, ankle, ".042", "shin")]:
            ET.SubElement(pelvis, "geom", name=f"{side}_{part}", type="capsule", size=r, fromto=vec(a + b), rgba=".74 .77 .81 1", **solid)
        ET.SubElement(pelvis, "geom", name=f"{side}_foot", type="box", pos=vec((0.038, y, 0.027 - PELVIS_Z)), size=".107 .045 .023",
                      rgba=".15 .17 .21 1", **solid)       # 4 mm above the floor: the feet do not rub on it
    cam = scene.find(".//camera[@name='head']")
    del cam.attrib["fovy"]
    px = 6e-6                                           # nominal pixel pitch: only the ratios below matter
    cam.attrib.update(resolution=f"{SIZE[1]} {SIZE[0]}", sensorsize=vec((SIZE[1] * px, SIZE[0] * px)),
                      focalpixel=vec((K[0, 0], K[1, 1])), principalpixel=vec((SIZE[1] / 2 - K[0, 2], SIZE[0] / 2 - K[1, 2])))
    model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
    for i in (1, 2):                                    # the fingers press with their full force on thin things too
        a = model.actuator(f"left_dex1_finger_joint_{i}").id
        model.actuator_gainprm[a, 0], model.actuator_biasprm[a, 1:3] = 12000, [-12000, -60]
    for pad in ("pad1", "pad2"):                        # finger pads: soft, high-friction contact with torsional grip
        g = model.body(pad).geomadr[0]
        model.geom_solref[g], model.geom_priority[g], model.geom_condim[g] = [0.005, 1], 1, 4
        model.geom_friction[g] = [1.1, 0.005, 0.0001]
    return model, names, boxes, L


class SimIO:
    """The robot as the sort loop sees it: frame() in, command() out, step() to let time pass."""

    def __init__(self, seed=0, layout=None, settle=True, depth_noise=False, walk_error=(0.0, 0.0)):
        """depth_noise: give frame() the faults of the real depth camera (see _real_depth) instead of exact depth.
        walk_error: (fraction of the distance, degrees) by which a walk may end off its target, drawn anew for every walk."""
        self.depth_noise, self.walk_error = depth_noise, walk_error
        self._cam_rng = np.random.default_rng(seed + 10_000)      # separate stream: the pile does not depend on how often frame() is called
        self.m, self.names, self._boxes, self.L = build(layout)
        m = self.m
        self.d = mj.MjData(m)
        self.rng = np.random.default_rng(seed)
        self.arm_act = [m.actuator("left_" + k).id for k in ARM]
        self.yaw_act = m.actuator("waist_yaw").id
        self.pitch_act = m.actuator("waist_pitch").id
        self.base_act = [m.actuator(n).id for n in ("base_x", "base_y", "base_yaw")]
        self.base_q = [m.joint(n).qposadr[0] for n in ("base_x", "base_y", "base_yaw")]
        self.pitch_q = m.joint("waist_pitch").qposadr[0]
        self.finger_act = [m.actuator(f"left_dex1_finger_joint_{i}").id for i in (1, 2)]
        self.arm_q = m.jnt_qposadr[m.actuator_trnid[self.arm_act, 0]]
        self.yaw_q = m.jnt_qposadr[m.actuator_trnid[self.yaw_act, 0]]
        self.cam = m.camera("head").id
        self.items = {n: m.body(n).id for n in self.names}
        self.pads = {m.body("pad1").id, m.body("pad2").id}
        root = m.body("pelvis").id
        self.robot_geom = (m.body_rootid[m.geom_bodyid] == root) & (m.geom_contype != 0)
        self._group = self._geom_groups()
        self._pairs = self._self_pairs()
        self._renderer = None
        self._log = {}                                   # (link, other) -> [group, max depth, seconds, max force]
        self._worst = {"self": 0.0, "items": 0.0}
        self.d.qpos[self.arm_q] = READY
        self.d.ctrl[self.arm_act] = READY
        self.d.qpos[self.pitch_q] = self.d.ctrl[self.pitch_act] = np.radians(self.L["waist_pitch_deg"])
        self.d.ctrl[self.finger_act] = HAND_OPEN
        for i in (1, 2):
            self.d.qpos[m.joint(f"left_dex1_finger_joint_{i}").qposadr[0]] = HAND_OPEN
        mj.mj_forward(m, self.d)
        self.drop(settle)
        self._log.clear()
        self._worst = {"self": 0.0, "items": 0.0}

    # ---- scene set-up -------------------------------------------------------------------------------------
    def _stuck(self, depth=0.004):
        """Products overlapping something by more than depth (one name per overlapping pair)."""
        m, d = self.m, self.d
        bodies = set(self.items.values())
        out = set()
        for i in np.flatnonzero(d.contact.dist[: d.ncon] < -depth):
            for b in m.geom_bodyid[d.contact.geom[i]][::-1]:
                if b in bodies:
                    out.add(m.body(b).name)
                    break
        return out

    def _drop_into_basket(self, names):
        m, d, L, rng = self.m, self.d, self.L, self.rng
        cx, cy = L["basket_center"]
        bx, by = L["basket_bottom"]
        for name in names:
            a = m.jnt_qposadr[m.body(name).jntadr[0]]
            v = m.jnt_dofadr[m.body(name).jntadr[0]]
            # Start just above the pile: a long fall drives thin parts into the products below.
            inside = [d.xpos[b][2] for n, b in self.items.items() if n != name and self.where(n) == "basket"]
            z = min(max(inside, default=L["basket_rim"] - L["basket_depth"]) + 0.12, L["basket_rim"] + 0.10)
            d.qpos[a:a + 3] = [cx + rng.uniform(-1, 1) * (bx / 2 - 0.09), cy + rng.uniform(-1, 1) * (by / 2 - 0.10), z]
            d.qpos[a + 3:a + 7] = Rotation.from_euler("zyx", [rng.uniform(0, 360), rng.uniform(-35, 35), rng.uniform(-35, 35)],
                                                      degrees=True).as_quat(scalar_first=True)
            d.qvel[v:v + 6] = 0
            mj.mj_step(m, d, nstep=160)

    def drop(self, settle=True):
        """Drop the products into the basket one after another in a seeded random order, then let the pile rest."""
        self._drop_into_basket(self.rng.permutation(self.names))
        for _ in range(4):                               # what bounced out, or came to rest inside another product, goes in again
            mj.mj_step(self.m, self.d, nstep=250)
            again = {n for n in self.names if self.where(n) != "basket"} | self._stuck()
            if not again:
                break
            self._drop_into_basket(sorted(again))
        m, d = self.m, self.d
        if settle:
            for _ in range(8):
                mj.mj_step(m, d, nstep=250)
                if max(np.abs(d.cvel[b]).max() for b in self.items.values()) < 0.02:
                    break
        d.time = 0.0

    # ---- what the real robot offers -----------------------------------------------------------------------
    def command(self, left_arm_q7=None, waist_yaw=None, hand_open01=None, waist_pitch=None):
        """Position targets, as sent to the motors: 7 left-arm angles, waist yaw, waist pitch (forward lean) [rad], hand 0 closed .. 1 open."""
        if waist_pitch is not None:
            self.d.ctrl[self.pitch_act] = float(waist_pitch)
        if left_arm_q7 is not None:
            self.d.ctrl[self.arm_act] = np.asarray(left_arm_q7, float)
        if waist_yaw is not None:
            self.d.ctrl[self.yaw_act] = float(waist_yaw)
        if hand_open01 is not None:
            self.d.ctrl[self.finger_act] = HAND_CLOSED + (HAND_OPEN - HAND_CLOSED) * float(np.clip(hand_open01, 0, 1))

    def base_pose(self):
        """(x, y, yaw) of the pelvis in the world."""
        return self.d.qpos[self.base_q].copy()

    def T_world_base(self):
        x, y, yaw = self.base_pose()
        T = np.eye(4)
        T[:3, :3] = _rot(yaw).as_matrix()
        T[:3, 3] = [x, y, PELVIS_Z]
        return T

    def to_base(self, p):
        """World point(s) [..., 3] in the base frame."""
        T = self.T_world_base()
        return (np.asarray(p, float) - T[:3, 3]) @ T[:3, :3]

    def walk(self, dx, dy, dyaw):
        """Move the pelvis by (dx, dy) in its own frame, then turn by dyaw, at walking speed. Arm, waist and hand targets stay.

        The legs do not step: they glide with the pelvis, and still collide with the chair, the case and the basket.
        With walk_error the end point is off like an open-loop walk; the caller has to look again afterwards.
        """
        frac, deg = self.walk_error
        scale = 1 + self._cam_rng.uniform(-frac, frac) if frac else 1.0
        dyaw = dyaw + (np.radians(self._cam_rng.uniform(-deg, deg)) if deg else 0.0)
        x, y, yaw = self.d.ctrl[self.base_act]
        goal = np.array([x + scale * (np.cos(yaw) * dx - np.sin(yaw) * dy), y + scale * (np.sin(yaw) * dx + np.cos(yaw) * dy), yaw])
        dt = self.m.opt.timestep
        for target, speed in ((goal, WALK_SPEED), (goal + [0, 0, dyaw], TURN_SPEED)):
            while True:
                rest = target - self.d.ctrl[self.base_act]
                dist = max(np.hypot(rest[0], rest[1]), abs(rest[2]))
                if dist < 1e-9:
                    break
                self.d.ctrl[self.base_act] += rest * min(1.0, speed * dt / dist)
                mj.mj_step(self.m, self.d)
                self._record()
        self.step(0.6)                                   # come to rest

    def step(self, dt):
        """Advance the physics by dt seconds, keeping the contact record up to date."""
        for _ in range(max(1, round(dt / self.m.opt.timestep))):
            mj.mj_step(self.m, self.d)
            self._record()

    @property
    def q(self):
        """29 joint angles in the motor order of rt/lowstate. Legs, waist roll/pitch and the right arm do not move here."""
        q = np.zeros(29)
        q[MOTORS_WAIST_YAW] = self.d.qpos[self.yaw_q]
        q[MOTORS_WAIST_PITCH] = self.d.qpos[self.pitch_q]
        q[MOTORS_LEFT_ARM] = self.d.qpos[self.arm_q]
        q[MOTORS_RIGHT_ELBOW] = RIGHT_ELBOW
        return q

    @property
    def hand_open01(self):
        j = self.m.joint("left_dex1_finger_joint_1").qposadr[0]
        return float((self.d.qpos[j] - HAND_CLOSED) / (HAND_OPEN - HAND_CLOSED))

    def hand_gap(self):
        """Distance between the inner faces of the two finger pads [m]."""
        a, b = (self.d.geom_xpos[self.m.body(p).geomadr[0]] for p in ("pad1", "pad2"))
        return float(np.linalg.norm(a - b) - FINGER_PAD[3])

    def T_base_cam(self):
        """Camera optical frame (z forward, x right, y down) in the base frame."""
        T = np.eye(4)
        T[:3, :3] = self.d.cam_xmat[self.cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = self.d.cam_xpos[self.cam]
        return np.linalg.inv(self.T_world_base()) @ T

    def frame(self, max_depth=6.0):
        """Head camera image and depth at the real camera's resolution and intrinsics, with the robot state."""
        if self._renderer is None:
            self._renderer = mj.Renderer(self.m, *SIZE)
            self._opt = mj.MjvOption()
            self._opt.geomgroup[3] = 0                   # the head shell would cover the lens
        mj.mj_forward(self.m, self.d)
        r = self._renderer
        r.disable_depth_rendering()
        r.update_scene(self.d, camera=self.cam, scene_option=self._opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.d, camera=self.cam, scene_option=self._opt)
        depth = r.render().astype(np.float32)
        depth[depth > max_depth] = 0
        if self.depth_noise:
            depth = self._real_depth(depth, rgb)
        return Frame(rgb=rgb, depth=depth, K=K.copy(), T_base_cam=self.T_base_cam(), q=self.q, stamp=float(self.d.time))

    def item_masks(self):
        """{product name: [H, W] bool} of the pixels each product covers in the head camera right now."""
        if self._renderer is None:
            self.frame()
        r = self._renderer
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=self.cam, scene_option=self._opt)
        seg = r.render()
        r.disable_segmentation_rendering()
        geom = np.where(seg[..., 1] == int(mj.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        body = np.where(geom >= 0, self.m.geom_bodyid[np.maximum(geom, 0)], -1)
        return {name: body == b for name, b in self.items.items() if (body == b).any()}

    def _real_depth(self, depth, rgb):
        """Stereo depth as the D435 gives it: no reading closer than 0.28 m, at depth steps, in the shadow a near object
        throws to its left, or on patches of dark surfaces; a few lost speckles, and noise that grows with the square of the distance."""
        rng = self._cam_rng
        out = depth + rng.normal(0, 1, depth.shape).astype(np.float32) * 0.004 * depth**2
        lost = depth < 0.28
        step = np.zeros(depth.shape, bool)
        for axis in (0, 1):
            jump = np.abs(np.diff(depth, axis=axis)) > 0.03
            pad = [(0, 0), (0, 0)]
            pad[axis] = (0, 1)
            jump = np.pad(jump, pad)
            step |= jump | np.roll(jump, 1, axis)
        # The left imager sees past the left edge of a near object: the band without a match is wider on that side.
        for shift in (1, 2, 3):
            step |= np.roll(step, -shift, 1) & (rng.random(depth.shape) < 0.7)
        lost |= step
        # Stereo shadow: what lies behind the left edge of a near object is seen by one imager only. The band without
        # depth is as wide as the difference of the two disparities, baseline * f * (1 / near - 1 / far) pixels.
        far, near = depth[:, :-1], depth[:, 1:]
        edge = (far - near > 0.03) & (near > 0.1)
        width = np.zeros(depth.shape, np.float32)
        front = np.zeros(depth.shape, np.float32)        # depth of the object that throws the shadow
        width[:, :-1][edge] = np.minimum(40, 0.05 * K[0, 0] * (1 / near[edge] - 1 / far[edge]))
        front[:, :-1][edge] = near[edge]
        cols = depth.shape[1]
        for k in range(int(width.max())):                # only what is behind that object is hidden, not a nearer thing in the band
            lost[:, : cols - k] |= (width[:, k:] > k) & (depth[:, : cols - k] > front[:, k:] + 0.02)
        cell = 32                                        # dark, textureless surfaces (the black case) lose large patches
        patch = rng.random((depth.shape[0] // cell + 1, depth.shape[1] // cell + 1)) < 0.35
        patch = np.kron(patch, np.ones((cell, cell), bool))[: depth.shape[0], : depth.shape[1]]
        lost |= patch & (rgb.sum(2) < 110)
        lost |= rng.random(depth.shape) < 0.004
        out[lost] = 0
        return out

    # ---- contact and penetration --------------------------------------------------------------------------
    def _geom_groups(self):
        m = self.m
        group = []
        for g in range(m.ngeom):
            name, body = m.geom(g).name, m.body(m.geom_bodyid[g]).name
            if self.robot_geom[g]:
                group.append("robot")
            elif m.geom_bodyid[g] in self.items.values():
                group.append("item")
            elif name.startswith("basket"):
                group.append("basket")
            elif name.startswith("box"):
                group.append("box")
            elif name.startswith("chair"):
                group.append("chair")
            elif name in ("case", "floor"):
                group.append(name)
            else:
                group.append("" if m.geom_contype[g] == 0 else body)
        return group

    def _link(self, g):
        return self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name

    def _self_pairs(self):
        """Robot geom pairs that must stay apart: the left arm and hand against the rest of the body and its own far links."""
        m = self.m
        geoms = np.flatnonzero(self.robot_geom)
        body = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        left = [g for g in geoms if body[g].startswith(("left_", "pad")) and not m.geom(g).name]   # the chain, shoulder first
        pairs = []
        for k, g in enumerate(left):
            if k == 0:
                continue                                 # the shoulder capsule sits in the torso
            near_torso = k == 1                          # the upper arm hangs right beside the torso at rest
            for o in geoms:
                far_left = o in left[: max(0, k - 2)]
                rest = (body[o].startswith(("torso_", "right_")) and not near_torso) or (body[o] == "pelvis" and k >= 2)
                hand = {"left_dex1_base_link", "pad1", "pad2"}       # the fingers slide inside the gripper body
                if (far_left or rest) and not (body[g] in hand and body[o] in hand):
                    pairs.append((g, o))
        return pairs

    def self_clearance(self):
        """[(distance, link a, link b)] for body parts closer than NEAR; negative distance = one part inside another."""
        out = []
        for a, b in self._pairs:
            dist = mj.mj_geomDistance(self.m, self.d, a, b, NEAR, None)
            if dist < NEAR:
                out.append((float(dist), self._link(a), self._link(b)))
        return sorted(out)

    def contacts(self):
        """Everything the robot touches now, and penetration anywhere.

        Returns a list of dicts: link, other (geom or body name), group ("item", "basket", "box", "case", "chair",
        "floor" or "self"), depth (metres one shape is inside the other, 0 when just touching), force [N],
        grasp (True for a finger pad on a product). Self entries come from self_clearance() with depth > 0.
        """
        m, d = self.m, self.d
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom
            if self.robot_geom[b] and not self.robot_geom[a]:
                a, b = b, a
            if not self.robot_geom[a]:
                continue
            f = np.zeros(6)
            mj.mj_contactForce(m, d, i, f)
            other = m.body(m.geom_bodyid[b]).name if self._group[b] == "item" else self._link(b)
            out.append({"link": self._link(a), "other": other, "group": self._group[b], "depth": max(0.0, -float(c.dist)),
                        "force": float(f[0]), "grasp": m.geom_bodyid[a] in self.pads and self._group[b] == "item"})
        for dist, a, b in self.self_clearance():
            if dist < 0:
                out.append({"link": a, "other": b, "group": "self", "depth": -dist, "force": 0.0, "grasp": False})
        return out

    def item_penetration(self):
        """Deepest overlap between products, or between a product and the basket, boxes, case, chair or floor [m]."""
        d = self.d
        if d.ncon == 0:
            return 0.0
        g = d.contact.geom
        env = ~self.robot_geom[g].any(axis=1)
        return float(max(0.0, -d.contact.dist[env].min())) if env.any() else 0.0

    def _record(self):
        dt = self.m.opt.timestep
        d = self.d
        if d.ncon and self.robot_geom[d.contact.geom].any():
            for c in self.contacts():
                if c["group"] == "self":
                    continue
                e = self._log.setdefault((c["link"], c["other"]), [c["group"], 0.0, 0.0, 0.0, c["grasp"]])
                e[1], e[2], e[3] = max(e[1], c["depth"]), e[2] + dt, max(e[3], c["force"])
        self._worst["items"] = max(self._worst["items"], self.item_penetration())
        if round(d.time / dt) % 10 == 0:                 # geom distances cost more than the step: sample at 50 Hz
            for dist, a, b in self.self_clearance():
                if dist < 0:
                    e = self._log.setdefault((a, b), ["self", 0.0, 0.0, 0.0, False])
                    e[1], e[2] = max(e[1], -dist), e[2] + 10 * dt
                    self._worst["self"] = max(self._worst["self"], -dist)

    def report(self):
        """Contacts since the start: per (link, other) the group, deepest overlap, seconds in contact and largest force.

        "unwanted" lists the entries that are not a finger pad holding a product.
        """
        rows = [{"link": a, "other": b, "group": g, "depth": round(depth, 4), "seconds": round(sec, 3), "force": round(force, 1), "grasp": grasp}
                for (a, b), (g, depth, sec, force, grasp) in sorted(self._log.items())]
        return {"contacts": rows, "unwanted": [r for r in rows if not r["grasp"]],
                "max_self_penetration": round(self._worst["self"], 4), "max_item_penetration": round(self._worst["items"], 4)}

    # ---- simulation ground truth (never used by code/real) ------------------------------------------------
    def kind(self, name):
        return name.rsplit("_", 1)[0]

    def held(self):
        """Name of the product both finger pads press on, or None."""
        m, d = self.m, self.d
        touch = {}
        for a, b in m.geom_bodyid[d.contact.geom[: d.ncon]] if d.ncon else []:
            for pad, other in ((a, b), (b, a)):
                if pad in self.pads and other in self.items.values():
                    touch.setdefault(other, set()).add(pad)
        for body, pads in touch.items():
            if pads == self.pads:
                return m.body(body).name
        return None

    def where(self, name):
        """"held", "basket", "box:<number>", "case", "chair", "floor" or "air" for one product."""
        if self.held() == name:
            return "held"
        L, p = self.L, self.d.xpos[self.items[name]]
        (cx, cy), (tx, ty) = L["basket_center"], L["basket_opening"]
        if abs(p[0] - cx) < tx / 2 and abs(p[1] - cy) < ty / 2 and L["basket_rim"] - L["basket_depth"] < p[2] < L["basket_rim"] + 0.03:
            return "basket"
        th = np.radians(L["case_depth_axis_deg"])
        ud, ur = np.array([np.cos(th), np.sin(th)]), np.array([np.sin(th), -np.cos(th)])
        w, dp = L["box_size"]
        top = L["case_top"]
        for number, (c, _) in self._boxes.items():
            r = p[:2] - c
            if abs(r @ ur) < w / 2 and abs(r @ ud) < dp / 2 and top < p[2] < top + L["box_body"] + L["box_flap"]:
                return f"box:{number}"
        speed = np.abs(self.d.cvel[self.items[name]][3:]).max()
        if speed > 0.05:
            return "air"
        if p[2] < 0.08:
            return "floor"
        if abs(p[2] - top) < 0.08:
            return "case"
        return "chair" if p[2] < L["basket_rim"] - L["basket_depth"] + 0.05 else "air"

    def truth(self):
        """The scene as scene_types.Scene in the base frame, straight from the simulator state."""
        L = self.L
        _, _, base_yaw = self.base_pose()
        xy = lambda c: self.to_base([*c, 0.0])[:2]
        tx, ty = L["basket_opening"]                     # Basket.size is [long, short], yaw the direction of the long side
        basket = Basket(center=xy(L["basket_center"]), yaw=(0.0 if tx > ty else np.pi / 2) - base_yaw, size=np.array([max(tx, ty), min(tx, ty)]),
                        rim_z=L["basket_rim"] - PELVIS_Z, floor_z=L["basket_rim"] - L["basket_depth"] - PELVIS_Z)
        w, dp = L["box_size"]
        boxes = [Box(number=n, center=xy(c), yaw=yaw - base_yaw, size=np.array([w - 0.007, dp - 0.007]),
                     rim_z=L["case_top"] + L["box_body"] + L["box_flap"] - PELVIS_Z, floor_z=L["case_top"] + 0.0035 - PELVIS_Z)
                 for n, (c, yaw) in sorted(self._boxes.items())]
        items = []
        exact, self.depth_noise = self.depth_noise, False
        frame = self.frame()
        self.depth_noise = exact
        for name, mask in self.item_masks().items():     # the visible products, with the surface points the camera sees
            pts, _ = frame.points(mask)
            if len(pts):
                items.append(Item(kind=self.kind(name), points=pts, mask=mask, score=1.0))
        return Scene(basket=basket, boxes=boxes, items=items)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class SimG1(Robot):
    """The simulated robot behind the calls of robot_io.Robot, so sort_loop.Sorter and Robot.follow run on it unchanged.

    The camera pose in the frames comes from the joint angles through kinematics.Arm, as on the real robot.
    """

    can_walk = True

    def __init__(self, io, arm):
        self.io, self.arm = io, arm

    def walk(self, dx, dy, dyaw, q7, waist, hand):
        self.command(q7, waist, hand)
        self.io.walk(dx, dy, dyaw)

    def q(self):
        return self.io.q

    def now(self):
        """The clock of the run: simulated seconds, which pass at another rate than real ones."""
        return float(self.io.d.time)

    def command(self, q7, waist, hand):
        self.io.command(q7, waist[0], hand, waist_pitch=waist[1])

    def tick(self, dt):
        self.io.step(dt)

    def frame(self):
        f = self.io.frame()
        f.T_base_cam = self.arm.T_base_cam(f.q)
        return f

    def hand_gap(self):
        """As the real hand reports it: from the motor angle, 0 when fully closed."""
        return self.io.hand_open01 * HAND_RAD * HAND_GAP_PER_RAD


def main():
    ap = argparse.ArgumentParser(description="Write head-camera frames of the simulated scene (rgb png + depth npz with K, like the recorded real frames).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "results/sim_io")
    ap.add_argument("--yaw", type=float, nargs="*", default=[0.0, -75.0], help="waist yaw angles to look from [deg]")
    ap.add_argument("--marker", type=float, default=0.0, help="edge of an ArUco marker on every box [m], 0 = none")
    ap.add_argument("--marker-face", choices=["far_inside", "near_outside"], default="far_inside")
    ap.add_argument("--depth-noise", action="store_true", help="depth with the holes and noise of the real camera")
    ap.add_argument("--container", choices=["basket", "carton"], default="basket", help="what stands on the chair")
    ap.add_argument("--counts", default=None, help="products as can,bag,caramel, e.g. 0,4,0 (default: the 20 of the event)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layout = {"container": args.container, "marker_size": args.marker, "marker_face": args.marker_face}
    if args.counts:
        layout["counts"] = dict(zip(("can", "bag", "caramel"), map(int, args.counts.split(","))))
    io = SimIO(args.seed, layout=layout, depth_noise=args.depth_noise)
    for yaw in args.yaw:
        io.command(waist_yaw=np.radians(yaw))
        io.step(1.5)
        f = io.frame()
        stem = args.out / f"seed{args.seed}_yaw{yaw:+.0f}"
        Image.fromarray(f.rgb).save(f"{stem}_rgb.png")
        seg = np.full(SIZE, -1, np.int16)                 # index into the "items" list of the truth file, -1 = no product
        for name, mask in io.item_masks().items():
            seg[mask] = io.names.index(name)
        np.savez_compressed(f"{stem}_depth.npz", depth=f.depth, K=f.K, T_base_cam=f.T_base_cam, q=f.q, seg=seg)
        print(f"{stem}_rgb.png  valid depth {np.mean(f.depth > 0.1):.2f}  camera {f.T_base_cam[2, 3] + PELVIS_Z:.3f} m above the floor")
    io.command(waist_yaw=0.0)
    io.step(1.5)
    s = io.truth()
    truth = {"basket": {"center": s.basket.center.tolist(), "size": s.basket.size.tolist(), "rim_z": s.basket.rim_z, "floor_z": s.basket.floor_z},
             "boxes": [{"number": b.number, "center": b.center.tolist(), "yaw": b.yaw, "size": b.size.tolist(), "rim_z": b.rim_z, "floor_z": b.floor_z} for b in s.boxes],
             "visible": sorted(io.item_masks()),
             "items": [{"name": n, "kind": io.kind(n), "where": io.where(n), "center": io.to_base(io.d.xpos[b]).round(4).tolist()}
                       for n, b in io.items.items()]}
    (args.out / f"seed{args.seed}_truth.json").write_text(json.dumps(truth, indent=1))
    print("in basket:", sum(i["where"] == "basket" for i in truth["items"]), "of", len(truth["items"]), "| report:", io.report())
    io.close()


if __name__ == "__main__":
    main()
