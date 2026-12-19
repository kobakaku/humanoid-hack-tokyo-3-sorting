"""Photo-based L1 practice scene. Dimensions are estimates in centimetres."""

import xml.etree.ElementTree as ET
from itertools import pairwise

import mujoco as mj
import numpy as np
from g1 import add_robot, vec
from products import visual


def cm(values):
    return vec(np.asarray(values) / 100)


def furniture(world, layout, basket_size):
    """The case center is the world XY origin. The chair faces the G1 (-X)."""
    w, d, h = layout["case_width_depth_height"]
    px, py, _ = layout["pelvis_xyz"]
    left, forward = layout["seat_left_forward"]
    x, y = px + left, py - forward
    sw, sd, seat = layout["seat_width_depth_height"]
    back = layout["back_top"]
    if x - sd / 2 <= w / 2 and y - sw / 2 <= d / 2:
        raise ValueError("Chair overlaps the case")
    if basket_size[0] > sw or basket_size[1] > sd:
        raise ValueError("Basket does not fit the seat")

    def box(pos, dims, color, name=None):
        attrs = {
            "type": "box",
            "pos": cm(pos),
            "size": cm(np.array(dims) / 2),
            "rgba": color,
        }
        if name:
            ET.SubElement(world, "geom", name=name, **attrs)
        else:
            visual(world, **attrs)

    # A single flat contact surface prevents the decorative grooves catching a can.
    black, lid = ".115 .113 .115 1", ".185 .18 .177 1"
    trim, metal = ".055 .054 .057 1", ".68 .68 .66 1"
    box((0, 0, h / 2), (w, d, h), "0 0 0 0", "table")
    box((0, 0, (h - 8) / 2), (w - 1, d - 3, h - 8), black)
    box((0, 0, h - 8), (w - 0.5, d - 1, 0.5), trim)
    box((0, 0, h - 4), (w, d, 7.6), lid)
    for i in range(4):
        box((0, (i - 1.5) * d / 4, h - 0.12), (w - 0.6, d / 4 - 0.45, 0.24), lid)
    for sign in (-1, 1):
        for i in (-1, 0, 1):
            u = i * w * 0.37
            box((u, sign * (d / 2 - 1), (h - 8) / 2), (w * 0.26, 2, h - 8), black)
            box((u, sign * d / 2, h - 9), (3.6, 0.45, 8), trim)
            box((u, sign * (d / 2 + 0.3), h - 9), (2.2, 0.45, 6), metal)
        box((sign * w * 0.37, sign * d / 2, h * 0.51), (9, 0.4, 14), trim)
        box((sign * w * 0.37, sign * (d / 2 + 0.3), h * 0.51), (2, 0.8, 11), metal)

    blue, frame = ".15 .205 .32 1", ".105 .13 .18 1"
    box((x, y, seat - 1), (sd, sw, 2), blue, "chair_seat")
    rear = x + sd / 2
    box(
        (rear, y, (seat + 5 + back) / 2),
        (2, sw - 2, back - seat - 5),
        blue,
        "chair_back",
    )
    for sign in (-1, 1):
        v = y + sign * (sw / 2 - 1)
        front = x - sd / 2 + 1
        points = [
            (front, v, seat - 2),
            (front, v, 0.8),
            (rear, v, 0.8),
            (rear, v, back - 9),
        ]
        for i, (a, b) in enumerate(pairwise(points)):
            ET.SubElement(
                world,
                "geom",
                name=f"chair_rail_{sign}_{i}",
                type="capsule",
                fromto=cm(a + b),
                size=".008",
                rgba=frame,
            )
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="0 0 .1", rgba=".44 .44 .46 1"
    )
    ET.SubElement(
        world,
        "light",
        type="directional",
        pos="2 -1 3",
        dir="-.5 .3 -1",
        diffuse=".52 .52 .5",
        ambient=".15 .15 .16",
        specular="0 0 0",
        castshadow="false",
    )
    return x, y, seat


def robot(scene, layout, files):
    """Add a fixed-base G1 and export a named, empty-hand inspection pose."""
    pos = np.array(layout["pelvis_xyz"]) / 100
    add_robot(scene, pos, layout["pitch_deg"], waist_yaw=True)
    pelvis = scene.find(".//body[@name='pelvis']")
    # Visual references only. The fixed pelvis does not simulate walking or balance.
    dark, white = ".15 .17 .21 1", ".74 .77 .81 1"
    visual(pelvis, type="box", pos="0 0 -.042", size=".067 .094 .058", rgba=dark)
    for sign in (-1, 1):
        y = 0.095 * sign
        hip, knee, ankle = (0, y, -0.1), (0.025, y, -0.43), (0, y, 0.072 - pos[2])
        for a, b, radius in [(hip, knee, ".052"), (knee, ankle, ".042")]:
            visual(pelvis, type="capsule", size=radius, fromto=vec(a + b), rgba=white)
        visual(pelvis, type="sphere", pos=vec(knee), size=".056", rgba=dark)
        visual(
            pelvis,
            type="box",
            pos=vec([0.038, y, 0.025 - pos[2]]),
            size=".107 .045 .025",
            rgba=dark,
        )
    torso = scene.find(".//body[@name='torso_link']")
    visual(torso, type="cylinder", pos="0 0 .31", size=".04 .05", rgba=dark)
    visual(torso, type="ellipsoid", pos="0 0 .19", size=".081 .116 .108", rgba=white)
    visual(torso, type="box", pos=".078 0 .208", size=".004 .036 .018", rgba=dark)
    visual(
        torso,
        type="box",
        pos=".058 0 .423",
        size=".011 .056 .02",
        rgba=".04 .05 .07 1",
        group="3",
    )
    # Preserve each product's free-joint quaternion when initializing the robot.
    m = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets=files)
    q, ctrl = m.qpos0.copy(), np.zeros(m.nu)
    for name, value in {
        "waist_yaw": np.radians(layout["basket_yaw_deg"]),
        "left_elbow": 1.4,
        "left_dex1_finger_joint_1": 0.0245,
        "left_dex1_finger_joint_2": 0.0245,
    }.items():
        q[m.joint(name).qposadr[0]] = ctrl[m.actuator(name).id] = value
    ET.SubElement(
        ET.SubElement(scene, "keyframe"),
        "key",
        name="inspect",
        qpos=vec(q),
        ctrl=vec(ctrl),
    )


def yaw_preview(start, goal, timestep):
    """Two-second empty-hand turn for the scene viewer, in simulation radians."""
    for t in np.linspace(0, 1, round(2 / timestep)):
        yield start + (goal - start) * t * t * (3 - 2 * t)
