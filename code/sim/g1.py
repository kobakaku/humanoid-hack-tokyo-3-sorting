"""Offline G1 kinematics. URDF joint frames with simplified collision geometry."""

import hashlib
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
URL = "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
SHA = "1a0a4f493d6686cd93952d8e67d6144d4c337929151c745e0440b8a28f08ed1a"


def urdf():
    path = ROOT / "external/g1/g1.urdf"
    raw = (
        path.read_bytes()
        if path.exists()
        else urllib.request.urlopen(URL, timeout=20).read()
    )
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unitree URDF differs from the tested version")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return ET.fromstring(raw)


def vec(x):
    return " ".join(str(float(v)) for v in x)


def quat(r):
    return vec(np.roll(r.as_quat(), 1))


def add_robot(scene, position, pitch, *, waist_yaw=False):
    """Fixed pelvis facing -Y, left arm and fingers, optional waist yaw."""
    joints = {j.get("name"): j for j in urdf().findall("joint")}
    actuators = ET.SubElement(scene, "actuator")

    def link(parent, name, angle=0):
        j = joints[name + "_joint"]
        origin = j.find("origin")
        r = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        if angle:
            r = r * Rotation.from_rotvec(
                np.fromstring(j.find("axis").get("xyz"), sep=" ") * angle
            )
        return ET.SubElement(
            parent,
            "body",
            name=j.find("child").get("link"),
            pos=origin.get("xyz"),
            quat=quat(r),
            gravcomp="1",
        )

    def drive(b, name):
        j = joints[name + "_joint"]
        lim = j.find("limit")
        limits = vec([np.degrees(float(lim.get(k))) for k in ("lower", "upper")])
        ET.SubElement(
            b,
            "joint",
            name=name,
            type="hinge",
            axis=j.find("axis").get("xyz"),
            range=limits,
            armature=".035",
            damping="1",
        )
        force = lim.get("effort")
        ET.SubElement(
            actuators,
            "position",
            name=name,
            joint=name,
            kp="240",
            kv="10",
            forcerange=f"-{force} {force}",
        )

    def geom(body, **kw):
        # bit 2 isolates adjacent robot approximations from each other, but not from table or products.
        ET.SubElement(body, "geom", contype="2", conaffinity="1", **kw)

    pelvis = ET.SubElement(
        scene.find("worldbody"),
        "body",
        name="pelvis",
        pos=vec(position),
        euler="0 0 -90",
    )
    waist = link(pelvis, "waist_yaw")
    if waist_yaw:
        drive(waist, "waist_yaw")
    torso = link(link(waist, "waist_roll"), "waist_pitch", np.radians(pitch))
    geom(torso, type="box", size=".062 .089 .13", pos="0 0 .14", rgba=".84 .86 .88 1")
    cam = link(torso, "d435")
    ET.SubElement(cam, "camera", name="head", xyaxes="0 -1 0 0 0 1", fovy="42.5")
    geom(
        torso,
        type="ellipsoid",
        size=".068 .073 .085",
        pos="0 0 .417",
        rgba=".23 .26 .31 1",
        group="3",
    )
    for side in ("left", "right"):
        parent = torso
        for i, key in enumerate(ARM):
            name = f"{side}_{key}"
            body = link(
                parent, name, 0 if side == "left" else (1.4 if key == "elbow" else 0)
            )
            if side == "left":
                drive(body, name)
            nxt = f"{side}_{ARM[i + 1] if i + 1 < len(ARM) else 'base'}_joint"
            endpoint = joints[nxt].find("origin").get("xyz")
            geom(
                body,
                type="capsule",
                size=".027" if i < 4 else ".019",
                fromto="0 0 0 " + endpoint,
                rgba=".77 .8 .84 1",
            )
            parent = body
        base = link(parent, side + "_base")
        # The right side supplies a stationary wrist reference, not a second gripper.
        if side == "left":
            geom(
                base,
                type="box",
                pos=".026 0 0",
                size=".026 .038 .017",
                rgba=".2 .23 .27 1",
            )
            for i, sign in ((1, -1), (2, 1)):
                name = f"left_dex1_finger_joint_{i}"
                j = joints[name]
                finger = ET.SubElement(base, "body", name=f"pad{i}", gravcomp="1")
                lim = j.find("limit")
                ET.SubElement(
                    finger,
                    "joint",
                    name=name,
                    type="slide",
                    axis=j.find("axis").get("xyz"),
                    range=f"{lim.get('lower')} {lim.get('upper')}",
                    armature=".035",
                )
                ET.SubElement(
                    actuators,
                    "position",
                    name=name,
                    joint=name,
                    kp="4000",
                    kv="32",
                    forcerange="-20 20",
                )
                geom(
                    finger,
                    type="box",
                    pos=vec([0.086, 0.024 * sign, 0]),
                    size=".034 .004 .011",
                    friction="1.2 .01 .001",
                    rgba=".12 .13 .14 1",
                )
        ET.SubElement(
            base,
            "site",
            name=side + "_tcp",
            pos=".107 0 0",
            xyaxes="0 1 0 0 0 1",
            size=".002",
            rgba="0 0 0 0",
        )
