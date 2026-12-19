"""Offline right Dex1 base position check. No robot connection, collision or grasp checks."""

import argparse
import hashlib
import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--center", type=float, default=89, help="pelvis x in layout cm")
parser.add_argument(
    "--gap", type=float, nargs="+", default=[10, 20, 30], help="pelvis setback in cm"
)
parser.add_argument("--height", type=float, default=80, help="pelvis height in cm")
parser.add_argument(
    "--pitch", type=float, default=15, help="waist forward pitch degrees"
)
parser.add_argument(
    "--clearance", type=float, default=15, help="Dex1 base above rim in cm"
)
a = parser.parse_args()
path = root / "external/g1/g1.urdf"
url = "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
raw = (
    path.read_bytes()
    if path.exists()
    else urllib.request.urlopen(url, timeout=20).read()
)
if (
    hashlib.sha256(raw).hexdigest()
    != "1a0a4f493d6686cd93952d8e67d6144d4c337929151c745e0440b8a28f08ed1a"
):
    raise ValueError("Upstream URDF changed. Verify before comparing results.")
path.parent.mkdir(exist_ok=True, parents=True)
if not path.exists():
    path.write_bytes(raw)
robot = ET.fromstring(raw)
for link in robot.findall("link"):
    for node in list(link):
        if node.tag in ("visual", "collision"):
            link.remove(node)
for node in robot.findall("mujoco"):
    robot.remove(node)
ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", fusestatic="false")
m = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
d = mj.MjData(m)
hand = m.body("right_dex1_base_link").id
joints = [
    m.joint("right_" + j + "_joint")
    for j in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]
q = [j.qposadr[0] for j in joints]
v = [j.dofadr[0] for j in joints]
lo, hi = np.array([j.range for j in joints]).T
d.joint("waist_pitch_joint").qpos[0] = np.radians(a.pitch)
assert (
    m.joint("waist_pitch_joint").range[0]
    <= np.radians(a.pitch)
    <= m.joint("waist_pitch_joint").range[1]
)
J = np.zeros((3, m.nv))


def forward(x):
    d.qpos[q] = x
    mj.mj_forward(m, d)
    return d.xpos[hand].copy()


def jac(x):
    forward(x)
    mj.mj_jacBody(m, d, J, None, hand)
    return J[:, v].copy()


starts = [
    np.clip(np.zeros(7), lo, hi),
    *np.random.default_rng(7).uniform(lo, hi, (3, 7)),
]


def matches(target):
    for seed in starts:
        fit = least_squares(
            lambda x: forward(x) - target, seed, jac=jac, bounds=(lo, hi), max_nfev=60
        )
        if np.linalg.norm(fit.fun) <= 0.01:
            return True
    return False


print(
    "Right Dex1 base position only, 1 cm tolerance. No collision, orientation or path checks."
)
print(vars(a))
for layout in ("venue", "practice", "line", "arc"):
    for mode in ("standard", "upright"):
        p = json.loads((root / "results/venue" / f"{layout}-{mode}.json").read_text())
        counts = []
        for gap in a.gap:
            hits = [
                matches(
                    np.array(
                        [
                            y + gap,
                            x - a.center,
                            p["rim_height_cm"] + a.clearance - a.height,
                        ]
                    )
                    / 100
                )
                for x, y in p["centers"]
            ]
            counts.append(f"{sum(hits)}/6")
        print(layout, mode, *counts, flush=True)
