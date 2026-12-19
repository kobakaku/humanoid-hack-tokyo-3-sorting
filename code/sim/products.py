"""Generate visual packaging meshes independently of the rigid collision proxies."""

import xml.etree.ElementTree as ET
from math import cos, pi, sin
from pathlib import Path

import numpy as np


def numbers(values):
    return " ".join(f"{v:.7g}" for v in values)


def register(scene, output, products):
    folder = Path(__file__).resolve().parent / "textures"
    assets = ET.SubElement(scene, "asset")
    paths = {}
    for name in ("caramel", "chips", "can"):
        filename = f"{name}.png"
        paths[filename] = (folder / filename).read_bytes()
        (output / filename).write_bytes(paths[filename])
        ET.SubElement(assets, "texture", type="2d", name=name, file=filename)
        ET.SubElement(
            assets, "material", name=name, texture=name, specular=".16", shininess=".32"
        )

    def surface(name, nx, ny, point):
        lines = []
        for j in range(ny + 1):
            for i in range(nx + 1):
                u, v = i / nx, j / ny
                xyz, uv = point(u, v)
                lines.extend(["v " + numbers(np.array(xyz) / 100), "vt " + numbers(uv)])
        for j in range(ny):
            for i in range(nx):
                a = 1 + i + j * (nx + 1)
                b = a + nx + 1
                for tri in ((a, a + 1, b + 1), (a, b + 1, b)):
                    lines.append("f " + " ".join(f"{k}/{k}" for k in tri))
        filename = name + ".obj"
        paths[filename] = ("\n".join(lines) + "\n").encode()
        (output / filename).write_bytes(paths[filename])
        ET.SubElement(assets, "mesh", name=name, file=filename, inertia="shell")

    diam, height = products["can_diameter_height"]

    def label(u, v):
        theta = (u - 0.5) * 2.78
        radius = diam / 2 + 0.01
        return (
            radius * sin(theta),
            -radius * cos(theta),
            (height - 0.55) * (v - 0.5),
        ), (0.5 + 0.49 * sin(theta), v)

    surface("label", 32, 2, label)
    length, width, thickness = products["caramel_box"]
    surface(
        "carton",
        2,
        2,
        lambda u, v: (
            (
                length * (0.5 - v),
                width * (u - 0.5),
                thickness / 2 + 0.012 + 0.003 * sin(pi * u) * sin(pi * v),
            ),
            (u, v),
        ),
    )
    thick, wide, long = products["chips_bag"]

    def pouch(u, v):
        # Taper the inflated center toward the flat heat seals.
        inflation = (sin(pi * u) * sin(pi * v)) ** 0.45
        wave = 0.08 * sin(14 * pi * u + v * 4) * sin(pi * v)
        return (
            (0.5 - v) * long,
            (u - 0.5) * wide * (1 - 0.06 * sin(pi * v)),
            0.08 + (thick / 2 - 0.08) * inflation + wave,
        ), (u, v)

    surface("pouch", 24, 26, pouch)
    return paths


def visual(parent, **kwargs):
    return ET.SubElement(
        parent, "geom", mass="0", contype="0", conaffinity="0", **kwargs
    )


def decorate(body, kind, products):
    if kind == "can":
        diam, height = products["can_diameter_height"]
        visual(body, type="mesh", mesh="label", material="can")
        for sign in (-1, 1):
            visual(
                body,
                type="cylinder",
                size=numbers([diam / 200 + 0.0003, 0.0013]),
                pos=numbers([0, 0, sign * (height / 200 - 0.0012)]),
                rgba=".72 .73 .70 1",
            )
        visual(
            body,
            type="cylinder",
            size=numbers([diam / 200 - 0.002, 0.0002]),
            pos=numbers([0, 0, height / 200 + 0.0001]),
            rgba=".78 .12 .08 1",
        )
    else:
        for angle in (0, 180):
            visual(
                body,
                type="mesh",
                mesh="carton" if kind == "caramel" else "pouch",
                material=kind,
                euler=f"{angle} 0 0",
            )
        if kind == "chips":
            _, wide, long = products["chips_bag"]
            for sign in (-1, 1):
                visual(
                    body,
                    type="box",
                    size=numbers([0.004, wide / 200, 0.001]),
                    pos=numbers([sign * (long / 200 - 0.004), 0, 0]),
                    rgba=".97 .68 .02 1",
                )


def basket_details(world, x, y, z, w, d, h, wall):
    # Slots are visual only. Solid invisible walls still contain loose objects.
    for g in world.findall("geom"):
        if g.get("name", "").startswith(("basket_side", "basket_end")):
            g.set("rgba", "0 0 0 0")

    def rail(pos, dims, color=".87 .81 .68 1"):
        visual(
            world,
            type="box",
            pos=numbers(np.array(pos) / 100),
            size=numbers(np.array(dims) / 200),
            rgba=color,
        )

    for side in (-1, 1):
        for across in (True, False):
            span, offset = (w, d) if across else (d, w)

            def slat(
                mid,
                level,
                length,
                depth,
                height,
                *,
                side=side,
                offset=offset,
                across=across,
            ):
                a, b = mid, side * (offset - depth) / 2
                rail(
                    (x + a, y + b, z + level) if across else (x + b, y + a, z + level),
                    (length, depth, height) if across else (depth, length, height),
                )

            for level, depth, size in [
                (1, wall, 2),
                (h * 0.45, wall, 1),
                (h - 1, 1.2, 2),
            ]:
                slat(0, level, span, depth, size)
            for mid in np.linspace(-span / 2 + 0.4, span / 2 - 0.4, round(span / 2)):
                slat(mid, h / 2, 0.72, wall, h)
        rail(
            (x, y + side * (d / 2 - 0.55), z + h - 2.6),
            (w * 0.64, 0.7, 1.1),
            ".54 .46 .37 1",
        )
