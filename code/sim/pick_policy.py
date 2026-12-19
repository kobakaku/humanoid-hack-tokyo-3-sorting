"""Pick exposed products from a simulated head RGB-D image. No scene body IDs."""

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import find_objects, label


class Rejected(RuntimeError):
    """The pick must stop before the next stage."""


@dataclass
class Candidate:
    pixel: tuple[int, int]
    center: np.ndarray
    jaws: np.ndarray
    kind: str = "caramel"
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))


def observe(m, d):
    with mj.Renderer(m, height=480, width=640) as renderer:
        renderer.update_scene(d, camera="head")
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
    # MuJoCo cameras look down -Z with +Y up. Transform pixel centers once.
    v, u = np.indices(depth.shape)
    f = 240 / np.tan(np.deg2rad(m.cam("head").fovy[0] / 2))
    rays = np.stack(
        ((u + 0.5 - 320) / f, (240 - v - 0.5) / f, -np.ones_like(depth)), axis=-1
    )
    camera = d.cam("head")
    xyz = (
        np.einsum("ij,hwj->hwi", camera.xmat.reshape(3, 3), rays * depth[..., None])
        + camera.xpos
    )
    return Image.fromarray(rgb), xyz


def candidates(xyz, basket_xy, half_size, rim):
    """Find complete 87 × 22 mm top faces protruding above the basket rim."""
    mask = (np.abs(xyz[..., :2] - basket_xy) < half_size - 0.007).all(axis=2)
    ids, _ = label(mask & (xyz[..., 2] > rim + 0.01) & (xyz[..., 2] < rim + 0.11))
    result = []
    for i, area in enumerate(find_objects(ids), 1):
        if any(s.start == 0 or s.stop == dim for s, dim in zip(area, ids.shape)):
            continue
        rows, cols = np.where(ids[area] == i)
        if rows.size < 300:
            continue
        cloud = xyz[area][rows, cols]
        top = cloud[cloud[:, 2] >= np.percentile(cloud[:, 2], 95) - 0.001]
        if len(top) < 200:
            continue
        _, axes = np.linalg.eigh(np.cov(top[:, :2].T))
        plane = np.einsum("ij,jk->ik", top[:, :2], axes)
        if not np.allclose(np.ptp(plane, axis=0), [0.022, 0.087], atol=0.004):
            continue
        # Choose the sign consistently so equivalent grasps don't flip the wrist.
        jaw = axes[:, 0] * (1 if axes[0, 0] >= 0 else -1)
        xy = axes @ ((plane.min(axis=0) + plane.max(axis=0)) / 2)
        # Contact slightly above mid-height to keep the fingertips off the support.
        center = np.r_[xy, np.median(top[:, 2]) - 0.019]
        pixel = (round(cols.mean()) + area[1].start, round(rows.mean()) + area[0].start)
        result.append(Candidate(pixel, center, np.r_[jaw, 0.0]))
    return sorted(result, key=lambda c: c.pixel[0])


def can_candidates(image, xyz, basket_xy, half_size, rim):
    """Fit the simulated red lid in 3D; reject partial discs and steep approaches."""
    red, green, blue = np.asarray(image, dtype=float).transpose(2, 0, 1)
    mask = (red > 120) & (red > 2 * green) & (red > 2 * blue)
    mask &= (np.abs(xyz[..., :2] - basket_xy) < half_size - 0.004).all(axis=2)
    mask &= (xyz[..., 2] > rim - 0.09) & (xyz[..., 2] < rim + 0.12)
    ids, _ = label(mask)
    result = []
    for i, area in enumerate(find_objects(ids), 1):
        rows, cols = np.where(ids[area] == i)
        if rows.size < 400:
            continue
        cloud = xyz[area][rows, cols]
        values, axes = np.linalg.eigh(np.cov(cloud.T))
        up = axes[:, 0]
        if up[2] < 0:
            up = -up
        if up[2] < np.cos(np.deg2rad(25)) or values[0] > 0.001**2:
            continue
        origin = cloud.mean(axis=0)
        plane = np.einsum("ij,jk->ik", cloud - origin, axes[:, 1:])
        if not np.allclose(np.ptp(plane, axis=0), [0.069, 0.069], atol=0.004):
            continue
        midpoint = (plane.min(axis=0) + plane.max(axis=0)) / 2
        if (
            np.linalg.norm(midpoint) > 0.002
            or np.max(np.linalg.norm(plane - midpoint, axis=1)) > 0.037
        ):
            continue
        lid = origin + axes[:, 1:] @ midpoint
        jaw = np.array([1.0, 0.0, 0.0]) - up[0] * up
        pixel = (round(cols.mean()) + area[1].start, round(rows.mean()) + area[0].start)
        result.append(
            Candidate(pixel, lid - 0.033 * up, jaw / np.linalg.norm(jaw), "can", up)
        )
    return result


def annotate(image, options):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    for name, candidate in options.items():
        x, y = candidate.pixel
        draw.ellipse(
            (x - 15, y - 15, x + 15, y + 15), fill="#042246", outline="white", width=2
        )
        draw.text(
            (x, y), name, font=ImageFont.load_default(21), fill="white", anchor="mm"
        )
    return marked


@lru_cache(maxsize=1)
def load_model(model_path):
    if not model_path.is_dir():
        raise Rejected("Expected a local MLX vision model directory")
    from mlx_vlm import load

    return load(str(model_path.resolve()))


def mlx_choice(model_path, image_path, names):
    """Optional local Apple Silicon inference. Only the annotated RGB goes to the VLM."""
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load_model(model_path)
    prompt = (
        "Which label marks the accessible product farthest from the large brown box? Output only "
        + " or ".join(names)
        + "."
    )
    query = apply_chat_template(
        processor, model.config, prompt, num_images=1, enable_thinking=False
    )
    return generate(
        model,
        processor,
        prompt=query,
        image=[str(image_path)],
        max_tokens=8,
        temperature=0,
        verbose=False,
    ).text.strip()


def detect(m, d, mixed):
    image, xyz = observe(m, d)
    floor = m.geom("basket_floor")
    wall = m.geom("basket_side1")
    region = floor.pos[:2], floor.size[:2], wall.pos[2] + wall.size[2]
    found = candidates(xyz, *region)
    if mixed:
        found.extend(can_candidates(image, xyz, *region))
        found.sort(key=lambda c: -c.center[2])
    return image, found


def center_choice(m, options):
    """Prefer the product nearest the midpoint of the basket's long axis."""
    center_y = m.geom("basket_floor").pos[1]
    return min(options, key=lambda n: abs(options[n].center[1] - center_y))


def select(m, d, output: Path, model_path=None, *, mixed=False, riser=False):
    image, found = detect(m, d, mixed)
    options = {chr(65 + i): c for i, c in enumerate(found)}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "choices.png"
    annotate(image, options).save(path)
    if not options:
        raise Rejected("No supported exposed product")
    if model_path is not None:
        name = mlx_choice(model_path, path, options)
    elif mixed:
        name = next(iter(options))
    elif riser:
        # Raising the basket invalidates the recorded camera view.
        name = center_choice(m, options)
    else:
        # Replay a prior image-only answer only on the corresponding camera fixture.
        if len(found) != 2 or not np.allclose(
            [c.pixel for c in found], [(147, 364), (305, 318)], atol=5
        ):
            raise Rejected("Recorded choice does not match this view")
        name = "A"
    if not re.fullmatch("[A-Z]", name) or name not in options:
        raise Rejected(f"Invalid VLM selection: {name!r}")
    return name, options[name]
