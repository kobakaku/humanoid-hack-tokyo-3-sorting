"""Pick one exposed carton from a simulated head RGB-D image. No scene body IDs."""

import re
from dataclasses import dataclass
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


def mlx_choice(model_path, image_path, names):
    """Optional local Apple Silicon inference. Only the annotated RGB goes to the VLM."""
    if not model_path.is_dir():
        raise Rejected("Expected a local MLX vision model directory")
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(str(model_path.resolve()))
    prompt = (
        "Which label marks the small carton farthest from the large brown box? Output only "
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


def select(m, d, output: Path, model_path=None):
    image, xyz = observe(m, d)
    floor = m.geom("basket_floor")
    wall = m.geom("basket_side1")
    found = candidates(xyz, floor.pos[:2], floor.size[:2], wall.pos[2] + wall.size[2])
    options = {chr(65 + i): c for i, c in enumerate(found)}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "choices.png"
    annotate(image, options).save(path)
    if not options:
        raise Rejected("No exposed carton supported by the pickup policy")
    if model_path is not None:
        name = mlx_choice(model_path, path, options)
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
