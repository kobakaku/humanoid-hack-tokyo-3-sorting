"""Review saved RGB-D pairs locally, optionally sending annotated RGB to Astra."""

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.s2a_find_items.review import MODEL, choice_label, review


@dataclass(frozen=True)
class CanLid:
    """Local review proposal, not a grasp or a cross-step command."""

    pixel: tuple[int, int]
    center_m: tuple[float, float, float]  # Optical frame: right, down, forward.
    radius_px: int
    support: int  # Depth samples consistent with the inclined face.


def lid_candidates(rgb, depth, K):
    """Screen visible red lids. No grasp, reachability or accessibility inference here."""
    if rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3) or depth.ndim != 2:
        raise ValueError("Expected RGB and aligned metric depth")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid intrinsics")
    inverse = np.linalg.inv(K)
    hue, sat, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (((hue < 10) | (hue > 169)) & (sat > 78) & (value > 140)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 500 or len(contour) < 5:
            continue
        (u, v), (minor, major), angle = cv2.fitEllipse(contour)
        if (
            minor < 20
            or minor < 0.5 * major
            or not 0.90 < area * 4 / (np.pi * minor * major) < 1.10
        ):
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if (
            x == 0
            or y == 0
            or x + width >= depth.shape[1]
            or y + height >= depth.shape[0]
        ):
            continue
        inside = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, -1)
        inside = cv2.erode(inside, np.ones((7, 7), np.uint8))
        rows, cols = np.where((inside > 0) & np.isfinite(depth) & (depth > 0))
        if len(rows) < max(100, 0.5 * inside.sum()):
            continue
        pixels = np.array([cols, rows, np.ones(len(rows))])
        points = (inverse @ pixels).T * depth[rows, cols, None]
        ray = inverse @ [u, v, 1.0]
        view = ray / np.linalg.norm(ray)
        # Weak-perspective circle projection gives two possible tilt directions.
        theta = np.deg2rad(angle)
        tilt = np.array([np.cos(theta), np.sin(theta), 0.0])
        tilt -= view * (view @ tilt)
        tilt /= np.linalg.norm(tilt)
        ratio = minor / major
        expected = 0.069 * (K[0, 0] + K[1, 1]) / (2 * major)
        fits = []
        for sign in (-1, 1):
            normal = view * ratio + sign * tilt * np.sqrt(1 - ratio**2)
            # Intersect the center ray with parallel planes through each depth sample.
            estimates = (points @ normal) / (ray @ normal)
            near = estimates[abs(estimates - expected) < 0.025]
            if len(near) < 100:
                continue
            z = np.median(near)
            inliers = abs(estimates - z) < 0.006
            if inliers.sum() < max(100, 0.30 * inside.sum()):
                continue
            fits.append((int(inliers.sum()), float(z)))
        if fits:
            support, z = max(fits)
            yield CanLid(
                (round(u), round(v)),
                tuple(map(float, ray * z)),
                round(major / 2),
                support,
            )


def proposals(first, second):
    """Recheck both frames. Exclude uncertain correspondence instead of switching targets."""
    if (
        not np.array_equal(first["K"], second["K"])
        or first["rgb"].shape != second["rgb"].shape
    ):
        raise ValueError("Camera configuration changed")
    digest = hashlib.sha256()
    if any(
        key in frame for frame in (first, second) for key in ("rgb_time", "depth_time")
    ):
        times = np.array(
            [[frame["rgb_time"], frame["depth_time"]] for frame in (first, second)],
            float,
        )
        if not np.isfinite(times).all() or not np.all(times[1] > times[0]):
            raise ValueError("Non-advancing frame timestamps")
        if np.max(abs(times[:, 0] - times[:, 1])) >= 0.1:
            raise ValueError("Color and depth arrivals too far apart")
        digest.update(times.tobytes())
    if np.array_equal(first["depth"], second["depth"]) or np.array_equal(
        first["rgb"], second["rgb"]
    ):
        raise ValueError("Duplicate RGB or depth stream")
    views = []
    for frame in (first, second):
        arrays = [frame[k] for k in ("rgb", "depth", "K")]
        for array in arrays:
            digest.update(array.tobytes())
        views.append(list(lid_candidates(*arrays)))
    previous, current = views
    options = {}
    for lid in sorted(current, key=lambda c: c.pixel):
        matches = [
            p
            for p in previous
            if np.linalg.norm(np.subtract(lid.center_m, p.center_m)) <= 0.005
        ]
        if len(matches) != 1:
            continue
        reverse = [
            p
            for p in current
            if np.linalg.norm(np.subtract(matches[0].center_m, p.center_m)) <= 0.005
        ]
        if len(reverse) == 1 and len(options) < 26:
            options[chr(65 + len(options))] = lid
    return digest.hexdigest()[:16], options


def select(token, options, answer):
    """An abstention or an invalid answer can never result in a fallback selection."""
    return options.get(choice_label(token, options, answer))


def preview(rgb, token, options):
    output = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for label, lid in options.items():
        u, v = lid.pixel
        cv2.circle(output, lid.pixel, lid.radius_px + 3, (0, 255, 0), 2)
        cv2.putText(
            output,
            label,
            (u - 9, max(26, v - lid.radius_px - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
    cv2.rectangle(output, (0, 0), (output.shape[1], 26), (30, 30, 30), -1)
    caption = (
        f"{token}   Select exposed can or NONE" if options else "NONE - no verified lid"
    )
    cv2.putText(
        output, caption, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs=2, type=Path)
    parser.add_argument("--preview", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answer", help="Astra response: <frame token>:<letter> or NONE")
    mode.add_argument(
        "--astra", action="store_true",
        help="Send the marked RGB image to Astra through Pi on this Mac",
    )
    args = parser.parse_args()
    try:
        with (
            np.load(args.frames[0], allow_pickle=False) as first,
            np.load(args.frames[1], allow_pickle=False) as second,
        ):
            token, options = proposals(first, second)
            marked = preview(second["rgb"], token, options)
            if args.preview and not cv2.imwrite(str(args.preview), marked):
                raise OSError("Cannot save preview")
            elapsed = None
            if args.astra and options:
                ok, encoded = cv2.imencode(".png", marked)
                if not ok:
                    raise ValueError("Cannot encode preview")
                started = time.monotonic()
                label = review(encoded.tobytes(), token, options)
                elapsed = round(time.monotonic() - started, 3)
                choice = options.get(label)
            else:
                choice = select(token, options, args.answer) if args.answer is not None else None
            print(
                json.dumps(
                    {
                        "token": token,
                        "labels": list(options),
                        "model": MODEL if elapsed is not None else None,
                        "review_seconds": elapsed,
                        "selected_lid": asdict(choice) if choice else None,
                    }
                )
            )
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()
