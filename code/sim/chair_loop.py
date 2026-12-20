"""Continuous MuJoCo sorting demo. One simulation state, no resets between tasks."""

import argparse
import hashlib
import io
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from chair import HOME, LABELS, destination
from chair_pick import (
    OPEN,
    RELEASE,
    EmptyClose,
    Transfer,
    Trial,
    practice_scene,
)
from chair_reach import replay
from g1 import ROOT
from pick_policy import Rejected, annotate, center_choice, detect, mlx_choice
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(ROOT / "code"))
from real.s2a_find_items.review import review


def screen(number):
    """Simulated task display; its pixels, not the queue, feed the reader."""
    image = Image.new("RGB", (80, 80), "#101d2d")
    ImageDraw.Draw(image).text(
        (40, 40),
        str(number),
        anchor="mm",
        fill="white",
        font=ImageFont.load_default(60),
    )
    return image


def read_screen(image):
    for number in LABELS:
        if number and np.array_equal(image, screen(number)):
            return LABELS.index(number) + 1
    raise Rejected("Unknown task display")


def preview(image, choice, display, task, attempt):
    card = Image.new("RGB", (360, 198), "#101d2d")
    card.paste(image.resize((240, 180)), (8, 9))
    draw = ImageDraw.Draw(card)
    if display is None:
        draw.text(
            (304, 113),
            "TABLE",
            anchor="mm",
            fill="white",
            font=ImageFont.load_default(18),
        )
    else:
        card.paste(display, (264, 73))
    if choice is not None:
        x, y = choice.pixel
        x, y = 8 + x * 3 / 8, 9 + y * 3 / 8
        draw.ellipse((x - 20, y - 20, x + 20, y + 20), outline="#30ffae", width=3)
    for y, text in [
        (18, f"Task {task}"),
        (42, choice.kind if choice else "Scanning"),
        (68, "BOX" if display else "LEVEL 1"),
        (160, f"Try {attempt}"),
    ]:
        draw.text(
            (304, y), text, fill="white", anchor="mt", font=ImageFont.load_default(17)
        )
    return np.asarray(card)


def programs(plan):
    """Preflight the fixed handoff and arm paths. Loaded contacts are checked at execution."""
    routes = {}
    home = np.r_[plan.start[0], HOME]
    for kind in RELEASE:
        for slot in [None] if plan.table else range(1, 7):
            turned, end, target = plan.placement(slot, kind)
            if not plan.edge(home, turned) or not plan.edge(turned, end):
                raise Rejected(
                    f"Blocked placement program: {kind}, {destination(slot) if slot else 'table'}"
                )
            routes[slot, kind] = turned, end, target
    return routes


class RetryPick(Rejected):
    """Only recoverable before lifting, with an empty gripper."""


class Loop(Trial):
    def __init__(self, plan, model=None, *, astra=False):
        super().__init__(plan)
        self.routes = programs(plan)
        self.model = model
        self.astra = astra
        self.timeline = []
        self.scans = 0

    def move(self, *args, **kwargs):
        try:
            super().move(*args, **kwargs)
        finally:
            self.timeline.extend(
                [(self.slot, self.card)] * (len(self.frames) - len(self.timeline))
            )

    def scan(self, task, attempt, display, excluded, previous=None):
        # Use the evolving basket for both head RGB-D and collision screening.
        self.plan.d.qpos[:] = self.d.qpos
        mj.mj_forward(self.m, self.plan.d)
        image, found = detect(self.m, self.d, mixed=True)
        self.scans += 1
        candidates = [
            c
            for c in found
            if all(np.linalg.norm(c.center - p) > 0.015 for p in excluded)
        ]
        candidates.sort(key=lambda c: c.pixel[0])
        options = {chr(65 + i): c for i, c in enumerate(candidates)}
        self.card = preview(image, None, display, task, attempt)
        if not options:
            raise RetryPick("No visible supported product")
        if self.astra and previous is not None:
            # Re-localize the selected object without asking the model to switch targets.
            matches = [
                key for key, c in options.items()
                if c.kind == previous.kind and np.linalg.norm(c.center - previous.center) <= 0.015
            ]
            if len(matches) != 1:
                raise RetryPick("Target changed or ambiguous during approach")
            name = matches[0]
        elif self.astra:
            encoded = io.BytesIO()
            annotate(image, options).save(encoded, format="PNG")
            png = encoded.getvalue()
            token = hashlib.sha256(png).hexdigest()[:16]
            started = time.monotonic()
            try:
                name = review(png, token, options)
            except ValueError as exc:
                raise Rejected(str(exc)) from exc
            print(f"Astra: {name or 'NONE'} in {time.monotonic() - started:.2f} s wall time", flush=True)
            if name is None:
                raise Rejected("Astra abstained; no fallback pick")
        elif self.model:
            folder = ROOT / "results/chair-loop"
            if self.plan.riser:
                folder /= "riser"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"scan-{self.scans}.png"
            annotate(image, options).save(path)
            name = mlx_choice(self.model, path, options)
            if name not in options:
                raise RetryPick(f"Unrecognized VLM response: {name!r}")
        else:
            name = center_choice(self.m, options)
        choice = options[name]
        self.card = preview(image, choice, display, task, attempt)
        print(f"Scan {self.scans}: {name} {choice.kind} at {choice.pixel}", flush=True)
        return choice

    def plan_pick(self, choice):
        try:
            poses = self.plan.pickup_path(choice)
        except Rejected as exc:
            raise RetryPick(str(exc)) from exc
        pick, lift, _, above = poses
        if not self.plan.edge(above, lift) or not self.plan.edge(lift, pick):
            raise RetryPick("No clear approach")
        return poses

    def recover(self, above, poses):
        if self.holding or self.obj is not None:
            raise Rejected("Cannot retry while holding a product")
        if poses is not None:
            pick, lift, _, _ = poses
            self.move("Miss / reopen", pick, OPEN, 0.5, True)
            self.move("Retry / lift empty hand", lift, OPEN, 0.8)
            self.move("Retry / clear rim", above, OPEN, 1.0)
        if above is not None:
            self.move("Retry / return to raised home", self.plan.start, OPEN, 1.7)
        self.move("Retry / refresh perception", self.plan.start, OPEN, 0.5)
        self.check_joints(self.plan.start)

    def pick(self, task, display, attempts):
        excluded = []
        for attempt in range(1, attempts + 1):
            self.clear_grasp()
            above = descended = None
            try:
                choice = self.scan(task, attempt, display, excluded)
                goal = "table" if self.slot is None else f"box {LABELS[self.slot - 1]}"
                self.move(
                    f"Task {task} preview / {choice.kind} to {goal}",
                    self.plan.start,
                    OPEN,
                    0.3,
                )
                # Hold the preview in playback without advancing the physics clock.
                self.frames.extend([self.frames[-1]] * 130)
                self.labels.extend([self.labels[-1]] * 130)
                self.timeline.extend([self.timeline[-1]] * 130)
                try:
                    above = self.plan_pick(choice)[3]
                except RetryPick:
                    excluded.append(choice.center)
                    raise
                self.approach(above)
                self.move("Recheck target / fresh RGB-D", above, OPEN, 0.3)
                updated = self.scan(task, attempt, display, excluded, previous=choice)
                if (
                    updated.kind != choice.kind
                    or np.linalg.norm(updated.center - choice.center) > 0.015
                ):
                    raise RetryPick("Target changed during approach")
                poses = self.plan_pick(updated)
                if not self.plan.edge(above, poses[1]):
                    raise RetryPick("Corrected descent is blocked")
                descended = poses
                try:
                    self.grasp(updated, poses)
                except EmptyClose as exc:
                    raise RetryPick("Empty close") from exc
                return updated, poses
            except RetryPick as exc:
                print(f"Attempt {attempt}: {exc}", flush=True)
                self.recover(above, descended)
        raise Rejected("Pick retries exhausted; no turn or release")

    def return_to_basket(self, turned):
        self.move("Retract / arm only", turned, OPEN, 1.6)
        self.move("Empty home", turned, OPEN, 0.3)
        self.check_joints(turned)
        self.move("Yaw back to basket", self.plan.start, OPEN, 2.2)
        self.move("Ready / read next task", self.plan.start, OPEN, 0.3)
        self.check_joints(self.plan.start)

    def task(self, task, display, attempts=3):
        self.slot = None if self.plan.table else read_screen(display)
        choice, poses = self.pick(task, display, attempts)
        route = self.routes[self.slot, choice.kind]
        self.deliver(self.slot, poses, route)
        self.return_to_basket(route[0])
        self.verify_result(self.slot)
        self.delivered[self.obj] = self.slot
        goal = (
            destination(self.slot)
            if self.slot
            else f"Table (drop {self.release_gap * 100:.1f} cm)"
        )
        print(
            f"Task {task}: {self.m.body(self.obj).name} -> {goal} | min turn gap {self.turn_gap * 100:.1f} cm | drift {self.drift * 1000:.2f} mm | back at basket | {self.d.time - 5:.2f} s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--table",
        action="store_true",
        help="Level 1: one mixed-basket pick onto the bare table",
    )
    mode.add_argument(
        "--tasks",
        nargs="+",
        type=int,
        choices=sorted(n for n in LABELS if n),
        default=[3, 5],
    )
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument(
        "--astra", action="store_true",
        help="Send annotated simulated RGB to Astra on the operator's Mac",
    )
    selector.add_argument(
        "--vlm",
        type=Path,
        help="Local MLX model directory; otherwise use geometric selection",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Use the mixed pile instead of the two-pick fixture",
    )
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument(
        "--riser", action="store_true", help="Raise the basket on the white support box"
    )
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    scene = practice_scene(
        args.mixed or args.table, args.seed, riser=args.riser, table=args.table
    )
    tasks = [None] if args.table else args.tasks
    status = 0
    try:
        loop = Loop(Transfer(scene), args.vlm, astra=args.astra)
    except Rejected as exc:
        print(f"STOP before pickup: {exc}")
        return 1
    try:
        for task, number in enumerate(tasks, 1):
            loop.task(task, screen(number) if number else None)
    except Rejected as exc:
        print(f"STOP: {exc}", flush=True)
        if loop.labels:
            loop.labels[-1] = f"STOP: {exc}"
        status = 1
    print(
        f"Completed {len(loop.delivered)}/{len(tasks)} tasks in one scene",
        flush=True,
    )
    if args.view and loop.frames:
        policy = "Astra" if args.astra else "Local VLM" if args.vlm else "Geometry"
        replay(loop.m, {0: loop.frames}, {0: loop.labels}, policy, loop.timeline)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
