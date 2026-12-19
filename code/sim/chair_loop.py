"""Continuous MuJoCo sorting demo. One simulation state, no resets between tasks."""

import argparse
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
    card.paste(display, (264, 73))
    draw = ImageDraw.Draw(card)
    if choice is not None:
        x, y = choice.pixel
        x, y = 8 + x * 3 / 8, 9 + y * 3 / 8
        draw.ellipse((x - 20, y - 20, x + 20, y + 20), outline="#30ffae", width=3)
    for y, text in [
        (18, f"Task {task}"),
        (42, choice.kind if choice else "Scanning"),
        (68, "BOX"),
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
        for slot in range(1, 7):
            turned, end, target = plan.placement(slot, kind)
            if not plan.edge(home, turned) or not plan.edge(turned, end):
                raise Rejected(
                    f"Blocked placement program: {kind}, {destination(slot)}"
                )
            routes[slot, kind] = turned, end, target
    return routes


class RetryPick(Rejected):
    """Only recoverable before lifting, with an empty gripper."""


class Loop(Trial):
    def __init__(self, plan, model=None):
        super().__init__(plan)
        self.routes = programs(plan)
        self.model = model
        self.timeline = []
        self.scans = 0

    def move(self, *args, **kwargs):
        try:
            super().move(*args, **kwargs)
        finally:
            self.timeline.extend(
                [(self.slot, self.card)] * (len(self.frames) - len(self.timeline))
            )

    def scan(self, task, attempt, display, excluded):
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
        if self.model:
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
                self.move(
                    f"Task {task} preview / {choice.kind} to box {LABELS[self.slot - 1]}",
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
                updated = self.scan(task, attempt, display, excluded)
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
        self.slot = read_screen(display)
        choice, poses = self.pick(task, display, attempts)
        route = self.routes[self.slot, choice.kind]
        self.deliver(self.slot, poses, route)
        self.return_to_basket(route[0])
        self.verify_result(self.slot)
        self.delivered[self.obj] = self.slot
        print(
            f"Task {task}: {self.m.body(self.obj).name} -> {destination(self.slot)} | min turn gap {self.turn_gap * 100:.1f} cm | drift {self.drift * 1000:.2f} mm | back at basket | {self.d.time - 5:.2f} s",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        type=int,
        choices=sorted(n for n in LABELS if n),
        default=[3, 5],
    )
    parser.add_argument(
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
    scene = practice_scene(args.mixed, args.seed, riser=args.riser)
    loop = Loop(Transfer(scene), args.vlm)
    status = 0
    try:
        for task, number in enumerate(args.tasks, 1):
            loop.task(task, screen(number))
    except Rejected as exc:
        print(f"STOP: {exc}", flush=True)
        if loop.labels:
            loop.labels[-1] = f"STOP: {exc}"
        status = 1
    print(
        f"Completed {len(loop.delivered)}/{len(args.tasks)} tasks in one scene",
        flush=True,
    )
    if args.view and loop.frames:
        policy = "Local VLM" if args.vlm else "Geometry"
        replay(loop.m, {0: loop.frames}, {0: loop.labels}, policy, loop.timeline)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
