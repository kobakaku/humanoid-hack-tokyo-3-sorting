"""Offline scoring and Dream adapter tests. The first run fetches the pinned G1 URDF."""

import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from benchmark import Episode, make_scene, orientation
from chair import HOME, LABELS, yaw_preview
from chair_loop import Loop, read_screen, screen
from chair_pick import MIN_TURN_GAP, OPEN, Transfer, Trial, practice_scene
from dream_sim import decode, feed
from pick_policy import Candidate, Rejected, can_candidates
from PIL import Image


class ChairLayout(unittest.TestCase):
    def scene(self, layout, name, *options):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("venue.py")),
                    "--layout",
                    layout,
                    *options,
                    "--export-only",
                    "--output",
                    tmp,
                ],
                check=True,
            )
            return mj.MjModel.from_xml_path(str(Path(tmp) / f"{name}.xml"))

    def test_centered_boxes(self):
        m = self.scene("chair-boxes", "chair-boxes-centered-upright", "--centered")
        table, seat = m.geom("table"), m.geom("chair_seat")
        self.assertAlmostEqual(table.pos[0], m.body("pelvis").pos[0])
        self.assertGreater(seat.pos[1] - seat.size[1], table.pos[1] + table.size[1])
        floors = [m.geom(f"bin_{i}_floor") for i in range(6)]
        for i, floor in enumerate(floors):
            self.assertAlmostEqual(
                floor.pos[2] - floor.size[2], table.pos[2] + table.size[2]
            )
            self.assertTrue(
                (
                    abs(floor.pos[:2] - table.pos[:2]) + floor.size[:2]
                    <= table.size[:2]
                ).all()
            )
            np.testing.assert_allclose(floor.size[:2] * 2, [0.166, 0.246])
            self.assertAlmostEqual(m.geom(f"bin_{i}_end1").size[2] * 2, 0.245)
            if LABELS[i] is not None:
                paper = m.geom(f"number_{LABELS[i]}_paper")
                self.assertEqual(paper.contype[0], 0)
                self.assertAlmostEqual(paper.pos[0], floor.pos[0])
                self.assertGreater(
                    (paper.pos[1] - floor.pos[1]) * (1 if i < 3 else -1), floor.size[1]
                )
        self.assertEqual(LABELS, [None, 3, 1, None, 4, 5])
        self.assertFalse(any(m.geom(i).name.startswith("tag_") for i in range(m.ngeom)))
        for row in (floors[:3], floors[3:]):
            self.assertGreater(row[0].pos[0], row[1].pos[0])
            self.assertGreater(row[1].pos[0], row[2].pos[0])
        self.assertGreater(floors[0].pos[1], floors[3].pos[1])

    def test_chair_riser(self):
        m = practice_scene(mixed=True, riser=True)
        seat, box, basket, wall = (
            m.geom(name)
            for name in ("chair_seat", "chair_riser", "basket_floor", "basket_side1")
        )
        self.assertNotEqual(box.contype[0], 0)
        np.testing.assert_allclose(2 * box.size, [0.20, 0.28, 0.15])
        for lower, upper in ((seat, box), (box, basket)):
            np.testing.assert_allclose(lower.pos[:2], upper.pos[:2])
            self.assertAlmostEqual(
                lower.pos[2] + lower.size[2], upper.pos[2] - upper.size[2]
            )
        self.assertAlmostEqual(wall.pos[2] + wall.size[2], 0.85)
        planner = Transfer(m)
        self.assertTrue(planner.clear())
        products = m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]
        self.assertEqual(len(products), 20)
        centers = planner.d.xpos[products]
        self.assertTrue((abs(centers[:, :2] - basket.pos[:2]) < basket.size[:2]).all())
        self.assertTrue((centers[:, 2] > basket.pos[2]).all())

    def test_folded_boxes(self):
        m = self.scene(
            "chair-boxes", "chair-boxes-centered-standard", "--centered", "--folded"
        )
        self.assertAlmostEqual(m.geom("bin_0_side1").size[2] * 2, 0.162)

    def test_left_basket_and_empty_turn(self):
        m = self.scene("chair", "chair")
        d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, m.key("inspect").id)
        mj.mj_forward(m, d)
        self.assertTrue(all(c.dist >= -1e-6 for c in d.contact))
        seat, basket, table = (
            m.geom(name) for name in ("chair_seat", "basket_floor", "table")
        )
        self.assertAlmostEqual(
            seat.pos[2] + seat.size[2], basket.pos[2] - basket.size[2]
        )
        self.assertGreater(basket.pos[0], d.body("pelvis").xpos[0])
        self.assertGreater(basket.pos[0] - basket.size[0], table.pos[0] + table.size[0])
        self.assertFalse(any(m.geom(i).name.startswith("bin_") for i in range(m.ngeom)))
        products = m.jnt_bodyid[m.jnt_type == mj.mjtJoint.mjJNT_FREE]
        self.assertEqual(len(products), 20)
        mj.mj_step(m, d, nstep=2500)
        yaw = d.actuator("waist_yaw").ctrl
        robot = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
        for goal in (0, yaw[0]):
            for value in yaw_preview(yaw[0], goal, m.opt.timestep):
                yaw[0] = value
                mj.mj_step(m, d)
                self.assertFalse(robot[d.contact.geom].any())
            mj.mj_step(m, d, nstep=250)
            self.assertAlmostEqual(d.joint("waist_yaw").qpos[0], goal, places=3)
            self.assertTrue(
                (abs(d.xpos[products, :2] - basket.pos[:2]) < basket.size[:2]).all()
            )
            self.assertTrue((d.xpos[products, 2] > basket.pos[2]).all())
            self.assertFalse(d.warning.number.any())


class CanSelection(unittest.TestCase):
    def test_tilted_lid_and_occlusion(self):
        y, x = (np.indices((101, 101)) - 50) * 0.001
        angle = np.deg2rad(15)
        normal = np.array([np.sin(angle), 0.0, np.cos(angle)])
        xyz = np.stack((x * np.cos(angle), y, 0.71 - x * np.sin(angle)), axis=-1)
        rgb = np.zeros_like(xyz, dtype=np.uint8)
        rgb[x * x + y * y < 0.0345**2] = [220, 20, 20]
        region = (np.zeros(2), np.array([0.16, 0.235]), 0.70)
        (choice,) = can_candidates(rgb, xyz, *region)
        self.assertEqual(choice.kind, "can")
        np.testing.assert_allclose(
            choice.center, [0, 0, 0.71] - 0.033 * normal, atol=0.001
        )
        np.testing.assert_allclose(choice.up, normal, atol=1e-6)
        self.assertAlmostEqual(choice.jaws @ normal, 0.0)
        rgb[:50] = 0
        self.assertFalse(can_candidates(rgb, xyz, *region))


class LoadedTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = Transfer(practice_scene())
        # Substitute a camera estimate to keep these physics checks independent of OpenGL and MLX.
        cls.choice = Candidate(
            (147, 364), np.array([0.36916, 0.58992, 0.73554]), np.array([1.0, 0.0, 0.0])
        )

    def test_mixed_can_to_number_one(self):
        planner = Transfer(practice_scene(mixed=True, seed=4))
        # Use the observed lid surface as an RGB-D surrogate, not the free body's pose.
        choice = Candidate(
            (201, 338),
            np.array([0.39330066, 0.54081149, 0.67773301]),
            np.array([0.99967709, 0.00020872, 0.0254100]),
            "can",
            np.array([-0.02541096, 0.00820706, 0.9996434]),
        )
        trial = Trial(planner)
        trial.run(LABELS.index(1) + 1, choice)
        self.assertEqual(trial.labels[-1], "Placement verified")
        self.assertTrue(planner.m.body(trial.obj).name.startswith("can_"))
        self.assertLess(trial.drift, 0.01)

    def test_level_one_table_and_return(self):
        planner = Transfer(practice_scene(mixed=True, seed=4, riser=True, table=True))
        loop = Loop(planner)
        self.assertFalse(planner.targets)
        self.assertEqual(len(loop.products), 20)
        image = Image.new("RGB", (640, 480))
        # Two distinct RGB-D measurements from before and after approach.
        scans = []
        for pixel, center, normal in [
            (
                (169, 256),
                [0.39338137, 0.54082438, 0.82772361],
                [-0.02494631, 0.00797375, 0.99965699],
            ),
            (
                (170, 255),
                [0.39352371, 0.54068154, 0.82768059],
                [-0.02297313, 0.00636322, 0.99971583],
            ),
        ]:
            up = np.array(normal)
            jaws = np.array([1.0, 0, 0]) - up[0] * up
            choice = Candidate(
                pixel, np.array(center), jaws / np.linalg.norm(jaws), "can", up
            )
            scans.append((image, [choice]))
        with patch("chair_loop.detect", side_effect=scans):
            loop.task(1, None)
        self.assertEqual(loop.delivered, {loop.obj: None})
        self.assertGreater(loop.release_gap, 0)
        self.assertGreaterEqual(loop.turn_gap, MIN_TURN_GAP)
        loop.check_joints(planner.start)
        begin, end = (
            loop.labels.index(phase)
            for phase in ("Move over table", "Retract / arm only")
        )
        self.assertIn("Release", loop.labels[begin:end])
        self.assertLess(
            np.ptp(np.asarray(loop.frames[begin:end])[:, planner.q[0]]), 0.01
        )
        # A product suspended above the surface must not pass a footprint-only check.
        z = planner.m.jnt_qposadr[planner.m.body(loop.obj).jntadr[0]] + 2
        loop.d.qpos[z] += 0.05
        mj.mj_forward(planner.m, loop.d)
        with self.assertRaisesRegex(Rejected, "direct tabletop support"):
            loop.verify_result(None)

    def test_continuous_handoff(self):
        loop = Loop(self.planner)
        image = Image.new("RGB", (640, 480))
        # Substitute the four RGB-D estimates from the two-task demo, including
        # the changed measurements after approaching each target.
        carton = Candidate(
            (147, 364),
            np.array([0.36916426591102375, 0.589916578447539, 0.7355419869901318]),
            np.array([0.9999999706643581, 0.0002422215575209758, 0]),
        )
        aligned = Candidate(
            (147, 364),
            np.array([0.36914973962687586, 0.5899161519130555, 0.7355425147251082]),
            np.array([0.9999998763314291, 0.0004973299974548532, 0]),
        )
        can = Candidate(
            (155, 374),
            np.array([0.36976057818768365, 0.5899792158504926, 0.677295487226555]),
            np.array(
                [0.9999814964408665, -0.000002232591232274399, 0.00608331906946037]
            ),
            "can",
            np.array(
                [-0.006083319479143258, -0.0003669953434214393, 0.9999814290968269]
            ),
        )
        corrected = Candidate(
            (154, 374),
            np.array([0.36993096558920135, 0.5899526020224906, 0.6772957213519628]),
            np.array(
                [0.9999836301577951, -0.00000342551173590655, 0.005721835780914387]
            ),
            "can",
            np.array(
                [-0.0057218368062959294, -0.0005986636419009397, 0.9999834509557676]
            ),
        )
        scans = [(image, [obj]) for obj in (carton, aligned, can, corrected)]
        with patch("chair_loop.detect", side_effect=scans):
            loop.task(1, screen(3))
            first = loop.obj
            elapsed = loop.d.time
            loop.task(2, screen(5))
        self.assertGreater(loop.d.time, elapsed)
        self.assertEqual(loop.scans, 4)
        self.assertNotEqual(first, loop.obj)
        self.assertEqual(loop.delivered, {first: 2, loop.obj: 6})
        self.assertEqual(len(loop.timeline), len(loop.frames))
        self.assertEqual(loop.labels[-1], "Ready / read next task")
        loop.check_joints(self.planner.start)
        np.testing.assert_allclose(self.planner.start[1:], HOME, atol=0.001)
        self.assertGreaterEqual(loop.turn_gap, MIN_TURN_GAP)
        returning = [
            q[self.planner.q[1:]]
            for q, phase in zip(loop.frames, loop.labels, strict=True)
            if phase in ("Yaw back to basket", "Ready / read next task")
        ]
        self.assertTrue(returning)
        self.assertLess(np.max(np.abs(np.asarray(returning) - HOME)), 0.01)

    def test_empty_close_retries_without_turning(self):
        loop = Loop(self.planner)
        with (
            patch(
                "chair_loop.detect",
                return_value=(Image.new("RGB", (640, 480)), [self.choice]),
            ),
            patch("chair_pick.CLOSED", OPEN),
            self.assertRaisesRegex(Rejected, "retries exhausted"),
        ):
            loop.task(1, screen(3), attempts=2)
        self.assertEqual(loop.scans, 4)
        self.assertFalse(loop.delivered)
        self.assertNotIn("Turn to boxes", loop.labels)
        self.assertNotIn("Release", loop.labels)
        self.assertEqual(loop.labels[-1], "Retry / refresh perception")
        loop.check_joints(self.planner.start)
        with self.assertRaises(Rejected):
            read_screen(screen(6))

    def test_no_contact_blocks_home_and_turn(self):
        trial = Trial(self.planner)
        with (
            patch("chair_pick.CLOSED", OPEN),
            self.assertRaisesRegex(Rejected, "two-finger"),
        ):
            trial.run(5, self.choice)
        self.assertNotIn("Return to home", trial.labels)
        self.assertNotIn("Turn to boxes", trial.labels)
        self.assertNotIn("Release", trial.labels)

    def test_low_payload_blocks_waist_turn(self):
        trial = Trial(self.planner)
        # A taller obstacle leaves the TCP clear but the carton below the required gap.
        trial.rim += 0.10
        with self.assertRaisesRegex(Rejected, "highest box rim"):
            trial.run(5, self.choice)
        self.assertGreater(trial.d.site("left_tcp").xpos[2] - trial.rim, MIN_TURN_GAP)
        self.assertLess(trial.turn_gap, MIN_TURN_GAP)
        self.assertEqual(trial.labels[-1], "Home")
        self.assertNotIn("Turn to boxes", trial.labels)
        self.assertNotIn("Release", trial.labels)

    def test_hold_home_turn_release(self):
        trial = Trial(self.planner)
        trial.run(5, self.choice)
        self.assertEqual(trial.labels[-1], "Placement verified")
        self.assertLess(trial.drift, 0.01)
        self.assertGreaterEqual(trial.turn_gap, MIN_TURN_GAP)
        phases = [
            "Test lift",
            "Home",
            "Turn to boxes",
            "Settle yaw",
            "Move over box",
            "Release",
        ]
        indices = [trial.labels.index(name) for name in phases]
        self.assertEqual(indices, sorted(indices))
        joints = np.asarray(trial.frames)[:, self.planner.q]
        np.testing.assert_allclose(joints[indices[2], 1:], HOME, atol=0.01)
        self.assertLess(np.max(abs(joints[indices[2] : indices[3], 1:] - HOME)), 0.01)
        self.assertLess(np.ptp(joints[indices[4] :, 0]), 0.01)
        with self.assertRaises(Rejected):
            trial.verify_result(6)


class Sorting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args = Namespace(layout="arc", seed=4, center=89, gap=15, height=80, pitch=15)
        with tempfile.TemporaryDirectory() as tmp:
            cls.model = make_scene(args, Path(tmp))

    def test_scoring(self):
        ep = Episode(self.model)
        self.assertFalse(ep.result("any", 2)["success"])
        # Construct the end of a synthetic trial to exercise the judge, not a grasp policy.
        i = next(i for i, name in ep.products.items() if name.startswith("can_"))
        start = self.model.body(i).jntadr[0]
        ep.d.qpos[self.model.jnt_qposadr[start] : self.model.jnt_qposadr[start] + 3] = (
            ep.bins[1].pos + [0, 0, 0.08]
        )
        ep.d.qvel[:] = 0
        mj.mj_forward(self.model, ep.d)
        self.assertFalse(ep.result("can", 2)["success"])
        ep.lifted.add(i)
        self.assertTrue(ep.result("can", 2)["success"])
        self.assertTrue(ep.result("any", 2)["success"])
        self.assertFalse(ep.result("chips", 2)["success"])
        self.assertFalse(ep.result("can", 1)["success"])
        ep.held.add(i)
        self.assertFalse(ep.result("can", 2)["success"])
        ep.held.clear()
        ep.collisions.add("basket_end1")
        self.assertFalse(ep.result("can", 2)["success"])

    def test_left_only(self):
        ep = Episode(self.model)
        client = Mock()
        self.assertTrue(
            all(
                self.model.actuator(i).name.startswith("left_")
                for i in range(self.model.nu)
            )
        )
        feed(client, ep, np.zeros((480, 640, 3), dtype=np.uint8), "pick one can", 0.0)
        frames, state = client.set_observation.call_args.args
        self.assertEqual(frames["video.wrist_l"], frames["video.wrist_r"])
        pos, rot = ep.pose()
        rot6 = state["state.left_eef_rot6"]
        np.testing.assert_allclose(orientation(rot6), rot, atol=1e-7)
        answer = {
            "per_key": {
                "action.left_eef_xyz": np.tile(pos, (48, 1)),
                "action.left_eef_rot6": np.tile(rot6, (48, 1)),
                "action.left_grip": np.ones(48),
            }
        }
        xyz, rotation, grip = decode(answer)
        ep.move6(xyz[0], rotation[0], grip[0])
        np.testing.assert_allclose(ep.pose()[0], pos, atol=1e-5)
        answer["per_key"]["action.left_grip"][0] = np.nan
        with self.assertRaises(ValueError):
            decode(answer)


if __name__ == "__main__":
    unittest.main()
