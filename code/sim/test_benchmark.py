"""Offline scoring and Dream adapter tests. The first run fetches the pinned G1 URDF."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import mujoco as mj
import numpy as np
from benchmark import Episode, make_scene, orientation
from dream_sim import decode, feed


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
