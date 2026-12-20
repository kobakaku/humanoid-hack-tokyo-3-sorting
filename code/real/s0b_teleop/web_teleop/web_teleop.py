"""Browser teleop for the G1 arms: drag a wrist gizmo, the arm follows through xr_teleoperate's IK.

Serves a viser page with the G1 (MuJoCo model), one transform gizmo per wrist, roll/pitch/yaw sliders and
nudge buttons per wrist, and a slider for the Dex1-1. Each loop reads the gizmos, solves the 14 arm joints with G1_29_ArmIK, applies joint
limits and a joint speed limit, and updates the model and the page.
--send also publishes rt/arm_sdk and the Dex1-1 target (see arm_sdk.py); --record saves episodes with xr_teleoperate's
EpisodeWriter (head image rendered from the model).

    python web_teleop.py                                    # simulation only
    python web_teleop.py --send --iface enP2p1s0            # also command the G1 arms
    python web_teleop.py --record --task-dir records --task-name pick_bag
"""
import argparse
import collections
import os
import signal
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pinocchio as pin
import viser
from arm_ik import ArmTeleop, pose_matrix, pose_wxyz
from g1_scene import GRIPPER_MAX_RAD, HEAD_IMAGE_SIZE, SURROUNDINGS, G1Scene

REPO = Path(__file__).resolve().parents[4]
DEFAULT_XR = REPO / "external" / "xr_teleoperate"
DEFAULT_URDF = REPO / "external" / "unitree_ros" / "robots" / "g1_description" / "g1_29dof_mode_15_with_dex1_1.urdf"


class WebTeleop:
    def __init__(self, xr_teleoperate=DEFAULT_XR, urdf=DEFAULT_URDF, host="0.0.0.0", port=8080, hz=30.0,
                 max_speed=1.0, send=False, iface=None, record=False, task_dir="records", task_name="web_teleop",
                 task_goal=None, hand_side="right"):
        self.dt = 1.0 / hz
        self.teleop = ArmTeleop(xr_teleoperate, max_speed=max_speed)
        self.scene = G1Scene(urdf)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.history = collections.deque(maxlen=200000)
        self.recording = False
        self._clients = set()
        self.hand_side = hand_side
        self._syncing = False  # set while the server writes the wrist sliders, so their callbacks do nothing
        self._ref_rot = {"left": np.eye(3), "right": np.eye(3)}

        self.sender = None
        if send:
            from arm_sdk import ArmSdkSender
            self.sender = ArmSdkSender(iface, hand_side=hand_side)
            self.sender.wait_state(5.0)
            q, _ = self.sender.measured_arms()
            if q is not None:
                self.teleop.reset(q)
            else:
                print("[web_teleop] no rt/lowstate yet; Engage waits for it")

        self.recorder = None
        if record:
            from teleop.utils.episode_writer import (
                EpisodeWriter,  # on sys.path via ArmTeleop
            )
            w, h = HEAD_IMAGE_SIZE
            self.recorder = EpisodeWriter(task_dir=os.path.join(task_dir, task_name), task_goal=task_goal,
                                          frequency=round(hz), image_size=[w, h], rerun_log=False)

        self.server = viser.ViserServer(host=host, port=port)
        self._build_scene()
        self._build_gui()
        self.snap_targets()

    # ---- page ----
    def _build_scene(self):
        s = self.server.scene
        s.set_up_direction("+z")
        self.server.initial_camera.position = (1.15, -0.85, 0.45)
        self.server.initial_camera.look_at = (0.25, 0.0, -0.05)
        s.add_grid("/floor", width=4.0, height=4.0, position=(0.0, 0.0, self.scene.floor_z))
        for k, (kind, size, pos, rgba) in enumerate(SURROUNDINGS[1:]):
            s.add_box(f"/surroundings/{k}", color=tuple(int(255 * c) for c in rgba[:3]),
                      dimensions=tuple(2 * np.asarray(size)), position=(pos[0], pos[1], pos[2] + self.scene.floor_z))
        self._body_names = []
        self._body_frames = []
        for k, (body, verts, faces, rgb, pos, quat) in enumerate(self.scene.visual_meshes()):
            if body not in self._body_names:
                self._body_names.append(body)
                self._body_frames.append(s.add_frame(f"/g1/{body}", show_axes=False))
            s.add_mesh_simple(f"/g1/{body}/mesh_{k}", verts, faces, color=rgb, position=pos, wxyz=quat)
        self.left_gizmo = s.add_transform_controls("/target/left", scale=0.2, line_width=3.0)
        self.right_gizmo = s.add_transform_controls("/target/right", scale=0.2, line_width=3.0)
        self.gizmos = {"left": self.left_gizmo, "right": self.right_gizmo}
        for side, gizmo in self.gizmos.items():
            gizmo.on_update(lambda _, side=side: self._sliders_from_gizmo(side))
        self._update_bodies()

    def _build_gui(self):
        g = self.server.gui
        self.status = g.add_markdown("starting")
        self.gripper = g.add_slider(f"{self.hand_side.capitalize()} gripper (rad, 0 = closed)", min=0.0,
                                    max=GRIPPER_MAX_RAD, step=0.1, initial_value=0.0)
        snap = g.add_button("Move targets to hands")
        snap.on_click(lambda _: self.snap_targets())
        # Wrist sliders: rotation (deg) of the target from the hand's orientation at the last
        # "Move targets to hands" (or Engage), about the hand's own axes: roll about x (along the hand),
        # pitch about y, yaw about z, applied in that order (R = R_ref * Rz(yaw) * Ry(pitch) * Rx(roll)).
        self.wrist_sliders = {}
        for side in ("left", "right"):
            with g.add_folder(f"{side.capitalize()} wrist"):
                sliders = [g.add_slider(f"{name} (deg)", min=-90.0, max=90.0, step=1.0, initial_value=0.0)
                           for name in ("Roll", "Pitch", "Yaw")]
                for sl in sliders:
                    sl.on_update(lambda _, side=side: self._gizmo_from_sliders(side))
                self.wrist_sliders[side] = sliders
                turn = g.add_button_group("Turn 10°", ("roll-", "roll+", "pitch-", "pitch+", "yaw-", "yaw+"))
                turn.on_click(lambda e, side=side: self.turn(side, e.target.value))
                move = g.add_button_group("Move 2 cm", ("x-", "x+", "y-", "y+", "z-", "z+"))
                move.on_click(lambda e, side=side: self.move(side, e.target.value))
        if self.sender is not None:
            engage = g.add_button("Engage arm_sdk")
            release = g.add_button("Release arm_sdk")
            engage.on_click(lambda _: self.engage())
            release.on_click(lambda _: self.release())
        if self.recorder is not None:
            self.record_button = g.add_button("Start recording")
            self.record_button.on_click(lambda _: self.toggle_recording())

        @self.server.on_client_connect
        def _(client):
            with self.lock:
                self._clients.add(client.client_id)

        @self.server.on_client_disconnect
        def _(client):
            with self.lock:
                self._clients.discard(client.client_id)
                if not self._clients:
                    self.release()

    def _update_bodies(self):
        pos, quat = self.scene.body_poses(self._body_names)
        with self.server.atomic():
            for frame, p, q in zip(self._body_frames, pos, quat):
                frame.position = p
                frame.wxyz = q

    # ---- actions (buttons, tests) ----
    def targets(self):
        return (pose_matrix(self.left_gizmo.position, self.left_gizmo.wxyz),
                pose_matrix(self.right_gizmo.position, self.right_gizmo.wxyz))

    def set_targets(self, left_pose, right_pose):
        with self.lock:
            for side, T in (("left", left_pose), ("right", right_pose)):
                wxyz, p = pose_wxyz(T)
                self.gizmos[side].position = p
                self.gizmos[side].wxyz = wxyz
                self._sliders_from_gizmo(side)

    def snap_targets(self):
        """Put the gizmos on the hands and make the hands' orientations the sliders' zero."""
        with self.lock:
            left, right = self.teleop.fk(self.teleop.q)
            self._ref_rot = {"left": left[:3, :3].copy(), "right": right[:3, :3].copy()}
            self.set_targets(left, right)

    def _gizmo_from_sliders(self, side):
        if self._syncing:
            return
        with self.lock:
            rpy = np.radians([sl.value for sl in self.wrist_sliders[side]])
            R = self._ref_rot[side] @ pin.rpy.rpyToMatrix(*rpy)
            q = pin.Quaternion(R)
            self.gizmos[side].wxyz = (q.w, q.x, q.y, q.z)

    def _sliders_from_gizmo(self, side):
        with self.lock:
            g = self.gizmos[side]
            R = pose_matrix(g.position, g.wxyz)[:3, :3]
            rpy = np.degrees(pin.rpy.matrixToRpy(self._ref_rot[side].T @ R))
            self._syncing = True
            try:
                for sl, v in zip(self.wrist_sliders[side], rpy):
                    sl.value = float(np.clip(round(float(v), 1), -90.0, 90.0))
            finally:
                self._syncing = False

    def turn(self, side, label, step_deg=10.0):
        """Nudge one wrist slider, e.g. turn("right", "yaw+")."""
        with self.lock:
            axis = ("roll", "pitch", "yaw").index(label[:-1])
            sl = self.wrist_sliders[side][axis]
            sl.value = float(np.clip(sl.value + (step_deg if label.endswith("+") else -step_deg), -90.0, 90.0))

    def move(self, side, label, step_m=0.02):
        """Nudge one wrist target along the pelvis axes (x forward, y left, z up), e.g. move("left", "z+")."""
        with self.lock:
            p = np.array(self.gizmos[side].position, dtype=float)
            p["xyz".index(label[0])] += step_m if label.endswith("+") else -step_m
            self.gizmos[side].position = p

    def engage(self):
        with self.lock:
            if self.sender is None:
                return False
            q, stream = self.sender.measured_arms()
            if q is None or not self.sender.engage(stream):
                return False
            self.teleop.reset(q)
            self.snap_targets()
            hand = self.sender.measured_hand()
            if hand is not None:  # start the gripper where it is, so Engage does not move it
                self.gripper.value = round(float(np.clip(hand, 0.0, GRIPPER_MAX_RAD)), 1)
            return True

    def release(self):
        with self.lock:
            if self.sender is not None:
                self.sender.release()

    def toggle_recording(self):
        with self.lock:
            if not self.recording:
                if self.recorder.create_episode():
                    self.recording = True
                    self.record_button.label = "Stop and save recording"
            else:
                self.recording = False
                self.recorder.save_episode()
                self.record_button.label = "Start recording"

    # ---- loop ----
    def step(self):
        with self.lock:
            left, right = self.targets()
            grip = float(self.gripper.value)
            q_state = self.teleop.q.copy()
            grip_state = grip
            weight = None
            mode = "sim"
            if self.sender is None:
                q = self.teleop.step(left, right, self.dt)
            else:
                mode = self.sender.mode
                measured, _ = self.sender.measured_arms()
                if measured is not None:
                    q_state = measured
                hand = self.sender.measured_hand()
                grip_state = hand
                if self.sender.mode == "idle":
                    if measured is not None:
                        self.teleop.reset(measured)
                    q = self.teleop.q.copy()
                elif self.sender.arm_may_move():
                    q = self.teleop.step(left, right, self.dt)
                else:
                    q = self.teleop.q.copy()
                weight = self.sender.update(q, grip)
                if measured is None or self.sender.arm_fault or (self.sender.hand_blocked and self.sender.busy()):
                    grip_state = None
                if self.sender.mode == "idle" and hand is not None:
                    grip = hand  # not sending: show the hand where it is
            self.scene.set_arm(q)
            self.scene.set_gripper(*((grip, 0.0) if self.hand_side == "right" else (0.0, grip)))
            self.scene.forward()
            if self.recording and grip_state is not None:
                self._record(q_state, q, grip_state, grip)
            self.history.append((time.monotonic(), mode, weight, q.copy(), self.teleop.last_ik_q.copy(), self.teleop.last_ik_ms))
        self._update_bodies()

    def _record(self, q_state, q_action, grip_state, grip_action):
        rgb = self.scene.render_head()
        colors = {"color_0": np.ascontiguousarray(rgb[:, :, ::-1])}  # EpisodeWriter writes with cv2 (BGR)

        def part(qpos):
            return {"qpos": list(map(float, qpos)), "qvel": [], "torque": []}

        def ee(value, side):
            return part([value if side == self.hand_side else 0.0])

        states = {"left_arm": part(q_state[:7]), "right_arm": part(q_state[7:]),
                  "left_ee": ee(grip_state, "left"), "right_ee": ee(grip_state, "right"), "body": {"qpos": []}}
        actions = {"left_arm": part(q_action[:7]), "right_arm": part(q_action[7:]),
                   "left_ee": ee(grip_action, "left"), "right_ee": ee(grip_action, "right"), "body": {"qpos": []}}
        self.recorder.add_item(colors=colors, depths={}, states=states, actions=actions)

    def _status_text(self):
        lines = [f"IK {self.teleop.last_ik_ms:.1f} ms"]
        if self.sender is not None:
            lines.append(f"arm_sdk: **{self.sender.mode}**, weight {self.sender.weight:.2f}")
            if not self.sender.has_state():
                lines.append("No fresh rt/lowstate")
            if self.sender.arm_fault:
                lines.append("Arm feedback interrupted; check the robot before re-engaging")
            hand = self.sender.measured_hand()
            lines.append(f"Dex1-1 ({self.hand_side}): " + ("no verified state" if hand is None else f"{hand:.2f} rad"))
            if self.sender.hand_blocked and self.sender.busy():
                lines.append("Hand commands blocked; release and re-engage after checking the hand")
        if self.recorder is not None:
            lines.append("recording" if self.recording else "not recording")
        return "  \n".join(lines)

    def run(self):
        """Loop until stop(); on stop or Ctrl-C, ramp the weight down before returning."""
        next_t = time.monotonic()
        last_status = 0.0
        stopping_since = None
        while True:
            if self.stop_event.is_set():
                if stopping_since is None:
                    stopping_since = time.monotonic()
                    self.release()
                    if self.recording:
                        self.toggle_recording()
                busy = self.sender is not None and self.sender.busy()
                if not busy or time.monotonic() - stopping_since > 10.0:
                    break
            self.step()
            now = time.monotonic()
            if now - last_status > 0.5:
                self.status.content = self._status_text()
                last_status = now
            next_t += self.dt
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()

    def stop(self):
        self.stop_event.set()

    def close(self):
        if self.recorder is not None:
            self.recorder.close()
        self.server.stop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xr-teleoperate", default=str(DEFAULT_XR), help="xr_teleoperate checkout (IK and EpisodeWriter)")
    p.add_argument("--urdf", default=str(DEFAULT_URDF), help="G1 with Dex1-1 URDF from unitree_ros")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--hz", type=float, default=30.0, help="loop and recording rate")
    p.add_argument("--max-speed", type=float, default=1.0, help="joint speed limit (rad/s)")
    p.add_argument("--send", action="store_true", help="publish rt/arm_sdk to the G1")
    p.add_argument("--iface", default=None, help="DDS network interface (e.g. enP2p1s0, lo)")
    p.add_argument("--hand-side", choices=["right", "left"], default="right", help="side of the Dex1-1")
    p.add_argument("--record", action="store_true", help="enable the recording button")
    p.add_argument("--task-dir", default="records")
    p.add_argument("--task-name", default="web_teleop")
    p.add_argument("--task-goal", default=None)
    a = p.parse_args()

    app = WebTeleop(a.xr_teleoperate, a.urdf, a.host, a.port, a.hz, a.max_speed, a.send, a.iface, a.record,
                    a.task_dir, a.task_name, a.task_goal, a.hand_side)
    signal.signal(signal.SIGTERM, lambda *_: app.stop())
    print(f"[web_teleop] open http://<this machine>:{a.port}")
    try:
        app.run()
    except KeyboardInterrupt:
        app.stop()
        app.run()
    finally:
        app.close()


if __name__ == "__main__":
    main()
