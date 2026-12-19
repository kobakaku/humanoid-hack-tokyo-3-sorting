"""The 3D view (viser, :8071): the G1 now (solid) and the newest or picked attempt (translucent, plan looped)."""
from conductor import *  # noqa: F401,F403

# ---------------------------------------------------------------- 3D (viser)
class Scene3D:
    def __init__(self, port):
        import viser
        import yourdfpy
        from viser.extras import ViserUrdf
        self.server = viser.ViserServer(host="0.0.0.0", port=port, label="g1replay 3D")
        self.server.scene.set_up_direction("+z")
        urdf = yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=True)
        self.urdf = urdf
        self.live = ViserUrdf(self.server, urdf, root_node_name="/robot_now")
        self.vu = ViserUrdf(self.server, yourdfpy.URDF.load(str(URDF), build_scene_graph=True, load_meshes=True),
                            root_node_name="/robot_plan", mesh_color_override=(0.3, 0.85, 1.0, 0.35))
        self.names = list(self.vu.get_actuated_joint_names())
        self.q = {n: 0.0 for n in self.names}
        self.qlive = {n: 0.0 for n in self.names}
        self.t_live = 0.0
        self.gui_filtered = self.server.gui.add_checkbox("show filtered grasps", False)
        self.gui_cloud = self.server.gui.add_checkbox("show scene cloud", True)
        self.gui_anim = self.server.gui.add_checkbox("animate plan", True)
        self.gui_ghost = self.server.gui.add_checkbox("show attempt robot (translucent)", True)
        self.gui_ghost.on_update(lambda _: self._ghost_visible())
        self.gui_info = self.server.gui.add_markdown("waiting for an attempt")
        self.gui_filtered.on_update(lambda _: self._draw_grasps())
        self.gui_cloud.on_update(lambda _: self._set_cloud_visible())
        self.sig, self.dir, self.d = None, None, None
        self.traj = None
        self.init_path_id, self.h_init = None, None
        self.handles, self.ghandles, self.h_cloud = [], [], None
        self.lock = threading.Lock()
        self.server.scene.add_frame("/pelvis", axes_length=0.1, axes_radius=0.004)

        @self.server.on_client_connect
        def _(client):  # start beside the robot, looking at the basket in front of its left hand
            client.camera.position = (-0.45, 0.95, 0.55)
            client.camera.look_at = (0.4, 0.05, -0.1)
            client.camera.up_direction = (0.0, 0.0, 1.0)
        threading.Thread(target=self._loop, daemon=True).start()

    def _ghost_visible(self):
        for f in getattr(self.vu, "_meshes", []) or []:
            f.visible = self.gui_ghost.value
        try:
            self.vu.show_visual = self.gui_ghost.value
        except Exception:
            pass

    def update_live(self):
        """The solid robot: the simulated joints during a Sim run (exec_pick --sim), else the G1 (rt/lowstate)."""
        if EXEC.sim and EXEC.active():
            S = read_sim_state()
            src = {"q": S["q"], "t": S["t"], "hand": S["hand"], "t_hand": S["t"]}
            self.update_item(S["item"] if S["t"] != self.t_live else False)
        else:
            src = LOW
        if src["q"] is None or src["t"] == self.t_live:
            return
        self.t_live = src["t"]
        for n, v in zip(RA.G1_JOINTS, src["q"]):
            if n + "_joint" in self.qlive:
                self.qlive[n + "_joint"] = float(v)
        h = src["hand"]
        if h is not None and time.time() - src["t_hand"] < 2:
            f = RA.Q_CLOSED + (RA.Q_OPEN - RA.Q_CLOSED) * min(1.0, max(0.0, h / 5.4))
            for n in self.qlive:
                if n.startswith("left_dex1_finger"):
                    self.qlive[n] = f
        self.live.update_cfg(np.array([self.qlive[n] for n in self.names]))

    def update_item(self, it):
        """The simulated item as a box (orange while held). False: no change; None: none."""
        if it is False:
            return
        h = getattr(self, "h_item", None)
        if it is None:
            if h is not None:
                h.remove()
                self.h_item = None
            return
        key = (tuple(np.round(it["size"], 3)), bool(it.get("held")))
        if h is None or getattr(self, "item_key", None) != key:
            if h is not None:
                h.remove()
            self.h_item = self.server.scene.add_box("/sim_item", dimensions=tuple(float(x) for x in it["size"]),
                                                    color=(255, 150, 40) if it.get("held") else (240, 220, 60))
            self.item_key = key
        self.h_item.position = tuple(float(x) for x in it["pos"])
        self.h_item.wxyz = tuple(float(x) for x in it["quat"])

    def _cfg(self):
        self.vu.update_cfg(np.array([self.q[n] for n in self.names]))

    def set_joints(self, q29=None, left=None, fingers=None):
        if q29 is not None:
            for n, v in zip(RA.G1_JOINTS, q29):
                if n + "_joint" in self.q:
                    self.q[n + "_joint"] = float(v)
        if left is not None:
            for n, v in zip(RA.LEFT, left):
                self.q[n + "_joint"] = float(v)
        if fingers is not None:
            for n in self.q:
                if "dex1_finger" in n:
                    self.q[n] = fingers
        self._cfg()

    def _tcp(self, left):
        cfg = dict(self.q)
        for n, v in zip(RA.LEFT, left):
            cfg[n + "_joint"] = float(v)
        self.urdf.update_cfg(cfg)
        T = self.urdf.get_transform("left_dex1_base_link", "pelvis")
        return (T @ np.array([0.111, 0, 0, 1]))[:3]

    def _set_cloud_visible(self):
        h = getattr(self, "h_cloud", None)
        if h is not None:
            h.visible = self.gui_cloud.value

    def load(self, d):
        sc = self.server.scene
        self.d = d
        self.cl = RA.classes(d) if "grasps" in d else np.zeros(0, object)
        m = d["meta"]
        if "obs" in d:
            o = d["obs"]
            dep = o["depth"]
            v, u = np.nonzero((dep > 0.1) & (dep < 2.0))
            k = np.random.default_rng(0).choice(len(u), min(40000, len(u)), replace=False)
            v, u = v[k], u[k]
            z = dep[v, u]
            K = o["K"]
            P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)], 1)
            pts = (o["T_base_cam"] @ P.T).T[:, :3]
            keep = np.linalg.norm(pts[:, :2], axis=1) < 1.3
            self.h_cloud = sc.add_point_cloud("/cloud", pts[keep].astype(np.float32), o["rgb"][v, u][keep], point_size=0.004)
            self.handles.append(self.h_cloud)
            self._set_cloud_visible()
            Tc = o["T_base_cam"]
            self.handles.append(sc.add_line_segments("/camera_axis", np.array([[Tc[:3, 3], Tc[:3, 3] + 0.12 * Tc[:3, 2]]]), (255, 220, 0), thickness=0.006))
            self.set_joints(q29=o["q"], fingers=RA.Q_OPEN)
        if "scene" in d and len(d["scene"]["item_pc"]):
            self.handles += [sc.add_point_cloud("/item", d["scene"]["item_pc"].astype(np.float32), (40, 255, 40), point_size=0.006)]
        if m.get("table_z") is not None:
            self.handles += [sc.add_box("/table_z", color=(80, 130, 255), dimensions=(0.6, 0.9, 0.002), position=(0.45, 0.1, float(m["table_z"])), opacity=0.25)]
        self._draw_grasps()
        # what to animate: the plan, else the arm at the start pose
        self.traj = None
        if "plan" in d:
            p = d["plan"]
            yaw = reach_yaw(p, m)   # the joint paths hold only with the waist turned to reach
            if yaw and "waist_yaw_joint" in self.q:
                self.q["waist_yaw_joint"] += yaw
                self._cfg()
            segs = [(k, p[k], float(p[f"dt_{k}"]) if f"dt_{k}" in p else float(p.get("dt", 0.05))) for k in ("approach", "reach", "lift") if k in p]
            self.traj = segs
            path = np.array([self._tcp(q) for _, tr, _ in segs for q in tr[:: max(1, len(tr) // 40)]])
            if len(path) > 1:
                self.handles += [sc.add_line_segments("/plan_path", np.stack([path[:-1], path[1:]], 1), (0, 255, 255), thickness=0.004)]
        elif "ik" in d:
            self.set_joints(left=d["ik"]["q0"])
        c = m.get("counts", {})
        self.gui_info.content = (f"**{m.get('name')}**  \n{m.get('target_name')} — {m.get('status')} {m.get('fail_stage') or ''}  \n"
                                 f"grasps {c.get('grasps_raw', '-')} → IK ok {c.get('ik_ok', '-')} → chosen {c.get('chosen', '-')}")

    def _draw_grasps(self):
        for h in self.ghandles:
            h.remove()
        self.ghandles = []
        if self.d is None or "grasps" not in self.d:
            return
        g = self.d["grasps"]
        sc = self.server.scene
        for k in RA.COL:
            idx = [i for i in range(len(self.cl)) if self.cl[i] == k]
            name = f"/grasps/{k}"
            if not idx or (k in ("not_down", "hits_scene") and not self.gui_filtered.value):
                continue
            segs = []
            for i in idx:
                T = g["T"][i]
                p, z, x, h = T[:3, 3], T[:3, 2], T[:3, 0], g["gap"][i] / 2
                b = p - 0.06 * z
                segs += [[p - RA.PRE_BACK * z, b], [b + h * x, b - h * x], [b + h * x, p + h * x], [b - h * x, p - h * x]]
            bgr = RA.COL[k]
            self.ghandles.append(sc.add_line_segments(name, np.array(segs), (bgr[2], bgr[1], bgr[0]), thickness=0.006 if k == "chosen" else 0.002))

    def _loop(self):
        t_anim, last_live, t_chk, d, sig = 0.0, 0.0, 0.0, None, None
        while True:
            if not self.server.get_clients():   # nobody looks at the 3D: do nothing (CPU on Thor is shared with planning)
                time.sleep(0.5)
                self.sig = None
                continue
            try:
                if time.time() - t_chk > 0.5:
                    t_chk = time.time()
                    d = current()
                    sig = signature(d) if d is not None else None
                if d is not None:
                    if sig != self.sig:
                        self.sig = sig
                        with self.lock:
                            for h in self.handles:
                                h.remove()
                            self.handles = []
                            self.h_cloud = None
                            self.load(safe_load(d))
                        t_anim = time.time()
                    self.update_live()
                    live = None
                    if (d / "live.json").exists():
                        try:
                            live = json.loads((d / "live.json").read_text())
                        except ValueError:
                            live = None
                    prev = INIT.path if INIT.state in ("confirm", "moving") else None
                    if (prev is None) != (self.init_path_id is None) or (prev is not None and id(prev) != self.init_path_id):
                        if self.h_init is not None:
                            self.h_init.remove()
                            self.h_init = None
                        self.init_path_id = None if prev is None else id(prev)
                        if prev is not None:
                            pts = np.array([self._tcp(q[15:22]) for q in prev])
                            self.h_init = self.server.scene.add_line_segments("/init_path", np.stack([pts[:-1], pts[1:]], 1), (255, 140, 0), thickness=0.006)
                        else:
                            self.sig = None  # back to the attempt's ghost
                    if prev is not None and len(prev):
                        k = int((time.time() * 6) % (len(prev) + 8))  # ~6 points/s, short pause at the end
                        self.set_joints(q29=prev[min(k, len(prev) - 1)])
                    elif live and time.time() - live["t"] < 3 and live.get("q_left") is not None:
                        if live["t"] != last_live:
                            last_live = live["t"]
                            h = live.get("hand")
                            self.set_joints(left=live["q_left"], fingers=None if h is None else RA.Q_CLOSED + (RA.Q_OPEN - RA.Q_CLOSED) * min(1, h / 5.0))
                    elif self.traj and self.gui_anim.value:
                        total = sum(len(tr) * dt for _, tr, dt in self.traj) + 1.5
                        t = (time.time() - t_anim) % total
                        for k, tr, dt in self.traj:
                            if t < len(tr) * dt:
                                self.set_joints(left=tr[min(len(tr) - 1, int(t / dt))], fingers=RA.Q_CLOSED if k == "lift" else RA.Q_OPEN)
                                break
                            t -= len(tr) * dt
            except Exception:
                traceback.print_exc()
                time.sleep(1)
            time.sleep(0.1)

