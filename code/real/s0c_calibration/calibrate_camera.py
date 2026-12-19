"""Check the head camera -> torso transform and measure the camera latency, from a perception.py recording.

A calibration tag sits on the left Dex1-1 at a measured pose (gripper_tag in config/perception.yaml). Its pose seen by
the camera is compared with the same pose from the joint angles and the URDF:
  static: frames where the arm and waist are still -> position / rotation error, and a correction for T_torso_cam
          fitted on half the frames and checked on the other half
  --latency: frames where the arm moves -> error for each camera latency, smallest one printed

  python code/real/perception.py --record records/perception/calib1 --print 0  # move the arm through 10+ poses
  python code/real/s0c_calibration/calibrate_camera.py records/perception/calib1 [--latency]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.kinematics import DEFAULT_URDF, LEFT_ARM, WAIST, Kinematics, _rpy, inv, translate  # noqa: E402
from real.perception import CONFIG, load_config, load_recording  # noqa: E402


def pose_error(A, B):
    """Position error [m] and rotation error [deg] between two 4x4 poses."""
    R = A[:3, :3].T @ B[:3, :3]
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def fit_correction(T_torso_cam, measured_cam_tag, fk_torso_tag, half=0.025):
    """X with T_torso_cam @ X @ M_i ~= F_i, by point registration (Kabsch) of the tag center and four points
    `half` away in its plane, so positions from PnP carry the fit rather than its noisier tilt."""
    pts = np.array([[0, 0, 0, 1], [half, 0, 0, 1], [-half, 0, 0, 1], [0, half, 0, 1], [0, -half, 0, 1]], float).T
    P = np.hstack([(M @ pts)[:3] for M in measured_cam_tag])                       # camera frame
    Q = np.hstack([(inv(T_torso_cam) @ F @ pts)[:3] for F in fk_torso_tag])        # where they should be
    pc, qc = P.mean(1, keepdims=True), Q.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd((Q - qc) @ (P - pc).T)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    X = np.eye(4)
    X[:3, :3] = U @ D @ Vt
    X[:3, 3] = (qc - X[:3, :3] @ pc).ravel()
    return X


def tag_in_base(tag):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rpy(*tag["rpy"]), tag["xyz"]
    return T


def samples(path, kin, cfg, markers_cfg, tag_id):
    """[(t_arrival, T_cam_tag)] and the joint buffer, from a recording. Detection runs once per frame."""
    from real.s2b_find_boxes.marker_pose import CONFIG as MARKERS, MarkerPoser
    poser = MarkerPoser(markers_cfg or MARKERS)
    (joints, _), frames = load_recording(path)
    if joints is None:
        sys.exit("the recording has no joint samples")
    out = []
    for _, load in frames:
        f = load()
        for m in poser.detect(f.rgb, f.K, f.depth):
            if m.id == tag_id:
                out.append((f.t_arrival, m.T))
    return out, joints


def fk_tag(kin, joints, t, T_base_tag):
    v, _ = joints.at(t)
    q, dq = v[:29], v[29:58]
    T = kin.poses(q)["T_torso_tcp"] @ translate(-kin.tcp_offset) @ T_base_tag
    return T, dq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--markers", help="markers.yaml with the tag under calibration")
    ap.add_argument("--urdf", default=str(DEFAULT_URDF))
    ap.add_argument("--latency", action="store_true", help="also sweep the camera latency on moving frames")
    a = ap.parse_args()
    cfg = load_config(a.config)
    tag = cfg.get("gripper_tag")
    if not tag:
        sys.exit("set gripper_tag (id, xyz, rpy in left_dex1_base_link) in config/perception.yaml first")
    kin = Kinematics(a.urdf, cfg["tcp_offset_m"], cfg["T_cam_correction"])
    T_base_tag = tag_in_base(tag)
    obs, joints = samples(a.recording, kin, cfg, a.markers, int(tag["id"]))
    print(f"tag {tag['id']} seen in {len(obs)} frames")
    m = cfg["moving"]
    L = cfg["camera_latency_s"]

    still = []
    for t, M in obs:
        F, dq = fk_tag(kin, joints, t - L, T_base_tag)
        if np.abs(dq[LEFT_ARM]).max() <= m["arm_rad_s"] and np.abs(dq[WAIST]).max() <= m["waist_rad_s"]:
            still.append((M, F))
    if len(still) < 4:
        print(f"only {len(still)} still frames with the tag; hold the arm still in more poses")
    else:
        err = np.array([pose_error(kin.T_torso_cam @ M, F) for M, F in still])
        print(f"static, {len(still)} frames: position mean {err[:, 0].mean() * 1000:.1f} mm, "
              f"worst {err[:, 0].max() * 1000:.1f} mm; rotation mean {err[:, 1].mean():.2f} deg, worst {err[:, 1].max():.2f} deg")
        fit, check = still[0::2], still[1::2]
        X = fit_correction(kin.T_torso_cam, [s[0] for s in fit], [s[1] for s in fit])
        e2 = np.array([pose_error(kin.T_torso_cam @ X @ M, F) for M, F in check])
        print(f"with a correction fitted on {len(fit)} frames, on the other {len(check)}: position mean "
              f"{e2[:, 0].mean() * 1000:.1f} mm, worst {e2[:, 0].max() * 1000:.1f} mm; rotation mean {e2[:, 1].mean():.2f} deg")
        old = np.eye(4) if cfg["T_cam_correction"] is None else np.asarray(cfg["T_cam_correction"], float)
        print("if people accept it, config/perception.yaml:\nT_cam_correction: "
              + str(np.round(old @ X, 5).tolist()))

    if a.latency:
        grid = np.arange(0.0, 0.2001, 0.01)
        rows = []
        for Lc in grid:
            e = []
            for t, M in obs:
                F, dq = fk_tag(kin, joints, t - Lc, T_base_tag)
                if np.abs(dq[LEFT_ARM]).max() > m["arm_rad_s"]:
                    e.append(pose_error(kin.T_torso_cam @ M, F)[0])
            rows.append((Lc, np.median(e) if e else np.nan, len(e)))
        for Lc, e, n in rows:
            print(f"latency {Lc:.2f} s: median position error {e * 1000:.1f} mm ({n} moving frames)")
        best = min(rows, key=lambda r: np.inf if np.isnan(r[1]) else r[1])
        print(f"smallest error at camera_latency_s: {best[0]:.2f}")


if __name__ == "__main__":
    main()
