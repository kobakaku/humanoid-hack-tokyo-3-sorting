"""What the head camera sees: one frame from teleimager on PC2 (or camera_server.py with --server), with the AprilTags (box numbers) and the displayed number.

Saves the picture with boxes drawn on it, and prints each tag's distance from its pose and from depth at its centre
(the two agree when depth is aligned to color). Read-only: sends nothing to the robot.

  python code/real/s0a_connect/check_view.py [--host 192.168.123.164] [--server] [--out view.png]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from real.camera import Camera, ServerCamera  # noqa: E402

TAG_SIZE = 0.08   # black square of the printed tags [m] (docs/print/README.md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.123.164")
    ap.add_argument("--server", action="store_true", help="read camera_server.py (TCP 5555) instead of teleimager")
    ap.add_argument("--out", default="view.png")
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()
    rgb, depth, K, _ = (ServerCamera(a.host) if a.server else Camera(a.host)).read()
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    import pupil_apriltags as ap_
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tags = ap_.Detector(families="tag36h11").detect(gray, estimate_tag_pose=True,
                                                    camera_params=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]), tag_size=TAG_SIZE)
    for t in tags:
        cv2.polylines(img, [t.corners.astype(np.int32)], True, (0, 220, 0), 2)
        x, y, z = t.pose_t.ravel()
        cv2.putText(img, f"{t.tag_id}", tuple(t.center.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cx, cy = t.center.astype(int)
        patch = depth[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4]
        dz = float(np.median(patch[patch > 0])) if (patch > 0).any() else 0.0
        print(f"tag {t.tag_id}: {z:.3f} m ahead, {x:+.3f} m right, {y:+.3f} m down (camera frame); depth at centre {dz:.3f} m")
    print(f"{len(tags)} tags")

    if not a.no_ocr:
        import easyocr
        for box, text, conf in easyocr.Reader(["en"], gpu=True, verbose=False).readtext(rgb, allowlist="0123456789"):
            cv2.polylines(img, [np.array(box, np.int32)], True, (255, 0, 0), 2)
            print(f"number {text!r} (confidence {conf:.2f})")

    valid = depth > 0
    print(f"depth: {valid.mean():.0%} of pixels, median {np.median(depth[valid]) if valid.any() else 0:.3f} m")
    cv2.imwrite(a.out, img)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
