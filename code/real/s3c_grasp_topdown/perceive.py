"""Find the requested item in the basket with the head camera and write a top-down grasp for the left Dex1-1.

Runs in .venv (SAM3, Claude API). Sends nothing to the robot. Output: a GraspTarget JSON (code/real/types.py)
that pick.py reads, and an annotated image next to it.

  python code/real/s3c_grasp_topdown/perceive.py --item "red Pringles can"     # name given
  python code/real/s3c_grasp_topdown/perceive.py --screen                      # read the name off the screen
  python code/real/s3c_grasp_topdown/perceive.py --item "..." --frame obs.npz  # saved frame (camera.py --save)

Tools in the order a pick uses them (the tool split follows rax's observe / pixel-to-position pattern):
  observe()           newest color + depth + K from the head camera
  read_request()      Claude reads the item name on the screen
  locate()            Claude gives the item's pixel box; SAM3 gives its mask inside that box
  pixels_to_points()  depth pixels -> points in the ik frame (camera fixed on the torso, URDF d435_link)
  top_down_grasp()    grasp point, closing axis and width from the item's top points

Claude credentials, either:
  Claude API      ANTHROPIC_API_KEY (or a sign-in from `ant auth login`)
  Amazon Bedrock  AWS_BEARER_TOKEN_BEDROCK (a Bedrock API key) and AWS_REGION (default ap-northeast-1).
                  Used when AWS_BEARER_TOKEN_BEDROCK is set, or with --provider bedrock.
"""
import argparse
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
from real.types import GraspTarget  # noqa: E402

URDF = REPO / "external" / "unitree_ros" / "robots" / "g1_description" / "g1_29dof_mode_15_with_dex1_1.urdf"
MODEL = "claude-opus-5-5"
BEDROCK_MODEL = "anthropic.claude-opus-5-5"
BEDROCK_REGION = "ap-northeast-1"   # a short-term Bedrock API key works only in the region that issued it
PROVIDER = "auto"                   # "anthropic", "bedrock", or "auto" (bedrock if AWS_BEARER_TOKEN_BEDROCK is set)

# Dex1-1 opens to about 9 cm between the pads (code/real/hand.py). Keep a margin for the approach.
GRIPPER_MAX_WIDTH = 0.085
# How far below the item's top the pads close. Cans lying down and bags are gripped near the top.
GRASP_DEPTH = 0.02
# Depth beyond this from the camera is not the basket.
MAX_RANGE = 1.5


# ---------------------------------------------------------------- observe
def observe(frame_path=None):
    """Return rgb [H,W,3] uint8, depth [H,W] m (0 = none), K 3x3, Thor time of the color frame."""
    if frame_path:
        d = np.load(frame_path)
        return d["rgb"], d["depth"].astype(np.float32), d["K"], float(d["t"]) if "t" in d else time.time()
    from real.camera import Camera
    return Camera().read()


# ---------------------------------------------------------------- Claude
def _use_bedrock():
    import os
    return PROVIDER == "bedrock" or (PROVIDER == "auto" and bool(os.environ.get("AWS_BEARER_TOKEN_BEDROCK")))


def _create(**kw):
    """messages.create on the Claude API (with server-side refusal fallback) or on Amazon Bedrock (Mantle)."""
    import os
    import anthropic
    if _use_bedrock():
        client = anthropic.AnthropicBedrockMantle(aws_region=os.environ.get("AWS_REGION", BEDROCK_REGION))
        return client.messages.create(model=BEDROCK_MODEL, **kw)   # Bedrock has no server-side fallbacks
    return anthropic.Anthropic().beta.messages.create(
        model=MODEL, betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)


def _ask_json(rgb, prompt, schema):
    """One image + prompt to Claude, structured JSON back."""
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    resp = _create(
        max_tokens=16000,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(jpg.tobytes()).decode()}},
            {"type": "text", "text": prompt},
        ]}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined: {resp.stop_details}")
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def read_request(rgb):
    """Item name shown on the screen in this image."""
    schema = {"type": "object", "additionalProperties": False, "required": ["screen_visible", "item"],
              "properties": {"screen_visible": {"type": "boolean"}, "item": {"type": "string"}}}
    out = _ask_json(rgb, "A display in this image shows the name of a product to pick. Report whether a display "
                         "is visible and the product name exactly as written on it (empty if none).", schema)
    if not out["screen_visible"] or not out["item"].strip():
        raise RuntimeError("no product name visible on a screen in this frame")
    return out["item"].strip()


def locate(rgb, item):
    """Pixel box [x0,y0,x1,y1] of the best instance of the item to pick, and a short SAM3 noun phrase for it."""
    h, w = rgb.shape[:2]
    schema = {"type": "object", "additionalProperties": False,
              "required": ["found", "box", "sam_prompt", "reason"],
              "properties": {"found": {"type": "boolean"},
                             "box": {"type": "array", "items": {"type": "integer"}},
                             "sam_prompt": {"type": "string"},
                             "reason": {"type": "string"}}}
    out = _ask_json(rgb, (
        f"This {w}x{h} image looks down into a basket of products. Find the product '{item}'. If several match, "
        "choose the one a gripper coming straight down can reach best: on top of the pile, least covered, "
        "away from the basket walls. Give its bounding box as absolute pixel coordinates [x0, y0, x1, y1] "
        "in this image, a 1-3 word noun phrase describing its shape and color for a segmentation model "
        "(e.g. 'green can', 'yellow bag'), and one sentence on why you chose it. found=false if absent."), schema)
    if not out["found"] or len(out["box"]) != 4:
        raise RuntimeError(f"'{item}' not found: {out['reason']}")
    x0, y0, x1, y1 = out["box"]
    box = [float(np.clip(x0, 0, w - 1)), float(np.clip(y0, 0, h - 1)),
           float(np.clip(x1, 0, w - 1)), float(np.clip(y1, 0, h - 1))]
    return box, out["sam_prompt"], out["reason"]


# ---------------------------------------------------------------- SAM3
def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def segment(rgb, box, prompt):
    """Mask of the SAM3 instance (from the text prompt) that overlaps the Claude box most; None if none does."""
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model
    import torch
    proc = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.3)
    with torch.autocast("cuda", dtype=torch.bfloat16):   # SAM3's weights run in bfloat16
        state = proc.set_text_prompt(state=proc.set_image(Image.fromarray(rgb)), prompt=prompt)
    masks = state["masks"].squeeze(1).cpu().numpy()
    boxes = state["boxes"].float().cpu().numpy()
    if len(boxes) == 0:
        return None, 0.0
    ious = [_iou(box, b) for b in boxes]
    k = int(np.argmax(ious))
    return (masks[k] if ious[k] >= 0.3 else None), float(ious[k])


# ---------------------------------------------------------------- geometry
def camera_in_ik_frame():
    """4x4 pose of the color optical frame (x right, y down, z forward) in the ik frame (waist joints at 0)."""
    import pinocchio as pin
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    T_link = data.oMf[model.getFrameId("d435_link")].homogeneous   # x forward, y left, z up
    R_link_opt = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    T_opt = np.eye(4)
    T_opt[:3, :3] = R_link_opt
    return T_link @ T_opt


def pixels_to_points(mask, depth, K):
    v, u = np.nonzero(mask & (depth > 0.1) & (depth < MAX_RANGE))
    z = depth[v, u]
    p_cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, np.ones_like(z)])
    return (camera_in_ik_frame() @ p_cam)[:3].T


def top_down_grasp(points):
    """Grasp point and closing axis from the item's upper points. Returns (position, closing_axis, width, top_z)."""
    z = points[:, 2]
    top_z = float(np.percentile(z, 95))
    # Upper layer only: what the pads touch, and less mixing with whatever lies under the item.
    top = points[z > top_z - 0.04]
    xy = top[:, :2]
    c = xy.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((xy - c).T))
    short = evecs[:, 0]                       # smallest spread: close the fingers along this
    proj = (xy - c) @ short
    width = float(np.percentile(proj, 97) - np.percentile(proj, 3))
    # Fingers close along the short axis; pick the sign with +y (left) so the wrist turns the least for the left arm.
    if short[1] < 0:
        short = -short
    pos = [float(c[0]), float(c[1]), top_z - GRASP_DEPTH]
    return pos, [float(short[0]), float(short[1]), 0.0], width, top_z


# ---------------------------------------------------------------- main
def annotate(rgb, box, mask, target, path):
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    if mask is not None:
        img[mask] = (0.5 * img[mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
    x0, y0, x1, y1 = map(int, box)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 2)
    cv2.putText(img, f"{target.item}  w={target.width * 100:.1f}cm", (x0, max(15, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--item", help="item name to pick")
    src.add_argument("--screen", action="store_true", help="read the item name off the screen first")
    ap.add_argument("--frame", help="saved frame npz (rgb, depth, K) instead of the live camera")
    ap.add_argument("--screen-frame", help="saved frame npz showing the screen (with --screen)")
    ap.add_argument("--out", default=str(REPO / "logs" / "grasp_target.json"))
    ap.add_argument("--no-sam", action="store_true", help="use the Claude box and depth only")
    ap.add_argument("--provider", choices=["auto", "anthropic", "bedrock"], default="auto",
                    help="where Claude runs (auto: Bedrock if AWS_BEARER_TOKEN_BEDROCK is set)")
    a = ap.parse_args()
    global PROVIDER
    PROVIDER = a.provider
    print(f"Claude via {'Amazon Bedrock' if _use_bedrock() else 'the Claude API'}")

    item = a.item
    if a.screen:
        if not a.screen_frame:
            input("Point the head camera at the screen, then press Enter.")
        item = read_request(observe(a.screen_frame)[0])
        print(f"screen asks for: {item}")
        if not a.frame:
            input("Point the head camera at the basket, then press Enter.")

    rgb, depth, K, t = observe(a.frame)
    notes = []
    box, sam_prompt, reason = locate(rgb, item)
    print(f"Claude box {np.round(box).astype(int).tolist()}  ({reason})")

    mask = None
    if not a.no_sam:
        mask, iou = segment(rgb, box, sam_prompt)
        notes.append(f"SAM3 '{sam_prompt}' IoU with Claude box {iou:.2f}")
    if mask is None:
        # Fall back to the inner half of the box: less basket and neighbors than the full box.
        x0, y0, x1, y1 = box
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4
        mask = np.zeros(depth.shape, bool)
        mask[int(cy - hh):int(cy + hh) + 1, int(cx - hw):int(cx + hw) + 1] = True
        notes.append("no SAM3 mask; used the inner half of the Claude box")

    pts = pixels_to_points(mask, depth, K)
    if len(pts) < 50:
        sys.exit(f"only {len(pts)} depth points on '{item}'. Depth missing there (black in the depth view)?")
    pos, closing, width, top_z = top_down_grasp(pts)
    if width > GRIPPER_MAX_WIDTH:
        notes.append(f"item is {width * 100:.1f} cm across the closing axis, wider than the gripper opening; "
                     "bags may still squeeze, rigid items will not")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    target = GraspTarget(item=item, side="left", frame="ik", position=pos, closing_axis=closing,
                         approach_axis=[0.0, 0.0, -1.0], width=width, top_z=top_z, n_points=int(len(pts)),
                         pixel_box=box, image_time=float(t), notes=notes,
                         image_path=str(out.with_suffix(".jpg")))
    annotate(rgb, box, mask, target, target.image_path)
    target.save(out)
    print(f"grasp at {np.round(pos, 3).tolist()} m (ik frame), close along {np.round(closing, 2).tolist()}, "
          f"width {width * 100:.1f} cm, {len(pts)} points")
    for n in notes:
        print("  note:", n)
    print(f"wrote {out} and {target.image_path}")


if __name__ == "__main__":
    main()
