#!/usr/bin/env bash
# Turn a LeRobot v3.0 dataset made by unitree_IL_lerobot (robot type Unitree_G1_Dex1_Mono) into the
# LeRobot v2 + meta/modality.json layout that GR00T N1.6 fine-tuning reads. Works on a copy.
#   usage: prepare_dataset.sh <HF_LEROBOT_HOME> <repo_id> <out_root>
#   e.g.   prepare_dataset.sh ~/humanoid-hack-tokyo-3-sorting/records/lerobot team/pick_bag ~/humanoid-hack-tokyo-3-sorting/records/gr00t
# Result: <out_root>/<repo_id> (pass it to launch_finetune.py --dataset-path).
set -euo pipefail
SRC_HOME=$1; REPO_ID=$2; OUT_ROOT=$3
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
rm -rf "$OUT_ROOT/$REPO_ID"
mkdir -p "$(dirname "$OUT_ROOT/$REPO_ID")"
cp -r "$SRC_HOME/$REPO_ID" "$OUT_ROOT/$REPO_ID"
# convert_v3_to_v2.py needs lerobot and jsonlines; .conda-lerobot has both.
"$REPO/.conda-lerobot/bin/python" "$REPO/external/Isaac-GR00T/scripts/lerobot_conversion/convert_v3_to_v2.py" \
  --repo-id "$REPO_ID" --root "$OUT_ROOT"
rm -rf "$OUT_ROOT/${REPO_ID}_v3.0"
cp "$HERE/modality.json" "$OUT_ROOT/$REPO_ID/meta/modality.json"
echo "ready: $OUT_ROOT/$REPO_ID"
