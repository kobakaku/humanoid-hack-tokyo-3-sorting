# 3-B. VLA による把持

[English](3b-vla.md) · [全体に戻る](../README.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | 形の決まらない袋も、テレオペから学んで掴める |
| **📥 入力** | 頭のカメラの画像と腕の状態 |
| **📤 出力** | 右腕とグリッパーの動き |
| **🛠 使うもの** | [PICO](https://www.picoxr.com/global)＋[xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate)（データ集め）、[LeRobot](https://github.com/huggingface/lerobot)、[GR00T](https://github.com/NVIDIA/Isaac-GR00T)（予備は [pi0.5](https://github.com/Physical-Intelligence/openpi)） |
| **✅ 完了の目安** | 集める → 学習 → Thor で動かす、を本番中に回せる |

## Thor で動かす（[unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot)、LeRobot 0.4.1）

Thor の `.conda-lerobot`（Python 3.10、torch 2.14.1 CUDA 13、Pinocchio 3.1）に入っている。[s3b_grasp_vla/unitree_IL_lerobot.patch](../../code/real/s3b_grasp_vla/unitree_IL_lerobot.patch) を当ててある：

| 直したこと | 理由 |
|---|---|
| robot_type `Unitree_G1_Dex1_Mono`（頭のカメラ 1 台、`cam_high`） | 元の `Unitree_G1_Dex1` は頭のカメラを左右 2 つ（ステレオ）として半分に切る。D435i は 1 台 |
| 推論で、ステレオでない頭の画像をそのまま `cam_high` に入れる | 同上 |
| teleimager 2.x の `{"camera": ...}` の形の設定を読む | 元のままだと `head_camera` が見つからない |
| ハンドが片手だけでも、届いた側の状態を使う | 元は両方そろわないと状態を更新しない（片手だと 0 のまま） |
| `G1_IFACE` で DDS の口を決める、`--image_host` を足す | 元は口を自動で選ぶ。`--image_host` は読むのに定義がなかった |

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/unitree_IL_lerobot
export HF_LEROBOT_HOME=~/humanoid-hack-tokyo-3-sorting/records/lerobot
PY=~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/python
# 変換（--raw-dir はタスクのフォルダの 1 つ上）
$PY unitree_lerobot/utils/convert_unitree_json_to_lerobot.py --raw-dir ~/humanoid-hack-tokyo-3-sorting/records --repo-id team/pick_bag --robot-type Unitree_G1_Dex1_Mono
# 学習（Thor でもできる。長い学習は Vast）
~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/lerobot-train --dataset.repo_id=team/pick_bag --policy.type=act --policy.push_to_hub=false --output_dir=<出力先>
# 実機で推論（Regular のまま rt/arm_sdk）
G1_IFACE=enP2p1s0 $PY unitree_lerobot/eval_robot/eval_g1.py --policy.path=<出力先>/checkpoints/last/pretrained_model --repo_id=team/pick_bag --root="" \
  --arm=G1_29 --ee=dex1 --motion=true --send_real_robot=true --image_host=192.168.123.164 --frequency=30
```

- 方策は Thor の GPU で推論し、PC2 は teleimager で画像を送るだけ。非同期推論はない
- G1 なしで確かめた：xr_teleoperate の記録の形で作った偽のデータ（4 本・360 コマ）を変換 → ACT を 200 ステップ学習（1 ステップ 0.15 秒）→ 録ったデータを入力に推論が 30 Hz で回る。偽のカメラのサーバーから `cam_high`（480×640）が取れる
- 実機の `eval_g1.py` は G1 がないと試せない
