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
| teleimager 2.x の `{"camera": ...}` の形の設定を読む。2.1 のキー（`enable_color_zmq`・`color_zmq_port`）を 2.0 の名前に読み替え、ない手首のカメラは off にする | 元のままだと `head_camera` が見つからない。PC2 の teleimager 2.1.2 では `KeyError: 'enable_zmq'` で止まった |
| ハンドが片手だけでも、届いた側の状態を使う | 元は両方そろわないと状態を更新しない（片手だと 0 のまま） |
| `G1_IFACE` で DDS の口を決める、`--image_host` を足す | 元は口を自動で選ぶ。`--image_host` は読むのに定義がなかった |

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/unitree_IL_lerobot
export HF_LEROBOT_HOME=~/humanoid-hack-tokyo-3-sorting/records/lerobot
PY=~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/python
# 変換（下の「データを集めて Hugging Face に上げる」。--push を付けると上げる）
$PY ~/humanoid-hack-tokyo-3-sorting/code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir ~/humanoid-hack-tokyo-3-sorting/records --repo-id team/pick_bag
# 学習：ACT（Thor で 1 ステップ 0.15 秒、batch 8）
~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/lerobot-train --dataset.repo_id=team/pick_bag --policy.type=act --policy.push_to_hub=false --output_dir=<出力先>
# 学習：SmolVLA（Thor で 1 ステップ 0.45 秒、batch 8。頭のカメラを camera1 として渡し、残り 2 台は空）
~/humanoid-hack-tokyo-3-sorting/.conda-lerobot/bin/lerobot-train --dataset.repo_id=team/pick_bag --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
  --rename_map='{"observation.images.cam_high": "observation.images.camera1"}' --policy.empty_cameras=2 --steps=5000 --batch_size=8 --output_dir=<出力先>
# 実機で推論（Regular のまま rt/arm_sdk）
G1_IFACE=enP2p1s0 $PY unitree_lerobot/eval_robot/eval_g1.py --policy.path=<出力先>/checkpoints/last/pretrained_model --repo_id=team/pick_bag --root="" \
  --arm=G1_29 --ee=dex1 --motion=true --send_real_robot=true --image_host=192.168.123.164 --frequency=30
```

- 方策は Thor の GPU で推論し、PC2 は teleimager で画像を送るだけ。非同期推論はない
- G1 なしで確かめた：xr_teleoperate の記録の形で作った偽のデータ（4 本・360 コマ）を変換 → ACT を 200 ステップ学習（1 ステップ 0.15 秒）→ 録ったデータを入力に推論が 30 Hz で回る。偽のカメラのサーバーから `cam_high`（480×640）が取れる
- 実機の `eval_g1.py` は G1 がないと試せない。読んだかぎり、実機の分かれ道（`eval_policy`）は `make_robot.py` の `setup_image_client`・`process_images_and_observations` の今の引数と合っていない（tuple を dict として読む）。動かないときは下の GR00T の [run_g1.py](../../code/real/s3b_grasp_vla/gr00t/run_g1.py) の `run_robot` と同じ呼び方に直す

## データを集めて Hugging Face に上げる

1. **記録する**：[0-B](0b-teleop.ja.md#thor-で動かす) のテレオペのコマンドに、記録のオプションを足す。`--task-goal` は方策の学習に使う文：

   ```bash
   ... --record --task-dir ~/humanoid-hack-tokyo-3-sorting/records --task-name pick_bag --task-goal "pick up the bag"
   ```

   `r` のあと、`s` で 1 本の記録を始め、もう一度 `s` で保存する。1 本ずつ `records/pick_bag/episode_XXXX/`（`data.json` と `colors/*.jpg`）に入る
2. **確かめて、変換して、上げる**：[s3b_grasp_vla/dataset_to_hub.py](../../code/real/s3b_grasp_vla/dataset_to_hub.py)（`.conda-lerobot`）

   ```bash
   cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-lerobot/lib
   .conda-lerobot/bin/hf auth login                     # 最初に 1 回、書き込みのトークンで
   .conda-lerobot/bin/python code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir records --repo-id <ユーザーか組織>/pick_bag --check-only
   .conda-lerobot/bin/python code/real/s3b_grasp_vla/dataset_to_hub.py --raw-dir records --repo-id <ユーザーか組織>/pick_bag --push
   ```

- まず 1 本ずつ確かめて 1 行ずつ出す：コマ数、長さ、タスク、左のグリッパーの範囲、左腕がどれだけ動いたか。`data.json` が終わっていないもの（2 回目の `s` の前にテレオペを止めた）、`--min-frames`（既定 30、1 秒）より短いもの、値か頭の画像が欠けているものは、理由を出して外す
- 残りを unitree_IL_lerobot の変換（robot_type `Unitree_G1_Dex1_Mono`、30 fps、頭の画像は AV1 の動画）で `records/lerobot/<repo-id>` にする。毎回、通ったすべての記録からこのフォルダを作り直す。そのあと読み直して、本数とコマ数が合うか確かめる
- `--push` で **非公開** のデータセットとして上げる（公開は `--public`）。上げると Hub のファイルを置き換えるので、Hub には最後に変換したものが載る。リポジトリがすでにあるときは、公開・非公開は変えない
- `--task <名前>` で一部のタスクのフォルダだけ使う。`--tag` でデータセットのカードにタグを足す
- G1 なしで確かめた（偽の記録 5 本）：3 本が通り、保存していない 1 本と 10 コマの 1 本は理由を出して外れ、3 本が変換されて（270 コマ）読み直せた。`--push` で非公開のデータセットとして上がり、Hub から空のフォルダに読み込むと同じ 3 本・270 コマだった。まだ確かめていない：実機の G1 の記録

## GR00T N1.6（[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) の `gr00t_1d6`）

Thor の `external/Isaac-GR00T/.venv`（Python 3.12、torch 2.10）に、[公式の Thor の手順](https://github.com/NVIDIA/Isaac-GR00T/tree/gr00t_1d6#jetson-agx-thor)で入れてある。G1 は全身のデータ向けの `UNITREE_G1` ではなく、`NEW_EMBODIMENT` と [gr00t/](../../code/real/s3b_grasp_vla/gr00t/) の設定を使う（腕 14 と左右のグリッパー、頭のカメラ 1 台、16 ステップ先まで出す。腕は今の姿勢からの差、グリッパーは角度そのもの）。

```bash
cd ~/humanoid-hack-tokyo-3-sorting
G=code/real/s3b_grasp_vla/gr00t
# 1. LeRobot v3（上の変換の結果）を GR00T の形（v2 と meta/modality.json）にする
$G/prepare_dataset.sh records/lerobot team/pick_bag $PWD/records/gr00t
# 2. 学習（短い確認は Thor。本番は H100 で kobakaku が Vast に流す）
cd external/Isaac-GR00T && source .venv/bin/activate && source scripts/activate_thor.sh
python gr00t/experiment/launch_finetune.py --base-model-path nvidia/GR00T-N1.6-3B --dataset-path ../../records/gr00t/team/pick_bag \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path ../../$G/g1_dex1_config.py --num-gpus 1 --output-dir ../../records/gr00t_train \
  --max-steps 5000 --save-steps 1000 --global-batch-size 64 --dataloader-num-workers 8 --no-use-wandb
# 3. 推論のサーバー（GR00T の環境）
python gr00t/eval/run_gr00t_server.py --model-path ../../records/gr00t_train/checkpoint-5000 --embodiment-tag NEW_EMBODIMENT --port 5556
# 4. 別の端末で、G1 に送る（.conda-lerobot。Regular のまま rt/arm_sdk。Enter で始まり Ctrl-C で腕を戻す）
cd ~/humanoid-hack-tokyo-3-sorting
G1_IFACE=enP2p1s0 .conda-lerobot/bin/python $G/run_g1.py --robot --task "pick up the bag" --image-host 192.168.123.164
# G1 なしで、録ったデータを入れて方策の出力と記録を比べる
.conda-lerobot/bin/python $G/run_g1.py --dataset records/gr00t/team/pick_bag --episode 0
```

| G1 なしで確かめたこと（Thor、2026-12-19） | 結果 |
|---|---|
| 公式の例（`GR00T-N1.6-3B`、GR1 のデモ、action 8 ステップ） | 1 回の推論 0.158 秒（6.3 Hz）。8 ステップずつ使えば 30 Hz の制御に足りる |
| 偽のデータ（4 本・360 コマ）を `prepare_dataset.sh` → 学習 20 ステップ（batch 8） | 読めて学習が回る。1 ステップ約 1.1 秒、メモリは最大 49 GB（Thor は 122 GB） |
| `run_g1.py --dataset` を、その checkpoint の推論のサーバーにつなぐ | 1 回の推論 139 ms（中央値） |

- 50 本（約 3 万コマ）なら、batch 64・5,000 ステップでデータを約 10 周。H100 で約 25〜40 分の見込み（公式の H100 の値から計算。測っていない）。Thor だと半日かかる
- `run_g1.py --robot` は G1 がないと試せない
