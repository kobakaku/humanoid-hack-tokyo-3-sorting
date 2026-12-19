# 0-B. 動作確認（テレオペ）

[English](0b-teleop.md) · [0. 準備](0-setup.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | このタスクで G1 をどう動かせばよいかが分かる（腰のひねり・歩く必要があるか、どの向きから掴めるか） |
| **📥 入力** | 人が PICO で G1 を動かす |
| **📤 出力** | 立つ位置、構えと置く姿勢の関節角、VLA の最初の学習データ |
| **🛠 使うもの** | [PICO](https://www.picoxr.com/global)＋[xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) |
| **✅ 完了の目安** | かごの底と 6 個の箱に届く動かし方が決まる |

## Thor で動かす

Thor の `.conda-teleop`（Python 3.10、Pinocchio 3.1 と casadi）に入っている。G1 のハンドが片手だけでも動くように、[s0b_teleop/xr_teleoperate.patch](../../code/real/s0b_teleop/xr_teleoperate.patch) を当ててある（元は左右両方のハンドの状態が届くまで待ち続ける）。

```bash
cd ~/humanoid-hack-tokyo-3-sorting/external/xr_teleoperate/teleop
export LD_LIBRARY_PATH=~/humanoid-hack-tokyo-3-sorting/.conda-teleop/lib
~/humanoid-hack-tokyo-3-sorting/.conda-teleop/bin/python teleop_hand_and_arm.py --arm G1_29 --ee dex1 --motion \
  --network-interface enP2p1s0 --display-mode pass-through --record --task-dir ~/humanoid-hack-tokyo-3-sorting/records --task-name pick_bag
```

- `--motion` は `rt/arm_sdk` を使う（Regular のまま）。xr_teleoperate の README では Regular は R1+X で、R2+A の Running mode には対応しない
- PICO のブラウザで `https://<Thor の IP>:8012/?ws=wss://<Thor の IP>:8012` を開く（[xr_teleoperate の README](https://github.com/unitreerobotics/xr_teleoperate)）。`pass-through` なら PICO は Thor にだけつながればよい
- 端末で `r` で動かし始め、`s` で記録の開始と保存、`q` で終わる。キーを読むので `ssh -t` か tmux の中で動かす
- PC2 で [teleimager](https://github.com/unitreerobotics/teleimager) が動いている必要がある。PC2 には v2.1.2 を入れた（[G1](../setup/g1.ja.md#3-頭のカメラ)）。xr_teleoperate は 2.0 の設定のキーを読むので、[xr_teleoperate.patch](../../code/real/s0b_teleop/xr_teleoperate.patch) で読み替えている。この形で頭の画像が 1 秒に 30 枚届いた（2026-12-19、ヘッドセットなし）
- G1 なしで確かめた：腕の IK が解ける（1 回 2 ms）。teleimager と同じ形で画像を送る偽のサーバーに対して、カメラの設定を受け取るところまで進む
