# Jetson Thor

[English](thor.md)

![G1 のネットワークの中の Thor](../images/thor/thor_network.svg)

## 1. 入り方

| | |
|---|---|
| 有線（G1 の LAN につなぐ） | `ssh user@192.168.123.222` |
| USB-C（予備） | `ssh user@192.168.55.1` |
| ユーザー | `user`（パスワードは kobakaku に聞く。sudo は使えない） |

## 2. 使い始める

```bash
cd ~/humanoid-hack-tokyo-3-sorting && git pull
```

```bash
source .venv/bin/activate
```

- 作業はこのフォルダの中で行う。コードは GitHub から `git pull` で取る（Thor から push はできない）
- G1 につながる口の名前は `enP2p1s0`。プログラムが聞くとき（`-n`・`--iface`）はこれを渡す

## 3. 中にあるもの

```
~/humanoid-hack-tokyo-3-sorting/   この repo
  .venv/                           Python 3.12 の環境（下の表の、テレオペと VLA 以外）
  .conda-teleop/                   テレオペ（xr_teleoperate）の環境
  .conda-lerobot/                  VLA（unitree_IL_lerobot）の環境
  external/                        外のライブラリ（git に入れない）。pc2/ は PC2 用の whl（[G1](g1.ja.md#3-頭のカメラ)）
```

| 使う段 | ライブラリ | 版 |
|---|---|---|
| G1 とのやりとり | [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python)（CycloneDDS 0.10.2） | |
| 頭のカメラ（[code/real/camera.py](../../code/real/camera.py)、PC2 の teleimager から） | [pyzmq](https://github.com/zeromq/pyzmq)・[zstandard](https://github.com/indygreg/python-zstandard) | 27.3.0 / 0.26.0 |
| [1. 番号の読み取り](../steps/1-read-number.ja.md) | [easyocr](https://github.com/JaidedAI/EasyOCR) | 1.7.2 |
| [2-A. 商品の検出](../steps/2a-find-items.ja.md) | [sam3](https://github.com/facebookresearch/sam3)（重みは入っている） | `e5c4f02` |
| [2-B. 箱の検出](../steps/2b-find-boxes.ja.md) | [pupil-apriltags](https://github.com/pupil-labs/apriltags) | 1.0.4 |
| [3-A. 把持](../steps/3a-graspgenx.ja.md) | [graspgenx](https://github.com/NVlabs/GraspGenX)（重みは入っている） | `16349a5` |
| [3-A](../steps/3a-graspgenx.ja.md)・[5. 腕の動き](../steps/5-place.ja.md) | [cuRobo](https://github.com/NVlabs/curobo) | `057a96f` |
| [4. 把持の確認・ハンド](../steps/4-check.ja.md) | [Dex1-1 のハンドのサーバー](#5-dex1-1-のハンド) | |
| [0-B. テレオペ](../steps/0b-teleop.ja.md#thor-で動かす) | [xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate)（`.conda-teleop`、Python 3.10） | `7e5026e` |
| [3-B. VLA](../steps/3b-vla.ja.md#thor-で動かすunitree_il_lerobotlerobot-041) | [unitree_IL_lerobot](https://github.com/unitreerobotics/unitree_IL_lerobot)（`.conda-lerobot`、Python 3.10、LeRobot 0.4.1） | `41c2805` |
| [3-B. GR00T N1.6](../steps/3b-vla.ja.md#gr00t-n16isaac-gr00t-の-gr00t_1d6) | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)（`external/Isaac-GR00T/.venv`、Python 3.12、torch 2.10） | `9b37aa1` |
| 全部 | [torch / torchvision](https://pytorch.org/)（CUDA 13） | 2.15.0 / 0.29.2 |

- 機械：Jetson Thor（JetPack 7.1、Ubuntu 24.04、CUDA 13.0、メモリ 122 GB）
- numpy は 1.26.4 に固定している（GraspGenX と SAM3 が 1.x を要る）。上げないこと
- `activate` で `HF_HUB_OFFLINE=1` になる。SAM3 の重みは手元にあるので、ネットにつながっていなくても読み込める（11 秒）

## 4. 検証したこと（2026-12-18、G1 なし）

| 確かめたこと | やり方 | 結果 |
|---|---|---|
| G1 のメッセージ（DDS） | `unitree_sdk2_python` で G1 の `LowState` を Thor の中だけで送受信 | 20 回中 20 回届いた |
| GPU | torch で 4096² の行列の掛け算を 20 回 | 0.51 秒 |
| [1. 番号の読み取り](../steps/1-read-number.ja.md) | EasyOCR（GPU）で、暗い画面の白い「4」を読む | 「4」と読めた、22 ms |
| [2-A. 商品の検出](../steps/2a-find-items.ja.md) | sim の頭のカメラの画像に、SAM3 を言葉で指定してかける | 1 つの言葉で 0.25 秒（最初の読み込み 9.6 秒）。この sim の画像では 3 個のうち 1 個 |
| [2-B. 箱の検出](../steps/2b-find-boxes.ja.md) | 作った画像から tag36h11 の ID 1〜6 を読む | 6 個全部、33 ms |
| [3-A. 把持](../steps/3a-graspgenx.ja.md) | SAM3 のマスクと depth から作った点群に GraspGenX をかける | 掴み方の候補 40 個、0.23 秒 |
| [3-A](../steps/3a-graspgenx.ja.md)・[5. 腕の動き](../steps/5-place.ja.md) | cuRobo の IK の例（障害物あり、50 個まとめて） | 解けた。ずれ 0.000 mm、50 個中 50 個 |
| [ハンドのサーバー](#5-dex1-1-のハンド) | ハンドなしで `DEX1_DETECT_ONLY=1` で起動 | 「Motors not found」で止まる（ハンドがないときの正しい動き） |
| 通しの流れ（sim） | sim の 1 回（番号を読む → 箱を探す → SAM3 → GraspGenX（Dex1-1）→ cuRobo（G1 の右腕）→ 入れる）を、Spark と同じコードで 3 回 | 3 回とも最後まで動いた。1 回 20〜60 秒。結果は 3 回とも失敗で、Spark でも同じ 3 回が失敗（2 回は同じ理由：番号が読めない・腕の道が見つからない）。sim の流れそのものはまだ直している途中 |

**1. 番号の読み取り**

![EasyOCR](../images/thor/easyocr.png)

**2-A. 商品の検出**（色が付いたところが SAM3 が見つけたもの）

![SAM3](../images/thor/sam3.png)

**2-B. 箱の検出**

![AprilTag](../images/thor/apriltag.png)

**3-A. 把持**（灰色：商品の点群、緑：グリッパーが近づく向き、赤：指先）

![GraspGenX](../images/thor/graspgenx.png)

## 5. Dex1-1 のハンド

運営の Discord の連絡（2026-12-18）と、運営の資料「[HHT3 G1 開発コンテキスト（AI に読ませる用）](https://docs.google.com/document/d/1liNWs8Q6Jk8cvhKHODGzz10FvF4nlrQGvmGjsKPWj8U/edit)」によると：

- 借りる Dex1-1 は 2 台ともモーター ID が 7。Unitree 公式のサーバー（[dex1_1_service](https://github.com/unitreerobotics/dex1_1_service)）は ID 0 と 1 しか探さないので、そのままでは動かない（Motors not found）
- ハンドの貸出元が公開している、ID を広く探すように直したサーバーを使う：[g1-teleop-console の dex1_server](https://github.com/team-WAZA/g1-teleop-console/tree/main/scripts/teleop/dex1_server)。Thor ではビルド済み（`external/dex1/dex1_port_mapped/bin/dex1_1_gripper_server`）
- G1 1 台にハンドは片手だけ
- 左右は ID ではなく USB のポートで決まる。右が先：`DEX1_PORTS=<右>,<左>`。ハンドのない側は `-`。ないポートを書くと、サーバーは止まる
- ポートは `ls /dev/ttyUSB* /dev/ttyCH343USB* /dev/ttyACM*` で確かめる
- 動かす前に `DEX1_DETECT_ONLY=1` を付けて起動し、見つかった ID・ポート・左右を確かめる（この起動ではハンドは動かない）
- ゼロ点合わせ（`--calibration`）はしない。角度がおかしいときはスタッフに声をかける

```bash
DEX1_PORTS=/dev/ttyUSB0,- DEX1_DETECT_ONLY=1 external/dex1/dex1_port_mapped/bin/dex1_1_gripper_server -n enP2p1s0
```
