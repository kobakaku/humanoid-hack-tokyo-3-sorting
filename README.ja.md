<div align="center">

# 🤖📦 humanoid-hack-tokyo-3-sorting

**表示の番号を読み、バラ積みのかごから商品を掴み、その番号の箱へ入れる。これを Unitree G1 が自分で繰り返す。**

[![Event](https://img.shields.io/badge/Humanoid%20Hack%20Tokyo%203-2026--12--19%E2%80%9320-1f6feb)](docs/event/README.ja.md)
[![Task](https://img.shields.io/badge/Task%202-Sorting%20by%20display-e36209)](docs/event/README.ja.md)
[![Robot](https://img.shields.io/badge/Robot-Unitree%20G1%20%2B%20Dex1--1-2da44e)](docs/steps/0a-connect.ja.md)
[![Compute](https://img.shields.io/badge/Compute-Jetson%20Thor-76b900)](docs/README.ja.md)

[English](README.md) · [ドキュメント](docs/README.ja.md) · [MuJoCo シミュレーションを実行](docs/simulation.ja.md) · [担当](docs/team.ja.md)

<img src="docs/images/grasp_pair.png" width="720" alt="sim で掴む">

</div>

## ✨ できること

1. 🔢 頭のカメラで、表示の番号を**読む**
2. 👀 かごの中の商品と、6 個の番号の箱を**見つける**
3. ✋ 商品を 1 個**掴む**（缶・ポテチの袋・キャラメルの箱）
4. ✅ 本当に持てているかを**確かめる**
5. 📦 その番号の箱へ**入れる**。これを繰り返す

## 🧭 仕組み

![states](docs/images/states.svg)

| 段 | 使うもの |
|---|---|
| [1. 番号の読み取り](docs/steps/1-read-number.ja.md) | [EasyOCR](https://github.com/JaidedAI/EasyOCR) |
| [2-A. 商品の検出](docs/steps/2a-find-items.ja.md) | [SAM3](https://github.com/facebookresearch/sam3) + depth |
| [2-B. 箱の検出](docs/steps/2b-find-boxes.ja.md) | [AprilTag](https://april.robotics.umich.edu/software/apriltag) |
| [3-A. 把持](docs/steps/3a-graspgenx.ja.md) | [GraspGenX](https://github.com/NVlabs/GraspGenX) + [cuRobo](https://github.com/NVlabs/curobo) |
| [3-B. 把持（選択肢）](docs/steps/3b-vla.ja.md) | VLA。学習データは [PICO](https://www.picoxr.com/global) のテレオペで集める |
| [4. 把持の確認](docs/steps/4-check.ja.md) | Dex1-1 の指の位置 |
| [5. 箱への配置](docs/steps/5-place.ja.md) | [cuRobo](https://github.com/NVlabs/curobo) |
| [6. 統合](docs/steps/6-integration.ja.md) | 状態遷移と、失敗からのやり直し |

## 🗂️ 構成

```
code/sim/    オフラインの MuJoCo シーンと左手の到達確認
code/real/   G1 で動かす本番のコード。段ごとに 1 つのフォルダ
  s0a_connect/  s0b_teleop/  s0c_calibration/
  s1_read_number/  s2a_find_items/  s2b_find_boxes/
  s3a_grasp_graspgenx/  s3b_grasp_vla/
  s4_check/  s5_place/  s6_integration/
docs/
  README.ja.md  全体像：状態遷移・段・機械
  steps/        段ごとのページ（code/real/ と同じ番号）
  event/        ハッカソンの決まり：お題・レベル・日程
  team.ja.md    当日の担当
```

## 👥 チーム Pickers

[@kobakaku](https://github.com/kobakaku) · [@SatArw](https://github.com/SatArw) · [@Sourish0911](https://github.com/Sourish0911) · [@toba007](https://github.com/toba007) · [@ash-ishh](https://github.com/ash-ishh)
