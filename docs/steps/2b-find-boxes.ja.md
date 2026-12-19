# 2-B. 箱の検出

[English](2b-find-boxes.md) · [全体に戻る](../README.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | 番号ごとの箱の位置が分かる |
| **📥 入力** | 頭のカメラの RGB |
| **📤 出力** | 番号ごとの箱の位置 |
| **🛠 使うもの** | 各箱に貼った [ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) マーカー（DICT_4X4_50、75 mm、ID＝箱の番号） |
| **✅ 完了の目安** | 6 個の箱が毎回見つかる |

![見つけた箱](../images/boxes_found.png)

## マーカーの姿勢

[`code/real/s2b_find_boxes/marker_pose.py`](../../code/real/s2b_find_boxes/marker_pose.py) は、頭のカメラの光学座標系（x 右、y 下、z 前）での各マーカーの姿勢を、ID・箱の番号・再投影誤差・曖昧さとともに出します。

```bash
python code/real/camera.py --save frame.npz                                    # フレームを保存
python code/real/s2b_find_boxes/marker_pose.py --npz frame.npz --out poses.png # 保存したフレームから
python code/real/s2b_find_boxes/marker_pose.py --n 0                           # ライブ（Ctrl-C で終了）
```

コードからは `MarkerPoser().detect(rgb, K, depth)` が `real.types.MarkerPose` のリストを返します。

設定は [`code/real/config/markers.yaml`](../../code/real/config/markers.yaml) にあります。

- `family`: `DICT_4X4_50`（印刷した箱マーカー）などの OpenCV ArUco 辞書、または `tag36h11` などの AprilTag ファミリー
- `boxes`: マーカー ID → 箱の番号と黒い正方形の一辺 [m]。複数の ID が同じ箱を指してもよい。同じ ID は一度だけ
- `calibration`: キャリブレーションシートの ID とサイズ。箱の ID と重ねない
- サイズは画像からは分からず、間違えると距離が同じ倍率でずれます。深度があれば、姿勢と深度の差が `depth_tolerance` を超えたマーカーに警告を出します

曖昧さが 1 に近いと、マーカーの傾きが定まっていません（小さい・遠い・正面を向いている）。位置は使えます。

テスト: `python -m pytest code/real/s2b_find_boxes/test_marker_pose.py`（既知の姿勢で描いたマーカー）
