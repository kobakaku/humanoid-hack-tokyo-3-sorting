# 0-C. キャリブレーション

[English](0c-calibration.md) · [0. 準備](0-setup.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | カメラで見つけた商品の位置へ、手を正しく動かせる |
| **📥 入力** | 頭のカメラの画像、腕の関節角 |
| **📤 出力** | カメラの取り付けの値、グリッパーの開閉の値 |
| **🛠 使うもの** | URDF の値、[cuRobo](https://github.com/NVlabs/curobo)。ずれていたときだけ [AprilTag](https://april.robotics.umich.edu/software/apriltag) |
| **✅ 完了の目安** | 指先を商品の 5 cm 上へ動かして、ずれが 1 cm くらいの内（3 か所） |
