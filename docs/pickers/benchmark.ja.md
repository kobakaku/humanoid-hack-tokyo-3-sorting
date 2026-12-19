# 左手仕分けベンチマーク

[English](benchmark.md) · [ローカル環境](measurements.ja.md) · [SAM3 基準テスト](testing.ja.md)

毎回、商品20個を混ぜたかごから開始し、左手の Dex1-1 で指定番号の箱に **1個** 移す。標準は任意の商品。`--item can`、`chips`、`caramel` で商品種別も指定できる。番号は指示文で与えるため画面認識は評価しない。`--box 1`～`--box 6` は配置データの中心座標順の [AprilTag 36h11 の ID](../print/README.ja.md)。各箱のロボット側の壁に、縁から6 cm下を中心に一辺80 mm、白い余白10 mmのタグを1枚貼る。数字や底面ラベルはない。`tags.png` は確認用の外部視点で、制御には使わない。`head.png` と比較して視認性を確認する。スクリプトは既知の箱座標を使い、Dream には指示文で対象 ID を渡すが、検出座標は渡さない。

## オフラインテスト

手元のリポジトリのルートで仮想環境を有効にして実行する。初回は Unitree URDF を取得しハッシュを確認する。実機、カメラ、クラウドモデルは不要。

```sh
python code/sim/test_benchmark.py
python code/sim/benchmark.py --box 5 --item can --seed 4
mjpython code/sim/benchmark.py --box 5 --item can --seed 4 --policy scripted --view
python code/sim/benchmark.py --policy scripted --suite any
python code/sim/benchmark.py --policy scripted --suite products
```

Linux では `mjpython` を `python` に置き換える。`--view` は採点後に動作を再生する。`scripted` は正解座標を参照して対象のうち最も高い商品を狙う診断で、認識の評価ではない。シード1～6に箱1、4、2、5、3、6を割り当てる。`any` は6試行、`products` は各配置で3種類を試す18試行。開発用で独立した検証ではない。各回リセットするため連続でかごを空にする動作は含まない。

`results/benchmark/<run>/` の `result.json`、`head.png`、`wide.png`、`final.png` を確認する。両指で3 cmを超えて持ち上げ、離した後1秒待ち、指定箱の縁より下に対象1個の中心があり、並進速度が3 cm/s未満なら配置と判定する。残りはかご上にあること。ロボットと固定物の接触は失敗。シミュレーション用の診断で、大会の判定や実機の安全確認ではない。

G1 左腕の関節座標と制限を使うが、リンク形状と指は近似、胴体と右腕は固定。自己衝突は検査しない。`--center`、`--gap`、`--height` は仮の骨盤位置（cm）、`--pitch` は腰の角度（度）。頭部カメラに箱が入らない場合がある。`--camera wide` は Dream 用の外部視点診断で、G1 の成績と分ける。

## Dream-1 Beta（任意、有料）

手元の別環境にインストールし、`DREAM_API_KEY` を非公開で設定する。鍵を Git に含めない。`--policy dream` 指定時のみ、仮想 RGB、指示文、仮想手先状態を Dream Labs に送る。手首カメラは黒画像。独自 IK で左手先予測のみを使う。1リクエストで最大1秒間の動作を実行するため、1回だけでは動作全体を評価できない。`--calls` は費用を確認して増やす（最大40）。一括テストは課金リクエスト不可。

```sh
python -m pip install -r code/sim/requirements-dream.txt
python code/sim/benchmark.py --policy dream --item can --box 5 --seed 4 --camera wide --calls 1
```

## 画像と正解マスク

`--policy` なしの `--suite any` で腕を動かさず6場面を出力する。`head.npz` は仮想 RGB、深度（m）、K。`head-gt.npz` は採点専用の可視物体マスクで Dream には渡さない。旧画像は回帰確認用に残す。実機の D435i は別に評価し、配置の違い、隠れ、商品の減ったかご、空のかごを含める。テクスチャに使った商品写真は独立評価に含めない。
