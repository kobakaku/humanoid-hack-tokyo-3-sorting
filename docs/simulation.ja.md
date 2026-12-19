# MuJoCo：G1 と 6 個の箱

[English](simulation.md) · [リポジトリ](../README.ja.md)

ノート PC でリポジトリのルートから実行する。プレビューと到達確認には実機、カメラ、クラウド推論、API キーは不要。初回は [Unitree の URDF](../code/sim/g1.py) を取得し、SHA-256 を照合して `external/g1/` に保存する。実機用の Python 環境とは分ける。

```sh
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r code/sim/requirements.txt
python code/sim/test_benchmark.py
```

## 6 個の箱への到達を再生する

`--view` を使うときは macOS では `mjpython`、Linux では `python` で実行する。`--view` なしの到達確認では画面は不要で、箱ごとの結果を表示する。

```sh
mjpython code/sim/chair_reach.py --view
```

macOS で uv 管理の Python を使用し、`Library not loaded: @rpath/libpython3.12.dylib` が出た場合は、シミュレーション環境を有効にした状態で次を一度実行し、`mjpython` を再実行する。

```sh
lib="$(python -c 'import sys; print(sys.base_prefix)')/lib/libpython3.12.dylib"
test -f "$lib" && ln -s "$lib" "$VIRTUAL_ENV/"
```

経路計画と物理シミュレーションが終わると画面が開く。**1〜6** で成功した箱を選び、**E** で最終姿勢、**R** で再スタート、**スペース** で一時停止する。青いグリッパーが緑の箱に向かう様子を 2 倍速で再生する。各試行では何も持たずに腰を回し、腰のヨー角の目標値を固定してから左腕を動かす。右腕は胴体に対して固定する。

目標点は箱の縁の 7 cm 上で、箱の中心から G1 側へ 5 cm、機体の中心線側へ最大 4 cm ずらす。鉛直と 30°、50° の傾きを試す。簡略形状で経路をサンプリングして確認した後、MuJoCo のアクチュエーターを動かし、接触と最終位置（許容誤差 1 cm）を確認する。失敗はこの探索で経路が見つからなかったことを示す。成功しても商品の保持・配置、実機の干渉回避やバランスは保証しない。再生データを実機に送らないこと。

## 配置を確認する

```sh
mjpython code/sim/venue.py --layout chair-boxes --centered --view
python code/sim/venue.py --layout chair-boxes --centered
```

シーンのビューアーでは **H** で頭部カメラと自由視点を切り替え、**Y** でかごとケースの間を旋回する。`--view` なしでは XML、JSON、画像を `results/venue/` に保存する。描画せずに XML とアセットを出力するには `--export-only` を使う。椅子のあるシーンの初期キーフレームは `inspect`。

- G1 の左側のかごには商品が 20 個入っている。G1 から見て手前左から 1〜3、奥左から 4〜6。[配置寸法と番号](../code/sim/config/layout-estimate.json)は暫定値。
- 到達確認の既定値はケースを正面に置く配置。ずらした配置との比較には `python code/sim/chair_reach.py --offset` を実行するか、ビューアーの `--centered` を外す。レベル 1 用に箱を置かない場合は `--layout chair` を使う。
- `python code/sim/benchmark.py --box 5` は別の 6 箱ベンチマークのプレビュー。オプションの Dream ポリシーには追加パッケージと有料の認証情報が必要だが、上記コマンドからは呼び出さない。
