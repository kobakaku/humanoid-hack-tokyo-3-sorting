# MuJoCo：G1 と 6 個の箱

[English](simulation.md) · [リポジトリ](../README.ja.md)

ノート PC でリポジトリのルートから実行する。プレビューと到達確認には実機、カメラ、クラウド推論、API キーは不要。初回は [Unitree の URDF](../code/sim/g1.py) を取得し、SHA-256 を照合して `external/g1/` に保存する。実機用の Python 環境とは分ける。

```sh
python3.12 -m venv .venv-sim
source .venv-sim/bin/activate
python -m pip install -r code/sim/requirements.txt
python code/sim/test_benchmark.py
```

## 把持・確認・旋回・配置

```sh
mjpython code/sim/chair_pick.py --box 5 --view
python code/sim/chair_pick.py --suite
```

Linux では `mjpython` の代わりに `python` を使う。既定では記録済みの VLM の**選択結果**だけを使い、軌道は毎回計算する。椅子を向いた姿勢から頭部 RGB-D を描画し、深度から露出した小箱の細い上面を検出する。記録した選択結果は想定した 2 領域が見つかったときだけ使用する。画像は `results/chair-pick/choices.png` に保存する。画面を開かない場合も描画環境が必要。

Apple Silicon で毎回推論するには、別のシミュレーション環境に基本パッケージと以下の追加パッケージを入れる。`MODEL` にローカルの MLX 形式 Qwen3.5-0.8B-bf16 のディレクトリを指定する。重みは同梱しない。

```sh
python -m pip install mlx-vlm==0.4.4 transformers==5.27.1 torch==2.16.0 torchvision==0.29.2
HF_HUB_OFFLINE=1 mjpython code/sim/chair_pick.py --vlm "$MODEL" --suite --view
```

VLM は候補を示した画像からラベルを選び、ローカルの逆運動学と制御で接近・把持する。同じ小箱に両指が接触し、試しに 3 cm 以上持ち上げられた場合のみ、腕を共通の高い搬送姿勢に戻す。腕の目標角を保って腰を指定の向きまで回し、そのヨー角を固定して箱へ接近する。商品と腕が開口部の上で静止してから指を開く。滑り、衝突、箱内での静止、残り 19 個の位置を確認する。右腕は胴体に対して固定する。

缶の上に小箱を載せた 20 個の練習配置で、接触特性は簡略化し、把持確認にはシミュレーションの状態を使う。`--suite` は **1 回**の選択結果を共有し、箱ごとに同じ初期配置に戻す。確認するのは 6 通りの行き先であり、独立した 6 回の認識やランダムな山からの把持ではない。ビューアーには成功した軌道のみ表示する。実機には接続しない。

## 何も持たずに 6 個の箱への到達を再生する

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
