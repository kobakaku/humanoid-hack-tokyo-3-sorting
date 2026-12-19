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
python code/sim/chair_pick.py --seed 4 --suite
python code/sim/chair_pick.py --staged --suite
```

Linux では `mjpython` の代わりに `python` を使う。`--box` は**紙に印刷された番号**を指す。G1 から見て左から手前は `? 3 1`、奥は `? 4 5`。見えない 2 か所の番号は推測せず、`--box 2` と `--box 6` は受け付けない。`--slot 1`〜`--slot 6` とビューアーの数字キーは手前左から順に**物理的な位置**を選ぶ。例えば 5 番の箱はスロット 6。対応は設定ファイルに記述し、OCR は使わない。

既定では椅子を向いた姿勢から始め、缶 6 個、小箱 6 個、袋の剛体モデル 8 個を重力で落ち着かせる。かごの片側には缶を集め、1 個は別の缶の上に落とし、反対側では袋が重なるようにする。シードで位置や角度を変えるが、任意の積み方を網羅するものではない。頭部 RGB-D から赤い缶のふたと露出した小箱の細い上面を検出する。`--vlm` を省略すると把持点が最も高い候補を選ぶ。缶は複数の把持角度と深さを試し、対象や干渉しない接近経路がない場合は停止する。シード 4 の候補画像は `results/chair-pick/mixed-4/choices.png`。画面を開かない場合も描画環境が必要。

`--staged` は缶の上に小箱を載せた回帰テスト用。`--vlm` を省略すると、想定した 2 領域が見つかった場合だけ記録済みの選択結果を使い、軌道は毎回計算する。

Apple Silicon で毎回推論するには、別のシミュレーション環境に基本パッケージと以下の追加パッケージを入れる。`MODEL` にローカルの MLX 形式 Qwen3.5-0.8B-bf16 のディレクトリを指定する。重みは同梱しない。

```sh
python -m pip install mlx-vlm==0.4.4 transformers==5.27.1 torch==2.16.0 torchvision==0.29.2
HF_HUB_OFFLINE=1 mjpython code/sim/chair_pick.py --vlm "$MODEL" --suite --view
```

`--vlm` を指定するとモデルが候補画像から記号を選び、ローカルの逆運動学と制御で接近・把持する。同じ商品に両指が接触し、試しに 3 cm 以上持ち上げられた場合のみ、腕を共通の高い搬送姿勢に戻す。腕の目標角を保って腰を指定の向きまで回し、そのヨー角を固定して箱へ接近する。商品と腕が開口部の上で静止してから指を開く。滑り、衝突、箱内での静止、残り 19 個の位置を確認する。右腕は胴体に対して固定する。

`--suite` は **1 回**の選択結果を共有し、6 か所それぞれで同じ初期配置に戻す。停止理由を表示し、1 件でも失敗すると終了コードは 0 以外になる。缶は着地後に転がるため静止を待つ時間を長くする。接触特性は簡略化し、把持確認にはシミュレーションの状態を使う。ビューアーには成功した軌道のみ表示する。実機には接続しない。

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

経路計画と物理シミュレーションが終わると画面が開く。**1〜6** で成功したスロットを選び、**E** で最終姿勢、**R** で再スタート、**スペース** で一時停止する。青いグリッパーが緑の箱に向かう様子を 2 倍速で再生する。各試行では何も持たずに腰を回し、腰のヨー角の目標値を固定してから左腕を動かす。右腕は胴体に対して固定する。

目標点は箱の縁の 7 cm 上で、箱の中心から G1 側へ 5 cm（右奥は 6 cm）、機体の中心線側へ最大 1.5 cm ずらす。鉛直と 30°、50°、60° の傾きを試す。簡略形状で経路をサンプリングして確認した後、MuJoCo のアクチュエーターを動かし、接触と最終位置（許容誤差 1 cm）を確認する。失敗はこの探索で経路が見つからなかったことを示す。成功しても商品の保持・配置、実機の干渉回避やバランスは保証しない。再生データを実機に送らないこと。

## 配置を確認する

```sh
mjpython code/sim/venue.py --layout chair-boxes --centered --view
python code/sim/venue.py --layout chair-boxes --centered
```

シーンのビューアーでは **H** で頭部カメラと自由視点を切り替え、**Y** でかごとケースの間を旋回する。`--view` なしでは XML、JSON、画像を `results/venue/` に保存する。描画せずに XML とアセットを出力するには `--export-only` を使う。椅子のあるシーンの初期キーフレームは `inspect`。

- `chair-boxes` では箱の印刷寸法 246 × 166 × 162 mm をもとに、幅 16.6 cm、奥行き 24.6 cm、本体の高さ 16.2 cm とした。立てたフラップは推定 8.3 cm で、`--folded` では省く。[各位置の中心とロボットの位置](../code/sim/config/layout-estimate.json)、壁厚は推定値。紙の番号は各列の外向きに貼り、椅子のない既存配置では AprilTag を維持する。
- 到達確認の既定値はケースを正面に置く配置。ずらした配置との比較には `python code/sim/chair_reach.py --offset` を実行するか、ビューアーの `--centered` を外す。レベル 1 用に箱を置かない場合は `--layout chair` を使う。
- `python code/sim/benchmark.py --box 5` は別の 6 箱ベンチマークのプレビュー。オプションの Dream ポリシーには追加パッケージと有料の認証情報が必要だが、上記コマンドからは呼び出さない。
