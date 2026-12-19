# 認識ベース

[English](perception-base.md) · [ドキュメントに戻る](README.ja.md)

Thor 上の読み取り専用プロセス 1 つで、頭部カメラ・関節状態・左 Dex1-1 の状態を時刻付きの **スナップショット** にまとめ、ブラウザで見られるようにします。3 つのステップが使います: [4. 把持確認](steps/4-check.ja.md)（画像による確認）、[2-B. 箱の検出](steps/2b-find-boxes.ja.md)（マーカー）、[5. 置く](steps/5-place.ja.md)（腰の旋回、横歩き、cuRobo）。ロボットには一切指令を送りません。

状況: 実装済み、ロボットなしでテスト済み（合成画像、描画した記録、保存済みの実画像 1 枚）。G1 ではまだ動かしていません。

## 1. 動かし方

Thor の `.venv` で、PC2 の teleimager が動き、G1 の LAN がつながった状態で:

```sh
cd ~/humanoid-hack-tokyo-3-sorting && source .venv/bin/activate
python code/real/perception.py --http 8082                     # マーカーを最初から有効にするなら --markers-on
```

同じネットワークのノート PC から `http://<Thor の IP>:8082/` を開きます（8080 は `view_server.py` と Web テレオペ、8081 は `live_view.py`）。ページの内容:

- カラー画像に箱マーカー（ID、箱番号、胴体座標の位置）と左 TCP の十字・指の範囲を重ねたもの、その横に深度
- 胴体座標の上面図: TCP、足、箱
- 表: マーカー、TCP、Dex1-1 の生の値、腰と左腕の関節、時刻、フラグ
- 実行時パラメータのスイッチ（4 章）
- SAM3 パネル:「指の間に何があるか」とテキストプロンプト。`segment_server.py` が動いているとき（7 章）

`view_server.py` と同時に動かせます（どちらも teleimager を購読するだけ）。

その他のモード:

```sh
python code/real/perception.py --http 8082 --record records/perception/run1   # 画像と状態も保存
python code/real/perception.py --replay records/perception/run1 --http 8082 [--loop]   # ロボットなし、Mac でも可
python code/real/perception.py --replay frame.npz --http 8082                 # 保存画像 1 枚（rgb, depth, K[, q]）
python code/real/perception.py --param markers.enabled=true                   # パラメータ設定。NAME で取得、list で一覧
python code/real/segment_server.py                                            # 要求に応じた SAM3（7 章）
python code/real/s0c_calibration/calibrate_camera.py records/perception/calib1 --latency   # 5 章
python -m pytest code/real/                                                   # テスト、ロボットも GPU も不要
```

Mac では `--urdf` を渡し（URDF は Thor の `external/` にある）、テストには `G1_URDF` を設定します。

## 2. 前提となる事実

| 事実 | 出典 |
|---|---|
| PC2 の teleimager: カラー JPEG（ZMQ 55555）、カラーに合わせた深度（ZMQ 56001）、640x480、撮影時刻なし。`real.camera.Camera` が Thor への到着時刻を付ける | `code/real/camera.py` |
| PC2 で D435i を開けるのは 1 プログラムだけ。Thor では teleimager を何プログラムでも購読できる | ZMQ PUB/SUB |
| `d435_link` は `torso_link` の **固定** の子（xyz 0.0576, 0.0175, 0.4299 m、ピッチ 0.8308 rad）。カメラ → 胴体は定数。関節が効くのは 胴体 → TCP（左腕）、骨盤 → 胴体（腰）、骨盤 → 足（脚） | URDF @ `42af079` |
| 左 TCP: `left_dex1_base_link` から x 方向に 0.110 m | プロジェクトチャット |
| `rt/lowstate` 29 モーター（0–11 脚、12–14 腰、15–21 左腕）。`rt/dex1/left/state` の `q`、`dq`、`tau_est`、`temperature`、`reserve`、500 Hz | `check_g1.py`、ハンドサーバー |
| SAM3 `e5c4f02`: テキストプロンプト 1 つ 0.25 秒（画像エンコード込み）、読み込み 11 秒、保存した実画像で 4/21 インスタンス。`enable_inst_interactivity` で SAM 1 のボックス予測 `predict_inst` が使える | [setup/thor.ja.md](setup/thor.ja.md)、`external/sam3` |

## 3. スナップショット

`code/real/types.py` の `Snapshot`、カラーフレームごとに 1 つ。座標系: カメラ光学、`torso`（`torso_link`）、`pelvis`。

| フィールド | 意味 |
|---|---|
| `seq`、`t`、`t_arrival` | フレーム番号。フレーム時刻 = カラーの到着時刻 − `camera_latency_s` |
| `skew_s` | カラーと深度の到着時刻の差 |
| `q`、`dq`、`t_joints` | `t` に補間した 29 関節、最も近いサンプルの時刻 |
| `T_pelvis_torso`、`T_torso_tcp`、`T_pelvis_tcp`、`T_pelvis_lfoot`、`T_pelvis_rfoot` | `t` での関節角から |
| `markers_state` | `disabled`（パラメータがオフ）、`skipped`（頻度制限でこのフレームでは実行せず）、`detected`（実行した。空なら見えなかった） |
| `markers`、`T_torso_markers` | `MarkerPose` の一覧（カメラ座標）と、各マーカーの胴体座標での姿勢 |
| `tcp_px`、`tcp_roi` | 画像上の TCP。指まわりの画素の矩形、視野外なら `None` |
| `tcp_cloud`、`between_fingers`、`roi_depth_valid` | TCP 付近の深度点（TCP 座標）、そのうち指の間にある数（ハンドか ROI がなければ −1）、ROI 内で深度のある画素の割合 |
| `hand` | `t` 以前で最新の `rt/dex1/left/state` の生サンプル: `q`、`dq`、`tau_est`、`temperature`、`reserve` と、その到着時刻 `t` |
| `flags` | `stale_joints`、`stale_hand`、`stale_camera`、`no_joints`、`no_hand`、`skew`、`moving`、`hand_error` |
| `rgb`、`depth` | `frame` トピックのみ |

**スナップショットに入れないもの:**

- **カメラ → 胴体と K。** 変わらないので、`PerceptionStatic`（`K`、`T_torso_cam`、`tcp_offset`、`camera_latency_s`、`urdf`）として制御サービスから一度だけ受け取る: `Subscriber.static()`。`T_torso_cam` は URDF の値に config の `T_cam_correction` を掛けたもの（5 章で決まるまでは単位行列）
- **マスク。** 要求に応じて `segment_server.py` から（7 章）
- **把持モニターの HOLDING 判定。** モニターは別プロセスのまま

**Dex1-1 の値は生のまま、作り直さない。** スナップショットはハンドサーバーのフィールドをそのままの名前で、フレーム時刻以前で最新のサンプルから、そのサンプルの到着時刻とともに持つ。開き幅、指令値、フィルタは入れない。ハンドだけが要る利用者（把持モニター）は `rt/dex1/left/state` を 500 Hz で直接購読する。それでも生サンプルを残すのは、「この画像の瞬間のハンド」を得るにはバッファとカメラ遅延が必要で直接購読では得られないこと、画像による把持確認が指の開き幅のためにフレーム時刻の `q` を必要とすることが理由。

## 4. 受け渡し、パラメータ、時刻

**スナップショット。** `tcp://127.0.0.1:5591` の ZMQ PUB、マルチパート `[topic, json ヘッダ, バイナリ]`、pickle なし。`.venv`、`.conda-lerobot`、GR00T のどれからでも読める。トピック `snap`: ヘッダと TCP の点、数 kB。トピック `frame`: 同じものに rgb と深度（uint16 mm）。`Subscriber(pixels=False).latest()` が最新を返す。

**パラメータ。** ROS2 のパラメータと同じ考え方を、既存の通信路で: `tcp://127.0.0.1:5593` の REQ/REP 制御サービスで `list`、`get`、`set`（型とチェックあり、全部か何もしないか）、`static`。ビューアのスイッチも同じものを使う。Python から: `Control().set(markers_enabled=True)`、シェルから: `perception.py --param markers.enabled=true`。

| パラメータ | 既定値 | 意味 |
|---|---|---|
| `markers.enabled` | false（`config/perception.yaml`） | 箱マーカー検出を実行する |
| `markers.rate_hz` | 5 | 1 秒あたりの検出回数。0 = 毎フレーム |
| `tcp_cloud.enabled` | true | TCP 付近の深度点を集める |

Thor には ROS2 Jazzy が入っている（`/opt/ros/jazzy`）が、このリポジトリでは使っておらず `.venv` からも見えない。チームが ROS2 に移るなら本物の `rclpy` パラメータサーバーを後から足せる。ZMQ のサービスは追加のものが要らず、ここにあるどの Python 環境からも使える。

**時刻。** すべて到着時に Thor の `time.time()` で記録する。フレームに対応する関節は、2 秒のバッファ（500 Hz）から `到着時刻 − camera_latency_s` で補間する。`camera_latency_s` は 5 章で測るまで 0.05 秒。`moving` は腕か腰の速度が config の上限を超えたことを示し、精度が要る用途（置く、キャリブレーション）はこれが立っていないスナップショットを待つ。`--server` では `camera_server.py` のフレームに到着時刻を付け直す（PC2 の時計で送ってくるため）。

## 5. キャリブレーション確認

記録に対して `code/real/s0c_calibration/calibrate_camera.py` を実行する。ロボットは読み取りのみ、腕は人が動かす:

1. `markers.yaml` の `calibration:` にある ID のタグを左 Dex1-1 に貼り、`left_dex1_base_link` での姿勢を測って `config/perception.yaml` の `gripper_tag` に書く
2. `perception.py --record records/perception/calib1 --markers-on` の後に `--param markers.rate_hz=0`。腕を **画像内と奥行きに広く散らばる** 10 以上の姿勢で止める（近い姿勢ばかりだと、補正の回転と並進が互いに打ち消し合って決まらない）。その後、遅延のためにゆっくり往復させる
3. `calibrate_camera.py records/perception/calib1 --latency` が、静止時の位置と回転の誤差、静止フレームの半分で当てはめ残り半分で確かめた `T_cam_correction`、0〜0.2 秒の各遅延での誤差を表示する

補正と遅延を適用するかは人が決める（0-C は約 1 cm）。描画した記録でのテスト: 既知の 6 mm / 1° のカメラのずれを 3 mm / 0.3° 以内で、既知の 80 ms の遅延を正しく求める。

## 6. 画像による把持確認（SAM なし）

`between_fingers` は指の間の空間にある深度点を数える: TCP 座標の箱で、幅はハンドの `q` から求めた開き幅から余白を引いたもの（config の `between_fingers`）。指そのものの点はまだ除いていない。左手の指が頭部カメラに映る **確認姿勢** が必要（未定）。その姿勢で空・箱・缶・袋を記録し、しきい値は人が決める。把持確認ステップがこれを把持モニターと組み合わせる。

## 7. SAM3

スナップショットは SAM3 の入力になるが、その結果は含まない。`segment_server.py` は SAM3 を一度だけ読み込み、直近 30 個の `frame` を保持し、REQ/REP `tcp://127.0.0.1:5592` で答える:

| 呼び出し | 用途 | SAM3 |
|---|---|---|
| `Segmenter().tcp()` | 指の間に何があるか: ボックス = スナップショットの `tcp_roi` | ボックス付き `predict_inst`、1 物体、テキストなし |
| `Segmenter().box(seq, xyxy)` | 任意の画素の矩形 | 同上 |
| `Segmenter().text(seq, prompts, roi)` | 領域内の物品（SAM3 の前に切り出す） | `set_image` を 1 回、プロンプトごとに `set_text_prompt` |

答えは `ObjectMask` の一覧: マスク、スコア、外接矩形、マスクの深度点を胴体座標にしたもの（静的な `T_torso_cam` を使う）。そのフレームの `T_pelvis_torso` は `Segmenter.last` に入る。マスクをスナップショットに入れないのは、スナップショットはカメラの速さで来るのに対し、SAM3 は GR00T と共有する GPU で約 0.3 秒かかるため。

`segment_server.py --bench --frame f.npz` で読み込み、エンコード、テキストプロンプトごと、ボックスプロンプトの時間を測る。SAM3 の代わりの部品でテスト済み。**SAM3 の呼び出しそのものはまだ動かしていない**: Thor での最初の実行で確かめる。

## 8. 進み具合

| # | マイルストーン | 状況 |
|---|---|---|
| 1 | `kinematics.py`: numpy での URDF 順運動学 | 完了。ランダムな関節角 50 組で MuJoCo と一致（< 1e-6 m、< 0.01°）、実画像とともに保存されたカメラ姿勢とも一致 |
| 2 | スナップショット作成、バッファ、送信形式、パラメータ、制御サービス | 完了、pytest |
| 3 | `perception.py` の実機動作、`--record`、`--replay` | Mac でビューアとともに再生を確認。**実機: G1 での初回実行** |
| 4 | キャリブレーション | スクリプト完成、描画した記録でテスト済み。**グリッパーへのタグ貼り付けが必要** |
| 5 | ビューア | 完了、再生で確認 |
| 6 | 画像による把持の指標 | 完了。**確認姿勢と記録が必要** |
| 7 | `segment_server.py` | 代わりの部品で完了。**Thor で SAM3 の呼び出しと `--bench`** |
| 8 | 腰の旋回後と横歩き後の箱の姿勢 | フィールドはある（`T_torso_markers`、`T_pelvis_torso`、足）。**ロボットでメジャーと比べる** |

## 9. ファイル

`code/real/`: `perception.py`、`perception_view.py`、`kinematics.py`、`segment_server.py`、`config/perception.yaml`、型は `types.py`、テストは `test_*.py`。`code/real/s0c_calibration/calibrate_camera.py`。記録は `records/perception/`（git の対象外）。マーカー検出は `s2b_find_boxes/marker_pose.py`。2 つのステップが使うようになったので `code/real/markers.py` に移すべき。

## 10. 人が決めること

- キャリブレーションと把持確認の合格基準
- 左手の指が見える確認姿勢
- GR00T の実行中に SAM3 を動かしてよいか
- `marker_pose.py` を `code/real/markers.py` に移すか
