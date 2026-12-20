# 0-B. 動作確認（テレオペ）

[English](0b-teleop.md) · [0. 準備](0-setup.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | このタスクで G1 をどう動かせばよいかが分かる（腰のひねり・歩く必要があるか、どの向きから掴めるか） |
| **📥 入力** | 人が PICO で G1 を動かす |
| **📤 出力** | 立つ位置、構えと置く姿勢の関節角、VLA の最初の学習データ |
| **🛠 使うもの** | [PICO](https://www.picoxr.com/global)＋[xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) |
| **✅ 完了の目安** | かごの底と 6 個の箱に届く動かし方が決まる |

## デモの受信専用記録

[record.py](../../code/real/s0b_teleop/record.py) は関節実測値・左ハンドの状態・既存のカメラ配信を受信するだけで、テレオペを起動せず指令も送信しない。承認済みの収録時に、テレオペとは別にプロジェクトの環境で実行する。

```bash
.venv/bin/python code/real/s0b_teleop/record.py --capture pickup_pringles --seconds 20
.venv/bin/python code/real/s0b_teleop/record.py --inspect records/trajectory-EXAMPLE
```

`--inspect` には表示されたディレクトリを指定する（オフライン、SDK 不要）。Ctrl-C で収録を終了する。動作ごとにラベルを付け、空振りや滑りも残し、確認後に `clip.json` の `outcome` に結果を記入する。既定値は `unknown`。`records/` 内で非公開に保つ。30 Hz で約 65 MB/秒、1 回の上限は 120 秒。

- 連番 NPZ に頭部の実画像、位置合わせ済み深度（m）、K、両方の受信時刻を保存する。露光時刻ではない。[Astra による確認](2a-find-items.ja.md)を参照。
- `states.npz` の `q` と `dq` は `joint_ids` 12～28 の実測値（rad、rad/s、目標 100 Hz）。`joint_time` の列は Unix 秒、単調時計の秒、ロボットの tick、mode_machine。`hand` は Unix 秒、単調時計の秒、q、dq、推定トルク、モーターエラー、応答連番、累積棄却数、検証済みストリーム ID（0 は未検証）。
- `frame_time` は色と深度の受信時刻。`joint_bracket` と `hand_bracket` は各組の前後のサンプル番号で、−1 は欠損または 100 ms 以上の間隔を表す。使用前に間隔、時刻差、途絶を確認する。ハンドの検証には [PC2 パッチ](../setup/g1.ja.md)が必要。記録を実機への指令に使ったり、ハンドの時系列を逆再生したりしない。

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

## Web テレオペ（ブラウザ、PICO なし）

[s0b_teleop/web_teleop/](../../code/real/s0b_teleop/web_teleop/) はブラウザに G1 のモデルを出す。手首の矢印（ギズモ）を引っ張るか、手首の roll・pitch・yaw のスライダーとボタンで腕を動かし、グリッパーはスライダーで開け閉めする。xr_teleoperate の `G1_29_ArmIK` で腕を解き、どの関節も 1 rad/s までにする。

![Web テレオペの画面](../images/web_teleop/page.png)

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/web_teleop/web_teleop.py --port 8090 --send --iface enP2p1s0 --hand-side left
```

- `http://<Thor の IP>:8090` を開く（8080 は頭のカメラの [view_server.py](../../code/real/view_server.py) が使う）。`--send` を外すとモデルだけで動く
- **Engage** を押すまで何も送らない。Engage は今の腕の角度から始め、`rt/arm_sdk` の重みを 2 秒で 0→1 にする。**Release**・ブラウザを閉じる・Ctrl-C で 2 秒で 1→0
- Web テレオペと `goto_pose.py` は、制御開始前に `rt/lowstate` を 2 回受信し、tick が進んだことを確認する。tick が 100 ms 以上進まない、逆行する、`mode_machine` が変わる、または腕・腰の角度が不正な場合、ハンドの送信を止め、最後の目標角のまま腕の制御の重みを徐々に 0 に戻す。自動では再開しない。通信断では解除指令も届かない場合があり、非常停止の代わりにはならない。
- 右腕の矢印は触らない（Engage のときの位置を保つ）。xr_teleoperate・hand.py・下の goto_pose.py と同時に動かさない
- `--record` で記録のボタンが出る（xr_teleoperate の `EpisodeWriter` の形。画像はモデルから描いたもの）

## 姿勢を保存して戻す

[s0b_teleop/poses/](../../code/real/s0b_teleop/poses/)：`save_pose.py <名前>` が今の関節（`rt/lowstate`）と左の Dex1-1 を `saved/<名前>.json` に保存する（読むだけ）。`goto_pose.py <名前>` がその姿勢まで腕を動かして保つ。

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/save_pose.py above_basket          # 保存
# 保存済みの開始姿勢と生成済みの経路を使うオフライン確認（SDK・DDS 不要）
python code/real/s0b_teleop/poses/goto_pose.py path_init --from-pose above_basket --dry-run
```

- 重みを 2 秒で上げる間は今の姿勢のまま。そのあと関節を直線で補間して動かし（既定 0.5 rad/s、一番遠い関節で時間が決まる）、着いたら保つ
- Enter で**腕の経由点のみ**逆にたどって開始姿勢に戻り、そこで重みを 2 秒で 0 に戻す。ハンドは最後の目標値を保ち、把持操作は逆再生しない。`--no-return`、Ctrl-C、標準入力の切断時には逆走せずその場で重みを下げる。非常停止ではない。
- ハンド目標値がある経路では、制御開始前および往路・保持・復路を通じて [PC2 の検証済みフィードバック](../setup/g1.ja.md) が必要。異常時は再生を中断し、ハンドの送信を止め、腕の制御の重みを徐々に下げる。`--no-hand` では全区間でハンドに指令を送らない。空のハンドでの復路を把持状態で検証済みの経路として使わない。
- `--arms left|right|both`（既定 left）。選ばない腕と腰は始めの位置のまま。`--no-hand` でグリッパーを動かさない
- `saved/init.json` が初期姿勢：左腕を前に上げた姿勢（`left_raised_1713`）と右腕（`right_moved_1723`）を組み合わせたもの
- 過去の Regular でのテストでは重みを 0 に戻しても腕はその場に残った。`mode_machine` だけでは動作モードを確定できない。

### 初期姿勢へ（前の箱をよけて横から回り込む）

`make_path.py init` が、今の腕から初期姿勢までの道を作って `saved/path_init.json` に書く（読むだけ、何も送らない）。左手は上げながら体の真横へ出て、肩のまわりを 90 度回り込んで初期姿勢に入る。右腕は同じ時間で初期姿勢の右腕へ関節を直線で動かす。`goto_pose.py path_init` がその道を動かす（`--arms` を付けなければ道に書いた両腕）。Enter で同じ道を逆に戻ってから離す。

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/make_path.py init                          # 道を作る（腕を動かしたら作り直す）
.conda-teleop/bin/python code/real/s0b_teleop/poses/render_path.py path_init --out /tmp/path_init.mp4  # MuJoCo で動画にして見る
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py path_init                      # 動かす（約 10 秒）
```

- `--side 90`（既定）が回り込む角度、`--top 0.20`（既定）が最初に上げる高さ（骨盤から m。0.25 より上では初期姿勢に着かない）。`--side 0` で「まっすぐ上げてから前へ直線」、`--right hold` で右腕を動かさない。`--speed`（既定 0.47 rad/s）は道に書き、`goto_pose.py` が `--speed` なしのときに使う
- 左腕のみで仕分ける場合は `--right hold` で経路を生成する。新しい経路は `start_q` を保存し、プレビューと最大関節変化量に最初の区間も含める。古い経路ではこの区間が表示されない場合がある。姿勢が変わったら再生成する。実機再生は実測姿勢から始まり、再生側の `--from-pose` は `--dry-run` との併用時に限る。
- IK は手首を合わせるため、肘の角度が保存値と異なることがある。IK 誤差や描画だけでは衝突しないことを保証できない。監督下で実機を試す前に、実際の開始姿勢、両腕、ハンド、周囲との隙間を往復とも確認する。`init` への直接移動は横からの経路を通らない。
- 過去の G1 姿勢テストでは左右 14 関節とも保存値から 0.02 rad 以内に到達した。これはフィードバック統合前の結果。
