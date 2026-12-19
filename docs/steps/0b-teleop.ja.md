# 0-B. 動作確認（テレオペ）

[English](0b-teleop.md) · [0. 準備](0-setup.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | このタスクで G1 をどう動かせばよいかが分かる（腰のひねり・歩く必要があるか、どの向きから掴めるか） |
| **📥 入力** | 人が PICO で G1 を動かす |
| **📤 出力** | 立つ位置、構えと置く姿勢の関節角、VLA の最初の学習データ |
| **🛠 使うもの** | [PICO](https://www.picoxr.com/global)＋[xr_teleoperate](https://github.com/unitreerobotics/xr_teleoperate) |
| **✅ 完了の目安** | かごの底と 6 個の箱に届く動かし方が決まる |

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
- 右腕の矢印は触らない（Engage のときの位置を保つ）。xr_teleoperate・hand.py・下の goto_pose.py と同時に動かさない
- `--record` で記録のボタンが出る（xr_teleoperate の `EpisodeWriter` の形。画像はモデルから描いたもの）

## 姿勢を保存して戻す

[s0b_teleop/poses/](../../code/real/s0b_teleop/poses/)：`save_pose.py <名前>` が今の関節（`rt/lowstate`）と左の Dex1-1 を `saved/<名前>.json` に保存する（読むだけ）。`goto_pose.py <名前>` がその姿勢まで腕を動かして保つ。

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/save_pose.py above_basket          # 保存
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py init --arms both --dry-run   # 動く量を見るだけ
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py init --arms both --speed 0.3  # 動かす
```

- 重みを 2 秒で上げる間は今の姿勢のまま。そのあと関節を直線で補間して動かし（既定 0.5 rad/s、一番遠い関節で時間が決まる）、着いたら保つ
- Enter で、来た道を逆にたどって始めの姿勢まで戻り、そこで重みを 2 秒で 0 に戻す（`--no-return` でその場で戻す）。Ctrl-C はいつでもその場で重みを 0 に戻す
- `--arms left|right|both`（既定 left）。選ばない腕と腰は始めの位置のまま。`--no-hand` でグリッパーを動かさない
- `saved/init.json` が初期姿勢：左腕を前に上げた姿勢（`left_raised_1713`）と右腕（`right_moved_1723`）を組み合わせたもの
- Regular（mode_machine 5）では、重みを 0 に戻しても腕はその場に残った
### 初期姿勢へ（前の箱をよけて横から回り込む）

`make_path.py init` が、今の腕から初期姿勢までの道を作って `saved/path_init.json` に書く（読むだけ、何も送らない）。左手は上げながら体の真横へ出て、肩のまわりを 90 度回り込んで初期姿勢に入る。右腕は同じ時間で初期姿勢の右腕へ関節を直線で動かす。`goto_pose.py path_init` がその道を動かす（`--arms` を付けなければ道に書いた両腕）。Enter で同じ道を逆に戻ってから離す。

```bash
cd ~/humanoid-hack-tokyo-3-sorting && export LD_LIBRARY_PATH=$PWD/.conda-teleop/lib
.conda-teleop/bin/python code/real/s0b_teleop/poses/make_path.py init                          # 道を作る（腕を動かしたら作り直す）
.conda-teleop/bin/python code/real/s0b_teleop/poses/render_path.py path_init --out /tmp/path_init.mp4  # MuJoCo で動画にして見る
.conda-teleop/bin/python code/real/s0b_teleop/poses/goto_pose.py path_init                      # 動かす（約 10 秒）
```

- `--side 90`（既定）が回り込む角度、`--top 0.20`（既定）が最初に上げる高さ（骨盤から m。0.25 より上では初期姿勢に着かない）。`--side 0` で「まっすぐ上げてから前へ直線」、`--right hold` で右腕を動かさない。`--speed`（既定 0.47 rad/s）は道に書き、`goto_pose.py` が `--speed` なしのときに使う
- 各点の手の位置を左腕 7 関節の減衰付き最小二乗 IK で解く。手の位置のずれは道の上で 0.1 mm、点の間で関節が動く量は最大 0.19 rad（2026-12-19、腕を下ろした姿勢から）。ひじの角度は保存した関節と 0.1 rad ほど違うことがある
- 実機の G1 で動かした（2026-12-19）

左腕と右腕が動く。`goto_pose.py` で 14 関節とも保存した値から 0.02 rad 以内に着く
