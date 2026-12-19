# s6_integration — conductor とページ

1 つのタスク（どの品物を、どの箱へ）を最初から最後まで動かし、その様子をページに出す。チームからの入力は [TASK_API.md](TASK_API.md)。

| ファイル | 中身 |
|---|---|
| `conductor.py` | タスクと箱の表、1 タスクの流れ（初期姿勢 → 計画 → つかむ → 確かめる → 運ぶ → 置く → 戻る）、Sim | Real、Init pose・Release・Check gripper の中身 |
| `page.py` | ページ（:8070）の HTML と HTTP。API（`/task`・`/boxes`・`/api/*`）の入口 |
| `scene3d.py` | 3D（viser、:8071）。今の G1（Sim の間は sim の関節）と、計画した腕 |
| `plan_server.py` | 常駐の計画サーバー（127.0.0.1:8075）。`s3a_grasp_graspgenx/ik_pick.py` をモデルを載せたまま呼ぶ |
| `server.sh`・`plan_server.sh` | start / stop / restart |

- 計画は `code/real/s3a_grasp_graspgenx/`（grab.py・ik_pick.py）、動かすのは `code/real/s5_place/exec_pick.py`、初期姿勢の道は `code/real/s0b_teleop/poses/`。記録の部品 `attempt_log.py` は 3 つが共通で使うので `code/real/` にある
- データは `logs/g1replay/` に書く：attempts/・frames/・plan_out/・task.json・boxes.json・ログ（serve.log・plan_server.log）
- 全体の図：[docs/images/architecture.svg](../../../docs/images/architecture.svg)

## 立ち上げ（Thor）

```bash
cd ~/humanoid-hack-tokyo-3-sorting/code/real/s6_integration
bash server.sh restart        # :8070 と :8071。動いているものがないときだけ
bash plan_server.sh restart   # :8075。立ち上げに約 40 秒
```

## 1 タスクの流れ

- **タスクは来たらすぐ始まる。Real のときは G1 が動く。** 来る道は `POST /task`（[TASK_API.md](TASK_API.md)）と、ページの **Send**（同じ処理）。走っている間に来たタスクは `409 busy`。同じタスクをもう一度やるときは Send をもう一度押す
- ページの上の **Sim | Real** で、タスクが何を動かすかを決める。サーバーを立ち上げたときは必ず Sim（Real は残さない）。Real に切り替えるときは「これから来るタスクはすべて G1 を動かす」と確認が出る。動いている間は切り替えない
  - **Sim**：exec_pick `--sim --hold-pose init.json --wait-plan --cycle --sim-state logs/g1replay/sim_state.json` を流す。ロボットには何も送らない。Image で選んだ `frames/` の画像から計画する。3D の不透明な G1 は sim の関節（`sim_state.json`）に従い、品物を箱で出す（持っている間はオレンジ）。exec_pick が 1 タスクごとに作る動画（`sim video: <mp4>`、attempt のフォルダの `sim_*.mp4`）は、閉じてある履歴の行に「sim video」のリンクで出す
  - **Real**：ロボットが動く（確認のダイアログつき）。exec_pick `--wait-plan --cycle --go` を 1 本流す。初期姿勢に着くたびに頭カメラで撮る
- どちらも、初期姿勢に着くたびに `--place <箱の点>` 付きで計画し、`plan <npz>` を渡す
- Sim の G1 も Real と同じ道を通る：タスクの初めに、sim の腕が今ある姿勢から `make_path.py init --from-pose`（ロボットなしで同じ道を作る）で初期姿勢への道を作り、exec_pick `--sim --pre-path` に渡す。sim の腕の最初の姿勢は、会場の G1 で測った腕を下ろした姿勢（`logs/g1replay/s0b/.../saved/path_init.json` の最初の点）
- Scan boxes（`POST /api/scan_boxes`）：タスクがなく腕が初期姿勢で保持しているとき（exec_pick が動いていなければ先に初期姿勢へ）、`config/box_scan.yaml` の角度ごとに exec_pick の stdin に `scan <deg>` を送り、`scan: at <deg> (still)` を待つ。頭の画像と関節（Real は grab.py、Sim は選んだ Image）を Satwik の `s2b_find_boxes/marker_pose.py`（MarkerPoser。branch perception-base から写したもの、MarkerPose は同じフォルダの `marker_types.py`）にかけ、`real.g1_head` のカメラ姿勢で pelvis へ、`box_scan.yaml` の箱ごとのずれで箱の口へ直して箱の表に `source: scan` で書く。角度ごとに画像を取ったら `scan back`（`scan: back` まで待つ）。描いた画像は `logs/g1replay/scans/<時刻>/scan_<deg>.jpg`（ページの History から開ける）
- Stop：exec_pick の stdin に `stop`。グリッパーが閉じていればかごの上で開き、初期姿勢へ戻って保持し、`task: failed stopped (Stop)`。計画中はタスクを `failed` にするだけ（腕は初期姿勢のまま、届いた計画は送らない）
- Release：Sim でも Real と同じ合図を送る（初期姿勢で待っている間は Enter、ほかの段は Ctrl-C）。Real は来た経路を戻って weight → 0、ほかの段はその場で weight → 0。Sim の戻り方は exec_pick `--sim` が sim の状態に書き、3D が run の終わりまでそれに従う
- Init pose：Real は今までどおり（make_path → 3D にオレンジの線 → Move → goto_pose で保持 → Release で同じ道を戻る）。Sim はロボットに何も送らない：sim の腕から `make_path.py --from-pose` で道を作り、Move でその道を goto_pose と同じ速さで sim の状態に流す。Release で同じ道を戻る。作った道は `logs/g1replay/sim_path_init.json`（チームの `saved/` には残さない）
- stage と終わりは exec_pick が出す行で決める：`stage: <init|pick|check|carry|place|return>`、`task: done <item>`（箱に置いて初期姿勢に戻った）→ `done`、`task: failed <理由>` → `failed`（箱の点がなくかごの上で放したときも）、`task: retry`（空振り）→ 同じタスクで計画し直す（3 回まで）。plan は初期姿勢で計画している間
- 計画の失敗・送らなかった計画・断られた計画が 5 回続くと `failed`
- 終わったら腕は初期姿勢で止めたまま、次のタスクを待つ（次のタスクはそこから計画する）
- 始められないタスク（ロボットが別のことで動いている、Sim の画像がないなど）は、その場で `failed` にする
- 箱の表とタスクは `logs/g1replay/boxes.json`・`task.json` に残し、立ち上げ直しても戻る（走っていたタスクは `failed`、`server restarted`。ひとりでに始まることはない）

## ページ

- 上の行：Sim | Real、品物 ▾ → 箱 ▾ と ▶ Send（タスクを送る。すぐ始まる）、右に位置のある箱（マウスを載せると点と何秒前か）。Real でロボットの状態が来ないときは「Robot not connected」
- 進み具合：品物 → 箱、状態の札（経過秒・エラー）、7 段（Init・Plan・Pick・Check・Carry・Place・Return）、今の様子 1 行。Plan の段を押すと計画の細かい段（Camera → SAM3 → …）が開く。タスクが待っているか走っている間は赤い **Stop**（`POST /stop` と同じ。続きはなく、腕は初期姿勢へ戻って止まる）
- 頭カメラ（ねらう品物を青で縁取る。Sim では上に Image）と 3D（今のロボット、点群、箱（今のタスクの箱は青と柱）、品物）を横に並べる。スマホの幅では縦に積む
- 下の行：Init pose・Release（最初の姿勢＝腕を下ろした姿勢へ戻して weight 0）・Check gripper（どちらのモードでも実機に送る。Init pose・Release は Sim では sim だけ）、右に History ▸（閉じてある。Sim の動画のリンクもここ）
- Real のときはページにオレンジの枠を付ける
- かごはいつも頭カメラから（SAM3）。計画だけを見たいときは Sim でタスクを送る
