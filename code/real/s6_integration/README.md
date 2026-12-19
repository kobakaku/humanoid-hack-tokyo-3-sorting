# s6_integration — conductor とページ

1 つのタスク（どの品物を、どの箱へ）を最初から最後まで動かし、その様子をページに出す。チームからの入力は [TASK_API.md](TASK_API.md)。

| ファイル | 中身 |
|---|---|
| `conductor.py` | タスクと箱の表、1 タスクの流れ（初期姿勢 → 計画 → つかむ → 確かめる → 運ぶ → 置く → 戻る）、Sim | Real、Init pose・Plan・Check gripper の中身 |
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

- `POST /task` で来たタスクは `waiting`。ページの **Start task** で始まる。「auto-start on new task」を ON にすると、来たときに始まる（既定は OFF）
- ページの上の **Sim | Real**（既定は Sim）で、Start task が何を動かすかを決める。動いている間は切り替えない
  - **Sim**：exec_pick `--sim --hold-pose init.json --wait-plan --cycle --sim-state logs/g1replay/sim_state.json` を流す。ロボットには何も送らない。Image で選んだ `frames/` の画像から計画する。3D の不透明な G1 は sim の関節（`sim_state.json`）に従い、品物を箱で出す（持っている間はオレンジ）。exec_pick が 1 タスクごとに作る動画（`sim video: <mp4>`、attempt のフォルダの `sim_*.mp4`）は、閉じてある履歴の行に「sim video」のリンクで出す
  - **Real**：ロボットが動く（確認のダイアログつき）。exec_pick `--wait-plan --cycle --go` を 1 本流す。初期姿勢に着くたびに頭カメラで撮る
- どちらも、初期姿勢に着くたびに `--place <箱の点>` 付きで計画し、`plan <npz>` を渡す
- Release：Real は今までどおり（初期姿勢で待っている間は来た経路を戻って weight → 0、ほかの段はその場で weight → 0）。Sim は sim の run を終える
- stage と終わりは exec_pick が出す行で決める：`stage: <init|pick|check|carry|place|return>`、`task: done <item>`（箱に置いて初期姿勢に戻った）→ `done`、`task: failed <理由>` → `failed`（箱の点がなくかごの上で放したときも）、`task: retry`（空振り）→ 同じタスクで計画し直す（3 回まで）。plan は初期姿勢で計画している間
- 計画の失敗・送らなかった計画・断られた計画が 5 回続くと `failed`
- 終わったら腕は初期姿勢で止めたまま、次のタスクを待つ（次の Start task はそこから計画する）
- 箱の表とタスクは `logs/g1replay/boxes.json`・`task.json` に残し、立ち上げ直しても戻る（実行中だったタスクは `failed`）

## ページ

- 上：Sim | Real、今のタスク（`#id 品物 → box N` と state）、Image（Sim のときだけ）、Start task、auto-start、7 段の ✅、箱の表（各箱の点と何秒前か）
- その下：Init pose・Release・Check gripper（この 3 つはどちらのモードでも実機に送る）、流れ（Camera → … → Return）、頭カメラと 3D。履歴は閉じてある（Sim の動画のリンクもここ）
- **Test**（閉じてある）：Item・Basket・Plan。手で試す用で、タスクを作らない。Sim では選んだ画像から計画だけ、Real では今までの繰り返し（ロボットが動き、Release まで計画し直す）
