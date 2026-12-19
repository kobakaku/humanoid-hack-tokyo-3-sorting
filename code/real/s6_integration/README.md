# s6_integration — conductor とページ

1 つのタスク（どの品物を、どの箱へ）を最初から最後まで動かし、その様子をページに出す。チームからの入力は [TASK_API.md](TASK_API.md)。

| ファイル | 中身 |
|---|---|
| `conductor.py` | タスクと箱の表、1 タスクの流れ（初期姿勢 → 計画 → つかむ → 確かめる → 運ぶ → 置く → 戻る）、Init pose・Plan・Robot moves・Check gripper の中身 |
| `page.py` | ページ（:8070）の HTML と HTTP。API（`/task`・`/boxes`・`/api/*`）の入口 |
| `scene3d.py` | 3D（viser、:8071）。今の G1 と、計画した腕 |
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
- Robot moves が OFF のときの Start task は計画だけ（ロボットは動かない）。Image で `frames/` の画像を選べば、ロボットなしで計画を試せる
- Robot moves が ON：exec_pick `--wait-plan --cycle --go` を 1 本流す。初期姿勢に着くたびに撮って、`--place <箱の点>` 付きで計画し、`plan <npz>` を渡す
- stage と終わりは exec_pick が出す行で決める：`stage: <init|pick|check|carry|place|return>`、`task: done <item>`（箱に置いて初期姿勢に戻った）→ `done`、`task: failed <理由>` → `failed`（箱の点がなくかごの上で放したときも）、`task: retry`（空振り）→ 同じタスクで計画し直す（3 回まで）。plan は初期姿勢で計画している間
- 計画の失敗・送らなかった計画・断られた計画が 5 回続くと `failed`
- 終わったら腕は初期姿勢で止めたまま、次のタスクを待つ（次の Start task はそこから計画する）
- 箱の表とタスクは `logs/g1replay/boxes.json`・`task.json` に残し、立ち上げ直しても戻る（実行中だったタスクは `failed`）

## ページ

- 上：今のタスク（`#id 品物 → box N` と state）、Start task、auto-start、7 段の ✅、箱の表（各箱の点と何秒前か）
- その下は今までどおり：Item・Basket・Image・Plan・Robot moves、Init pose・Release・Check gripper、流れ（Camera → … → Return）、頭カメラと 3D、履歴
- Plan ボタンは手で試す用（タスクを作らない。`--place` は付かない）
