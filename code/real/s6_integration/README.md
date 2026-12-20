# s6_integration — conductor とページ

1 つのタスク（どの品物を、どの箱へ）を最初から最後まで動かし、その様子をページに出す。チームからの入力は [TASK_API.md](TASK_API.md)。

| ファイル | 中身 |
|---|---|
| `conductor.py` | タスクと箱の表、1 タスクの流れ（かごへ寄る → 計画 → 初期姿勢 → つかむ → 確かめる → 運ぶ → 置く → 戻る）、Sim | Real、Init pose・Release・Check gripper の中身 |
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
- タスクの最初の段は Approach（かごへ寄る）：`code/real/s0a_connect/approach_basket.py` を子プロセスで流し、出た行をページの段の下に出す
  - Real：まず dry run（何も送らない）。かごのマーカー（ID 1）が x 0.62 m 以内で横 15 cm 以内、または目標（x 0.55、y 0）からのずれが 8 cm 未満なら歩かない（approach_basket の `good_enough`。歩いている途中の「着いた」も同じ）。x 0.62 m 以内で横 15 cm を超えたら止まって `failed`（近くで横には歩かない）。向き：歩く前と最後に、かごの向き（ID 2→ID 1 の線、片方だけならマーカーの面、3 frame の中央値）が 5° を超えてずれていれば、その場で回してそろえる（1 回 30° まで、ばらつき 4° を超えたら回さない、2 回まで）。歩く間は IMU の yaw を歩き出す前の値に保ち（0.3 rad/s まで）、各 round の後に 2° を超えてずれていたら、その場で戻す。各 round に IMU の yaw とかごの向きを出す。箱の表は、回った分も回して直す。一歩は最低 0.10 m（ずれそのものより大きくはしない）：10 cm 未満の一歩はほとんど進まない（#56・#59）。外なら `--go --page-task <タスク番号>` で歩く（`--page-task` は、このタスクを「ページが動いている」と数えないため）。マーカーが見えない・信頼できる範囲の外・歩きが断られた（FSM が 501 でない、ほかの送り手）ときも、タスクは止めない：approach_basket が歩き終わって（StopMove を送って）終わってから、その場で計画へ進む（段は黄色で理由と「continuing to plan」）。止めるのは Stop だけ。歩いた後に届く範囲の少し外（x 0.70 m・横 15 cm まで）で止まったときは、失敗にせず計画へ進み、届くかは計画が決める（計画が失敗すれば腕は動かない）。タスク #56 では 6 回歩いて x 0.62 m で止まった（近くの小さい一歩はほとんど進まない）
  - 前のタスクの後や Init pose で、ページが腕を初期姿勢で持っているときは、Approach を飛ばす（approach_basket はほかの送り手がいると断るため。ロボットはそのタスクのときの場所に立っている）。寄り直すときは Release してから Send
  - 歩いたら、箱の表の点をすべて、歩いた分だけ逆にずらす（`source` に `+ walk`）。歩いた分は、最初と最後に見たマーカーの差（測った値）に、最後に見た後の歩き（指令の値）を足したもの。回った分は入らないので、残ったずれは置く前の確認（8 cm まで合わせる、それより大きければ Scan からやり直す）で直す
  - Stop：approach_basket に SIGINT（Ctrl-C と同じ。歩きを止めて腕を返す）
  - Sim：dry run の行を出すだけで、歩かない（結果にかかわらず次へ）
- どちらも、タスクの最初の計画は腕を動かす前に立てる：今の姿勢（腕を下ろしたまま）で頭カメラの画像を撮り（Sim は選んだ Image）、開始姿勢を初期姿勢（`--start-pose init.json`）にして `--place <箱の点>` 付きで計画する。計画ができてから初期姿勢へ動き、着いたらその `plan <npz>` をすぐ渡す。計画が 5 回続けて失敗したら、腕は動かさずにタスクを `failed`。計画の成功は、ik_pick が 0 で終わったことではなく、`ikplan_*.npz` ができたことで決める（plan_server 経由の ik_pick は、計画できなくても 0 で終わる。理由は attempt の meta.json）。計画中の Stop も腕は動かさずに `failed`（できた計画は送らない）。前のタスクのあと初期姿勢で保持しているときと、空振りのあとは、これまでどおり初期姿勢で撮って計画する
- 撮る姿勢が違っても計画は同じ：腕を下ろしたときと初期姿勢で、頭カメラの画像に腕は入らない。初期姿勢へ動く間の腰の変わりは 0.022 rad まで（会場の Real タスク #42〜#48 の記録。exec_pick の腰の確認は 0.05 rad）
- Sim の G1 も Real と同じ道を通る：タスクの初めに、sim の腕が今ある姿勢から `make_path.py init --from-pose`（ロボットなしで同じ道を作る）で初期姿勢への道を作り、exec_pick `--sim --pre-path` に渡す。sim の腕の最初の姿勢は、会場の G1 で測った腕を下ろした姿勢（`logs/g1replay/s0b/.../saved/path_init.json` の最初の点）
- Scan boxes（`POST /api/scan_boxes`）：タスクがなく腕が初期姿勢で保持しているとき（exec_pick が動いていなければ先に初期姿勢へ）、`config/box_scan.yaml` の角度ごとに exec_pick の stdin に `scan <deg>` を送り、`scan: at <deg> (still)` を待つ。頭の画像と関節（Real は grab.py、Sim は選んだ Image）を Satwik の `s2b_find_boxes/marker_pose.py`（MarkerPoser。branch perception-base から写したもの、MarkerPose は同じフォルダの `marker_types.py`）にかけ、`real.g1_head` のカメラ姿勢で pelvis へ、`box_scan.yaml` の箱ごとのずれで箱の口へ直して箱の表に `source: scan` で書く。角度ごとに画像を取ったら `scan back`（`scan: back` まで待つ）。描いた画像は `logs/g1replay/scans/<時刻>/scan_<deg>.jpg`（ページの History から開ける）
- 歩いて運ぶ（`config/carry_walk.yaml` の `enabled: true`）：持ち上げの確認のあと、品物をかごの縁より上に出し、0.10 m 下がって右へ 90° 回り、そこで保持する（置くのはしない）。`task: carried` でタスクは完了。Release で歩いて戻り、かごの上で開いて初期姿勢へ。`--place` は渡さない。詳しくは [6. 統合](../../../docs/steps/6-integration.ja.md#歩いて運ぶ)
- 置く前の確認：exec_pick が箱の上で止まり `place check frame: <npz|sim|none>` と言うと、その画像（関節つき）でタスクの箱のマーカーを見て、箱の口と計画の置き場所の差を stdin に返す（`place ok`／`place offset dx dy`（pelvis、m）／`place unknown`。3 s 来なければ計画どおり）。3 cm まで計画どおり、8 cm まで置き場所を箱に合わせる、それより大きいと exec_pick が `task: retry box moved`（かごの上で放して初期姿勢へ）。そのときは初期姿勢で Scan boxes をしてから計画し直す（1 タスクで 2 回まで）。測った箱は表に `source: place check`。描いた画像は attempt の `place_markers.jpg`。Sim は画像の上の「Box moved dx, dy cm」で箱が動いたことにして試す
- ライブ画像のマーカー：ページがライブ画像を出している間、約 2 Hz（1 枚 30 ms）でマーカーを探して描き、3D に今見えている箱を小さな水色の四角で出す。3D の箱の表は測ってからの時間で色を変える（1 分まで緑、10 分まで黄、それより古いと灰）
- タスクの動画：タスクの間（始まりから done／failed まで）、約 5 Hz で頭カメラ（ライブ画像の jpg、Real だけ）・関節（rt/lowstate、Sim は sim state）・グリッパー（Dex1）と、stage・grasp check・place check・task の行を `logs/g1replay/tasks/<id>_<時刻>/rec.jsonl` と `head/` に記録する。終わると `render_task.py` を nice 15 の別プロセスで動かし、最後の attempt のフォルダに `task_<id>.mp4`（頭カメラ｜計った姿勢の 3D：かごの点群・箱・計画の手の道｜段・retry n/3・最後の確認の行）を作る。次のタスクは待たない。作れたら `head/` は消す（rec.jsonl は残す）。History の行の「task video」から開く
- Auto（上の帯の Manual | Auto）：`code/real/s1_read_number/display_reader.py`（127.0.0.1:8077、server.sh が一緒に起動・停止）が Thor の USB カメラ（EMEET C960、/dev/video0）の画像を約 1 s ごとに VLM（Thor の ollama、qwen3-vl:2b-instruct）で読み、表示の注文（品物 → 箱）を出す。Auto では、腕が空いているとき同じ読みが 2 回続いたら POST /task と同じに送る（前のタスクと同じ注文は、別の読みが出るまで送らない）。起動時・Sim⇔Real の切り替え・Stop で Manual に戻る。画像ファイルを読んでいる間（`server.sh reader --display <file>`、試し用）は赤で TEST IMAGE と出し、送らない。表示カメラの画像は上の帯（`/display.jpg`）
- Stop：exec_pick の stdin に `stop`。グリッパーが閉じていればかごの上で開き、初期姿勢へ戻って保持し、`task: failed stopped (Stop)`。計画中はタスクを `failed` にするだけ（腕は初期姿勢のまま、届いた計画は送らない）
- Release：Sim でも Real と同じ合図を送る（初期姿勢で待っている間は Enter、ほかの段は Ctrl-C）。Real は来た経路を戻って weight → 0、ほかの段はその場で weight → 0。Sim の戻り方は exec_pick `--sim` が sim の状態に書き、3D が run の終わりまでそれに従う
- Init pose：Real は今までどおり（make_path → 3D にオレンジの線 → Move → goto_pose で保持 → Release で同じ道を戻る）。Sim はロボットに何も送らない：sim の腕から `make_path.py --from-pose` で道を作り、Move でその道を goto_pose と同じ速さで sim の状態に流す。Release で同じ道を戻る。作った道は `logs/g1replay/sim_path_init.json`（チームの `saved/` には残さない）
- stage と終わりは exec_pick が出す行で決める：`stage: <init|pick|check|carry|place|return>`、`task: done <item>`（箱に置いて初期姿勢に戻った）→ `done`、`task: failed <理由>` → `failed`（箱の点がなくかごの上で放したときも）、`task: retry`（空振り）→ 同じタスクで計画し直す（3 回まで）。plan は計画している間（タスクの最初は腕を動かす前）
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
