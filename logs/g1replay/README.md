# g1replay — G1 の把持パイプラインを 1 回ごとに記録して動画にする

SAM3 → GraspGenX → IK → cuRobo を 1 回流し、その 1 回で何を見て、何を計算し、どこで止まったかをフォルダに残す。
そのフォルダから動画を 1 本作る。ロボットには何も送らない（読むのは rt/lowstate と teleimager の頭カメラだけ）。

置き場所は Thor の `~/humanoid-hack-tokyo-3-sorting/logs/g1replay/`（`/tmp/g1replay` はそこへの symlink。再起動で消える）。パイプラインのコードは `/tmp/g1grasp` の `core/` を import して使う（grasp-plan セッションのもの。書き換えない）。

## 使い方（Thor）

```bash
cd /tmp/g1replay
PY=~/humanoid-hack-tokyo-3-sorting/.venv/bin/python

# 実機のカメラと lowstate から 1 回記録（Thor が G1 の LAN につながっていること）
nice -n 19 $PY record_attempt.py --item can --tag can1

# 保存した 1 枚（rgb, depth, K[, q] の npz）から記録。q が無いと waist は --q-waist、左腕は ready の姿勢と仮定し meta.json に書く
nice -n 19 $PY record_attempt.py --frame frames/x.npz --prompt can "chips bag" --item can

# 動画にする（attempt.mp4、最初のコマの attempt.png、--gif で GIF も）
$PY render_attempt.py attempts/<名前> --gif
```

主な引数：`--start ready|now`（cuRobo の始めの腕の姿勢。ready は try 018 の ready を左に写したもの）、`--table-z`（省略すると depth の一番多い高さ）、`--pipeline`（core/ の場所）。

1 回でおよそ 45 秒かかる（SAM3 14 s、GraspGenX 4 s、cuRobo の読み込み 15 s、grasp ごとの IK 8 s、plan_pick 1–2 s）。

## フォルダの中（attempts/<YYYYmmdd-HHMMSS>-<tag>/）

| ファイル | 中身 |
|---|---|
| `meta.json` | 対象の物、数（masks、raw の grasp → フィルタ後 → IK ok → chosen）、段ごとの時間、`status`・`fail_stage`・`reason` |
| `obs.npz`・`rgb.png` | rgb、depth [m]、K、T_base_cam（カメラ → pelvis）、q（lowstate の 29 関節。waist は 12–14） |
| `masks.npz` | SAM3 の masks、scores、prompts。どれを対象にしたかは meta.json の `target` と `target_name` |
| `scene.npz` | 対象の点群（`item_pc`）と、そのまわりの点群（`rest_pc`）。どちらも pelvis 座標 |
| `grasps.npz` | GraspGenX の全部の grasp（T、conf、gap）、`status`（ok / not_down / hits_scene）、`clear_dist`（手とまわりの点の最短距離）、`order`（パイプラインが試す順番） |
| `ik.npz` | grasp ごとの cuRobo IK。pre-grasp（8 cm 手前、物を障害物にする）と grasp の ok・位置の誤差・関節の解、`reason`（`pre: unreachable 35.0cm`、`grasp: collision/limit` など） |
| `plan.npz` | 選ばれた grasp と、approach・reach・lift の関節の軌道（plan があるときだけ） |
| `plan_calls.json` | plan_pick の中で呼ばれた cuRobo `plan()` の 1 回ずつ（狙いの数、成否、秒） |

`collision/limit` は「姿勢には届いたが、ぶつかるか関節の限界で解けない」、`unreachable` は「位置が届かない（数字は残った誤差）」の意味。

## 動画

左から、頭カメラ（mask と、IK の結果で色分けした grasp）、3D（MuJoCo。G1 と Dex1、点群、grasp、机の面）、状態（どの段で止まったか、数、時間、理由）。
plan があれば approach → reach → lift を動かす。plan が無ければ、IK を確かめた grasp を順に、腕を IK の解の姿勢にして見せる。

色：シアン＝選ばれた grasp、緑＝IK ok、橙＝pre-grasp で IK が解けない、赤＝grasp で解けない、紫＝まわりに当たるので外した、灰＝下を向いていないので外した、青＝IK を確かめていない。

## パイプラインに組み込むとき

`attempt_log.Attempt` を `check_grasp.py` などから呼べば、同じフォルダの形で書ける（`A.obs()`・`A.masks()`・`A.arrays("grasps", ...)`・`with A.stage("sam3"):`・`A.fail(stage, reason)`／`A.done()`）。書き方は attempt_log.py の先頭の説明にある。

## web で見る・操作する（serve_attempts.py）

```bash
cd ~/humanoid-hack-tokyo-3-sorting/logs/g1replay
./server.sh restart        # start / stop / restart。ログは serve.log（操作は時刻・送り元つきで残る）
```

- http://192.168.35.64:8070 。操作のボタンは、そのブラウザで一度 ?t=<token>（token.txt）付きで開くと出る（ブラウザが覚える）。会場の Wi-Fi は共用なので token は人に渡さない

画面：上にボタン → 流れ（ピック：カメラ → SAM3 → GraspGenX → IK → 軌道計画 → 実行 → 把持 → 持ち上げ／初期姿勢：道を作る → 確認待ち → 移動中 → 保持 → 解放。✅ 済み・⏳ 実行中・❌ 失敗と理由・灰色はまだ）→「いま：」の行（何も動いていなければ待機中。ほかの送信も出す）→ 頭カメラ（ふだんは今の映像。計画中・実行中と、計画が終わってから 60 秒は、その計画の画像（右上に撮った時刻）。計画の後は SAM3 の mask を全部色分け、把持候補を IK の結果で色分け）と 3D（不透明＝今の G1、半透明＝計画、オレンジ＝初期姿勢への経路）。履歴は下に折りたたみ。

- **計画する**：物とかご（既定はカメラから SAM3。見つからないと壁なしで計画する。段ボール箱などは手入力 cx,cy,lx,ly,rim,floor）を選んで押す。`logs/g1pick/grab.py` で頭カメラを 1 枚撮り、`logs/g1pick/ik_pick.py --record attempts/` を流す。ロボットには何も送らない。IK が解けても動かない。ほかの計画や送信が動いているときは断る
- **初期姿勢へ**：`s0b/.../poses/make_path.py init`（今の腕から。経路は make_path の既定）で経路を作り、3D にオレンジで出して確認待ち。**動かす**（確認のダイアログつき）で `goto_pose.py path_init`（速さは経路の json の値、既定 0.47 rad/s で約 10 秒）（両腕。json の arms に従う）。経路は 2 分で古くなり、作った後に腕が 0.05 rad 以上動いたら作り直し。ほかの送信（web_teleop・teleop_hand_and_arm・hand.py・goto_pose・exec_pick --go）があるとき、lowstate が来ていないときは断る
- **Image**：`live camera`（既定。頭の画像を撮る）か、`frames/` に残した画像。残した画像を選ぶと、ロボットなしで計画だけする（Robot moves が ON でも計画だけ）。計画にはいつも `--grasps shape --waist-deg -45`（腰を回して届かせる）を付ける
- **Robot moves**（toggle、既定 OFF）：OFF なら Plan は計画だけ。ON にすると（確認のダイアログに「腰が 45° 回る」と書いてある）、Plan で繰り返しが始まる。今の腕から `make_path.py init` で初期姿勢への経路を作り（先頭に今の関節角を足す）、`logs/g1pick/exec_pick.py --pre-path saved/path_init_exec.json --hold-pose <init.json> --wait-plan --cycle --go` を 1 本だけ流す。`at init; waiting for plan` のたびに、腕と腰が止まるのを待って（0.5 秒で 0.003 rad 未満、最大 10 秒）頭の画像を撮り、`--start-pose init --grasps shape --waist-deg -45`（空振りした把持は `--avoid`）で計画し、stdin に `plan <npz> <attempt>` を書く。計画の失敗・送らなかった計画・断られた計画は 3 秒後に撮り直す。exec_pick は 1 回ごとに：計画の始点 → 開く → approach → reach → 閉じる → lift（最大 48 cm。24 cm で止めてグリッパーの中を確かめる。判定の画像 hand_check.png をページに出す。ページの Held / Empty ボタンで上書きできる）→ 入っていれば腰を時計回りに 90°（計画が腰を回して届かせたときは、つかむ前にも最大 45° 回る。3D はその角度で描く） → 開く → 腰を戻す → 初期姿勢、空なら開いて初期姿勢 → 次の計画。腕を動かすと足がずれるので、撮るのは毎回初期姿勢に着いてから。初期姿勢で待っている間の Release は来た経路を戻って weight → 0、それ以外の段の Stop は Ctrl-C（その場から weight → 0）。グリッパーの状態・lowstate がない、ほかの送信があるときは始めない。Init pose ボタンで保持中なら、先にその保持を Release（同じ経路で戻る）し、腕が止まるのを待ってから経路を作る（確認待ちなら取り消す）
- **Check gripper**（確認のダイアログつき。Robot moves は要らない）：チーム repo の `code/real/hand.py --side left --to 5.0`、続けて `--to 0.5` を流し、そのあとの角度で判定する（開いて 4.5 rad より上、閉じて 1.0 rad より下なら ✅）。止まった角度で ❌ のときは、PC2 のハンドのサーバーが動きを止めている見込み（`~/dex1/server.log` を見て立ち上げ直す）。ほかの送信・ページの流れが動いているとき、`rt/dex1/left/state` がないときは動かさない
- **かごが見つからない**：かごを「カメラから」にして SAM3 がかごを見つけられなかった計画（壁なしで計画した）は、オレンジの警告を出し、toggle が ON でも動かさない
- **at init**：Init pose ボタンの横に、今の両腕が init.json から 0.05 rad 以内なら ✅ at init、離れていれば差（rad）を出す（lowstate と比べるだけ。後で作る実行ボタンは同じ判定を押せる条件にする）
- **Release / Stop**：保持中の Release は Enter と同じで、goto_pose が来た経路を逆にたどって元の姿勢まで戻り（ボタンは ⏳ Returning。今の既定の経路で約 10 秒）、それから weight → 0。移動中・戻り中の Stop は Ctrl-C と同じで、その場から weight → 0。確認待ちなら取り消し。サーバーを止めても goto_pose は離す
- make_path.py・goto_pose.py は /tmp/s0btest から `s0b/` に写したもの（中身は同じ）。`.conda-teleop` の python で動く

## 常駐の計画サーバー（plan_server.py）

```bash
./plan_server.sh restart   # 127.0.0.1:8075。ログは plan_server.log。立ち上げに約 42 秒（モデルの読み込みと 1 回の試し）
```

- 8070 の Plan はここに頼む。動いていない・準備中なら、今までどおり ik_pick.py を新しく立ち上げる（約 56 秒）
- grasp-plan の `logs/g1pick/ik_pick.py` をそのまま呼ぶ（ファイルは直さない）。GraspGenerator と BatchIK を使い回す。BatchIK は腰の角度ごとに作るので、腰が 0.01 rad より動くと作り直し（12〜16 秒）
- ik_pick.py が変わったら次の計画の前に読み直す。core/・pick_target.py・check_grasp.py が変わったら、計画の後に自分で立ち上げ直す
- 測った時間（ポテチ、頭カメラの新しい画像）：腰が動いていないとき 10.5〜12.8 秒、腰が 0.08 rad 動いたとき 27.9 秒
- ロボットには何も送らない
