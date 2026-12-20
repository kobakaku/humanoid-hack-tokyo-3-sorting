# G1 のタスク API（conductor、:8070）

> **`POST /task` を送ると、その場でタスクが始まる。ページが Real のときは G1 が動く。** 押すボタンはない。止めるのは `POST /stop`（ページの赤い Stop）。ページは立ち上げたときは必ず Sim（ロボットに何も送らない）で、Real にするのは人がページで切り替えたときだけ。

表示を読む人（display）は「どの品物を、どの箱へ」を、箱を見つける人（boxes）は「箱の口がどこか」を、ロボットのページ（Thor の 8070）に送る。conductor が 1 つのタスクを最初から最後まで動かす：かごへ寄る → 計画 → 初期姿勢 → つかむ → 確かめる → 運ぶ → 箱に置く → 初期姿勢に戻る。

- 会場：`http://192.168.35.64:8070`
- 家：`http://192.168.0.37:8070`
- ページの Sim | Real（既定は Sim）で、何が動くかが変わる。Sim はロボットに何も送らず、記録した画像と sim でタスクを最後まで流す（`GET /task` は Real と同じように `done` になる）。Real はロボットが動く。API はどちらも同じ
- 1 つのタスクで、1 回つかんで置く。終わると `state` が `done` になる。腕は初期姿勢で次のタスクを待つ

## 流れ

1. boxes が `POST /boxes` で箱の位置を送る（変わったら何度でも）
2. display が `POST /task` で品物と箱の番号を送る
3. `GET /task` を見て、`state` が `done` か `failed` になるのを待つ（1 秒に 1 回くらい）
4. 表示を読み直し、次のタスクを `POST /task` で送る

## POST /task

```json
{"item": "ポテトチップス", "box": 3, "source": "display"}
```

| キー | 中身 |
|---|---|
| `item` | `プリングルズ`・`ポテトチップス`・`ミルクキャラメル`。英語の `pringles`・`chips`・`caramel` でもよい。必須 |
| `box` | 箱の番号 1〜6 |
| `source` | 送り手の名前（ページに出る）。なくてもよい |

- 成功：`200` と、そのタスク（`GET /task` と同じ形）。`id` は 1 つずつ増え、すぐに始まる（`state` は `running`）
- 始められなかったとき（ロボットが別のことで動いている、Sim の画像がないなど）も `200` で、`state` は `failed`、`error` に理由
- タスクの実行中：`409` と `{"error": "busy", "task": …}`。`done` か `failed` になってから送り直す
- 品物の名前の誤り・箱の番号が 1〜6 でない：`400` と `{"error": "理由"}`
- 箱の位置は、箱の表（`POST /boxes`）から引く。表にその箱がないと `box_xyz` は `null` になり、置く段はしない（つかんで持ち上げ、かごの上で放す）

## POST /stop

本文は要らない。走っているタスクを止める。続きはしない。

- 計画している間：計画をやめ、タスクは `failed`（`stopped: Stop pressed`）。腕は初期姿勢のまま
- ロボットが動いている間：グリッパーが閉じていれば（かごの上で）開き、初期姿勢へ戻って止まる。タスクは `failed`（`stopped: Stop pressed`）
- 走っているタスクがないとき：何もしない
- 返事：`200` と `{"result": "…", "task": …}`。次の `POST /task` は、初期姿勢から始まる
- ページの Release は別のもので、腕を最初の姿勢（腕を下ろした姿勢）まで戻して力を抜く

## GET /task

```json
{"id": 4, "item": "ポテトチップス", "box": 3, "box_xyz": [0.30, -0.35, 0.05],
 "state": "running", "stage": "carry", "error": null, ...}
```

- `state`：`running`・`done`・`failed`。タスクがまだ 1 つもないときは `none`。ページを立ち上げ直すと、そのとき走っていたタスクは `failed`（`server restarted`）
- `stage`：`approach`（かごへ寄る。Sim は dry run だけ）・`plan`（撮って計画。最初の計画は腕を動かす前）・`init`（初期姿勢へ）・`pick`（近づいてつかみ、持ち上げる）・`check`（グリッパーの中を確かめる）・`carry`（箱へ運ぶ）・`place`（置いて放す）・`return`（初期姿勢へ戻る）
- `error`：`failed` の理由。例：計画が 5 回続けて失敗した、空振りが 3 回続いた、ロボット側が止まった
- 空振りしたときは、同じタスクで計画し直す（3 回まで）

## POST /boxes

```json
{"frame": "pelvis", "boxes": {"3": [0.30, -0.35, 0.05], "5": [0.15, -0.45, 0.05]}, "source": "apriltag"}
```

- 点は **箱の口の真ん中、縁の高さ**。どれだけ上で放すかは、ロボットの計画が決める
- 箱ごとに上書きする。送らなかった箱は前の値のまま。箱ごとに受け取った時刻を持ち、ページに「何秒前」と出す
- 1 つでもおかしい箱があれば、全部を断る（`400`）
- ロボット自身も箱を探せる：ページの Scan boxes（`POST /api/scan_boxes`、本文なし）。タスクがなく、腕が初期姿勢にいるときだけ動く（Real は腕が初期姿勢になければ先にそこへ動かす）。腰を回して箱のマーカー（DICT_4X4_50、75 mm、ID = 箱の番号）を頭カメラで見て、表に `source: "scan"` で書く。スキャン中の `POST /task` は `409`
- 置く直前にも、ロボットが箱の上で頭カメラから箱のマーカーを見て、表を `source: "place check"` で直す（箱が 8 cm より動いていれば、スキャンしてからつかみ直す）
- 外からの `POST /boxes` はいつでも効き、スキャンの値を上書きする
- `GET /boxes`：今の表（`{"boxes": {"3": {"xyz": […], "age": 秒, "source": …}}}`）

## 座標（`frame`）

- `pelvis`（既定）：G1 の pelvis。x が前、y が左、z が上。メートル。腰を回しても動かない
- `camera`：頭の D435 のカラーの光学座標。z が前、x が右、y が下。メートル
  - 深度画像の画素 (u, v) と深度 d（m）からは `x = (u − cx)·d / fx`、`y = (v − cy)·d / fy`、`z = d`（`fx, fy, cx, cy` はカラーの内部パラメータ）
  - ページは受け取った瞬間の腰の角度（ロボットの `rt/lowstate`）で pelvis に直す。腰が回っている最中に測った点は、腰が戻ってから送るとずれる。ロボットが初期姿勢で止まっているときに測って送る
  - ロボットにつながっていないとき（`rt/lowstate` がない）は `camera` を断る
  - 自分で直すとき：`T_pelvis_cam = T_pelvis_torso(腰の 3 関節) · T_torso_d435_link（URDF の d435_joint）· R`。`R` は d435_link（x 前）から光学座標（z 前・x 右・y 下）への回転 `[[0,0,1],[-1,0,0],[0,-1,0]]`。URDF は `external/unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf`
- pelvis で x −0.1〜0.9、y −0.8〜0.8、z −0.6〜0.9 m の外は、単位か座標の誤りとして断る

## 例

会場（`192.168.35.64`）。家では `192.168.0.37` に替える。

```bash
curl -s -X POST http://192.168.35.64:8070/boxes -H 'Content-Type: application/json' \
  -d '{"frame":"pelvis","boxes":{"3":[0.30,-0.35,0.05],"5":[0.15,-0.45,0.05]},"source":"apriltag"}'
```

```bash
curl -s -X POST http://192.168.35.64:8070/task -H 'Content-Type: application/json' \
  -d '{"item":"chips","box":3,"source":"display"}'
```

```bash
curl -s http://192.168.35.64:8070/task
```

```bash
curl -s http://192.168.0.37:8070/boxes
```

```python
import time, requests
U = "http://192.168.35.64:8070"   # 家：http://192.168.0.37:8070
requests.post(U + "/boxes", json={"frame": "pelvis", "boxes": {"3": [0.30, -0.35, 0.05]}, "source": "apriltag"}, timeout=2)
r = requests.post(U + "/task", json={"item": "pringles", "box": 3, "source": "display"}, timeout=2)
if r.status_code == 409:
    print("busy: wait")
while requests.get(U + "/task", timeout=2).json()["state"] not in ("done", "failed"):
    time.sleep(1)
```

## 試し用の入力

`POST /api/task` は手で試す用。`/task` と同じタスクを作り、箱の表の代わりに置き場所を直接渡せる：`{"item": "chips", "box": 3, "place": {"frame": "pelvis", "xyz": [0.30, -0.35, 0.05]}}`
