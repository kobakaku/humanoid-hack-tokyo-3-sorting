# タスクの入り口（`/api/task`）

表示を読む人・箱を見つける人が、「どの品物を、どの箱へ」をロボットのページ（Thor の 8070）に渡す口。受け取るだけで、ロボットは動かない（動くのはページで Robot moves を ON にして Plan を押したときだけ）。

- 送り先：`http://192.168.35.64:8070/api/task`（Thor。同じ LAN から）
- 新しい `POST` が来るたびに、前のタスクを置き換える。ページの上に大きく出し、Plan の品物の選択もそれに合わせる（手で選び直してもよい）。繰り返しの途中に来たら、次の 1 回からその品物を狙う
- 置いたタスクは Thor の `logs/g1replay/task.json` にも書く（exec_pick が置き場所に使う）

## 送るもの

```json
{"item": "ポテトチップス",
 "box": 3,
 "place": {"frame": "pelvis", "xyz": [0.35, -0.20, 0.10], "stamp": 1734600000.0},
 "source": "display-reader"}
```

| キー | 中身 |
|---|---|
| `item` | `プリングルズ`・`ポテトチップス`・`ミルクキャラメル`（英語の `pringles`・`chips`・`caramel` でもよい）。必須 |
| `box` | 表示の箱の番号。なくてもよい |
| `place` | 置き場所。なくてもよい（ないと、ページに「no place target」と出る） |
| `place.frame` | `pelvis`（既定）か `camera` |
| `place.xyz` | 箱の口の少し上の点。メートル |
| `place.stamp` | 測った時刻（unix 秒）。なくてもよい |
| `source` | 送り手の名前。ページに出る |

## 座標

- `pelvis`：G1 の pelvis の座標。x が前、y が左、z が上。メートル。腰を回しても動かない
- `camera`：頭の D435 のカラーの光学座標。z が前、x が右、y が下。メートル。深度画像の画素 (u, v) と深度 d からは `x = (u - cx) d / fx`、`y = (v - cy) d / fy`、`z = d`（`fx, fy, cx, cy` はカラーの内部パラメータ）
- `camera` で送ると、ページは受け取った瞬間の腰の角度（`rt/lowstate`）で pelvis に直して置く。腰を回している最中に測った点は、腰が戻ってから送ると位置がずれる。初期姿勢で止まっているときに測って送るか、自分で pelvis に直して送る
- 自分で直すとき：`T_pelvis_cam = T_pelvis_torso(腰の 3 関節) · T_torso_d435_link（URDF の d435_joint） · R`、`R` は d435_link（x 前）から光学座標（z 前、x 右、y 下）への回転 `[[0,0,1],[-1,0,0],[0,-1,0]]`。URDF は `external/unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf`
- pelvis で x −0.1〜0.9、y −0.8〜0.8、z −0.6〜0.9 m の外は、単位か座標の間違いとして断る

## 返事

- 成功：`200` と、置いたタスク（`place.xyz` は pelvis に直した値、`place.given` は送られた値）
- 失敗：`400` と `{"error": "理由"}`（品物の名前・数でない xyz・範囲の外・`camera` なのに `rt/lowstate` がない など）
- 今のタスク：`GET /api/task`

## 例

```bash
curl -s -X POST http://192.168.35.64:8070/api/task -H 'Content-Type: application/json' \
  -d '{"item":"chips","box":3,"place":{"frame":"pelvis","xyz":[0.35,-0.20,0.10]},"source":"display-reader"}'
```

```bash
curl -s http://192.168.35.64:8070/api/task
```

```python
import requests, time
requests.post("http://192.168.35.64:8070/api/task", json={
    "item": "pringles", "box": 1,
    "place": {"frame": "camera", "xyz": [0.05, 0.10, 0.60], "stamp": time.time()},
    "source": "apriltag"}, timeout=2).json()
```
