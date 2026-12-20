# s1_read_number — 表示と箱の地図を conductor へ

[English](README.md)

`send_task.py` は、表示の注文（「商品 → 箱の番号」）を読み、conductor（`main` の `code/real/s6_integration/`、`TASK_API.md`）に `POST /task` で送ります。箱は conductor が自分で探します（ページの「Scan boxes」）。`--boxes` を付けると、番号の付いた箱の位置も `POST /boxes` で送ります。これは conductor が自分で読んだ値を上書きします。読むのは頭のカメラと conductor の状態だけで、ロボットには何も指令しません。

読み取りには、`../s6_integration/` にある自動の仕組みの認識を使います。

- 表示: `perceive_display.read`（`perceive_vlm.read_order` から呼ばれる）。まず LLM が画面の文字を写して画面の位置を答え、足りなければ画面だけを切り出して拡大し、もう一度読ませます。LLM が無いか答えないときは Thor の EasyOCR（日本語＋英語）で読みます（`DISPLAY_OCR=0` で止まります）。商品名と番号は、写した文字からだけ決めます（「→ 4番」の数字が優先、53g や 12粒 の数字は使いません）
- 箱: `perceive_geometry.find_boxes`、`perceive_vlm.read_box_numbers`、`perceive_geometry.number_in_row`

## 動かし方（Thor）

```bash
export VLM_BASE_URL=https://<pod>-8000.proxy.runpod.net/v1 VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct VLM_API_KEY=<key>
python code/real/s1_read_number/send_task.py                 # conductor は 127.0.0.1:8070
python code/real/s1_read_number/send_task.py --once --dry-run   # 1 回だけ。送る中身を表示するだけ
python code/real/s1_read_number/send_task.py --boxes            # 箱の地図も送る
python code/real/s1_read_number/send_task.py --boxes-only       # 箱の地図だけ
python code/real/s1_read_number/send_task.py --display 0        # 表示を USB カメラ 0 で見る
```

| オプション | 中身 |
|---|---|
| `--url` | conductor のページ（既定 `http://127.0.0.1:8070`） |
| `--display` | 表示を見るもの: `head`（既定）、USB カメラの番号、画像ファイル |
| `--frame f.npz` | カメラの代わりに、保存した頭の画像（`rgb`、`depth`、`K`、`q` か `T_base_cam`） |
| `--stable N` | 同じ読みが N 回続いたら注文とする（既定 2） |
| `--boxes-every S` | 箱の地図を送る間隔（秒、既定 10） |
| `--dry-run` | 表示するだけで送らない |
| `--allow-real` | ページが Real のときも仕事を送る |

## いつ送るか

- **箱**（`--boxes` か `--boxes-only` のときだけ）: 見えている番号付きの箱ごとに、箱の口の中心をふたの上端の高さで、pelvis 座標で送ります。conductor が受け付ける範囲（x −0.1〜0.9、y −0.8〜0.8、z −0.6〜0.9 m）の外の箱は送らず、端末に名前を出します。範囲外の箱が 1 つでもあると、conductor は全部を断るためです。
- **仕事**: 次の 3 つがそろったときに送ります。
  - 同じ注文を `--stable` 回続けて読んだ
  - 走っている仕事がない
  - 前に送った注文と違う、または途中で表示が別のものに変わった
- **Sim のときだけ**: ページが Sim のときだけ仕事を送ります（`--allow-real` を付けない限り）。ページを Real にするのは、操作する人の判断です。
- **頭の画像**: 腰の角度は conductor の `GET /api/state` から取ります。撮っている間に腰が 0.01 rad より動いた画像は使いません。

## 未解決の点

- **見る姿勢**: conductor は初期姿勢で待つ間、腰を回しません。表示と箱をどの姿勢で見るかは、conductor の持ち主と決める必要があります。
- **右側の机**: 実機では、箱が右に約 0.9 m（y ≈ −0.9 m）の所で測れています。これは conductor が受け付ける y の範囲の外です。
