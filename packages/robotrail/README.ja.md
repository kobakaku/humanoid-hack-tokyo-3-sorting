# RoboTrail

[English](README.md)

ロボットの実行をローカルに記録し、ブラウザでイベントと画像を確認する。機械が出した結果を変えずに人の評価を保存できる。Python 3.10 以上と SQLite を使い、クラウドは不要。ロボットを操作する機能はない。

```sh
python -m pip install -e packages/robotrail
robotrail serve --root logs/robotrail
```

http://127.0.0.1:8078 を開く。SDK とサーバーで同じ作業ディレクトリまたは `ROBOTRAIL_HOME` を指定する。既定ではループバックのみで待ち受ける。ローカルまたは SSH 転送で接続すると記録の閲覧と評価の変更ができる。`--share <LAN-IPv4>` を追加すると、指定したインターフェースの同じポートでも閲覧専用の画面を提供する。接続できる人は誰でも認証なしで記録・設定・メモを閲覧できる。

```python
import robotrail as rt

run = rt.start_run('pick and carry', 'G1', mode='real', config={'item': 'chips'})
with run.stage('planning'):
    run.log(candidates=96, ik_valid=58)
    run.image('head camera', 'frame.png')  # supply an existing PNG or JPEG
run.finish('carried')
run.flush(timeout=5)  # optional, outside the control loop
print(run.dropped)
```

`mode` は `real`、`sim`、`unknown` のいずれか。1 回の実行につき 1 つの送信元を使う。キューは最大 256 件で、`finish` 用に別の枠を確保する。実行ごとに `finish` を 1 回呼ぶ。入力が不正な場合やキューが満杯のときは、処理を待たせずに記録を落とす。`flush` は失敗した書き込みも含めて処理の終了を待つので、`dropped` を確認する。記録には JSON に変換できる値を使い、書き込みが終わるまで変更しない。`image` には PNG/JPEG のバイト列や、OpenCV があれば RGB 配列も渡せる。高頻度の映像記録やハードリアルタイム制御ではなく、イベント記録用の SDK。

実行と評価は `runs.sqlite3`、SDK の画像は `media/` に保存する。両方を一緒に保管する。自動削除はしない。`GET /api/runs` で一覧、`GET /api/runs/<id>` でイベント、測定値、メディアへのリンクを取得できる。手動評価は成功・部分成功・失敗・未評価から選び、分類やメモも付けられる。成功率の分母は部分成功を含む評価済みの件数。検索とモードは統計にも適用し、評価フィルターは一覧だけに適用する。

インストール後、パッケージのディレクトリで `python -m unittest discover -s tests` を実行する。
