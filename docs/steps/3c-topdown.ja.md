# 3-C. 深度からの上方向把持（左手）

[English](3c-topdown.md) · [全体に戻る](../README.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | 画面に出た名前の商品を、学習なしで、左の Dex1-1 でカゴから取る |
| **📥 入力** | 頭カメラのカラー＋深度、商品名（画面から読む、または入力） |
| **📤 出力** | 商品を挟み、15 cm 持ち上げたグリッパー |
| **🛠 使うもの** | [Claude API](https://platform.claude.com/docs)（画面を読む・どの商品を取るか選ぶ）、[SAM3](https://github.com/facebookresearch/sam3)（商品のマスク）、xr_teleoperate の G1_29_ArmIK（腕の関節）、rt/arm_sdk |
| **✅ 完了の目安** | 実機で、指定の商品を取れる。実機ではまだ試していない（動かさない計画と、実カメラ画像での認識のみ確認） |

小さな道具（観測、位置特定、画素から点、試し計画つきの移動、グリッパー）に分ける形は [rax](https://github.com/robot-agent-exploration/rax) にならった。rax 自体は G1 を x86_64 上の Isaac Sim でしか動かさないため、コードは使っていない。

## 仕組み

1. **perceive.py**（`.venv`）は頭カメラの 1 フレームを読む。Claude が画面の商品名を読み（`--screen`）、カゴの中で一番取りやすい 1 個の画素の枠を返す。SAM3 がその商品をマスクし、深度でマスクを G1_29_ArmIK の骨盤座標の点にする（カメラ取付は URDF の `d435_link`、未較正）。商品の上 4 cm の点から、掴む点（上端の 2 cm 下）と指を閉じる向き（水平で一番細い向き）を決める。`logs/grasp_target.json` と、印をつけた `logs/grasp_target.jpg` を書く。
2. **pick.py**（`.conda-teleop`）は、事前位置（近づく向きに 12 cm 手前）、まっすぐ入る動き、15 cm の持ち上げを IK で解く。まず真下から、次に 15°・30°・45° 傾けて試し、全ての動きで 1 cm・10° 以内に収まる最初の向きを使う。動きごとに Enter を待つ。

## 動かす

G1 はバランスモードで立ち、カゴは前方、左手の届く所に置く。PC2 でハンドサーバー（[G1、4 節](../setup/g1.ja.md#4-dex1-1-のハンド)）と teleimager を動かしておく。誰かがリモコンの非常停止を持つ。

Claude は Claude API（`ANTHROPIC_API_KEY`）か Amazon Bedrock（Bedrock API キーを `AWS_BEARER_TOKEN_BEDROCK` に、リージョンは `AWS_REGION`、既定は `ap-northeast-1`）で動く。`AWS_BEARER_TOKEN_BEDROCK` があれば Bedrock を使う。キーは自分だけが読めるファイルに置き（`install -m 600 /dev/null ~/.bedrock_key` のあと書き込む）、使うコマンドにだけ渡す。`~/.bashrc` で export しない。

```bash
cd ~/humanoid-hack-tokyo-3-sorting && AWS_BEARER_TOKEN_BEDROCK=$(cat ~/.bedrock_key) .venv/bin/python code/real/s3c_grasp_topdown/perceive.py --screen
```

短期の Bedrock API キーは最長 12 時間で切れ、発行したリージョンでしか使えない。

`logs/grasp_target.jpg` で、緑のマスクが指定の商品であることを確かめる。次に、動かさずに計画する:

```bash
.conda-teleop/bin/python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json --via init --dry-run
```

それから実行する。動きごとに Enter を待つ（`s` でその動きを飛ばす、`q` で止めて保持）:

```bash
.conda-teleop/bin/python code/real/s3c_grasp_topdown/pick.py logs/grasp_target.json --via init
```

- `--via init` は、まず左腕を保存済みの `init` 姿勢まで上げる。カゴの縁を横切らず、上から越えて届く
- `--screen` の代わりに `--item "red Pringles can"` で商品名を直接渡せる。`--frame f.npz` で `code/real/camera.py --save` が保存した画像を使える
- web_teleop.py・goto_pose.py・xr_teleoperate・hand.py と同時に動かさない（同じトピックに送る）

## まだ確かめていないこと

- カメラ取付は URDF の値。実カメラ画像では床が骨盤座標で約 -0.84 m に出た。事前位置で止め、指と商品の位置を測って誤差を確かめる（[0-C](0c-calibration.ja.md)）
- pick.py の `HAND_EMPTY_BELOW`（これより閉じたら空振り、の角度）は未測定
- `TCP_FROM_EE`（G1_29_ArmIK の L_ee から指の腹の中心まで）は URDF とメッシュの寸法から決めた
