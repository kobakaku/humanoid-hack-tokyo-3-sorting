# 2-A. 商品の検出

[English](2a-find-items.md) · [全体に戻る](../README.ja.md)

| 項目 | 内容 |
|---|---|
| **🎯 できるようになること** | かごの中の商品の位置が 3 次元で分かる |
| **📥 入力** | 頭の [D435i](https://www.intelrealsense.com/depth-camera-d435i/) の RGB と depth |
| **📤 出力** | 商品ごとの点群 |
| **🛠 使うもの** | [SAM3](https://github.com/facebookresearch/sam3)＋depth |
| **✅ 完了の目安** | 白い布の上の商品が毎回見つかる |

![SAM3 のマスク](../images/sam3_pair.png)

## Astra による保存画像の確認：露出した缶のふたのみ

[静止中の記録](0b-teleop.ja.md)から連続する 2 フレームを使う。[astra.py](../../code/real/s2a_find_items/astra.py) は赤い楕円に対し、直径 69 mm のふたの傾斜面と深度の整合性を調べ、2 フレーム間の位置差が 5 mm 以内の候補を残す。これは実験用の候補抽出条件で、位置精度の保証ではない。同一画像や同一深度の再送時は中断する。受信時刻のない古い RGB-D データは事後確認に限る。

```bash
clip=records/trajectory-EXAMPLE
PYTHONPATH=code .venv/bin/python -m real.s2a_find_items.astra "$clip/000000.npz" "$clip/000001.npz" --preview "$clip/options.png"
```

既定ではオフラインで処理する。手動確認なら表示されたトークンと選択した文字で `--answer TOKEN:A`、または見送りの `--answer NONE` を追加して再実行する。操作者の Mac で自動確認する場合は代わりに `--astra` を付ける。認証済みの Pi でツールとセッション保存を無効にし、印付きの RGB 画像と選択肢を `openai-codex/gpt-6.3-astra` に送信する。共有を許可された画像のみ使用する。深度、関節データ、記録ファイルは送信しない。候補がなければ呼び出さない。タイムアウト、未知のラベル、トークン不一致では代替候補を選ばず停止する。Thor では Pi を実行しない。

`selected_lid` はカメラ座標系（右・下・前、単位 m）の観測値。指先の隙間、較正、到達性、把持姿勢を保証しない。モーター制御への入力には使わない。
