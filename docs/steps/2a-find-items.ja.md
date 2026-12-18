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
