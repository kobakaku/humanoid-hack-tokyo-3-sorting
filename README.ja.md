# Humanoid Hack Tokyo 3 · チーム Pickers

[English](README.md) · [仕分けの流れと担当](docs/team.ja.md) · [セットアップ](docs/README.ja.md) · [MuJoCo](docs/simulation.ja.md) · [大会ルール](docs/event/README.ja.md)

左手に Dex1-1 を装着した Unitree G1 で、かごの商品を 6 個の箱に仕分けることが目標。ディスプレイの番号で投入先が決まり、視覚言語モデル（VLM）が取り出しやすい商品を選ぶ。

## デモの計画

1. **作業内容を表示する。** 動作前に、選んだ商品と表示番号に対応する箱を同じ画面に示す。
2. **商品を掴み、把持を確認する。** 最新のカメラ画像を見ながら商品を掴む。空なら投入先を変えずに再試行し、把持を判定できなければ停止する。
3. **商品を運び、開始姿勢に戻る。** 腕をホーム姿勢に戻してから腰をテーブル側に旋回し、箱ごとに検証した軌道で商品を運ぶ。商品を放して腕を引き、次の番号に備えてかご側に戻る。

[オフラインの到達確認](docs/simulation.ja.md)で検証するのは空の手の動き。実機での把持や仕分けの一連の動作は別途確認する。

## チーム

[@kobakaku](https://github.com/kobakaku) · [@SatArw](https://github.com/SatArw) · [@Sourish0911](https://github.com/Sourish0911) · [@toba007](https://github.com/toba007) · [@ash-ishh](https://github.com/ash-ishh)
