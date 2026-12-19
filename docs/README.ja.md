# セットアップと統合

[English](README.md) · [リポジトリ](../README.ja.md)

現在の計画は[仕分けの流れと担当](team.ja.md)を参照。各工程のページには入出力や実装の選択肢を記載している。各工程の合格基準は引き続き適用する。

## 部品のつながり

![アーキテクチャ](images/architecture.svg)

表示を読む部品と箱を見つける部品は、`POST /task` と `POST /boxes` だけでロボットに渡す。形は [TASK_API.md](../code/real/s6_integration/TASK_API.md)。conductor・ページと立ち上げ方は [s6_integration](../code/real/s6_integration/README.md)。

## G1 実機

- PC2 の頭部カメラと左手の Dex1-1 は [G1 セットアップ](setup/g1.ja.md)、チームの実行環境は [Thor セットアップ](setup/thor.ja.md)を参照。
- 画像上の座標を動作に使う前に、[接続](steps/0a-connect.ja.md)と[キャリブレーション](steps/0c-calibration.ja.md)を確認する。会場で 6 個の箱の印字番号と位置を照合する。
- 採点、締め切り、提出物は[大会ルール](event/README.ja.md)を参照。

## オフライン

[MuJoCo のシーンと到達確認](simulation.ja.md)はノート PC で実行する。シミュレーションの配置やリプレイデータを実機制御に使わない。`code/real/` は `code/sim/` に依存せずに動作させる。
