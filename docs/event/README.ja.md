# 運営からの情報

[English](README.md)

運営の資料（2026-12-18 時点）の要点。最新は元の資料を見る。

| 資料 | 中身 |
|---|---|
| [開発ガイド](https://docs.google.com/document/d/1NfWB5netN2j6-VPjlBMgow8MndPR083Uc_Sm0v2wdmo/edit) | 持ち物・守ること・提出・発表順・資料一覧 |
| [お題の条件書](https://docs.google.com/document/d/1_E0pF8qRNkDkin8Qha-lGaCeyh5PTVsNcmRDrEMkro8/edit) | レベル・ルール |
| [お題の物品一覧](https://docs.google.com/document/d/1U0IDeoh1R_RwfBYTVKLQPR1noYknkv4KwJCaVUlC2O4/edit) | 写真・寸法・重さ |
| [G1 の AI 用コンテキスト](https://docs.google.com/document/d/1liNWs8Q6Jk8cvhKHODGzz10FvF4nlrQGvmGjsKPWj8U/edit) | ネットワーク・モード・コードの決まり |
| [G1 の手順書](https://docs.google.com/document/d/1DK0Ujg7t4MotFctuY3TWP9fjlTrFuK5hS8V265FanH0/edit) | 起動・止め方・バッテリー（作成中） |
| [GPU を借りる手順](https://docs.google.com/document/d/1NmF0OT0tIFmTNABibptMgpPBCm_o9c13RRP4XT-ylqg/edit) | Vast.ai |

## 日程

| いつ | 何 |
|---|---|
| 12/19（土）11:25 | G1 レクチャー（つなぎ方・操作） |
| 12/20（日）14:00 | 提出の締切（[提出フォーム](https://tally.so/r/o9B7AX)：概要・repo の URL・スライド・デモ動画）。未提出は受賞の対象外 |
| 12/20（日）15:05 | 発表。Pickers は 2 番目 |

- 実機は 30 分単位の予約制。1 チーム約 8 時間。お題②の G1 は東西ピッカーズと共用
- repo が非公開なら、運営のアカウントを collaborator に招待する

## お題② 表示に従った仕分け

かごから商品を 1 つ取り出し、表示の番号の箱に入れる。これを繰り返す。

| レベル | 内容 |
|---|---|
| L1 | かごから商品を 1 つ取り出し、台に置く |
| L2 | 表示された番号の箱へ 1 つ入れる |
| L3 | 表示に従って、5 個続けて正しい箱に入れる |

| もの | 寸法・重さ | 数 |
|---|---|---|
| [プリングルズ S 缶](https://www.amazon.co.jp/dp/B0BD73VYKB)（転がる筒） | 直径 73 mm・高さ 117 mm・85 g | 12 |
| [湖池屋 小袋ポテトチップス](https://www.amazon.co.jp/dp/B07BCHQ6HR)（形が変わる袋） | 4×16×21 cm・27 g | 24 |
| [森永ミルクキャラメル](https://www.amazon.co.jp/dp/B005UWIIZ2)（小箱） | 8.7×4.5×2.2 cm・60 g | 10 |
| [かご](https://www.monotaro.com/g/03015946/) | 内形 470×328×221 mm | 1 |
| [番号の箱](https://www.amazon.co.jp/dp/B08B5FJBF1) | 12.5 cm 角、口を開ける。前面に番号札 | 1〜6 番 |
| 番号の表示 | ノート PC かタブレットのスライド | 1 |

- かごには商品を混ぜて 20 個入れる（残りは予備）
- 判定は発表の 5 分の中（質疑は別に 2 分）。回数の制限はない。判定員が入ったのを見てから表示を進める
- 番号の順は全チーム共通で、事前に渡されない。同じ番号は 2 回続かない
- 表示はカメラで読む形だけ（機器とのデータ連携は不可）。表示器が使えないときは印刷したカード
- 台は会場の机（高さ約 70 cm）に白い布。箱・かご・表示の位置にテープで印。配置は当日案内

## G1

| 項目 | 内容 |
|---|---|
| ハンド | 片手だけ。Dex1-1（2 本指）か Manmaru AI 製。どちらかは当日案内。sim は Dex1-1 |
| PC1（運動制御） | 192.168.123.161 |
| PC2（開発用） | 192.168.123.164。`ssh unitree@192.168.123.164`（パスワードは AI 用コンテキスト） |
| 自分の PC | 192.168.123.x の固定 IP（例 .222）。DHCP はない |
| GPU | 提供なし。会場に Wi-Fi あり |

| モード | 入り方 | 使う場面 |
|---|---|---|
| Locked Standing | Damping の後に L2+↑ | 純正の操作で立たせる |
| Regular Mode | Locked Standing の後に R2+A | 純正の制御でバランスを取る。この状態で低レベル制御を始めない（崩れる） |
| Debug Mode | L2+R2 長押し | 外の PC から関節を直接制御する（吊った状態で） |
| Damping（停止） | L2+B（機体によっては L1+A。当日案内） | 緊急時・終わり。脱力して沈む |

## 守ること

- 開発中は吊り具に吊る。デモだけ外し、緊急停止を持ち、表示から約 5 m の線の内側で動かす
- 発表とレベル判定でのテレオペは禁止（学習データ集めは可）
- ファームウェアを更新しない。激しい動作をさせない。実機は 2 人以上で扱う
- 実機に指令を出すコードには、必ず止める処理を入れる。今の姿勢から少しずつ動かす。関節の範囲・速度・トルクに上限
- 制御のプログラムを止めてから電源を切る（動いたまま入れ直すと暴れることがある）
- 全身の力が抜けたら、プログラムを止めて電源を約 5 分切る。運営に声をかける
- 連続で動かすのは 1 時間未満が目安（バッテリー交換）
- 質問は Discord の #hht-3-qa
