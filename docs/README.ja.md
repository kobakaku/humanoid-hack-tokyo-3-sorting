# アーキテクチャ

[English](README.md)

ロボットが表示の番号を読み、バラ積みのかごから商品を 1 個掴み、その番号の箱へ入れる。これを人の手なしで繰り返す。0 は会場での準備、1〜6 が自分で動く段。段ごとのページに、できるようになること・入力と出力・使うもの・完了の目安を書いた。

![状態遷移](images/states.svg)

| 段 | できるようになること |
|---|---|
| [0. 準備](steps/0-setup.ja.md) | 会場で 1〜6 を動かせる：0-A 接続、0-B 動作確認（テレオペ）、0-C キャリブレーション |
| [1. 番号の読み取り](steps/1-read-number.ja.md) | 次の商品をどの箱（1〜6）へ入れるかが分かる |
| [2. 商品と箱の検出](steps/2-find.ja.md) | 商品・かご・6 個の箱の位置が 3 次元で分かる |
| [3. 把持](steps/3-grasp.ja.md) | 商品を 1 個、グリッパーで持つ：[3-A. GraspGenX＋cuRobo](steps/3a-graspgenx.ja.md) か [3-B. VLA](steps/3b-vla.ja.md) |
| [4. 把持の確認](steps/4-check.ja.md) | 本当に持てているかが分かる |
| [5. 箱への配置](steps/5-place.ja.md) | 持った商品を、番号の箱へ落とす |
| [6. 統合](steps/6-integration.ja.md) | 1〜5 を人の手なしで繰り返し、失敗から戻る |

学習するのは、3 の選択肢の 1 つの VLA だけ。

## 機械

![機械](images/machines.svg)

重い処理は [Jetson Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/)。G1 の中の PC2 は頭のカメラを送るだけ。G1・Thor・Mac はスイッチで同じネットワーク（192.168.123.x）にし、[PICO](https://www.picoxr.com/global) はそこにつないだ Wi-Fi ルーターから入る。

ハッカソンの決まり（お題・レベル・日程）は [event/](event/README.ja.md)。

当日の担当は [team.ja.md](team.ja.md)。Jetson Thor は [setup/thor.ja.md](setup/thor.ja.md)、G1 の API とカメラは [setup/g1.ja.md](setup/g1.ja.md)、印刷するタグは [print/README.ja.md](print/README.ja.md)。
