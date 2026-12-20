# 下半身の動き: かごへ寄る、箱の方へ体を回す

[English](BODY_MOVES.md)

`body_moves.py` は、Unitree の歩行(LocoClient の速度指令。バランス制御は入ったまま)で G1 の足を少しだけ動かします。動きは 2 つです。

- `align_to_basket(measure, legs, keep, stopped)`: つかむ前に使います。左腕が届く立ち位置からかごがどれだけずれているかを読み、1 歩(最大 10 cm・30 度)寄り、読み直します。最大 3 歩。かごが 5 cm・8 度以内に入れば True。
- `turn_body(deg, legs, keep, stopped, back=0.0)`: その場で体ごと回ります(+ が左)。1 回 30 度までに分け、骨盤の IMU の向きで止めます。`back` を渡すと、先にまっすぐ後ろへ下がります。

`--go` を付けない限り、ロボットには何も送りません。

## 単独で試す

G1 は歩行モード(リモコンのスティックで歩く状態)にし、最初は吊り具を付け、人がリモコンを持って見ていること。ほかのプログラムが `rt/arm_sdk` に送っていると始めません(スクリプトが確かめて断ります)。

```
python body_moves.py step 0.05 0 0            # 送らずに、1 歩の中身を表示
python body_moves.py step 0.05 0 0 --go       # 前へ 5 cm
python body_moves.py turn -30 --go            # 右へ 30 度
python body_moves.py turn -90 --go            # 右の箱の方へ。戻りは turn 90 --go
python body_moves.py align --stance DIR       # 送らずに、かごを読んで最初の 1 歩を表示
python body_moves.py align --stance DIR --go
```

`DIR` は `basket_stance.py` のあるフォルダです(枝 `toba/auto-sort` の `code/real/s6_integration`)。
止め方: Ctrl-C、または標準入力に `stop` の 1 行。足が止まり、その後、腕を Unitree の制御に返します。

## mover から呼ぶ

mover(`exec_pick.py`)は `ArmSdkSender` をすでに持っています。`rt/arm_sdk` に送れるのは 1 つのプログラムだけなので、この部品は自分で送信を開かず、mover の sender と腕の保ち方を受け取ります。

```python
import body_moves as bm
legs = bm.Legs(sender)                              # 1 回だけ。sender が状態を受け取った後
keep = lambda: send(q_now, hand_now)                # mover の send(): 腕を今のまま保つ指令を 1 回
stopped = lambda: rec.get("stop", False)            # mover の Stop の旗

bm.align_to_basket(measure, legs, keep, stopped)    # init の姿勢で、計画用の絵を撮る前
...つかむ、持てたか確かめる、物を持って init へ戻る...
bm.turn_body(-90, legs, keep, stopped)              # 箱の方へ
...箱を読み直す、置く...
bm.turn_body(+90, legs, keep, stopped)              # 戻る
bm.align_to_basket(measure, legs, keep, stopped)    # 戻りの回転はぴったりには決まらない
```

`measure()` は `(前, 左 [m], 回す [rad])` か `None` を返します。`basket_stance.offset(frame)` がそのまま使えます。

呼ぶ側の決まり:

- 足はぴったりには止まりません。動く前に骨盤の座標で測った物(かご、箱、計画)は、動いた後は使えません。絵を撮り直して計画し直します。
- 足を動かすのは、左腕が init の姿勢(手がかごの縁より上)か、それより高いときだけにします。腕を下ろしたままかごの前で回ると、手がかごの中を横切ります。そのときは `back=bm.BACK_OFF` を使います。
- 90 度の回転は約 10 秒かかります(3 回に分け、各回 1.5 秒静止)。

## 確かめたこと

シミュレーターだけです(骨盤が滑って動き、脚は踏みません)。かごは正面、6 箱は右に横一列、歩きの誤差は 15%・5 度。腕を init の姿勢にした 16 回で、かごへ寄る → 右へ 90 度 → 左へ 90 度 → もう一度寄る、を行いました。ロボットとかご・椅子・台の接触は 0 でした。戻った後の体の向きは 10 度以内で、2 回目の寄りでかごが届く範囲に戻ったのは 16 回中 14 回です(残り 2 回は 3 歩では足りませんでした)。
腕を下ろしたままだと、回るときに手がかごの壁に触れました。先に 15 cm 下がると触れませんでした。

実機ではまだ確かめていません: この小さな速度で歩行が動くか、1 歩が実際にどれだけ進むか、物を持ったときに体がどれだけ揺れるか。
