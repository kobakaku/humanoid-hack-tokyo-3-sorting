# Body moves: step to the basket, turn to the boxes

[日本語](BODY_MOVES.ja.md)

`body_moves.py` moves the G1's feet a little with Unitree's own gait (LocoClient velocity commands; the balance
control stays on). Two moves:

- `align_to_basket(measure, legs, keep, stopped)`: before a pick. Reads how far the basket is from the place where
  the left arm reaches into it, steps (at most 10 cm and 30 deg at a time), reads again; at most 3 steps. True when
  the basket is within 5 cm and 8 deg.
- `turn_body(deg, legs, keep, stopped, back=0.0)`: turns the whole body on the spot (+ = left), in pieces of at
  most 30 deg, each ended on the pelvis IMU's yaw. `back` steps straight back first.

Nothing is sent without `--go`.

## Try it alone

The G1 must be in its walking mode (the remote's sticks make it walk), on the hoist for the first runs, a person
at the remote. No other program may be sending on `rt/arm_sdk` (the script checks and refuses).

```
python body_moves.py step 0.05 0 0            # dry run: prints the step
python body_moves.py step 0.05 0 0 --go       # 5 cm forward
python body_moves.py turn -30 --go            # 30 deg to the right
python body_moves.py turn -90 --go            # to the boxes on the right; then  turn 90 --go  back
python body_moves.py align --stance DIR       # dry run: reads the basket, prints the first step
python body_moves.py align --stance DIR --go
```

`DIR` is the folder with `basket_stance.py` (branch `toba/auto-sort`, `code/real/s6_integration`).
Stop: Ctrl-C, or a line `stop` on stdin. The feet stop, then the arms are given back to Unitree's controller.

## Calling it from the mover

The mover (`exec_pick.py`) already holds the `ArmSdkSender`; only one program may send on `rt/arm_sdk`, so the
moves take the mover's sender and its way of holding the arm instead of opening their own:

```python
import body_moves as bm
legs = bm.Legs(sender)                              # once, after the sender has state
keep = lambda: send(q_now, hand_now)                # the mover's own send(): one arm command, arm as it is
stopped = lambda: rec.get("stop", False)            # the mover's Stop flag

bm.align_to_basket(measure, legs, keep, stopped)    # at init, before the frame for the plan is taken
...pick, check the grasp, back at init with the item...
bm.turn_body(-90, legs, keep, stopped)              # towards the boxes
...read the boxes again, place...
bm.turn_body(+90, legs, keep, stopped)              # back
bm.align_to_basket(measure, legs, keep, stopped)    # the turn back does not land exactly
```

`measure()` returns `(forward, left [m], turn [rad])` or `None`; `basket_stance.offset(frame)` gives exactly that.

Rules for the caller:

- The feet do not land exactly. Everything measured before a move in the pelvis frame (basket, boxes, a plan) is
  void after it: take a new frame and plan again.
- Move the feet only with the left arm at the init pose (hand above the basket rim) or higher. With the arm
  hanging down, the hand sweeps through the basket when the body turns in front of it: use `back=bm.BACK_OFF`.
- A turn of 90 deg takes about 10 s (three pieces, each with 1.5 s of standing still).

## What was checked

In simulation only (pelvis glides, the legs do not step): basket in front, six boxes in a row on the right, walk
error 15 % and 5 deg. 16 runs with the arm at the init pose: step to the basket, turn -90, turn +90, step again:
no contact of the robot with the basket, the chair or the table; after the turn back the body was within 10 deg,
and the second align brought the basket back into reach in 14 of 16 (the other two needed more than 3 steps).
With the arm hanging down, the hand touched the basket wall while turning unless the robot stepped 15 cm back first.

Not checked on the robot: whether the gait follows these small velocities, how far a step really goes, and how
much the body sways with an item in the hand.
