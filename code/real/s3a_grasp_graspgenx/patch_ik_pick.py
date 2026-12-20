"""Put small changes from branch toba/pick-check into an ik_pick.py that has local changes of its own (so it cannot be
checked out from the branch). Each change is an exact text replacement; a change whose old text is not there exactly
once is left out and said so. The file is copied to <name>.bak-<time> before anything is written.

  python patch_ik_pick.py <path to ik_pick.py> [--hang] [--look] [--look-basket] [--hint] [--soft-grip] [--approach] [--budget] [--dry]

--hang  carry and place as high as the held item reaches below the fingertips (pick_target.hang_below / clearances)
--look  name SAM3 masks by the head-camera product classifier (pick_target.name_by_look): a part-hidden caramel box is found
--look-basket  an ik_pick.py that already names the masks: also give the naming the basket (the wall strips are then no targets)
--hint  tell shape_grasps which product it is, also for the can and the caramel box (their known shapes are then fitted)
--soft-grip  ../s5_place/exec_pick.py: close on a can or a box with a limited force (the target stays --grip-squeeze past the fingers)
--approach  ../s0a_connect/approach_basket.py: look again for 3 s when the basket marker is missed, 8 rounds instead of 6
--budget  core/ikpick.py next to it: stop trying the grasps of one item after PICK_BUDGET seconds and go on to the next item
--dry   say what would change, write nothing
Needs pick_target.py (and for --look core/product_classifier.py) from the same branch next to it.
"""
import os
import shutil
import sys
import time

HANG = [
    ('''            place = carry = None
            if pick is not None and basket and a.carry_clear > 0:
                carry = plan_carry(Bik, pick["lift"][0][-1], np.array(g[pick["grasp"]][:3, :3], float), float(basket["rim"]), a.carry_clear, world_t)''',
     '''            place = carry = None
            carry_clear, place_clear = a.carry_clear, a.place_clear
            if pick is not None:   # how far this item reaches below the fingertips at this grasp: carry and place that much higher
                hang = PT.hang_below(pc_t, np.array(g[pick["grasp"]], float), key)
                carry_clear, place_clear = PT.clearances(hang)
                log["hang"] = {"m": round(hang, 3), "carry_clear": round(carry_clear, 3), "place_clear": round(place_clear, 3)}
            if pick is not None and basket and a.carry_clear > 0:
                carry = plan_carry(Bik, pick["lift"][0][-1], np.array(g[pick["grasp"]][:3, :3], float), float(basket["rim"]), carry_clear, world_t)'''),
    ('''                                   basket, [float(v) for v in a.place_up.split(",")], a.place_clear,
                                   qw=[joints[k] for k in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")])
                Bik.set_world(world_t)''',
     '''                                   basket, [float(v) for v in a.place_up.split(",")], place_clear,
                                   qw=[joints[k] for k in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")])
                if place["path"] is None and place_clear > a.place_clear:   # the arm does not reach that high over the box: as high as before
                    place = plan_place(Bik, q_carry, R_carry, [float(v) for v in a.place.split(",")], yaw,
                                       basket, [float(v) for v in a.place_up.split(",")], a.place_clear,
                                       qw=[joints[k] for k in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")])
                Bik.set_world(world_t)'''),
]
LOOK = [
    ('''                    found.append({"mask": m, "score": float(s), "item": k, "prompt": pr})
        res["time"]["sam3_s"] = round(time.time() - t, 2)''',
     '''                    found.append({"mask": m, "score": float(s), "item": k, "prompt": pr})
        res["look_renamed"] = PT.name_by_look(rgb, obs, found, segment.points, basket)
        res["time"]["sam3_s"] = round(time.time() - t, 2)'''),
]
LOOK_BASKET = [
    ('PT.name_by_look(rgb, obs, found, segment.points)', 'PT.name_by_look(rgb, obs, found, segment.points, basket)'),
]
HINT = [
    ('hint={"chips": "bag"}.get(key)', 'hint={"chips": "bag", "pringles": "cylinder", "caramel": "box"}.get(key)'),
]
APPROACH = [
    ('''            xyz, n, src = look()
            if xyz is None:
                print(f"round {r}: no basket marker seen in {N_FRAMES} frames: stop")
                break
''',
     '''            xyz, n, src = look()
            t_miss = time.monotonic()
            while xyz is None and time.monotonic() - t_miss < LOOK_AGAIN:   # standing still: a marker is missed for a moment after a step
                time.sleep(0.2)
                xyz, n, src = look()
            if xyz is None:
                print(f"round {r}: no basket marker seen in {LOOK_AGAIN:g} s: stop")
                break
'''),
    ("N_FRAMES = 3\n", "N_FRAMES = 3\nLOOK_AGAIN = 3.0              # no marker in N_FRAMES frames: stand and look again for at most this long [s]\n"),
    ('ap.add_argument("--rounds", type=int, default=6,', 'ap.add_argument("--rounds", type=int, default=8,'),
]
SOFT_GRIP = [
    ('''    ap.add_argument("--finger-empty-below", type=float, default=0.8,''',
     '''    ap.add_argument("--grip-squeeze", type=float, default=1.2, help="--cycle, --finger-items: while closing and holding, the Dex1-1 target is "
                    "never more than this far past where the fingers are [rad], so they press with a limited force instead of the motor's "
                    "full one (which dents a can); 0 = close fully as for a bag")
    ap.add_argument("--finger-empty-below", type=float, default=0.8,'''),
    ('''        held = f is not None and f >= a.finger_empty_below
        say(f"grip: {'no finger reading' if f is None else f'stopped at {f:.2f} rad'} after {dt:.1f} s -> {'held' if held else 'empty'}",
            "grip", angle=f, held=held)
        return held
''',
     '''        held = f is not None and f >= a.finger_empty_below
        say(f"grip: {'no finger reading' if f is None else f'stopped at {f:.2f} rad'} after {dt:.1f} s -> {'held' if held else 'empty'}",
            "grip", angle=f, held=held)
        if held and a.grip_squeeze > 0:   # hold it there with the limited force: every later HAND_CLOSED of this pick is this target
            globals()["HAND_CLOSED"] = max(0.0, float(f) - a.grip_squeeze)
            send(last["q"], HAND_CLOSED)
            print(f"grip: held with the target {HAND_CLOSED:.2f} rad ({a.grip_squeeze:g} rad past the fingers)", flush=True)
        return held
'''),
    ('''        t_close = time.monotonic()
        say("close"); line(last["q"], last["q"], HAND_OPEN, HAND_CLOSED, dur=a.close_s)
''',
     '''        t_close = time.monotonic()
        globals()["HAND_CLOSED"] = 0.0   # a soft grip of the pick before may have raised it
        say("close")
        if a.cycle and uses_finger(pl) and a.grip_squeeze > 0:
            # a can or a box: the same ramp, but the target stops --grip-squeeze past the measured fingers once they meet the item
            n_close = max(1, int(round(a.close_s / period)))
            for k_close in range(1, n_close + 1):
                f_now = finger_now()
                ramp = HAND_OPEN * (1.0 - k_close / n_close)
                send(last["q"], ramp if f_now is None else max(ramp, f_now - a.grip_squeeze)); time.sleep(period)
        else:
            line(last["q"], last["q"], HAND_OPEN, HAND_CLOSED, dur=a.close_s)
'''),
]
BUDGET = [
    ("MAX_GRASPS = 128 ", "PICK_BUDGET = 12.0      # one item's grasps are tried for at most this long [s]; then the next item gets its turn\nMAX_GRASPS = 128 "),
    ('''    for i in cand[:20]:
        tried += 1
''',
     '''    for i in cand[:20]:
        if time.time() - t0 > PICK_BUDGET:
            why.append({"stopped": f"{PICK_BUDGET:g} s spent on this item"})
            break
        tried += 1
'''),
]


def patch(path, flag, changes, dry):
    """Apply one set of changes to one file, all or nothing. -> what happened, as a line."""
    text = open(path, encoding="utf-8").read()
    if all(b in text for _, b in changes):
        return f"{flag}: already there"
    if any(text.count(a) != 1 for a, _ in changes):
        return f"{flag}: the text to replace was not found exactly once in {path}: left out, nothing changed"
    new = text
    for a, b in changes:
        new = new.replace(a, b)
    compile(new, path, "exec")        # a file that does not parse is never written
    if dry:
        return f"{flag}: {len(changes)} place(s) would change in {path}"
    backup = f"{path}.bak-{time.strftime('%H%M%S')}"
    shutil.copy(path, backup)
    open(path, "w", encoding="utf-8").write(new)
    return f"{flag}: {len(changes)} place(s) changed in {path}; the file as it was: {backup}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or not ({"--hang", "--look", "--look-basket", "--hint", "--soft-grip", "--approach", "--budget"} & set(sys.argv)):
        sys.exit(__doc__)
    path, dry = args[0], "--dry" in sys.argv
    core = os.path.join(os.path.dirname(os.path.abspath(path)), "core", "ikpick.py")
    mover = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "s5_place", "exec_pick.py")
    walker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "s0a_connect", "approach_basket.py")
    for flag, target, changes in (("--hang", path, HANG), ("--look", path, LOOK), ("--look-basket", path, LOOK_BASKET), ("--hint", path, HINT), ("--soft-grip", mover, SOFT_GRIP), ("--approach", walker, APPROACH), ("--budget", core, BUDGET)):
        if flag in sys.argv:
            print(patch(target, flag, changes, dry))


if __name__ == "__main__":
    main()
