"""Put small changes from branch toba/pick-check into an ik_pick.py that has local changes of its own (so it cannot be
checked out from the branch). Each change is an exact text replacement; a change whose old text is not there exactly
once is left out and said so. The file is copied to <name>.bak-<time> before anything is written.

  python patch_ik_pick.py <path to ik_pick.py> [--hang] [--look] [--dry]

--hang  carry and place as high as the held item reaches below the fingertips (pick_target.hang_below / clearances)
--look  name SAM3 masks by the head-camera product classifier (pick_target.name_by_look): a part-hidden caramel box is found
--dry   say what would change, write nothing
Needs pick_target.py (and for --look core/product_classifier.py) from the same branch next to it.
"""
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
        res["look_renamed"] = PT.name_by_look(rgb, obs, found, segment.points)
        res["time"]["sam3_s"] = round(time.time() - t, 2)'''),
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1 or not ({"--hang", "--look"} & set(sys.argv)):
        sys.exit(__doc__)
    path = args[0]
    text = open(path, encoding="utf-8").read()
    new, done = text, 0
    for flag, changes in (("--hang", HANG), ("--look", LOOK)):
        if flag not in sys.argv:
            continue
        if all(b in new for _, b in changes):
            print(f"{flag}: already there")
            continue
        if any(new.count(a) != 1 for a, _ in changes):
            print(f"{flag}: the text to replace was not found exactly once: left out, nothing of it changed")
            continue
        for a, b in changes:
            new = new.replace(a, b)
        done += 1
        print(f"{flag}: {len(changes)} place(s) changed")
    if new == text or "--dry" in sys.argv:
        print("nothing written")
        return
    compile(new, path, "exec")        # a file that does not parse is never written
    backup = f"{path}.bak-{time.strftime('%H%M%S')}"
    shutil.copy(path, backup)
    open(path, "w", encoding="utf-8").write(new)
    print(f"written; the file as it was: {backup}")


if __name__ == "__main__":
    main()
