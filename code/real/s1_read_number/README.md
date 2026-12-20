# s1_read_number — display and box map to the conductor

[日本語](README.ja.md)

`send_task.py` reads the display's order ("product → box number") and sends it to the conductor (`code/real/s6_integration/` on `main`, see its `TASK_API.md`) as `POST /task`. The conductor finds the boxes itself ("Scan boxes" on its page); with `--boxes` this program also sends where the numbered boxes stand as `POST /boxes`, which overwrites the conductor's own scan. It reads the head camera and the conductor's state only; it never commands the robot.

The reading itself is the sort loop's perception in `../s6_integration/`: `perceive_display.read` for the display (called by `perceive_vlm.read_order`: the LLM copies the screen's text and says where the screen is, then reads the screen again cut out and enlarged if a part is missing; EasyOCR in Japanese and English on Thor when the LLM is not set or does not answer, `DISPLAY_OCR=0` turns it off; the product and the number come only from the copied text, a digit marked as the box such as "→ 4番" first, never the digits of 53g or 12粒), and `perceive_geometry.find_boxes`, `perceive_vlm.read_box_numbers` and `perceive_geometry.number_in_row` for the boxes.

## Run (Thor)

```bash
export VLM_BASE_URL=https://<pod>-8000.proxy.runpod.net/v1 VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct VLM_API_KEY=<key>
python code/real/s1_read_number/send_task.py                 # conductor at 127.0.0.1:8070
python code/real/s1_read_number/send_task.py --once --dry-run   # one round, print what would be sent
python code/real/s1_read_number/send_task.py --boxes            # also the box map
python code/real/s1_read_number/send_task.py --boxes-only       # only the box map
python code/real/s1_read_number/send_task.py --display 0        # the display through USB camera 0
```

| Option | What it does |
|---|---|
| `--url` | the conductor's page (default `http://127.0.0.1:8070`) |
| `--display` | where the display is seen: `head` (default), a USB camera index, or an image file |
| `--frame f.npz` | a saved head frame (`rgb`, `depth`, `K`, and `q` or `T_base_cam`) instead of the camera |
| `--stable N` | the same reading N times in a row is the order (default 2) |
| `--boxes-every S` | seconds between box maps (default 10) |
| `--dry-run` | print, send nothing |
| `--allow-real` | also send tasks while the page is in Real |

## When it sends

- **Boxes** (only with `--boxes` or `--boxes-only`): every numbered box in view, as the opening centre at the top of its flaps, pelvis frame. A box outside what the conductor accepts (x −0.1 to 0.9, y −0.8 to 0.8, z −0.6 to 0.9 m) is left out and named on the terminal, since one such box makes the conductor refuse the whole request.
- **Task**: when the same order is read `--stable` times in a row, no task is running, and the order differs from the last one sent or the display showed something else in between.
- **Only in Sim**: tasks are sent only while the conductor's page is in Sim, unless `--allow-real` is given. Switching the page to Real stays the operator's decision.
- **Head frames**: the waist angles come from the conductor's `GET /api/state`. A frame taken while the waist moved more than 0.01 rad is not used.

## Open points

- **Pose for looking**: the conductor holds the waist while it waits at the init pose. In which pose the display and the boxes are looked at has to be agreed with the conductor's owner.
- **Table to the right**: on the real robot the boxes were measured about 0.9 m to the right (y ≈ −0.9 m). That is outside the y range the conductor accepts.
