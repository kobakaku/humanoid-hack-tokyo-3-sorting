# Information from the organizers

[日本語](README.ja.md)

Key points of the organizers' documents (as of 2026-12-18, in Japanese). The originals are the latest.

| Document | Contents |
|---|---|
| [Development guide](https://docs.google.com/document/d/1NfWB5netN2j6-VPjlBMgow8MndPR083Uc_Sm0v2wdmo/edit) | What to bring, rules, submission, presentation order, document list |
| [Task conditions](https://docs.google.com/document/d/1_E0pF8qRNkDkin8Qha-lGaCeyh5PTVsNcmRDrEMkro8/edit) | Levels and rules |
| [Task items](https://docs.google.com/document/d/1U0IDeoh1R_RwfBYTVKLQPR1noYknkv4KwJCaVUlC2O4/edit) | Photos, sizes, weights |
| [G1 context for AI](https://docs.google.com/document/d/1liNWs8Q6Jk8cvhKHODGzz10FvF4nlrQGvmGjsKPWj8U/edit) | Network, modes, coding rules |
| [G1 procedures](https://docs.google.com/document/d/1DK0Ujg7t4MotFctuY3TWP9fjlTrFuK5hS8V265FanH0/edit) | Start, stop, battery (draft) |
| [Renting a GPU](https://docs.google.com/document/d/1NmF0OT0tIFmTNABibptMgpPBCm_o9c13RRP4XT-ylqg/edit) | Vast.ai |

## Schedule

| When | What |
|---|---|
| Sat 12/19 11:25 | G1 lecture (connection and operation) |
| Sun 12/20 14:00 | Submission deadline ([form](https://tally.so/r/o9B7AX): summary, repo URL, slides, demo video). No submission, no award |
| Sun 12/20 15:05 | Presentations. Pickers is 2nd |

- Robot time is booked in 30-minute slots, about 8 hours per team. The task 2 G1 is shared with 東西ピッカーズ
- If the repo is private, invite the organizers' account as a collaborator

## Task 2: sorting by the display

Take one item from the basket and put it in the box whose number is shown. Repeat.

| Level | Goal |
|---|---|
| L1 | Take one item from the basket and put it on the table |
| L2 | Put one item into the box with the displayed number |
| L3 | Put 5 items in a row into the right boxes, following the display |

| Object | Size, weight | Count |
|---|---|---|
| [Pringles S can](https://www.amazon.co.jp/dp/B0BD73VYKB) (rolling cylinder) | 73 mm dia., 117 mm tall, 85 g | 12 |
| [Koikeya chips bag](https://www.amazon.co.jp/dp/B07BCHQ6HR) (soft bag) | 4×16×21 cm, 27 g | 24 |
| [Morinaga caramel box](https://www.amazon.co.jp/dp/B005UWIIZ2) | 8.7×4.5×2.2 cm, 60 g | 10 |
| [Basket](https://www.monotaro.com/g/03015946/) | inside 470×328×221 mm | 1 |
| [Numbered boxes](https://www.amazon.co.jp/dp/B08B5FJBF1) | 12.5 cm cubes, open top, number card on the front | 1 to 6 |
| Number display | slides on a laptop or tablet | 1 |

- 20 mixed items go in the basket (the rest are spares)
- Judging is within the 5-minute presentation (questions take 2 more minutes), any number of tries. The judge moves the display on after seeing the item go in
- The number order is the same for all teams and not given in advance. The same number never comes twice in a row
- The robot must read the display with its camera (no data link to the device). Printed cards if the display fails
- Table: venue desk, about 70 cm high, white cloth. Tape marks for the boxes, basket and display. Layout is given on the day

## G1

| Item | Value |
|---|---|
| Hand | One hand only: Dex1-1 (2 fingers) or a Manmaru AI gripper, told on the day. Use Dex1-1 in sim |
| PC1 (motion control) | 192.168.123.161 |
| PC2 (development) | 192.168.123.164. `ssh unitree@192.168.123.164` (password in the AI context document) |
| Our PC | static IP in 192.168.123.x (e.g. .222). No DHCP |
| GPU | Not provided. Venue Wi-Fi available |

| Mode | How | Use |
|---|---|---|
| Locked Standing | L2+Up after Damping | Stand with the stock controller |
| Regular Mode | R2+A after Locked Standing | Stock balance controller. Never start low-level control here (it collapses) |
| Debug Mode | Hold L2+R2 | Direct joint control from an external PC (on the gantry) |
| Damping (stop) | L2+B (L1+A on some robots, told on the day) | Emergency and end. The robot goes limp |

## Rules

- Hang on the gantry during development. Only the demo is off the gantry, with an emergency stop, inside a line about 5 m from the display
- No teleoperation in the presentation or level judging (allowed for collecting training data)
- No firmware updates, no violent motion. At least 2 people handle the robot
- Code that commands the robot must have a stop path. Move gradually from the current pose. Limit joint range, speed and torque
- Stop the control program before turning power off (restarting while it runs can make the robot jerk)
- If the whole body goes limp, stop the program and cut power for about 5 minutes; tell the staff
- Run under 1 hour at a time (battery swaps)
- Questions: Discord #hht-3-qa
