"""Save the G1 joint state (rt/lowstate), the left Dex1-1 state and the rt/arm_sdk weight to saved/<name>.json. Read only: sends nothing.

  save_pose.py <name>          # e.g. save_pose.py above_basket
"""
import json
import sys
import time
from pathlib import Path

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from real.hand_feedback import HandFeedback

name = sys.argv[1] if len(sys.argv) > 1 else time.strftime("pose_%H%M%S")
ChannelFactoryInitialize(0, "enP2p1s0")
last = {}
feedback = HandFeedback()
hand = ChannelSubscriber("rt/dex1/left/state", MotorStates_)
hand.Init(feedback.update, 1)
subs = []
for topic, typ, key in [("rt/lowstate", LowState_, "st"), ("rt/arm_sdk", LowCmd_, "cmd")]:
    s = ChannelSubscriber(topic, typ); s.Init(lambda m, k=key: last.__setitem__(k, m), 10); subs.append(s)
time.sleep(1.5)
st = last["st"]
sample, problem = feedback.read()
if problem:
    print(f"Saving arm joints only: {problem}", file=sys.stderr)
out = {"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode_machine": st.mode_machine,
       "q": [st.motor_state[i].q for i in range(29)],
       "left_arm_q_15_21": [st.motor_state[i].q for i in range(15, 22)],
       "right_arm_q_22_28": [st.motor_state[i].q for i in range(22, 29)],
       "waist_q_12_14": [st.motor_state[i].q for i in range(12, 15)],
       "dex1_left_q": sample.q if sample else None,
       "arm_sdk_weight": last["cmd"].motor_cmd[29].q if "cmd" in last else None}
path = Path(__file__).resolve().parent / "saved" / f"{name}.json"
path.write_text(json.dumps(out, indent=1) + "\n")
print(path)
print(json.dumps({k: out[k] for k in ("left_arm_q_15_21", "waist_q_12_14", "dex1_left_q", "arm_sdk_weight")}))
