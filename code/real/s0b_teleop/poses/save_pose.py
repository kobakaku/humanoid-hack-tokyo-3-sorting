"""Save the G1 joint state (rt/lowstate), the left Dex1-1 state and the rt/arm_sdk weight to saved/<name>.json. Read only: sends nothing.

  save_pose.py <name>          # e.g. save_pose.py above_basket
"""
import json, sys, time
from pathlib import Path
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
name = sys.argv[1] if len(sys.argv) > 1 else time.strftime("pose_%H%M%S")
ChannelFactoryInitialize(0, "enP2p1s0")
last = {}
subs = []
for topic, typ, key in [("rt/lowstate", LowState_, "st"), ("rt/arm_sdk", LowCmd_, "cmd"), ("rt/dex1/left/state", MotorStates_, "dex1_left")]:
    s = ChannelSubscriber(topic, typ); s.Init(lambda m, k=key: last.__setitem__(k, m), 10); subs.append(s)
time.sleep(1.5)
st = last["st"]
out = {"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "mode_machine": st.mode_machine,
       "q": [st.motor_state[i].q for i in range(29)],
       "left_arm_q_15_21": [st.motor_state[i].q for i in range(15, 22)],
       "right_arm_q_22_28": [st.motor_state[i].q for i in range(22, 29)],
       "waist_q_12_14": [st.motor_state[i].q for i in range(12, 15)],
       "dex1_left_q": last["dex1_left"].states[0].q if "dex1_left" in last else None,
       "arm_sdk_weight": last["cmd"].motor_cmd[29].q if "cmd" in last else None}
path = Path(__file__).resolve().parent / "saved" / f"{name}.json"
json.dump(out, open(path, "w"), indent=1)
print(path)
print(json.dumps({k: out[k] for k in ("left_arm_q_15_21", "waist_q_12_14", "dex1_left_q", "arm_sdk_weight")}))
