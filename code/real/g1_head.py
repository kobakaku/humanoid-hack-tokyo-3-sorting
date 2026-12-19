"""The G1's joint chain from the URDF, the head camera's optical frame, and one read of the joint angles.
Shared by the planner (s3a), the grasp check (s4) and grab.py. Reading only: sends nothing."""
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh.transformations as tra

URDF = Path(__file__).resolve().parents[2] / "external/unitree_ros/robots/g1_description/g1_29dof_mode_15_with_dex1_1.urdf"
R_LINK_OPT = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])  # optical (z fwd, x right, y down) in d435_link (x fwd)


def joint_T(name, q=0.0):
    j = ET.parse(URDF).getroot().find(f"joint[@name='{name}']")
    o = j.find("origin")
    T = tra.euler_matrix(*map(float, o.get("rpy", "0 0 0").split()), "sxyz")
    T[:3, 3] = list(map(float, o.get("xyz").split()))
    ax = j.find("axis")
    if ax is not None:
        T = T @ tra.rotation_matrix(q, list(map(float, ax.get("xyz").split())))
    return T


def lowstate():
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    ChannelFactoryInitialize(0, "enP2p1s0")
    got = []
    s = ChannelSubscriber("rt/lowstate", LowState_)
    s.Init(lambda m: got.append(m), 10)
    t0 = time.time()
    while not got and time.time() - t0 < 3:
        time.sleep(0.01)
    assert got, "no rt/lowstate"
    return np.array([got[-1].motor_state[i].q for i in range(29)])
