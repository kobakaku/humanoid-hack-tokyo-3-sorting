"""GR00T N1.6 modality config for the G1 arms with Dex1-1 grippers (NEW_EMBODIMENT).

Matches unitree_IL_lerobot's Unitree_G1_Dex1_Mono dataset after convert_v3_to_v2.py and with
modality.json (next to this file) copied to <dataset>/meta/. State and action are 16 numbers:
left arm 7, right arm 7, left gripper, right gripper. One head camera (cam_high -> ego_view).
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

ARM = ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
GRIPPER = ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
KEYS = ["left_arm", "right_arm", "left_gripper", "right_gripper"]

g1_dex1_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=KEYS,
        action_configs=[ARM, ARM, GRIPPER, GRIPPER],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}

register_modality_config(g1_dex1_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
