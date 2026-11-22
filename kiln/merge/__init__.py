"""Weight-space merging: task arithmetic, TIES, DARE, SLERP, soups, LoRA sums.

These methods need a shared architecture and, for task vectors, a shared base.
They do not need a training loop. LoRA-into-base merging itself is Chapter 54.
"""
from .state import apply_to_model, copy_state, state_add, state_scale, state_sub, tensor_dot, tensor_norm
from .task_arithmetic import apply_task_arithmetic, task_vector
from .ties import ties_merge
from .dare import dare_vector
from .slerp import slerp_states
from .soup import soup
from .lora_composite import add_lora_deltas, lora_delta

__all__ = [
    "apply_to_model", "copy_state", "state_add", "state_scale", "state_sub",
    "tensor_dot", "tensor_norm", "apply_task_arithmetic", "task_vector",
    "ties_merge", "dare_vector", "slerp_states", "soup",
    "add_lora_deltas", "lora_delta",
]
