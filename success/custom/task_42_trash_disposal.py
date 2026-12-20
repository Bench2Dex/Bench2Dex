"""Task-specific success evaluator for 42_trash_disposal.

Supports phases via params:
  - phase: "terminal" (default) — all 3 objects inside trashcan, all static, trashcan upright, lid closed
  - phase: "stage" + object: "<id>" — single object inside trashcan + static + trashcan upright
  - phase: "placed" + object: "<id>" — single object inside trashcan only (for drop safety)
"""

from __future__ import annotations

import math
from typing import Any, Dict

from success.condition_evaluator import evaluate_conditions
from success.state_utils import get_joint_position, quat_rotate_vector


_TRASHCAN = 'obj_122_trashcan_6'

# Midpoints of the untransformed USD bounds, scaled as in scene 42.
# In particular the bottle and peel origins are outside their meshes.
_CENTERS = {
    "obj_341_banana_peel_1": (0.006444, -0.079223, 0.076800),
    "obj_349_paper_low_2": (0.000137, -0.000136, 0.0),
    "obj_080_bottle_3": (0.0, 0.121724, 0.119684),
}

# Approximate the fixed upright can by a cylinder inside the scaled
# exterior bounds (radius ~0.13 m, height ~0.28 m).
_RADIUS_M = 0.12
_HALF_HEIGHT_M = 0.13
_CLOSED_RAD = 0.05  # joint_1 lower limit and initial angle in scene 42
_LID_TOLERANCE_RAD = 0.15


def _inside(states: Dict[str, Any], obj_id: str) -> bool:
    if any(states.get(k, {}).get("pose_world") is None for k in (_TRASHCAN, obj_id)):
        return False
    x, y, z = quat_rotate_vector(states[obj_id], _CENTERS[obj_id])
    cx, cy, cz = states[_TRASHCAN]["pose_world"][:3]
    return math.hypot(x - cx, y - cy) < _RADIUS_M and abs(z - cz) < _HALF_HEIGHT_M


_STATIC = [
    {'type': 'object_static', 'object': 'obj_341_banana_peel_1', 'threshold': 0.05, 'check_angular': False},
    {'type': 'object_static', 'object': 'obj_349_paper_low_2', 'threshold': 0.05, 'check_angular': False},
    {'type': 'object_static', 'object': 'obj_080_bottle_3', 'threshold': 0.05, 'check_angular': False},
]

_TRASHCAN_UPRIGHT = [
    {'type': 'object_upright', 'object': _TRASHCAN, 'tolerance_deg': 30},
]



def _static_for(obj_id: str) -> list[dict]:
    return [c for c in _STATIC if c['object'] == obj_id]


def check_success(states: Dict[str, Any], ctx: Dict[str, Any], params: Dict[str, Any]) -> bool:
    phase = str(params.get("phase", "terminal"))

    if phase == "terminal":
        lid = get_joint_position(states.get(_TRASHCAN, {}), "joint_1", math.nan)
        return (
            abs(lid - _CLOSED_RAD) <= _LID_TOLERANCE_RAD
            and all(_inside(states, obj) for obj in _CENTERS)
            and evaluate_conditions(_STATIC + _TRASHCAN_UPRIGHT, states, ctx)
        )

    if phase not in ("stage", "placed"):
        raise ValueError(f"Unknown phase: {phase!r}")
    obj_id = str(params.get("object", ""))
    if obj_id not in _CENTERS:
        raise ValueError(f"Unknown object for {phase} phase: {obj_id!r}")
    if not _inside(states, obj_id):
        return False
    return phase == "placed" or evaluate_conditions(
        _static_for(obj_id) + _TRASHCAN_UPRIGHT, states, ctx
    )
