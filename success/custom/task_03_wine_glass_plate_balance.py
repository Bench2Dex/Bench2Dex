"""Success evaluator for 03_wine_glass_plate_balance.

Match upright glasses to distinct plates at their current poses, in any order.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict

from success.condition_evaluator import evaluate_conditions
from success.state_utils import quat_rotate_vector, world_axis_from_pose


GLASS_IDS = ("obj_194_wineglass_1", "obj_194_wineglass_2", "obj_194_wineglass_3")

PLATE_IDS = ("obj_029_plate_1", "obj_029_plate_2", "obj_029_plate_3")
# Local XY midpoint of the plate mesh at the scene scale (1.1).
PLATE_CENTER = (-0.012783, 0.000018, 0.0)
# The glass origin is at its base. The highest point on the plate is ~26 mm.
MAX_BASE_HEIGHT_M = 0.03
TOLERANCE_M = 0.10
UPRIGHT_TOLERANCE_DEG = 30.0
LOCAL_UPRIGHT_AXIS = "y"  # rpy_deg [90, 0, 0] rotates Y into world +Z


def _upright(states: Dict[str, Any], obj_id: str) -> bool:
    state = states.get(obj_id)
    if state is None or state.get("pose_world") is None:
        return False
    axis = world_axis_from_pose(state, LOCAL_UPRIGHT_AXIS)
    return axis[2] > math.cos(math.radians(UPRIGHT_TOLERANCE_DEG))


def _count_placed(states: Dict[str, Any]) -> int:
    """Count resting glasses with a one-to-one assignment to live plates."""
    if any(states.get(k, {}).get("pose_world") is None for k in GLASS_IDS + PLATE_IDS):
        return 0

    centers = [quat_rotate_vector(states[p], PLATE_CENTER) for p in PLATE_IDS]
    matches = []
    for glass in GLASS_IDS:
        static = {"type": "object_static", "object": glass, "threshold": 0.05, "check_angular": True}
        if not _upright(states, glass) or not evaluate_conditions([static], states, ctx={}):
            continue
        x, y, z = states[glass]["pose_world"][:3]
        matches.append({
            i for i, (px, py, pz) in enumerate(centers)
            if math.hypot(x - px, y - py) <= TOLERANCE_M and 0 < z - pz <= MAX_BASE_HEIGHT_M
        })

    return max(
        sum(i in candidates for i, candidates in zip(assignment, matches))
        for assignment in itertools.permutations(range(len(PLATE_IDS)), len(matches))
    )


def check_success(states: Dict[str, Any], ctx: Dict[str, Any], params: Dict[str, Any]) -> bool:
    phase = str(params.get("phase", "terminal"))

    if phase == "one_placed":
        return _count_placed(states) >= 1
    if phase == "two_placed":
        return _count_placed(states) >= 2
    if phase == "three_placed":
        return _count_placed(states) >= 3

    return _count_placed(states) == len(GLASS_IDS)
