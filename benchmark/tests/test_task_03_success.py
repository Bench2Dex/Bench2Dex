import math

import pytest

from success.custom import task_03_wine_glass_plate_balance as task


def _scene():
    states = {}
    h = math.sqrt(0.5)
    for i, x in enumerate((0.38, -0.12, -0.62), 1):
        states[f"obj_029_plate_{i}"] = {"pose_world": [x, 0.4, 0.75, 0, 0, 0, 1]}
        states[f"obj_194_wineglass_{i}"] = {"pose_world": [x, 0.4, 0.76, h, 0, 0, h]}
    return states


def test_authored_plates_and_moved_plates_in_any_order():
    states = _scene()
    assert task.check_success(states, {}, {})
    states["obj_029_plate_1"]["pose_world"][0] += 0.3
    assert not task.check_success(states, {}, {})
    states["obj_194_wineglass_1"]["pose_world"][0] += 0.3
    first, last = task.GLASS_IDS[0], task.GLASS_IDS[-1]
    states[first], states[last] = states[last], states[first]
    assert task.check_success(states, {}, {})


def test_stale_targets_do_not_count_as_plates():
    states = _scene()
    for glass, x in zip(task.GLASS_IDS, (0.58, 0.08, -0.42)):
        states[glass]["pose_world"][:2] = [x, 0.25]
    assert not task.check_success(states, {}, {"phase": "one_placed"})


@pytest.mark.parametrize("case", ["duplicate", "hover", "tipped", "moving"])
def test_invalid_third_glass_cannot_latch(case):
    states = _scene()
    glass = states[task.GLASS_IDS[2]]
    if case == "duplicate":
        glass["pose_world"][0] = 0.38
    elif case == "hover":
        glass["pose_world"][2] += 0.2
    elif case == "tipped":
        glass["pose_world"][3:] = [0, 0, 0, 1]
    else:
        glass["lin_vel_world"] = [0.3, 0, 0]
    assert task.check_success(states, {}, {"phase": "two_placed"})
    assert not task.check_success(states, {}, {"phase": "three_placed"})
    assert not task.check_success(states, {}, {})


def test_missing_plate_does_not_default_to_success():
    states = _scene()
    del states["obj_029_plate_1"]
    assert not task.check_success(states, {}, {})
