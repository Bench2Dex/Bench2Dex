import pytest

from success.custom import task_42_trash_disposal as task


CAN = "obj_122_trashcan_6"
BOTTLE = "obj_080_bottle_3"
PEEL = "obj_341_banana_peel_1"


def _scene():
    return {
        CAN: {"pose_world": [0, 0.17, 0.91, 0, 0, 0, 1], "qpos": {"joint_1": 0.05}},
        BOTTLE: {"pose_world": [0, 0.048, 0.79, 0, 0, 0, 1]},
        PEEL: {"pose_world": [0.05, 0.25, 0.82, 0, 0, 0, 1]},
        "obj_349_paper_low_2": {"pose_world": [-0.04, 0.17, 0.85, 0, 0, 0, 1]},
    }


def test_open_lid_permits_placement_but_not_terminal_success():
    states = _scene()
    states[CAN].update(joint_names=["joint_0", "joint_1"], qpos=[0, 2.094])
    ctx = {}
    assert task.check_success(states, ctx, {"phase": "stage", "object": BOTTLE})
    assert not task.check_success(states, ctx, {})
    states[CAN]["qpos"][1] = 0.05
    assert task.check_success(states, ctx, {})
    del states[CAN]["qpos"]
    assert not task.check_success(states, ctx, {})


@pytest.mark.parametrize("phase", ["placed", "stage"])
@pytest.mark.parametrize("shift", [(0.16, 0), (0, 0.25), (0, -0.25)])
def test_item_beside_above_or_below_can(phase, shift):
    states = _scene()
    states[BOTTLE]["pose_world"][0] += shift[0]
    states[BOTTLE]["pose_world"][2] += shift[1]
    assert not task.check_success(states, {}, {"phase": phase, "object": BOTTLE})
    assert not task.check_success(states, {}, {})


def test_rotated_bottle_center_moves_with_container():
    states = _scene()
    states[BOTTLE]["pose_world"] = [0, 0.292, 0.79, 0, 0, 1, 0]
    for state in states.values():
        state["pose_world"][0] += 0.3
    assert task.check_success(states, {}, {})
    states[BOTTLE]["lin_vel_world"] = [0.3, 0, 0]
    assert task.check_success(states, {}, {"phase": "placed", "object": BOTTLE})
    assert not task.check_success(states, {}, {"phase": "stage", "object": BOTTLE})
    assert not task.check_success(states, {}, {})
