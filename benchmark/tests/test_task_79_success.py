from success.custom import task_79_bimanual_piano_melody as task


def _play(notes):
    piano = {"pose_world": [0, 0, 0, 0, 0, 0, 1]}
    states = {"obj_325_piano_1": piano}
    ctx = {}
    for left, right in notes:
        piano["qpos"] = {f"joint_{k}_to_1": 0.005 for k in (left, right)}
        task.check_success(states, ctx, {})
        piano["qpos"] = {}
        task.check_success(states, ctx, {})
    return task.check_success(states, ctx, {})


def test_outer_octaves_play_twinkle_in_c():
    # White keys in increasing X order, including B and the following C.
    bass = [16, 17, 18, 19, 21, 22, 23, 24]
    treble = [31, 32, 33, 34, 35, 36, 38, 39]
    assert _play([(bass[i], treble[i]) for i in (0, 0, 4, 4, 5, 5, 4)])


def test_e_e_b_b_c_c_b_is_not_the_requested_melody():
    assert not _play([(18, 33)] * 2 + [(23, 38)] * 2 + [(24, 39)] * 2 + [(23, 38)])
