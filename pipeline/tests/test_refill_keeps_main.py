from types import SimpleNamespace as N

from plypipe.stages.sfm import _grown_from


def model(names):
    return N(images={i: N(name=n, has_pose=True) for i, n in enumerate(names)})


def test_a_bigger_unrelated_model_does_not_replace_the_one_refill_grew():
    reg = {f"a{i}" for i in range(100)}
    grown = model([*reg, "a_new1", "a_new2"])
    other = model([f"b{i}" for i in range(500)])  # one short clip re-cut densely: bigger, but none of the old frames
    m, names = _grown_from({0: other, 1: grown}, reg)
    assert m is grown and len(names) == 102


def test_a_round_that_loses_old_frames_is_refused():
    reg = {f"a{i}" for i in range(100)}
    shrunk = model([f"a{i}" for i in range(80)] + [f"n{i}" for i in range(200)])
    assert _grown_from({0: shrunk}, reg) == (None, set())
