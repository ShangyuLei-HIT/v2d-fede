from copy import deepcopy

from fede.eal.sorting_replay import compare_sorting_initial_state


def state():
    return {"epoch": 1, "time": 10., "qpos": [0., 0., .8, 1., 0., 0., 0., .1],
        "qvel": [0.] * 7, "ctrl": [0.], "physics_valid": True,
        "objects": {"p": {"position": [0., 0., .8], "quaternion_wxyz": [1., 0., 0., 0.],
            "hand_contacts": [], "support_contacts": ["feed_trough"], "support_force_n": {"feed_trough": 4.}}},
        "logistics_cycle": {"running": False, "events": []}}


def test_native_initial_comparison_uses_sorting_units_but_cannot_certify_T1():
    source, cold = state(), state()
    cold["epoch"] = 2
    cold["qpos"][0] = .0009
    cold["qpos"][3] = -1.
    cold["objects"]["p"]["support_force_n"]["feed_trough"] += .04
    report = compare_sorting_initial_state(source, cold)
    assert report["status"] == "pass"
    assert report["scope"] == "native_initial_state_only"
    assert report["native_t1_certified"] is False
    assert report["determinism_tier"] is None
    cold["qpos"][7] += .002
    assert compare_sorting_initial_state(source, cold)["status"] == "fail"


def test_contact_identity_and_applied_effort_require_exact_match():
    source = state()
    for change in ("contact", "control", "missing"):
        cold = deepcopy(source)
        if change == "contact":
            cold["objects"]["p"]["support_contacts"] = ["floor"]
        elif change == "control":
            cold["ctrl"][0] = .00001
        else:
            del cold["objects"]["p"]
        assert compare_sorting_initial_state(source, cold)["status"] == "fail"


def test_empty_or_nonfinite_state_cannot_pass():
    assert compare_sorting_initial_state({}, {})["status"] == "fail"
    source = state()
    source["qvel"][0] = float("nan")
    assert compare_sorting_initial_state(source, source)["status"] == "fail"
