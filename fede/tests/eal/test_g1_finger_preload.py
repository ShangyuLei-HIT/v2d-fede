"""Source bounds and measured tactile feedback, without any physics claim."""
import numpy as np

from fede.eal.g1_tote_grasp_probe import G1ToteGraspProbe


def probe():
    return G1ToteGraspProbe({"goal": {"old_bin_id": "old", "spare_bin_ids": []},
        "workcell": {"nominal_totes": [{"id": "old", "position_xyz": [0., 1., 1.],
            "rotation_xyzw": [0., 0., 0., 1.], "half_extents_xyz": [.3, .2, .21]}]}})


def contact(side, digit, mean=5., peak=5., object_id="old"):
    return {"robot_link": side + "_hand_" + digit + "_1_link", "object_id": object_id,
            "normal_mean_n": mean, "normal_peak_step_n": peak}


def test_empty_space_closure_has_source_rate_bound_and_original_maximum_ray():
    p = probe()
    opening = p.hand_positions(.575)
    q = previous = dict(opening)
    bounds = p.hand_positions(1.1)
    for i in range(500):
        refs, ready = p.gentle_closure.step(q, {"available": True, "pairs": []}, .1, i * .1)
        assert not ready
        for name, value in refs.items():
            assert abs(value - previous[name]) <= .002000001
            assert min(opening[name], bounds[name]) <= value <= max(opening[name], bounds[name])
        q = previous = refs


def test_native_impulse_overshoot_is_a_controller_stop_not_a_grip_confirmation():
    p = probe()
    q = p.hand_positions(.575)
    before, _ = p.gentle_closure.step(q, {"available": True, "pairs": []}, .1, 0.)
    refs, ready = p.gentle_closure.step(before, {"available": True,
        "pairs": [contact("right", "thumb", 459., 34677.)]}, .1, .1)
    assert not ready and p.gentle_closure.report["status"] == "overpressure_stop"
    for name in refs:
        assert (refs[name] - before[name]) * (p.hand_positions(1.1)[name] - q[name]) <= 1e-12


def test_unknown_tactile_force_and_another_box_cannot_confirm_opposition():
    p = probe()
    q = p.hand_positions(.575)
    refs, ready = p.gentle_closure.step(q, {"available": False}, .1, 0.)
    assert refs == q and not ready
    rows = [contact(side, digit, object_id="another") for side in ("left", "right") for digit in ("thumb", "index")]
    for i in range(10):
        refs, ready = p.gentle_closure.step(q, {"available": True, "pairs": rows}, .1, i * .1)
        q = refs
        assert not ready


def test_body_palm_drift_pauses_finger_loading_even_with_real_opposition():
    p = probe()
    q = p.hand_positions(.575)
    rows = [contact(side, digit) for side in ("left", "right") for digit in ("thumb", "index", "middle")]
    for i in range(10):
        refs, ready = p.gentle_closure.step(q, {"available": True, "pairs": rows}, .1, i * .1)
    assert ready
    previous = dict(refs)
    refs, ready = p.gentle_closure.step(q, {"available": True, "pairs": rows}, .1, 1., palms_stable=False)
    assert refs == previous and not ready


def test_close_holds_measured_world_palms_and_lift_starts_from_actual_closed_frames():
    p = probe()
    actual = {side: np.eye(4) for side in ("left", "right")}
    actual["left"][:3, 3] = [.2, .8, 1.3]
    actual["right"][:3, 3] = [-.2, .81, 1.305]
    p.phase, p.close_frames = "close", actual
    closed = p._phase_targets()
    for side in actual:
        np.testing.assert_array_equal(closed[side]["position"], actual[side][:3, 3])
    p.phase, p.lift_start_frames = "lift", actual
    lifting = p._phase_targets()
    # This fixture is the floor-only workcell: its existing source controller
    # uses an 8 cm lift. Keep checking the measured closed-palm origin without
    # imposing the elevated workcell's old 10 cm policy on the floor condition.
    for side in actual:
        np.testing.assert_allclose(lifting[side]["position"], actual[side][:3, 3] + [0., 0., .08])
