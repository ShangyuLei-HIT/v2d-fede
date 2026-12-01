"""Single-hand transport preserves the compact grasp until scanner approach.

These control-flow regressions do not claim native physical success.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from logistics_benchmark import scripted
from logistics_benchmark.tools import check_manipulation, diagnose_logistics_isaac


def setup_transport(monkeypatch, navigation_codes, regrasp_code="OK"):
    calls, notes = [], []
    context = SimpleNamespace(carried={"right": {"state": "verified"}})
    cell = SimpleNamespace(
        backend=SimpleNamespace(snapshot=lambda: object()), context=context,
        label_ids={"parcel_target": 7}, scan_bounds=np.array([[-.2, 0., .7], [.2, .4, 1.1]]),
        note=lambda kind, **values: notes.append((kind, values)),
    )

    def skill(name, arguments):
        calls.append(name)
        return {"skill": name, "code": "OK"}

    def navigate(session, arguments, *, evidence_name):
        calls.append("navigate")
        code = navigation_codes.pop(0)
        session.outcome["steps"].append({"skill": "navigate", "code": code})
        if code == "CARRY_CLEARED":
            context.carried.clear()
        return code == "OK"

    def regrasp(session, backend, target, hand):
        calls.append("regrasp")
        result = {"skill": "pick", "code": regrasp_code,
                  "message": "floor target below calibrated arm reach"}
        session.outcome["steps"].append(result)
        if regrasp_code == "OK":
            context.carried[hand] = {"state": "verified"}
        return regrasp_code == "OK"

    def orient(*args, **kwargs):
        calls.append("orient")
        # Stop at this boundary: a failed scanner alignment must still fail.
        return False

    cell.skill = skill
    monkeypatch.setattr(check_manipulation, "target_click", lambda *args: (1, 1))
    monkeypatch.setattr(check_manipulation, "normalized", lambda *args: [500, 500])
    monkeypatch.setattr(scripted, "_scan_approach", lambda cell: (np.zeros(2), 1.0))
    monkeypatch.setattr(diagnose_logistics_isaac, "navigate_with_recovery", navigate)
    monkeypatch.setattr(diagnose_logistics_isaac, "regrasp_once", regrasp)
    monkeypatch.setattr(diagnose_logistics_isaac, "orient_label_up", orient)
    return cell, calls, notes


@pytest.mark.parametrize("codes,expected", [
    (["OK"], ["pick", "navigate", "orient"]),
    (["CARRY_CLEARED", "OK"], ["pick", "navigate", "regrasp", "navigate", "orient"]),
])
def test_alignment_is_required_after_transport_without_rotating_before_gait(monkeypatch, codes, expected):
    cell, calls, notes = setup_transport(monkeypatch, codes)
    with pytest.raises(scripted.ScriptError, match="intake alignment could not be verified"):
        scripted.single_hand_sort(cell, "parcel_target")
    assert calls == expected
    assert notes[0][1]["alignment_phase"] == "after_transport"
    assert notes[0][1]["scanner_alignment_required"] is True


def test_unreachable_regrasp_preserves_real_failure_and_never_resumes_motion(monkeypatch):
    cell, calls, _ = setup_transport(monkeypatch, ["CARRY_CLEARED"], "UNREACHABLE")
    with pytest.raises(scripted.ScriptError, match="UNREACHABLE") as caught:
        scripted.single_hand_sort(cell, "parcel_target")
    assert calls == ["pick", "navigate", "regrasp"]
    assert caught.value.verdict["code"] == "single_carry_recovery_failed"
    evidence = caught.value.verdict["evidence"]
    assert evidence["last_skill_result"]["code"] == "UNREACHABLE"
    assert evidence["initial_navigation_code"] == "CARRY_CLEARED"
    assert evidence["carry_record_present"] is False


def test_uncertain_hold_never_opens_or_replaces_the_carry(monkeypatch):
    cell, calls, _ = setup_transport(monkeypatch, ["HOLD_UNCERTAIN"])
    with pytest.raises(scripted.ScriptError, match="HOLD_UNCERTAIN") as caught:
        scripted.single_hand_sort(cell, "parcel_target")
    assert calls == ["pick", "navigate"]
    assert caught.value.verdict["evidence"]["carry_record_present"] is True


def test_support_release_preflight_uses_current_rgbd_geometry(monkeypatch):
    from logistics_benchmark.runtime.skills import place

    cell, calls, _ = setup_transport(monkeypatch, ["OK"])
    points = np.array([[0., .1, .7]])
    frame = SimpleNamespace(depth=np.ones((7, 7)), labels=np.full((7, 7), 9),
                            point=lambda u, v: points[0], target_points=lambda label: points)
    cell.backend.snapshot = lambda: frame
    # This reproduces the native packet split: Measurement has no RGB-D
    # target_points; a caller selecting it would crash support_release.
    cell.backend.measure = lambda: SimpleNamespace()
    cell.context.planning = lambda: None
    cell.label_ids["belt_platform"] = 9
    cell.objects = {"parcel_target": {"barcode": {"size_m": [.06, .04]}}}
    monkeypatch.setattr(diagnose_logistics_isaac, "orient_label_up", lambda *a, **k: True)
    seen = []

    def prepare(arguments, selected, current, planning):
        seen.append(current.target_points(9))
        assert current is selected is frame
        return SimpleNamespace(pre_joints=np.zeros(7), point=points[0])

    monkeypatch.setattr(place, "prepare", prepare)
    monkeypatch.setattr(scripted, "wait_for_sort", lambda cell, parcel: "native_sort_pending")
    assert scripted.single_hand_sort(cell, "parcel_target") == "native_sort_pending"
    assert len(seen) == 1
    assert calls == ["pick", "navigate", "place"]


def test_support_pixel_sampling_is_deterministic_and_evenly_capped():
    pixels = [(float(i), i, i) for i in range(762)]
    selected = scripted._bounded_support_pixels(pixels)
    assert len(selected) == 128
    assert selected[0] == pixels[0]
    assert selected[-1] == pixels[-1]
    assert selected == scripted._bounded_support_pixels(list(reversed(pixels)))


def heading_recovery_cell(monkeypatch, after_turn_reachable=True):
    cell, calls, notes = setup_transport(monkeypatch, ["OK", "OK"])
    before, after = object(), object()
    captures = iter([before, before, after])  # pick, first placement, after real turn
    cell.backend.snapshot = lambda: next(captures)
    monkeypatch.setattr(diagnose_logistics_isaac, "orient_label_up",
                        lambda *a, **k: calls.append("orient") or True)
    monkeypatch.setattr(scripted, "_single_support_pixels", lambda *a: [(0.1, 1, 1)])
    observed = []

    def choice(cell, hand, frame, pixels, **kwargs):
        observed.append(frame)
        if frame is after and after_turn_reachable:
            return ({"hand": hand}, SimpleNamespace(point=np.ones(3)), .1), {}
        return None, {"UNREACHABLE": 1}

    monkeypatch.setattr(scripted, "_single_place_choice", choice)
    turn = {"goal_xy_m": [0., 0.], "yaw": .4, "snap": False,
            "loaded": True, "skip_departure": True}
    monkeypatch.setattr(scripted, "_single_place_heading", lambda *a: (turn, []))
    monkeypatch.setattr(scripted, "wait_for_sort", lambda *a: "sort_pending")
    return cell, calls, notes, observed, before, after


def test_heading_recovery_requires_fresh_alignment_and_actual_placement_plan(monkeypatch):
    cell, calls, _, observed, before, after = heading_recovery_cell(monkeypatch)
    assert scripted.single_hand_sort(cell, "parcel_target") == "sort_pending"
    assert calls == ["pick", "navigate", "orient", "navigate", "orient", "place"]
    assert observed == [before, after]


def test_failed_actual_heading_preflight_never_executes_predicted_release(monkeypatch):
    cell, calls, _, observed, before, after = heading_recovery_cell(monkeypatch, False)
    with pytest.raises(scripted.ScriptError, match="no reachable support pixel") as caught:
        scripted.single_hand_sort(cell, "parcel_target")
    assert calls == ["pick", "navigate", "orient", "navigate", "orient"]
    assert observed == [before, after]
    assert caught.value.verdict["code"] == "single_placement_unreachable"
    assert caught.value.verdict["evidence"]["rejected"][-1]["placement_refusals"] == {
        "UNREACHABLE": 1}


def test_rejected_heading_candidates_stop_without_additional_motion(monkeypatch):
    cell, calls, _, _, _, _ = heading_recovery_cell(monkeypatch)
    monkeypatch.setattr(scripted, "_single_place_heading",
                        lambda *a: (None, [{"reason": "COLLISION"}]))
    with pytest.raises(scripted.ScriptError) as caught:
        scripted.single_hand_sort(cell, "parcel_target")
    assert calls == ["pick", "navigate", "orient"]
    assert caught.value.verdict["evidence"]["rejected"][0]["heading_rejections"] == [
        {"reason": "COLLISION"}]


def test_heading_carry_failure_never_releases(monkeypatch):
    cell, calls, _, _, _, _ = heading_recovery_cell(monkeypatch)
    navigations = iter(["OK", "HOLD_UNCERTAIN"])

    def navigate(session, arguments, **kwargs):
        calls.append("navigate")
        code = next(navigations)
        session.outcome["steps"].append({"skill": "navigate", "code": code})
        return code == "OK"

    monkeypatch.setattr(diagnose_logistics_isaac, "navigate_with_recovery", navigate)
    with pytest.raises(scripted.ScriptError, match="HOLD_UNCERTAIN") as caught:
        scripted.single_hand_sort(cell, "parcel_target")
    assert calls == ["pick", "navigate", "orient", "navigate"]
    assert caught.value.verdict["code"] == "single_placement_heading_failed"


def test_heading_prediction_keeps_captured_cloud_and_actual_state_immutable():
    from logistics_benchmark.runtime.primitives.observations import Frame, NavigationMap

    torso = np.eye(4)
    torso[:3, 3] = [1.1, 2., .8]
    frame = Frame(1, 2, 3., np.zeros((3, 3, 3), dtype=np.uint8), np.ones((3, 3)),
                  np.eye(3), np.eye(4), torso, np.array([1., 2., 0.]), np.zeros(29), {},
                  np.zeros((3, 3), dtype=int), NavigationMap(np.zeros((3, 3)), np.eye(3), .05))
    predicted = scripted._single_heading_frame(frame, np.pi / 2)
    np.testing.assert_allclose(predicted.world_torso[:3, 3], [1., 2.1, .8])
    np.testing.assert_array_equal(predicted.world_camera, frame.world_camera)
    np.testing.assert_array_equal(predicted.depth, frame.depth)
    np.testing.assert_array_equal(frame.world_torso, torso)
    np.testing.assert_array_equal(frame.base_pose, [1., 2., 0.])


def test_heading_prediction_requires_current_sensor_retention():
    settings = SimpleNamespace(grasp=object())
    planning = SimpleNamespace(carried={"right": {"label": 7}}, settings=settings)
    frame = SimpleNamespace(hands={"right": SimpleNamespace(retained=lambda settings: False)})
    cell = SimpleNamespace(context=SimpleNamespace(planning=lambda: planning))
    turn, rejected = scripted._single_place_heading(cell, "right", frame, [])
    assert turn is None
    assert rejected == [{"reason": "current hand retention is unavailable"}]


@pytest.mark.parametrize("failure", ["endpoint", "collision", "map"])
def test_heading_prediction_keeps_endpoint_collision_and_map_gates(monkeypatch, failure):
    from logistics_benchmark.runtime.helpers import collision
    from logistics_benchmark.runtime.skills import navigate, place
    from logistics_benchmark.runtime.skills.contract import SkillFailure

    settings = SimpleNamespace(grasp=object(), collision=SimpleNamespace(joint_step=.1),
                               motion=SimpleNamespace(arrival_angle=.1, stop_distance=.03,
                                                      arrival_distance=.1))
    planning = SimpleNamespace(carried={"right": {"label": 7}}, settings=settings, arms={})
    frame = SimpleNamespace(hands={"right": SimpleNamespace(retained=lambda settings: True)},
                            base_pose=np.zeros(3), arm_joints=lambda side: np.zeros(7))
    cell = SimpleNamespace(context=SimpleNamespace(planning=lambda: planning))
    monkeypatch.setattr(scripted, "_single_heading_frame", lambda *a: frame)
    monkeypatch.setattr(scripted, "_single_place_choice",
                        lambda *a, **k: (({"hand": "right"}, object(), .1), {}))
    monkeypatch.setattr(place, "prepare", lambda *a: SimpleNamespace(
        pre_joints=None if failure == "endpoint" else np.zeros(7)))
    monkeypatch.setattr(collision, "Clearance", lambda *a: SimpleNamespace(
        violation=lambda joints: "payload intersects fixture" if failure == "collision" else None))

    def map_check(*args):
        assert failure == "map", "an earlier failed gate must stop prediction"
        raise SkillFailure("NO_ROUTE", "base cell occupied at unchanged radius")

    monkeypatch.setattr(navigate, "prepare", map_check)
    turn, rejected = scripted._single_place_heading(cell, "right", frame, [])
    assert turn is None
    assert len(rejected) == 4
    expected = {"endpoint": "placement unreachable", "collision": "payload intersects fixture",
                "map": "NO_ROUTE"}[failure]
    assert all(expected in row["reason"] for row in rejected)
