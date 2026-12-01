"""Independent stop-plant checks for the native position-drive gripper loop."""
from __future__ import annotations

import numpy as np
import pytest

from fede.eal.tiago_sorting_grasp_probe import TiagoSortingGraspProbe


def _stop_plant(stops, *, seconds=12., contact_evidence=True):
    controller = TiagoSortingGraspProbe(control_hz=60)
    controller.phase = "close"
    names = controller.profile["joint_groups"]["right_gripper"]
    measured = {name: controller.profile["joints"][name]["control_limits"][1] for name in names}
    rows = []
    for step in range(round(seconds * 60)):
        forces = {name.removesuffix("_joint") + "_link":
                  (.3 if contact_evidence and measured[name] <= stop + 1e-9
                   and stop > controller.profile["joints"][name]["control_limits"][0] + 1e-9 else 0.)
                  for name, stop in zip(names, stops)}
        values, ready = controller._finger_control(measured, 1 / 60, step / 60, forces)
        rows.append((dict(measured), dict(zip(names, values)), dict(controller.finger_blocked), ready))
        for name, reference, stop in zip(names, values, stops):
            measured[name] = max(stop, measured[name] + float(np.clip(reference - measured[name], -.006 / 60, .006 / 60)))
        if ready:
            break
    return controller, names, rows


def test_earlier_finger_stop_waits_gently_for_the_other_contact_before_pressurizing():
    controller, names, rows = _stop_plant([.035, .025])
    assert rows[-1][-1]
    waiting = [(q, ref) for q, ref, blocked, _ in rows if blocked[names[0]] and not blocked[names[1]]]
    assert waiting
    assert max(q[names[0]] - ref[names[0]] for q, ref in waiting) <= .00060001
    for measured, refs, _, _ in rows:
        for name, value in refs.items():
            low, high = controller.profile["joints"][name]["control_limits"]
            assert low <= value <= high
            assert measured[name] - value <= .00900001


def test_one_finger_reaching_its_empty_stroke_limit_cannot_confirm_bilateral_contact():
    probe = TiagoSortingGraspProbe(control_hz=60)
    names = probe.profile["joint_groups"]["right_gripper"]
    low = probe.profile["joints"][names[1]]["control_limits"][0]
    _, _, rows = _stop_plant([.035, low])
    assert not any(row[-1] for row in rows)


def test_loaded_motion_keeps_pressure_when_contact_motion_changes_encoder_velocity():
    controller, names, rows = _stop_plant([.035, .025])
    assert rows[-1][-1]
    controller.phase = "lift"
    moved = {name: rows[-1][0][name] + .001 for name in names}
    forces = {name.removesuffix("_joint") + "_link": 2. for name in names}
    values, _ = controller._finger_control(moved, .1, 20., forces)
    assert all(abs(moved[name] - target - .009) < 1e-9 for name, target in zip(names, values))


def test_measured_bilateral_object_contact_keeps_ramping_during_encoder_micro_motion():
    controller = TiagoSortingGraspProbe(control_hz=60)
    controller.phase = "close"
    names = controller.profile["joint_groups"]["right_gripper"]
    measured = dict.fromkeys(names, .04)
    forces = {name.removesuffix("_joint") + "_link": .5 for name in names}
    for step in range(300):
        # Loaded compliant contact moves the encoders, and remains physically
        # measured on both real actors. This must not be called contact loss.
        measured = {name: .04 + (1 if step % 2 else -1) * .00005 for name in names}
        _, ready = controller._finger_control(measured, 1 / 60, step / 60, forces)
    assert ready
    assert controller.finger_compression == .009
    assert all(controller.finger_blocked.values())


def test_static_joint_friction_without_object_contact_cannot_enable_pressure_or_grasp():
    controller, _, rows = _stop_plant([.035, .025], contact_evidence=False)
    assert not any(row[-1] for row in rows)
    assert controller.finger_compression == .0006


@pytest.mark.parametrize("forces", [None, {}, {"gripper_right_left_finger_link": 0.},
    {"gripper_right_left_finger_link": float("nan"), "gripper_right_right_finger_link": 0.},
    {"gripper_right_left_finger_link": -1., "gripper_right_right_finger_link": 0.}])
def test_missing_or_invalid_contact_force_is_not_an_observed_zero(forces):
    controller = TiagoSortingGraspProbe(control_hz=60)
    names = controller.profile["joint_groups"]["right_gripper"]
    with pytest.raises(ValueError, match="Both native finger"):
        controller._finger_control(dict.fromkeys(names, .03), 1 / 60, 0., forces)


def test_native_matrix_preserves_each_real_finger_actor_without_changing_hand_total():
    import sys
    from types import SimpleNamespace
    from fede.eal.scenes.embodiments import BENCHMARK
    sys.path.insert(0, str(BENCHMARK / "src"))
    from logistics_benchmark.runtime.backends.isaac import IsaacBackend

    class Core:
        def get_world_pose(self):
            return np.zeros(3), np.array([1., 0., 0., 0.])

        def get_linear_velocity(self):
            return np.zeros(3)

        get_angular_velocity = get_linear_velocity

    class View:
        calls = 0

        def get_contact_force_matrix(self, dt):
            self.calls += 1
            assert dt == .001
            return np.array([[[3., 4., 0.], [0., 0., 0.], [0., 0., 2.]]])

    backend = IsaacBackend.__new__(IsaacBackend)
    view = View()
    backend._views, backend._retired = {"parcel": (Core(), view)}, set()
    backend._objects = {"parcel": {"corners_local": np.zeros((8, 3))}}
    backend._contact_categories = [
        ("/World/Robot/gripper_right_left_finger_link", "hand", "right"),
        ("/World/Robot/gripper_right_right_finger_link", "hand", "right"),
        ("/World/Feed", "support", "feed")]
    backend._fixture_parts = {}
    backend.settings = SimpleNamespace(physics=SimpleNamespace(timestep=.001))
    parcel = backend._object_states()["parcel"]
    assert view.calls == 1
    assert parcel["hand_force_n"] == {"left": 0., "right": 5.}
    assert parcel["hand_link_force_n"] == {"gripper_right_left_finger_link": 5.,
                                           "gripper_right_right_finger_link": 0.}
    assert parcel["hand_link_force_xyz_n"] == {"gripper_right_left_finger_link": [3., 4., 0.],
                                              "gripper_right_right_finger_link": [0., 0., 0.]}
    assert "gripper_left_left_finger_link" not in parcel["hand_link_force_n"]
    assert parcel["support_force_n"] == {"feed": 2.}
    assert parcel["hand_link_force_evidence"]["rigid_actor_paths"][
        "gripper_right_left_finger_link"] == ["/World/Robot/gripper_right_left_finger_link"]


def test_budgeted_native_sorting_uses_the_actual_wrapped_contact_tracker(tmp_path):
    import sys
    from types import SimpleNamespace
    from fede.eal.scenes.embodiments import BENCHMARK
    sys.path.insert(0, str(BENCHMARK / "src"))
    from fede.eal.backends.isaac_sorting import IsaacSortingBackend
    from logistics_benchmark.evaluator import SortingEvaluator
    backend = IsaacSortingBackend.__new__(IsaacSortingBackend)
    backend.native = SimpleNamespace(scene=tmp_path, manifest={"objects": {"parcel": {}}},
                                     judgement_profile="realistic_v1")
    backend.target, backend.task_id = "parcel", "physical_sorting_single_v1"
    backend.episode = {"effective_budget": {"frozen": True}}
    evaluator = backend._evaluator()
    assert isinstance(evaluator, SortingEvaluator)
    assert evaluator.v3.contacts.require_native_timing is True
    backend.episode = {}
    assert backend._evaluator().v3.contacts.require_native_timing is False
