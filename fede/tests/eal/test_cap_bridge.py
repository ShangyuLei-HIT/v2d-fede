from __future__ import annotations

import pytest

from fede.eal.cap_bridge import binding, validate_policy, wrap_policy


def test_task_bindings_match_native_policy_shapes():
    assert binding("logistics_sorting").callback_arity == 1
    assert binding("tote_exchange").callback_arity == 2


def test_sorting_policy_is_defensively_copied_and_validated():
    seen = []
    def policy(actor):
        seen.append(actor)
        actor["joint_positions"][0] = 99
        return {"seconds": 0.02, "base_velocity": [0.0, 0.0, 0.0]}

    wrapped = wrap_policy(policy, "logistics_sorting", agent_profile="online_runtime")
    actor = {"joint_positions": [0.1], "joint_velocities": [0.0]}
    command = wrapped(actor)
    assert command["seconds"] == pytest.approx(0.02)
    assert actor["joint_positions"] == [0.1]
    assert seen[0] != actor


def test_tote_requires_public_task_and_rejects_privileged_or_unknown_fields():
    def good(actor, public):
        return {"hold_ticks": 1}
    assert validate_policy(good, "tote_exchange").backend == "isaac_tote_exchange"
    with pytest.raises(TypeError):
        wrap_policy(lambda actor: {"hold_ticks": 1}, "tote_exchange")
    with pytest.raises(ValueError, match="privileged"):
        wrap_policy(lambda actor, public: {"hold_ticks": 1}, "tote_exchange", agent_profile="online_runtime")(
            {"world_fact": {}}, {})
    with pytest.raises(ValueError, match="unsupported"):
        wrap_policy(lambda actor, public: {"teleport": True}, "tote_exchange", agent_profile="online_runtime")({}, {})


def test_policy_rejects_nonfinite_values():
    wrapped = wrap_policy(lambda actor, public: {"hold_ticks": float("nan")}, "tote_exchange", agent_profile="online_runtime")
    with pytest.raises(ValueError, match="non-finite"):
        wrapped({}, {})


def test_offline_profile_requires_split_world_and_robot_channels_and_online_stays_restricted():
    def offline(actor):
        assert actor["world_fact"]["objects"]["parcel"]["position"] == [1.0, 2.0, 3.0]
        assert actor["robot_observable"]["joint_positions"] == [0.1]
        return {"seconds": 0.02, "base_velocity": [0.0, 0.0, 0.0]}

    wrapped = wrap_policy(offline, "logistics_sorting", agent_profile="offline_data_engine")
    result = wrapped({"world_fact": {"objects": {"parcel": {"position": [1.0, 2.0, 3.0]}}},
                         "robot_observable": {"joint_positions": [0.1]}})
    assert result["seconds"] == 0.02
    with pytest.raises(ValueError, match="separate world_fact"):
        wrap_policy(offline, "logistics_sorting", agent_profile="offline_data_engine")({"world_fact": {}})
    with pytest.raises(ValueError, match="privileged"):
        wrap_policy(lambda actor: {"seconds": 0.02}, "logistics_sorting", agent_profile="online_runtime")({"world_fact": {}})


def test_default_cap_policy_reads_both_channels_and_frozen_controller_predicates():
    original = {"world_fact": {"pose": [1., 2., 3.], "contacts": ["parcel"]},
                "robot_observable": {"joint_positions": [0.1]},
                "scene": {"task_structure": "full"}, "controller_geometry": {"limits": [1.]}}
    seen = []

    def policy(observation):
        seen.append(observation["world_fact"]["pose"][:])
        observation["world_fact"]["pose"][0] = 999.
        observation["robot_observable"]["joint_positions"][0] = 999.
        observation["controller_geometry"]["limits"][0] = 999.
        return {"seconds": 0.02}

    wrapped = wrap_policy(policy, "logistics_sorting")
    assert wrapped(original) == {"seconds": 0.02}
    assert seen == [[1., 2., 3.]]
    assert original["world_fact"]["pose"][0] == 1.
    assert original["robot_observable"]["joint_positions"] == [0.1]
    assert original["controller_geometry"]["limits"] == [1.]
    assert wrapped.agent_profile == "offline_data_engine"
    assert wrapped.information_contract["condition_id"] == "fede_offline_data_engine"
    assert binding("logistics_sorting").as_dict()["forbidden_policy_keys"] == []
    assert binding("logistics_sorting").observation_channel == "separate_world_and_robot"


def test_aspire_keeps_separate_condition_and_rejects_added_world_channel():
    wrapped = wrap_policy(lambda obs: {"seconds": 0.02}, "logistics_sorting", agent_profile="aspire_reference")
    assert wrapped({"joint_positions": [0.]}) == {"seconds": 0.02}
    assert wrapped.information_contract["condition_id"] == "aspire_pinned_upstream"
    assert wrapped.information_contract["upstream_boundary_pin_required"] is True
    with pytest.raises(ValueError, match="privileged"):
        wrapped({"world_fact": {}, "robot_observable": {}})


def test_online_public_task_cannot_smuggle_world_fact_channel():
    wrapped = wrap_policy(lambda obs, task: {"hold_ticks": 1}, "tote_exchange", agent_profile="online_runtime")
    with pytest.raises(ValueError, match="public task"):
        wrapped({}, {"nested": {"world_fact": {}}})
