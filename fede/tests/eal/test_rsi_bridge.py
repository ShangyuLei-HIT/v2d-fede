from __future__ import annotations

import pytest

from fede.eal.rsi_bridge import (
    episode_spec,
    execute_episode,
    result_row,
    task_binding,
    task_robot_binding,
)


def test_both_eal_tasks_have_frozen_rsi_bindings():
    assert task_binding("sorting").backend == "isaac_logistics"
    assert task_binding("tote").robot == "pal_tiago_dual"


def test_episode_spec_is_public_and_versioned():
    spec = episode_spec("logistics_sorting", seed=23001, scene="small", embodiment=None)
    # The default must use the canonical native deployment id, not the legacy
    # compatible-URDF label retained inside TASK_BINDINGS.
    assert spec["embodiment"] == "g1_dex3"
    assert spec["schema"] == "fede.eal.rsi.episode_spec.v1"
    assert spec["native_validation_required"] is True
    assert "world_fact" not in spec
    assert spec["agent_profile"] == "offline_data_engine"
    assert spec["information_contract"]["world_fact_read"] is True


def test_cross_robot_episode_uses_task_specific_native_dispatch():
    sorting = episode_spec("logistics_sorting", seed=23001, scene="small", embodiment="pal_tiago_dual")
    assert sorting["backend"] == "isaac_logistics"
    assert sorting["embodiment"] == "pal_tiago_dual"
    tote = episode_spec("tote_exchange", seed=23001, scene="small", embodiment="g1_dex3")
    assert tote["backend"] == "isaac_tote_exchange"
    assert tote["embodiment"] == "g1_dex3"
    with pytest.raises(ValueError, match="unsupported EAL task/embodiment pair"):
        episode_spec("logistics_sorting", seed=23001, scene="small", embodiment="unknown_robot")
    assert task_robot_binding("tote_exchange", "pal_tiago_dual").backend == "isaac_tote_exchange"


def test_pending_native_receipt_cannot_become_a_success_metric():
    spec = episode_spec("tote_exchange", seed=23002, scene="base")
    row = result_row({"status": "native_validation_pending", "failure_class": "native_backend_not_attached"}, spec=spec, revision_id="r001")
    assert row["execution_complete"] is False
    assert row["success"] is None
    assert row["outcome"] is None
    assert row["condition_id"] == "fede_offline_data_engine"


def test_invalid_task_is_rejected():
    with pytest.raises(ValueError):
        task_binding("robotwin_place_empty_cup")


def test_execute_episode_keeps_pending_adapter_inconclusive():
    class PendingAdapter:
        def __init__(self):
            self.closed = False

        def start_episode(self, spec):
            return {"status": "native_validation_pending", "failure_class": "no_kit"}

        def close_episode(self):
            self.closed = True

    adapter = PendingAdapter()
    row = execute_episode(adapter, episode_spec("tote_exchange", seed=23002, scene="base"),
                          revision_id="r001", request={"attempt_id": "a0"})
    assert row["execution_complete"] is False and row["success"] is None
    assert adapter.closed


def test_rsi_propagates_offline_access_and_records_condition_without_flattening_channels():
    class Adapter:
        closed = False

        def start_episode(self, spec):
            assert spec["information_contract"]["recorded_channels"] == ["world_fact", "robot_observable"]
            return {"status": "available"}

        def run_attempt(self, request):
            assert request["agent_profile"] == "offline_data_engine"
            assert request["information_contract"]["world_fact_read"] is True
            return {"status": "valid", "task_success": False, "agent_profile": request["agent_profile"]}

        def close_episode(self):
            self.closed = True

    adapter = Adapter()
    row = execute_episode(adapter, episode_spec("tote", seed=1, scene="base"),
                          revision_id="cap_rsi_v1", request={"attempt_id": "a"})
    assert row["information_contract"]["condition_id"] == "fede_offline_data_engine"
    assert adapter.closed


def test_rsi_cannot_relabel_native_result_as_the_other_information_condition():
    spec = episode_spec("tote", seed=1, scene="base")
    with pytest.raises(ValueError, match="different information profile"):
        result_row({"status": "valid", "agent_profile": "online_runtime"}, spec=spec, revision_id="r")
    with pytest.raises(ValueError, match="different information contract"):
        result_row({"status": "valid", "information_contract": {"world_fact_read": False}}, spec=spec, revision_id="r")


def test_offline_rsi_feedback_keeps_both_recorded_channels_and_frozen_predicates():
    native = {"status": "valid", "task_success": False,
              "observations": [{"sample_id": "s1", "world_fact": {"parcel_position": [1., 2., 3.]},
                                "robot_observable": {"joint_positions": [0.25]}}],
              "task_verdict": {"predicate": "native_scan_and_retirement"}}
    row = result_row(native, spec=episode_spec("sorting", seed=1, scene="small"), revision_id="rsi")
    feedback = row["data_engine_evidence"]
    assert feedback["observations"][0]["world_fact"] == native["observations"][0]["world_fact"]
    assert feedback["observations"][0]["robot_observable"] == {"joint_positions": [0.25]}
    assert feedback["task_verdict"] == native["task_verdict"]
    feedback["observations"][0]["world_fact"]["parcel_position"][0] = 999.
    assert native["observations"][0]["world_fact"]["parcel_position"][0] == 1.
    for profile in ("online_runtime", "aspire_reference"):
        public = result_row(native, spec=episode_spec("sorting", seed=1, scene="small", agent_profile=profile),
                            revision_id="public")
        assert "data_engine_evidence" not in public
