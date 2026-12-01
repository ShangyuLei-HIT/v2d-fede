import pytest

from fede.eal.cap_bridge import wrap_policy
from fede.eal.information_access import information_contract, resolve_request_profile


def test_default_generation_and_default_training_exports_are_different_views():
    contract = information_contract()
    assert contract["delivered_channels"] == ["world_fact", "robot_observable"]
    assert contract["default_training_export_channels"] == ["robot_observable"]
    assert not contract["simulator_state_mutation"] and not contract["grader_mutation"]


def test_native_profile_mismatch_is_rejected_before_execution():
    policy = wrap_policy(lambda obs: None, "logistics_sorting", agent_profile="online_runtime")
    with pytest.raises(ValueError, match="different information profiles"):
        resolve_request_profile({"policy": policy})
    assert resolve_request_profile({"policy": policy, "agent_profile": "online_runtime"}) == "online_runtime"


def test_aspire_is_not_relabeled_as_downstream_online():
    aspire, online = information_contract("aspire_reference"), information_contract("online_runtime")
    assert aspire["condition_id"] != online["condition_id"]
    assert aspire["upstream_boundary_pin_required"]
    assert not online["upstream_boundary_pin_required"]
