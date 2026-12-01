"""Research execution keeps physical truth while allowing a failing baseline."""
import copy
import json

import pytest

from fede.eal.cap_bridge import wrap_policy
from fede.eal.comparison_campaign import integration_revision
from fede.eal.policy_feedback import LivePolicyFeedback
from fede.eal.research_protocol import research_actor_request, research_protocol
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from tools.run_eal_scene_native import validate_tote_worker_scope
from tools.run_eal_sorting_native import require_qualified_actor_scope


def request(tmp_path):
    source = tmp_path / "policy.py"
    source.write_text("def policy(observation):\n    return None\n")
    integration = {"agent_profile": "offline_data_engine", "plan_hash": "sha256:" + "1" * 64,
        "entrypoints": {"logistics_sorting": "policy:policy", "tote_exchange": "policy:policy"},
        "source_files": {str(source.resolve()): file_sha256(source)}}
    integration["revision_sha256"] = integration_revision(integration)
    protocol = research_protocol(integration["plan_hash"])
    return {"mode": "attempt", "reference": False, "policy": "policy:policy",
        "agent_profile": "offline_data_engine", "agent_integration": integration,
        "research_protocol": protocol, "research_protocol_hash": sha256(protocol),
        "effective_budget": {"provider_calls": 40}, "work_order": {"target_count": 1},
        "execution_binding": {"execution_role": "round_evaluation", "physical_episode_id": "root1"}}


def test_explicit_research_can_measure_unsolved_agents_without_qualification(tmp_path):
    value = request(tmp_path)
    assert research_actor_request(value)
    require_qualified_actor_scope(value)
    assert validate_tote_worker_scope(value) == "attempt"


@pytest.mark.parametrize("change", ["state_write", "test_to_outer", "changed_hash", "reference", "no_binding", "no_agent", "no_policy"])
def test_research_request_rejects_boundary_or_identity_changes(tmp_path, change):
    value = request(tmp_path)
    if change == "state_write":
        value["research_protocol"]["native_actions_and_frozen_predicates"] = False
    elif change == "test_to_outer":
        value["research_protocol"]["test_feedback_to_outer_rsi"] = True
    elif change == "changed_hash":
        value["research_protocol_hash"] = "sha256:" + "2" * 64
    elif change == "reference":
        value["reference"] = True
    elif change == "no_binding":
        value.pop("execution_binding")
    elif change == "no_agent":
        value.pop("agent_integration")
    else:
        value.pop("policy")
    with pytest.raises(ValueError):
        research_actor_request(value)


def test_legacy_actor_paths_still_require_qualification():
    value = {"mode": "attempt", "reference": False, "agent_profile": "aspire_reference", "policy": "policy:policy"}
    assert research_actor_request(value) is False
    with pytest.raises(ValueError, match="qualification"):
        require_qualified_actor_scope(value)
    with pytest.raises(ValueError, match="qualification"):
        validate_tote_worker_scope(value)


def test_repair_feedback_only_for_unapplied_commands_and_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(tmp_path / "provider_usage"))
    events = []

    def policy(obs):
        return {"seconds": .02}

    def feedback(event, repair=True):
        events.append(copy.deepcopy(event))

    policy.record_native_feedback = feedback
    wrapped = wrap_policy(policy, "logistics_sorting")
    reporter = LivePolicyFeedback(max_rejections=1)
    options = {"task": "logistics_sorting", "tick": 9, "action_index": 0}
    assert not reporter.rejected(wrapped, ValueError("bad duration"), {}, physics_unchanged=False, **options)
    assert reporter.rejected(wrapped, ValueError("bad duration"), {}, physics_unchanged=True, **options)
    assert not reporter.rejected(wrapped, ValueError("bad duration"), {}, physics_unchanged=True, **options)
    assert len(events) == 1 and events[0]["recovery_mode"] == "live_continue"
    assert events[0]["command_applied"] is False and events[0]["physics_advanced"] is False
    saved = json.loads((tmp_path / "native_live_repair_events.jsonl").read_text())
    assert saved == events[0]
