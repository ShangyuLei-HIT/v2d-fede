"""Explicit execution conditions for native Data Engine research rounds.

The sealed world/work-order matrix is unchanged. A research trial measures the
attached agent even when an engineering policy has not solved that world.
It still requires native startup, physical actions and unmodified predicates.
"""
from __future__ import annotations

import copy
import re

from .schema import sha256


def research_protocol(plan_hash):
    return {
        "schema": "fede.eal.data_engine_research_protocol.v1",
        "plan_hash": plan_hash,
        "execution_role": "round_evaluation",
        "native_startup_and_physics_required": True,
        "native_actions_and_frozen_predicates": True,
        "engineering_success_is_not_agent_admission": True,
        "budget_calibration_status": "uncalibrated_measured_during_research",
        "outer_agent_skill_and_initial_memory_frozen": True,
        "trial_local_detection_replanning_program_repair": True,
        "physical_recovery": "live_continue",
        "fresh_reset_is_new_physical_root": True,
        "test_feedback_to_outer_rsi": False,
        "outer_updates_require_sealed_round_and_development_evidence": True,
        "unsupported_provider_limits": "record_actual_capability_and_usage",
    }


def validate_research_protocol(value, *, plan_hash=None):
    if (not isinstance(value, dict)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", str(value.get("plan_hash", "")))):
        raise ValueError("native research execution requires an explicit registered protocol")
    expected = research_protocol(plan_hash or value["plan_hash"])
    if value != expected:
        raise ValueError("native research protocol changed its physical, RSI or holdout boundaries")
    return copy.deepcopy(value)


def research_actor_request(request):
    """Opt in only with a source-bound agent, work order, budget and root ID."""
    protocol = request.get("research_protocol")
    if protocol is None:
        return False
    from .comparison_campaign import verify_agent_sources

    integration = request.get("agent_integration") or {}
    if integration.get("plan_hash") != protocol.get("plan_hash"):
        raise ValueError("research protocol must bind the attached matrix plan")
    validate_research_protocol(protocol, plan_hash=integration.get("plan_hash"))
    verify_agent_sources(integration)
    binding = request.get("execution_binding") or {}
    if (request.get("mode") != "attempt" or request.get("reference") is not False
            or not request.get("policy") or request.get("actions") or request.get("source")
            or not request.get("effective_budget") or not request.get("work_order")
            or binding.get("execution_role") != "round_evaluation"
            or not binding.get("physical_episode_id")
            or request.get("agent_profile") != integration.get("agent_profile")
            or request.get("research_protocol_hash") != sha256(protocol)):
        raise ValueError("research execution is limited to an attached native Agent trial")
    return True
