"""Read-access conditions for EAL generation, reference validation and exports.

Permissions describe delivered inputs, not simulator authority. Physical action
and grader validation stay independent. ASPIRE's upstream tool surface must be
pinned by its integration; the EAL robot projection cannot certify that surface.
"""
from __future__ import annotations

import copy

OFFLINE_DATA_ENGINE = "offline_data_engine"
ONLINE_RUNTIME = "online_runtime"
ASPIRE_REFERENCE = "aspire_reference"
DEFAULT_AGENT_PROFILE = OFFLINE_DATA_ENGINE
AGENT_PROFILES = frozenset({OFFLINE_DATA_ENGINE, ONLINE_RUNTIME, ASPIRE_REFERENCE})


def validate_agent_profile(profile):
    if profile not in AGENT_PROFILES:
        raise ValueError(f"unknown EAL agent profile: {profile!r}")
    return profile


def information_contract(agent_profile=DEFAULT_AGENT_PROFILE):
    profile = validate_agent_profile(agent_profile)
    offline = profile == OFFLINE_DATA_ENGINE
    aspire = profile == ASPIRE_REFERENCE
    return {
        "schema": "fede.eal.information_access.v1",
        "agent_profile": profile,
        "condition_id": ("fede_offline_data_engine" if offline else
                         "aspire_pinned_upstream" if aspire else "downstream_online_runtime"),
        "information_regime": ("full_simulator_read" if offline else
                               "pinned_upstream_information_and_actions" if aspire else "robot_only"),
        "delivered_channels": ["world_fact", "robot_observable"] if offline else ["robot_observable"],
        "world_fact_read": offline,
        "robot_observable_read": True,
        "context_read": (["scene_structure", "task_structure", "authored_controllers",
                          "control_geometry", "native_task_predicates"] if offline else []),
        "recorded_channels": ["world_fact", "robot_observable"],
        "default_training_export_channels": ["robot_observable"],
        "upstream_boundary_pin_required": aspire,
        "upstream_boundary_scope": "upstream_observations_and_tools_unchanged" if aspire else None,
        "simulator_state_mutation": False,
        "grader_mutation": False,
        "native_physical_actions_required": True,
    }


def comparison_conditions():
    """Conditions differ deliberately; shared worlds do not imply matched inputs."""
    return {"aspire": information_contract(ASPIRE_REFERENCE),
            "cap": information_contract(OFFLINE_DATA_ENGINE)}


def resolve_request_profile(request):
    profile = validate_agent_profile(request.get("agent_profile", DEFAULT_AGENT_PROFILE))
    policy_profile = getattr(request.get("policy"), "agent_profile", profile)
    if policy_profile != profile:
        raise ValueError("policy wrapper and native request have different information profiles")
    expected = information_contract(profile)
    if "condition_id" in request and request["condition_id"] != expected["condition_id"]:
        raise ValueError("request experimental condition differs from its agent profile")
    if "information_contract" in request and request["information_contract"] != expected:
        raise ValueError("request information contract differs from its agent profile")
    return profile


def annotate_condition(result, agent_profile=DEFAULT_AGENT_PROFILE):
    """Return detached condition metadata without modifying native outcomes."""
    value = copy.deepcopy(dict(result))
    contract = information_contract(agent_profile)
    value.update(agent_profile=contract["agent_profile"], condition_id=contract["condition_id"],
                 information_contract=contract)
    return value
