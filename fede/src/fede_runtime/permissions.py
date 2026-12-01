"""Information access profiles for offline generation and downstream execution."""

from __future__ import annotations

OFFLINE_DATA_ENGINE = "offline_data_engine"
ONLINE_RUNTIME = "online_runtime"
OMNISCIENT_PROMPT = "P0+P1+P2"
ROBOT_PROMPT = "P0+P1"
OFFLINE_READ_APIS = frozenset({"world_fact", "robot_observable", "scene_metadata", "task_context"})


def information_access(*, agent_profile=None, program_privilege=None, prompt_privilege=None):
    """Resolve a recorded profile; an explicit perceived program stays restricted.

    ``omniscient`` is a human-friendly alias for the offline Data Engine role.
    Profiles grant read access only. Native actions and frozen graders retain
    their existing validation and replay boundaries.
    """
    profile = agent_profile or (ONLINE_RUNTIME if program_privilege == "perceived" else OFFLINE_DATA_ENGINE)
    if profile == "omniscient":
        profile = OFFLINE_DATA_ENGINE
    if profile not in {OFFLINE_DATA_ENGINE, ONLINE_RUNTIME}:
        raise ValueError("agent_profile must be offline_data_engine or online_runtime")
    program = program_privilege or ("P2" if profile == OFFLINE_DATA_ENGINE else "perceived")
    prompt = prompt_privilege or (OMNISCIENT_PROMPT if profile == OFFLINE_DATA_ENGINE else ROBOT_PROMPT)
    if program not in {"P2", "perceived"}:
        raise ValueError("program_privilege must be P2 or perceived")
    if prompt not in {ROBOT_PROMPT, OMNISCIENT_PROMPT}:
        raise ValueError("prompt_privilege must be P0+P1 or P0+P1+P2")
    if profile == ONLINE_RUNTIME and (program != "perceived" or prompt != ROBOT_PROMPT):
        raise ValueError("online_runtime may read robot knowledge only")
    if profile == OFFLINE_DATA_ENGINE and program != "P2":
        raise ValueError("offline_data_engine requires P2 world-fact access")
    return {
        "schema": "fede.information_access.v1",
        "agent_profile": profile,
        "program_privilege": program,
        "prompt_privilege": prompt,
        "world_fact_read": profile == OFFLINE_DATA_ENGINE,
        "robot_knowledge_read": True,
        "simulator_mutation": False,
        "grader_mutation": False,
    }


def campaign_information_access(config, options=None):
    options = options or {}
    execution = config.get("execution", {})
    generation = config.get("generation", {})
    # A cell can deliberately switch role (e.g. a robot-only ablation of an
    # offline campaign). Do not inherit the other role's resolved defaults.
    role_override = "agent_profile" in options or "program_privilege" in options
    profile = options.get("agent_profile") if role_override else execution.get("agent_profile")
    program = options.get("program_privilege") if role_override else execution.get("program_privilege")
    prompt = options.get("prompt_privilege") if role_override else generation.get("prompt_privilege")
    if "prompt_privilege" in options:
        prompt = options["prompt_privilege"]
    return information_access(agent_profile=profile, program_privilege=program, prompt_privilege=prompt)
