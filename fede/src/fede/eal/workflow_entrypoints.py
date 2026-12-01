"""Static native entrypoints for immutable, separately bound TaskProgram plans."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .research_entrypoints import FrozenNativeAgent
from .schema import sha256

_agent = None


def _load():
    global _agent
    if _agent is None:
        native = Path(os.environ["FEDE_EAL_PROVIDER_TRACE_DIR"]).parent
        request = json.loads((native / "native_request.json").read_text())
        bundle = json.loads((native.parent / "candidate_resources.json").read_text())
        agent = bundle.get("agent")
        profile = {"cap": "offline_data_engine", "aspire": "aspire_reference"}.get(agent)
        integration = request.get("agent_integration", {})
        if (profile is None or integration.get("agent") != agent
                or integration.get("agent_profile") != profile or request.get("agent_profile") != profile):
            raise ValueError("TaskProgram Agent/profile differs from the frozen native attachment")
        if sha256(bundle["configurations"]) != request["execution_binding"]["program_bundle_hash"]:
            raise ValueError("TaskProgram resources differ from the registered physical root")
        _agent = FrozenNativeAgent(agent, bundle["configurations"],
                                   request["execution_binding"]["program_bundle_hash"])
    return _agent


def cap_sorting(observation):
    return _load().sorting_policy(observation)


def run_sorting_program(native_api, public_task=None):
    return _load().run_sorting_program(native_api, public_task)


cap_sorting.run_sorting_program = run_sorting_program


def aspire_sorting(observation):
    return _load().sorting_policy(observation)


def tote(observation, public_task):
    return _load().tote_policy(observation, public_task)


def native_tote_factory(backend, output):
    return _load().native_tote_factory(backend, output)


tote.native_tote_factory = native_tote_factory


def record_native_feedback(feedback, *, repair=True):
    return _load().record_native_feedback(feedback, repair=repair)
