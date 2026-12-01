"""CPU-only checks for custom Aspire CAP's offline/online information profiles."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from fede_runtime.permissions import information_access
from tools.fede.aspire_data_engine import AspireDataEngine
from tools.fede.aspire_information import OFFLINE_FUNCTIONS, OfflineInformation, source_context
from tools.fede.aspire_native_worker import (
    execute_public,
    public_api_documentation,
    validate_request,
)
from tools.fede.aspire_staged_generation import build_implementation_prompt, build_planner_prompt
from tools.fede.run_aspire_task_debug import Pilot


def test_custom_aspire_request_defaults_offline_and_online_remains_explicit():
    request = validate_request({"seed": 101, "source": "facts = world_fact()"})
    assert request["agent_profile"] == "offline_data_engine"
    assert request["information_access"]["world_fact_read"] is True
    online = validate_request({"seed": 101, "source": "print(1)", "agent_profile": "online_runtime"})
    assert online["program_privilege"] == "perceived" and online["prompt_privilege"] == "P0+P1"
    with pytest.raises(ValueError, match="robot knowledge only"):
        validate_request({"seed": 101, "source": "print(1)", "agent_profile": "online_runtime", "program_privilege": "P2"})
    assert "world_fact()" in public_api_documentation(agent_profile="offline_data_engine")
    assert "removes all native object poses" in public_api_documentation(agent_profile="online_runtime")


def test_offline_world_queries_are_current_copied_and_logged(tmp_path):
    state = SimpleNamespace(qpos=np.array([0.2]), qvel=np.zeros(1), body_xpos=np.array([[1., 2., 3.]]),
        ncon=1, contact=[SimpleNamespace(geom1=1, geom2=2, dist=-0.001, pos=np.array([1., 2., 3.]))])
    model = SimpleNamespace(body_mass=np.array([0.5]), geom_friction=np.array([[1., 0.01, 0.001]]))
    native = SimpleNamespace(sim=SimpleNamespace(data=state, model=model), _hammer_pos=np.array([1., 2., 3.]),
        height_threshold=0.1)
    env = SimpleNamespace(robosuite_env=native, _sim_step_count=4, task_completed=lambda: False)
    ledger = []
    info = OfflineInformation(env, tmp_path, lambda: {"robot0_joint_pos": np.array([0.3])}, ledger)
    functions = info.functions()
    assert set(functions) == set(OFFLINE_FUNCTIONS)
    result = execute_public('facts = world_fact()\nfacts["native_state"]["qpos"][0] = 99\n'
        'print(robot_observable()["robot0_joint_pos"][0])', functions)
    assert result["program_ok"] and result["stdout"].strip() == "0.3"
    assert state.qpos[0] == 0.2
    state.qpos[0] = 0.4
    facts = functions["world_fact"]()
    assert facts["native_state"]["qpos"] == [0.4] and facts["objects"]["hammer_pos"] == [1., 2., 3.]
    assert facts["contacts"][0]["geom1"] == 1
    assert [row["channel"] for row in ledger] == ["world_fact", "robot_observable", "world_fact"]
    model.extra_control_geometry = np.array([0.7, 0.8])
    assert functions["world_fact"](section="model", field="extra_control_geometry")["value"] == [0.7, 0.8]
    assert "extra_control_geometry" in functions["world_fact"]()["queryable_fields"]["model"]
    assert functions["world_fact"](section="model", field="not_available")["available"] is False
    assert all("sha256" in row and row["simulator_step"] == 4 for row in ledger)
    assert execute_public("world_fact()", {})["program_ok"] is False


def test_authored_source_query_is_read_only_confined_and_prompt_metadata_is_bounded(tmp_path):
    relative = "aspire/sim/cap/envs/tasks/franka/two_arm_handover.py"
    source = tmp_path / relative
    source.parent.mkdir(parents=True)
    source.write_text("AUTHORED_PHASES = ['pick', 'handover']\n")
    metadata = source_context(tmp_path, include_source=False)["authored_controllers"][relative]
    assert metadata["available"] and "source" not in metadata
    full = source_context(tmp_path)["authored_controllers"][relative]
    assert full["source"] == source.read_text() and full["sha256"] == metadata["sha256"]


def test_data_engine_propagates_full_recovery_feedback_and_preserves_history(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.fede.aspire_data_engine.CodexCLIProvider", lambda **kwargs: object())
    engine = AspireDataEngine(tmp_path / "new")
    assert engine.access["world_fact_read"]
    public = tmp_path / "public.json"
    public.write_text(json.dumps({"stdout": "failure"}))
    generation = tmp_path / "generation.json"
    generation.write_text(json.dumps({"channels": {"world_fact": {"hammer_pos": [1, 2, 3]}}}))
    program = tmp_path / "program.py"
    program.write_text("print(1)\n")
    from tools.fede.aspire_data_engine import sha
    parent = {"public_feedback_path": str(public), "generation_feedback_path": str(generation),
        "program_path": str(program), "program_hash": sha(program.read_bytes()),
        "attempt_id": "parent", "diagnosis": {"failure_type": "grasp"}}
    captured = []
    engine.call = lambda prompt, *args, **kwargs: captured.append(json.loads(prompt)) or '{"program":"print(1)"}'
    engine.generate_recovery(parent, 1)
    assert captured[0]["generation_feedback"]["channels"]["world_fact"]["hammer_pos"] == [1, 2, 3]
    assert captured[0]["parent_program"]["source"] == program.read_text()
    assert captured[0]["parent_program"]["base_hash"] == sha(program.read_bytes())
    old = tmp_path / "historical"
    old.mkdir()
    manifest = old / "manifest.json"
    manifest.write_text('{"schema":"fede.aspire.data_engine.v1"}\n')
    original = manifest.read_bytes()
    with pytest.raises(ValueError, match="new output directory"):
        AspireDataEngine(old)
    assert manifest.read_bytes() == original


def test_recovery_rejects_missing_or_hash_mismatched_parent_before_model_call(tmp_path):
    engine = AspireDataEngine.__new__(AspireDataEngine)
    with pytest.raises(ValueError, match="complete executable parent"):
        engine.generate_recovery({}, 0)
    program = tmp_path / "parent.py"
    program.write_text("print(1)\n")
    with pytest.raises(ValueError, match="parent source hash mismatch"):
        engine.generate_recovery({"program_path": str(program), "program_hash": "sha256:" + "0" * 64}, 0)


def test_data_engine_multimodal_call_supplies_image_bytes(tmp_path):
    import base64
    from types import SimpleNamespace

    from fede.providers.base import GenerationResponse
    engine = AspireDataEngine.__new__(AspireDataEngine)
    engine.model, engine.effort, engine.access = "synthetic-model", "medium", {"agent_profile": "offline_data_engine"}
    engine._context_docs = lambda: "synthetic docs"
    requests = []
    engine.provider = SimpleNamespace(generate=lambda request: requests.append(request) or GenerationResponse(text='{"program":"print(1)"}'))
    path = tmp_path / "parent-observation.png"
    path.write_bytes(b"synthetic-image-content")
    engine.call("repair context", tmp_path / "generation", role="episode_recovery", image_paths=[path])
    content = requests[0].messages[1]["content"]
    assert content[0]["text"] == "repair context"
    uri = content[1]["image_url"]["url"]
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == path.read_bytes()


def test_debug_and_staged_roles_receive_only_authorized_current_train_facts(tmp_path):
    path = tmp_path / "revisions/r1/train/seed_101/generation_feedback.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"channels":{"world_fact":{"hammer_pos":[1,2,3]}}}')
    pilot = Pilot.__new__(Pilot)
    pilot.root = tmp_path
    pilot.config = {"execution": {"agent_profile": "offline_data_engine"}}
    evidence = pilot._generation_evidence()
    assert len(evidence) == 1 and "world_fact" in evidence[0]["feedback"]["channels"]
    prompt = build_planner_prompt({"information_access": information_access(), "generation_evidence": evidence})
    assert prompt["generation_evidence"] == evidence and "world_fact()" in prompt["information_contract"]
    assert "Do not access hidden state" not in prompt["instructions"]
    implementation = build_implementation_prompt(prompt, json.dumps({"hypothesis": "regrasp using current truth",
        "observed_facts": [{"evidence_id": evidence[0]["evidence_id"]}]}), plan_id="synthetic-plan")
    assert implementation["plan_preconditions"]["unknown_evidence_ids"] == []
    pilot.config = {"execution": {"agent_profile": "online_runtime"}}
    assert pilot._generation_evidence() == []
    online = build_planner_prompt({"information_access": information_access(agent_profile="online_runtime"),
        "generation_evidence": evidence})
    assert "generation_evidence" not in online
