"""Synthetic receipts exercise program identity and retention, never capability."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fede.rsi.program import CONTRACTS, ProgramSession, digest, native_verdict, write_new
from fede.rsi.task_debug import TaskDebugProtocol

SOURCE = 'def run(api):\n    api.mark("baseline")\n'


@pytest.fixture
def session(tmp_path):
    dependency = tmp_path / "controller.py"
    dependency.write_text("CONTROLLER_VERSION = 1\n")
    config = {"task": "logistics_sorting", "backend": "eal", "evidence_mode": "synthetic",
        "contracts": {name: {"version": "synthetic-v1", "name": name} for name in CONTRACTS},
        "dependencies": {"controller.py": str(dependency)}, "release_min_successes": 2,
        "cases": [{"case_id": f"case-{i}", "scene_manifest_hash": digest(f"scene-{i}"),
                   "asset_family": "fixture", "scene_seed": i, "execution_seed": i, "condition": "fixture"}
                  for i in range(3)]}
    return ProgramSession(tmp_path / "session", config)


def bootstrap(session):
    return session.add_revision(program=SOURCE)


def record_matrix(session, bundle, outcomes):
    for index, success in enumerate(outcomes):
        native = session.root / "fixtures" / bundle["revision_id"] / (f"case-{index}.json")
        write_new(native, {"synthetic": True, "native_success": success})
        session.record(bundle["revision_id"], f"case-{index}", 0, native,
            task_success=success, execution_complete=True, native_action_count=5,
            wall_seconds=1., synthetic=True)


def repair(session, bundle, label):
    matrix = session.matrix(bundle["revision_id"])
    refs = [r["native_receipt_sha256"] for row in matrix for r in row["receipts"]]
    source = (session.root / "programs" / bundle["revision_id"] / "program.py").read_text()
    old = source.split('api.mark("')[1].split('"')[0]
    return session.add_revision(parent_revision_id=bundle["revision_id"], proposal={
        "base_hash": bundle["program_bytes_sha256"], "hypothesis": "a synthetic regression hypothesis",
        "evidence_refs": refs, "expected_effect": "one additional success without regression",
        "edits": [{"old": f'"{old}"', "new": f'"{label}"'}]})


def test_partial_success_parent_can_improve_and_regression_cannot_replace_champion(session):
    parent = bootstrap(session)
    record_matrix(session, parent, [True, False, False])
    assert session.consider(parent["revision_id"])["accepted"]
    child = repair(session, parent, "improved")
    record_matrix(session, child, [True, True, False])
    assert session.consider(child["revision_id"])["accepted"]
    bad = repair(session, child, "regressed")
    record_matrix(session, bad, [False, True, True])
    decision = session.consider(bad["revision_id"])
    assert not decision["accepted"] and decision["regression_seeds"] == [0]
    assert session.learning.latest_revision_id == bad["revision_id"]
    assert session.learning.best_validated_revision_id == child["revision_id"]
    assert session.freeze(child["revision_id"])["evidence_mode"] == "synthetic"
    with pytest.raises(ValueError, match="champion"):
        session.freeze(bad["revision_id"])


def test_missing_case_is_inconclusive_and_old_success_cannot_fill_it(session):
    parent = bootstrap(session)
    record_matrix(session, parent, [True, False, False])
    session.consider(parent["revision_id"])
    child = repair(session, parent, "missing")
    record_matrix(session, child, [True, True])
    decision = session.consider(child["revision_id"])
    assert decision["status"] == "inconclusive" and decision["missing_cases"] == ["case-2"]
    assert session.learning.best_validated_revision_id == parent["revision_id"]


def test_receipt_cannot_mix_revisions_or_case_hashes(session):
    parent = bootstrap(session)
    record_matrix(session, parent, [True, False, False])
    path = session.root / "validation" / parent["revision_id"] / "case-0/repeat-000/receipt.json"
    row = json.loads(path.read_text())
    row["case_hash"] = digest("different scene but same seed")
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="another bundle, case"):
        session.matrix(parent["revision_id"])


def test_hash_bound_patch_and_parent_are_explicit(session):
    parent = bootstrap(session)
    with pytest.raises(ValueError, match="explicit"):
        session.add_revision(program=SOURCE)
    with pytest.raises(ValueError, match="base_hash"):
        session.add_revision(parent_revision_id=parent["revision_id"], proposal={"base_hash": digest("wrong")})
    with pytest.raises(ValueError, match="evidence_refs"):
        session.add_revision(parent_revision_id=parent["revision_id"], proposal={
            "base_hash": parent["program_bytes_sha256"], "hypothesis": "unsupported", "expected_effect": "unverified",
            "evidence_refs": ["invented evidence"], "edits": [{"old": "baseline", "new": "changed"}]})


@pytest.mark.parametrize("target", ["live", "snapshot", "program"])
def test_dependency_or_program_drift_invalidates_evidence(session, target):
    parent = bootstrap(session)
    if target == "live":
        Path(session.config["dependencies"]["controller.py"]).write_text("CONTROLLER_VERSION = 2\n")
        check = session.verify_dependencies
    else:
        directory = session.root / "programs" / parent["revision_id"]
        path = directory / ("dependencies/controller.py" if target == "snapshot" else "program.py")
        path.write_text("changed\n")
        check = lambda: session.bundle(parent["revision_id"])
    with pytest.raises(ValueError, match="drift|changed|mismatch"):
        check()


def test_native_receipt_changes_are_detected(session):
    parent = bootstrap(session)
    record_matrix(session, parent, [True])
    row = session.matrix(parent["revision_id"])[0]["receipts"][0]
    Path(row["native_receipt_path"]).write_text('{"synthetic": true, "native_success": false}')
    with pytest.raises(ValueError, match="native receipt changed"):
        session.matrix(parent["revision_id"])


def test_reopen_reconciles_receipt_committed_before_learning_state(session, monkeypatch):
    parent = bootstrap(session)
    monkeypatch.setattr(session, "_record_learning", lambda *_: (_ for _ in ()).throw(RuntimeError("power loss")))
    with pytest.raises(RuntimeError, match="power loss"):
        record_matrix(session, parent, [False])
    reopened = ProgramSession(session.root)
    assert len(reopened.learning.episodes) == 1
    assert reopened.learning.budget["episodes"] == 1
    assert reopened.learning.budget["sim_steps"] == 5
    again = ProgramSession(session.root)
    assert again.learning.budget == reopened.learning.budget


def test_scene_identity_includes_manifest_family_and_condition(session):
    config = copy.deepcopy(session.config)
    config["cases"][1]["scene_seed"] = config["cases"][0]["scene_seed"]
    config["cases"][1]["execution_seed"] = config["cases"][0]["execution_seed"]
    different = ProgramSession(session.root.parent / "same_seed", config)
    assert different.config["cases"][0]["case_hash"] != different.config["cases"][1]["case_hash"]


def test_generic_partition_is_explicit_and_aspire_wrapper_retains_pin():
    generic = TaskDebugProtocol(task="fixture", backend="eal", train_seeds=(8, 9),
        selection_seeds=(20,), test_seeds=(30,), min_skill_verification_seeds=1)
    assert generic.train_seeds == (8, 9)
    with pytest.raises(ValueError, match="frozen Robosuite"):
        TaskDebugProtocol(task="fixture", train_seeds=(8, 9))
    with pytest.raises(ValueError, match="disjoint"):
        TaskDebugProtocol(task="fixture", backend="eal", train_seeds=(8,), selection_seeds=(8,),
                          test_seeds=(), min_skill_verification_seeds=1)


def test_sdk_extension_version_plus_is_a_safe_dependency_path(session):
    config = copy.deepcopy(session.config)
    path = config["dependencies"].pop("controller.py")
    logical = "sdk/extscache/omni.physx-110.1.13+110.1.2.lx64.r.cp311/omni/physx/controller.py"
    config["dependencies"][logical] = path
    sdk_session = ProgramSession(session.root.parent / "sdk_version", config)
    bundle = sdk_session.add_revision(program=SOURCE)
    assert logical in bundle["source_manifest"]
    for unsafe in ("../controller.py", "/sdk/controller.py", "sdk/../../controller.py"):
        rejected = copy.deepcopy(config)
        rejected["dependencies"] = {unsafe: path}
        with pytest.raises(ValueError, match="logical path"):
            ProgramSession(session.root.parent / ("unsafe-" + digest(unsafe)[7:15]), rejected)


def test_native_extraction_keeps_unknown_and_completed_failure_separate():
    result = {"execution_complete": False, "native_success": False, "steps_executed": 17, "program_hash": digest("program")}
    assert native_verdict(result, "aspire_robosuite")[:3] == (None, False, 17)
    result["execution_complete"] = True
    assert native_verdict(result, "aspire_robosuite")[:3] == (False, True, 17)


def test_synthetic_receipts_cannot_be_registered_as_native(session):
    parent = bootstrap(session)
    path = session.root / "fixture.json"
    write_new(path, {"synthetic": True})
    with pytest.raises(ValueError, match="modes cannot be mixed"):
        session.record(parent["revision_id"], "case-0", 0, path, task_success=True, execution_complete=True)


def test_generation_rejects_missing_parent_before_provider_dispatch(session, monkeypatch):
    from tools.fede.run_cap_continuous import generate
    bootstrap(session)
    calls = []
    monkeypatch.setattr("fede.providers.codex_cli.CodexCLIProvider", lambda **_: calls.append("dispatched"))
    with pytest.raises(ValueError, match="before model dispatch"):
        generate(session, parent=None, context_path=None, request_id="must-not-dispatch")
    assert not calls
    assert not (session.root / "generation").exists()


def test_generation_response_resumption_restores_costs_without_new_request(session):
    from tools.fede.run_cap_continuous import generate
    directory = session.root / "generation/recovered-request"
    write_new(directory / "registration.json", {"parent_revision_id": None})
    write_new(directory / "request.json", {"model": "synthetic-model"})
    write_new(directory / "response.json", {
        "text": json.dumps({"program": SOURCE, "hypothesis": "fixture"}), "usage_is_exact": True,
        "usage": {"input_tokens": 31, "output_tokens": 7}, "generation_wall_seconds": 2.5,
        "provider_attempt_count": 1})
    first, provenance = generate(session, parent=None, context_path=None, request_id="recovered-request")
    assert first["program"] == SOURCE
    assert session.learning.budget["provider_calls"] == 1
    assert session.learning.budget["wall_seconds"] == 2.5
    assert session.learning.budget["input_tokens"] == 31
    second, again = generate(session, parent=None, context_path=None, request_id="recovered-request")
    assert second == first and provenance == again
    assert session.learning.budget["provider_calls"] == 1


def test_provider_ambiguous_registration_is_not_replayed(session):
    from tools.fede.run_cap_continuous import generate
    write_new(session.root / "generation/unknown-request/registration.json", {"parent_revision_id": None})
    with pytest.raises(ValueError, match="unknown/failed outcome"):
        generate(session, parent=None, context_path=None, request_id="unknown-request")
    assert session.learning.budget["provider_calls"] == 0


def test_native_receipt_requires_worker_binding_and_cannot_change_verdict(session):
    config = copy.deepcopy(session.config)
    config.update(backend="aspire_robosuite", task="two_arm_handover", evidence_mode="native")
    for case in config["cases"]:
        case["task"] = "two_arm_handover"
    native_session = ProgramSession(session.root.parent / "native_bindings", config)
    bundle = native_session.add_revision(program='print("unit-test fixture")\n')
    case = native_session.config["cases"][0]
    result = {"task": "two_arm_handover", "seed": case["execution_seed"], "execution_complete": True,
        "native_success": False, "steps_executed": 5, "program_hash": bundle["program_bytes_sha256"],
        "agent_bundle_hash": native_session.config.get("agent_bundle_hash"), "program_bundle_hash": bundle["bundle_hash"],
        "case_hash": case["case_hash"], "protocol_hash": native_session.protocol_hash,
        "budget_hash": native_session.config["contract_hashes"]["budget"]}
    path = native_session.root / "fixture_native_result.json"
    write_new(path, result)
    with pytest.raises(ValueError, match="contradicts"):
        native_session.record(bundle["revision_id"], case["case_id"], 0, path,
                              task_success=True, execution_complete=True, native_action_count=5)
    changed = native_session.root / "fixture_wrong_agent.json"
    write_new(changed, {**result, "agent_bundle_hash": digest("another agent")})
    with pytest.raises(ValueError, match="did not bind"):
        native_session.record(bundle["revision_id"], case["case_id"], 0, changed,
                              task_success=False, execution_complete=True, native_action_count=5)


def test_strategy_is_actual_generation_input_and_full_parent_source_is_retained(session):
    from tools.fede.run_cap_continuous import generation_context
    parent = bootstrap(session)
    record_matrix(session, parent, [True, False, False])
    context = generation_context(session, parent["revision_id"], None)
    assert context["parent_source"] == SOURCE
    assert context["agent_development_strategy"]["strategy_version"].startswith("continuous-agent-")
    assert context["successful_case_constraints"] == ["case-0"]
    assert len(context["native_evidence"]) == 3


def test_independent_heads_keep_rejected_exploration_separate_from_champion_and_release(session):
    assert session.status()["best_experimental"] is None
    assert session.status()["best_validated"] is None
    assert session.status()["production_release"] is None
    parent = bootstrap(session)
    record_matrix(session, parent, [True, True, False])
    session.consider(parent["revision_id"])
    release = session.freeze(parent["revision_id"])
    bad = repair(session, parent, "regression")
    record_matrix(session, bad, [False, True, True])
    assert not session.consider(bad["revision_id"])["accepted"]
    assert session.best_experimental_revision_id is None
    decision = session.retain_exploration(bad["revision_id"], reason="explicit alternative hypothesis; preserve incumbent successes",
                                          evidence_refs=[bad["bundle_hash"]])
    assert decision["value"]["native_improvement_demonstrated"] is False
    status = session.status()
    assert status["latest_candidate"] == bad["revision_id"]
    assert status["best_experimental"] == bad["revision_id"]
    assert status["best_validated"] == parent["revision_id"]
    assert status["production_release"]["release_hash"] == release["release_hash"]
    assert status["production_release"]["eligible_for_collection"] is False  # Synthetic fixture.
    assert session.select_parent("champion") == parent["revision_id"]
    assert session.select_parent("exploration") == bad["revision_id"]
    assert session.select_parent("release") == parent["revision_id"]
    with pytest.raises(ValueError, match="explicit"):
        session.add_revision(program=SOURCE)
    assert ProgramSession(session.root).status()["production_release"] == status["production_release"]


def test_incomplete_exploration_never_manufactures_validation_and_foreign_evidence_is_rejected(session):
    parent = bootstrap(session)
    record_matrix(session, parent, [False])
    assert session.consider(parent["revision_id"])["status"] == "inconclusive"
    receipt = session.matrix(parent["revision_id"])[0]["receipts"][0]
    decision = session.retain_exploration(parent["revision_id"], reason="unresolved physical hypothesis under bounded exploration",
                                          evidence_refs=[receipt["native_receipt_sha256"]])
    assert decision["value"]["validation_status"] == "inconclusive"
    assert session.learning.best_validated_revision_id is None and session.production_release is None
    with pytest.raises(ValueError, match="no registered head"):
        session.select_parent("champion")
    with pytest.raises(ValueError, match="no registered head"):
        session.select_parent("release")
    child = repair(session, parent, "unvalidated")
    with pytest.raises(ValueError, match="this candidate"):
        session.retain_exploration(child["revision_id"], reason="cannot cite unrelated child validation",
                                   evidence_refs=[receipt["native_receipt_sha256"]])
    session.clear_exploration(reason="stop the unvalidated branch without promoting it")
    assert session.best_experimental_revision_id is None and session.learning.best_validated_revision_id is None


def test_release_pointer_changes_only_on_explicit_freeze_or_activation_and_supports_rollback(session):
    parent = bootstrap(session)
    record_matrix(session, parent, [True, True, False])
    session.consider(parent["revision_id"])
    old_release = session.freeze(parent["revision_id"])
    child = repair(session, parent, "release-candidate")
    record_matrix(session, child, [True, True, True])
    assert session.consider(child["revision_id"])["accepted"]
    assert session.production_release["revision_id"] == parent["revision_id"]
    new_release = session.freeze(child["revision_id"])
    assert session.production_release["release_hash"] == new_release["release_hash"]
    event = session.activate_release(parent["revision_id"], reason="explicit canary rollback to previously qualified scope")
    count = len(list((session.root / "decisions/heads").glob("head-*.json")))
    assert session.activate_release(parent["revision_id"], reason=event["reason"]) == event
    assert len(list((session.root / "decisions/heads").glob("head-*.json"))) == count
    assert session.production_release["release_hash"] == old_release["release_hash"]
    assert session.learning.best_validated_revision_id == child["revision_id"]
    assert (session.root / "releases" / (child["revision_id"] + ".json")).is_file()


def test_head_decision_tampering_is_detected_on_restart(session):
    parent = bootstrap(session)
    session.retain_exploration(parent["revision_id"], reason="explicit static exploration candidate",
                               evidence_refs=[parent["bundle_hash"]])
    path = next((session.root / "decisions/heads").glob("head-*.json"))
    decision = json.loads(path.read_text())
    decision["reason"] = "rewritten history"
    path.write_text(json.dumps(decision))
    with pytest.raises(ValueError, match="head decision history"):
        ProgramSession(session.root)


def test_cli_parent_policy_is_explicit_and_missing_head_rejects_before_generation(session, monkeypatch, capsys):
    from tools.fede import run_cap_continuous as cli
    parent = bootstrap(session)
    record_matrix(session, parent, [False])
    monkeypatch.setattr(cli, "generate", lambda *args, **kwargs: pytest.fail("missing parent head cannot dispatch"))
    with pytest.raises(ValueError, match="no registered head"):
        cli.main(["develop", "--session", str(session.root), "--parent-policy", "champion", "--generate"])
    assert cli.main(["retain-exploration", "--session", str(session.root), "--revision", parent["revision_id"],
                     "--reason", "explicit exploratory branch", "--evidence-ref", parent["bundle_hash"]]) == 0
    capsys.readouterr()
    newer = repair(session, parent, "different-latest")
    proposal = {"base_hash": parent["program_bytes_sha256"], "hypothesis": "patch the explicitly retained exploration parent",
        "evidence_refs": [session.matrix(parent["revision_id"])[0]["receipts"][0]["native_receipt_sha256"]],
        "expected_effect": "bounded candidate from the requested parent", "edits": [{"old": '"baseline"', "new": '"selected"'}]}
    proposal_path = session.root / "explicit-parent-proposal.json"
    write_new(proposal_path, proposal)
    assert cli.main(["develop", "--session", str(session.root), "--parent-policy", "exploration",
                     "--proposal", str(proposal_path)]) == 0
    child = json.loads(capsys.readouterr().out)
    assert child["parent_revision_id"] == parent["revision_id"] != newer["revision_id"]
    assert child["generation_provenance"]["parent_selection"]["policy"] == "exploration"
    assert cli.main(["status", "--session", str(session.root)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["best_experimental"] == parent["revision_id"] and status["best_validated"] is None


def test_eal_provenance_binding_cannot_become_physical_work_order(session, monkeypatch):
    from fede.eal.scenes.native import validate_execution_binding
    from fede.rsi.program import _run_case

    bundle = bootstrap(session)
    case = {**session.config["cases"][0], "scene_manifest": "frozen-scene.json"}
    registration = {"bundle_hash": bundle["bundle_hash"], "case_hash": case["case_hash"],
                    "physical_episode_id": "fixture-root", "repetition": 0}
    calls = []
    monkeypatch.setattr("fede.eal.scenes.native.run_native_attempt", lambda *args, **kwargs: calls.append(kwargs))
    program = session.root / "programs" / bundle["revision_id"] / "program.py"
    _run_case(session, case, program, session.root / "native-fixture", registration)
    assert calls[0]["work_order"] is None
    binding = calls[0]["execution_binding"]
    assert binding["physical_episode_id"] == "fixture-root"
    assert binding["program_bundle_hash"] == bundle["bundle_hash"]
    assert validate_execution_binding(binding, episode_context=calls[0]["episode_context"]) == binding
    work_order = {"target_count": 1, "targets": [{"entity_id": "actual-parcel"}]}
    _run_case(session, {**case, "work_order": work_order}, program, session.root / "other-native-fixture", registration)
    assert calls[1]["work_order"] == work_order
    assert "targets" not in calls[1]["execution_binding"]


def test_eal_execution_binding_rejects_task_fields_and_wrong_root_before_launch(tmp_path):
    from fede.eal.scenes.native import run_native_attempt, validate_execution_binding

    with pytest.raises(ValueError, match="complete frozen identity fields"):
        run_native_attempt("missing-scene", tmp_path / "not-created", execution_binding={"targets": []})
    assert not (tmp_path / "not-created").exists()
    binding = {name: digest(name) for name in (
        "agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash")}
    binding.update(physical_episode_id="a", execution_role="program_validation")
    with pytest.raises(ValueError, match="physical root"):
        validate_execution_binding(binding, episode_context={"episode_id": "b"})
    with pytest.raises(ValueError, match="case_hash"):
        validate_execution_binding({**binding, "case_hash": "not-a-sha256"})
