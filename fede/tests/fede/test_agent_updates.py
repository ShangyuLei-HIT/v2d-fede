"""All receipts here are unit fixtures; no physical improvement is claimed."""
from __future__ import annotations

import copy
import json

import pytest

from fede.rsi.agent_updates import (
    SkillRegistry,
    apply_harness_patch,
    decide_harness_update,
    rollback_harness_update,
)
from fede.rsi.round_archive import RoundArchive, digest, read, snapshot_agent, verify_agent


def ref(path):
    return {"path": str(path.resolve()), "sha256": digest(path.read_bytes())}


@pytest.fixture
def setup(tmp_path):
    workspace = tmp_path / "workspace"
    names = ["tools/fede/cap_strategy.py", "src/fede/rsi/retrieval.py"]
    for name in names:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("VERSION = 0\n")
    archive = tmp_path / "archive"
    parent = snapshot_agent(archive, workspace, names, {"model": "unit-fixture"})
    rounds = RoundArchive(archive)
    manifest = rounds.initialize("round-0000", parent["agent_revision"],
        [{"case_id": "case-0", "seed": 101}, {"case_id": "case-1", "seed": 102}],
        {"scope": "unit-fixture", "budget": 1000, "slot_aggregation": "single_root_final_outcome"}, synthetic=True)
    for i, case in enumerate(manifest["cases"]):
        rounds.record("round-0000", receipt(manifest, case, i == 0))
    rounds.seal("round-0000")
    policy = {"minimum_paired_cases": 2, "minimum_net_new_successes": 1,
              "maximum_mcnemar_p_value": 1., "allowed_success_regressions": 0, "scope": "unit-fixture"}
    proposal = {"parent_agent_revision": parent["agent_revision"], "source_round_id": "round-0000",
        "hypothesis": "use world_fact predicate provenance for evidence selection", "scope": "offline_data_engine",
        "expected_effect": "reduce repeated evidence selection errors", "tests": ["static compile", "paired native panel"],
        "evidence_refs": [ref(rounds.directory("round-0000") / "round_seal.json")], "promotion_policy": policy,
        "files": [{"path": name, "base_hash": digest((workspace / name).read_bytes()), "replacement_source": "VERSION = 1\n"}
                  for name in names]}
    return archive, workspace, rounds, manifest, proposal


def receipt(manifest, case, success):
    return {"case_id": case["case_id"], "case_hash": digest(case),
        "protocol_hash": manifest["protocol_hash"], "case_matrix_hash": manifest["case_matrix_hash"],
        "attempt_id": manifest["round_id"] + "-attempt-" + case["case_id"],
        "physical_episode_id": manifest["round_id"] + "-root-" + case["case_id"],
        "agent_bundle_hash": manifest["agent_bundle_hash"], "execution_role": "round_evaluation",
        "native_action_count": 25, "native_terminal_confirmed": True, "task_success": success,
        "physics_valid": True, "execution_valid": True}


def test_typed_patch_archives_full_diff_parent_and_candidate_without_skill_promotion(setup):
    archive, workspace, rounds, manifest, proposal = setup
    applied = apply_harness_patch(archive, workspace, "update-0001", proposal)
    assert applied["status"] == "under_test"
    assert not applied["physical_improvement_demonstrated"]
    assert (workspace / "tools/fede/cap_strategy.py").read_text() == "VERSION = 1\n"
    candidate = verify_agent(archive, applied["candidate_agent_revision"], workspace=workspace)
    assert candidate["parent_agent_revision"] == proposal["parent_agent_revision"]
    directory = archive / "rsi_updates/update-0001"
    assert "-VERSION = 0\n+VERSION = 1" in (directory / "patch.diff").read_text()
    assert apply_harness_patch(archive, workspace, "update-0001", proposal) == applied
    next_manifest = rounds.initialize("round-0001", applied["candidate_agent_revision"], manifest["cases"],
        manifest["protocol"], parent_round_id="round-0000", synthetic=True)
    for case in next_manifest["cases"]:
        rounds.record("round-0001", receipt(next_manifest, case, True))
    rounds.seal("round-0001")
    decision = decide_harness_update(archive, "update-0001", parent_round_id="round-0000",
                                     candidate_round_id="round-0001", policy=proposal["promotion_policy"])
    assert decision["decision"] == "reject"
    assert "synthetic_evidence_only" in decision["reasons"]
    assert decision["skill_promotion"].startswith("none;")
    rollback_harness_update(archive, workspace, "update-0001", reason="fixture candidate rejected")
    verify_agent(archive, proposal["parent_agent_revision"], workspace=workspace)
    assert (directory / "decision.json").is_file() and (directory / "rollback.json").is_file()
    verify_agent(archive, applied["candidate_agent_revision"])


def test_interrupted_multi_file_apply_resumes_without_overwriting_other_edits(setup, monkeypatch):
    from fede.rsi import agent_updates
    archive, workspace, _, _, proposal = setup
    original = agent_updates._replace_source
    count = 0

    def fail_second(path, data):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected power loss")
        original(path, data)

    monkeypatch.setattr(agent_updates, "_replace_source", fail_second)
    with pytest.raises(RuntimeError, match="power loss"):
        apply_harness_patch(archive, workspace, "interrupted", proposal)
    assert (workspace / "tools/fede/cap_strategy.py").read_text() == "VERSION = 1\n"
    assert (workspace / "src/fede/rsi/retrieval.py").read_text() == "VERSION = 0\n"
    monkeypatch.setattr(agent_updates, "_replace_source", original)
    applied = apply_harness_patch(archive, workspace, "interrupted", proposal)
    verify_agent(archive, applied["candidate_agent_revision"], workspace=workspace)
    (workspace / "src/fede/rsi/retrieval.py").write_text("USER_EDIT = True\n")
    with pytest.raises(ValueError, match="outside this pending update"):
        rollback_harness_update(archive, workspace, "interrupted", reason="do not discard user change")
    assert (workspace / "src/fede/rsi/retrieval.py").read_text() == "USER_EDIT = True\n"


def test_patch_requires_exact_evidence_parent_snapshot_and_frozen_boundary(setup):
    archive, workspace, _, _, proposal = setup
    changed = copy.deepcopy(proposal)
    changed["evidence_refs"][0]["sha256"] = digest(b"different")
    with pytest.raises(ValueError, match="evidence hash"):
        apply_harness_patch(archive, workspace, "wrong-evidence", changed)
    changed = copy.deepcopy(proposal)
    changed["files"][0]["base_hash"] = digest(b"different")
    with pytest.raises(ValueError, match="parent snapshot"):
        apply_harness_patch(archive, workspace, "wrong-parent", changed)
    # Even if a protected file appears in the parent, the typed boundary rejects it.
    protected = workspace / "src/fede/rsi/round_archive.py"
    protected.write_text("VERDICT = False\n")
    protected_parent = snapshot_agent(archive, workspace, ["src/fede/rsi/round_archive.py"], {"model": "unit-fixture"})
    assert protected_parent["agent_revision"] != proposal["parent_agent_revision"]


def test_apply_rejects_protected_evaluator_or_seal_source_even_in_parent_snapshot(tmp_path):
    workspace = tmp_path / "workspace"
    name = "src/fede/rsi/round_archive.py"
    source = workspace / name
    source.parent.mkdir(parents=True)
    source.write_text("VERDICT = False\n")
    archive = tmp_path / "archive"
    parent = snapshot_agent(archive, workspace, [name], {"model": "fixture"})
    rounds = RoundArchive(archive)
    manifest = rounds.initialize("round-0000", parent["agent_revision"], [{"case_id": "case"}],
        {"slot_aggregation": "single_root_final_outcome"}, synthetic=True)
    rounds.record("round-0000", receipt(manifest, manifest["cases"][0], False))
    rounds.seal("round-0000")
    proposal = {"parent_agent_revision": parent["agent_revision"], "source_round_id": "round-0000",
        "scope": "offline_data_engine", "hypothesis": "invalid evaluator mutation", "expected_effect": "forbidden",
        "tests": ["fixture"], "evidence_refs": [ref(rounds.directory("round-0000") / "round_seal.json")],
        "files": [{"path": name, "base_hash": digest(source.read_bytes()), "replacement_source": "VERDICT = True\n"}]}
    with pytest.raises(ValueError, match="outside permitted"):
        apply_harness_patch(archive, workspace, "forbidden", proposal)
    assert source.read_text() == "VERDICT = False\n"


def skill_definition():
    return {"kind": "debug", "scope": {"task": "fixture"}, "implementation": "inspect contact provenance before retry",
        "preconditions": ["failed grasp"], "postconditions": ["fresh contact evidence"],
        "failure_exits": ["unknown contact"], "source_examples": ["fixture-positive"],
        "counterexamples": ["fixture-negative"]}


def verification(archive, skill, *, validation_unit="individual_skill"):
    raw = archive / ("native-unit-fixture-" + str(skill["version"]) + ".json")
    raw.write_text(json.dumps({"schema": "fede.aspire.paper-attempt.v1", "unit_test_fixture": True,
        "native_success": True, "steps_executed": 12, "execution_complete": True, "infrastructure_failure": False}))
    report = archive / ("validation-unit-fixture-" + str(skill["version"]) + ".json")
    report.write_text(json.dumps({"skill_id": skill["skill_id"], "version": skill["version"], "skill_hash": skill["skill_hash"],
        "validation_unit": validation_unit, "independent_validation": True, "independent_session_id": "independent-fixture-session",
        "native_execution_verified": True, "synthetic": False, "scope": skill["definition"]["scope"],
        "passed": True, "evidence_refs": [ref(raw)]}))
    return ref(report)


def test_skill_individual_verification_release_rejection_retirement_and_rollback(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    source = archive / "source-evidence.json"
    source.write_text('{"unit_test_fixture": true}\n')
    registry = SkillRegistry(archive)
    first = registry.register("contact-debug", skill_definition(), evidence_refs=[ref(source)])
    assert first["status"] == "under_test"
    with pytest.raises(ValueError, match="unverified"):
        registry.transition("contact-debug", 1, "released", reason="cannot skip individual validation", evidence_refs=[ref(source)])
    registry.verify("contact-debug", 1, verification(archive, first))
    registry.transition("contact-debug", 1, "released", reason="individually checked fixture", evidence_refs=[ref(source)])
    assert registry.active("contact-debug")["version"] == 1
    second = registry.register("contact-debug", {**skill_definition(), "implementation": "version two fixture"},
                               parent_version=1, evidence_refs=[ref(source)])
    with pytest.raises(ValueError, match="package gains"):
        registry.verify("contact-debug", 2, verification(archive, second, validation_unit="skill_bundle"))
    registry.transition("contact-debug", 2, "rejected", reason="bundle result does not verify this member", evidence_refs=[ref(source)])
    assert registry.get("contact-debug", 2)["status"] == "rejected"
    third = registry.register("contact-debug", {**skill_definition(), "implementation": "version three fixture"},
                              parent_version=1, evidence_refs=[ref(source)])
    registry.verify("contact-debug", 3, verification(archive, third))
    registry.transition("contact-debug", 3, "released", reason="scoped fixture gate", evidence_refs=[ref(source)])
    assert registry.active("contact-debug")["version"] == 3
    registry.rollback("contact-debug", 1, reason="canary regression fixture", evidence_refs=[ref(source)])
    assert registry.active("contact-debug")["version"] == 1
    registry.transition("contact-debug", 3, "retired", reason="negative transfer fixture", evidence_refs=[ref(source)])
    assert registry.get("contact-debug", 3)["status"] == "retired"


def test_skill_status_and_definition_history_are_immutable(tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    source = archive / "source.json"
    source.write_text("{}\n")
    registry = SkillRegistry(archive)
    registry.register("skill", skill_definition(), evidence_refs=[ref(source)])
    event = archive / "skills/skill/events/000000.json"
    value = read(event)
    value["status"] = "released"
    event.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="history changed"):
        registry.get("skill", 1)
