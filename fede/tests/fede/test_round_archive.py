"""The paper curve must be reconstructible, including failures and regressions."""
import json

import pytest

from fede.rsi.round_archive import (
    RoundArchive,
    digest,
    native_fields,
    primary_bucket,
    promotion_decision,
    read,
    snapshot_agent,
    validate_harness_patch,
    verify_agent,
)


def setup_archive(tmp_path, count=100):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "agent.py"
    source.write_text("VERSION = 0\n")
    root = tmp_path / "archive"
    first = snapshot_agent(root, workspace, ["agent.py"], {"model": "fixture"})
    cases = [{"case_id": f"case-{n:03d}", "task": "fixture", "seed": n} for n in range(count)]
    protocol = {"slot_aggregation": "single_root_final_outcome", "budget": 1000,
                "information_role": "offline_data_engine", "scope": "synthetic"}
    archive = RoundArchive(root)
    manifest = archive.initialize("round-0000", first["agent_revision"], cases, protocol, synthetic=True)
    return archive, workspace, manifest


def receipt(manifest, index, success=False, recovery=False):
    case = manifest["cases"][index]
    return {"case_id": case["case_id"], "case_hash": digest(case),
        "protocol_hash": manifest["protocol_hash"], "case_matrix_hash": manifest["case_matrix_hash"],
        "attempt_id": "attempt-" + case["case_id"], "physical_episode_id": "root-" + case["case_id"],
        "agent_bundle_hash": manifest["agent_bundle_hash"], "execution_role": "round_evaluation",
        "native_action_count": 50, "native_terminal_confirmed": True, "task_success": success,
        "recovery_attempted": recovery, "physics_valid": True, "execution_valid": True}


def finish(archive, manifest, successes):
    for i in range(len(manifest["cases"])):
        archive.record(manifest["round_id"], receipt(manifest, i, i < successes, i % 2 == 0))
    return archive.seal(manifest["round_id"])


def test_all_rounds_and_correction_failures_reconstruct_growth(tmp_path):
    archive, workspace, manifest = setup_archive(tmp_path)
    first = finish(archive, manifest, 10)
    assert first["F0"] + first["Fr"] == 90
    assert first["Fr"] == 45
    assert first["final_failure_rate"] == .9
    assert first["physical_roots"] == 100
    assert first["S0"] + first["Sr"] == 10
    (workspace / "agent.py").write_text("VERSION = 1\n")
    second = snapshot_agent(archive.root, workspace, ["agent.py"], {"model": "fixture"},
                            parent_agent_revision=manifest["agent_revision"])
    m1 = archive.initialize("round-0001", second["agent_revision"], manifest["cases"], manifest["protocol"],
        parent_round_id="round-0000", synthetic=True)
    updated = finish(archive, m1, 20)
    assert updated["final_failure_rate"] == .8
    assert sum(r["old_outcome"] in {"complete_fail", "correction_still_fail"}
               and r["new_outcome"] in {"first_success", "episode_recovery_success"}
               for r in archive.transitions("round-0001")) == 10
    # A worse candidate remains a plotted point; never replace it by best-so-far.
    (workspace / "agent.py").write_text("VERSION = 2\n")
    third = snapshot_agent(archive.root, workspace, ["agent.py"], {"model": "fixture"})
    m2 = archive.initialize("round-0002", third["agent_revision"], manifest["cases"], manifest["protocol"],
        parent_round_id="round-0001", synthetic=True)
    regressed = finish(archive, m2, 5)
    assert regressed["final_failure_rate"] == .95
    assert [r["final_failure_rate"] for r in archive.report()] == [.9, .8, .95]
    assert (archive.root / "reports/growth_curve.csv").is_file()
    assert (archive.directory("round-0001") / "trajectory_inventory.parquet").read_bytes()[:4] == b"PAR1"
    decision = promotion_decision(first, updated, archive.transitions("round-0001"), {
        "minimum_paired_cases": 25, "minimum_net_new_successes": 1, "scope": "fixture"})
    assert not decision["M5_improvement_demonstrated"]
    assert "synthetic_evidence_only" in decision["reasons"]


def test_duplicate_and_missing_receipts_are_not_new_samples(tmp_path):
    archive, _, manifest = setup_archive(tmp_path, 2)
    row = receipt(manifest, 0)
    archive.record("round-0000", row)
    archive.record("round-0000", row)
    with pytest.raises(ValueError, match="incomplete round"):
        archive.seal("round-0000")
    result = archive.seal("round-0000", aborted=True, stop_reason="injected power loss")
    assert result["N_planned"] == 2
    assert result["N_closed"] == 1
    assert result["physical_roots"] == 1
    assert result["counts"]["not_executed"] == 1
    assert archive.verify_seal("round-0000")["status"] == "aborted"
    with pytest.raises(ValueError, match="already sealed"):
        archive.record("round-0000", receipt(manifest, 1))


@pytest.mark.parametrize(("failure", "gate", "bucket"), [
    ("physics_unstable", "failed", "invalid_physics"),
    ("feasibility_unknown", "unknown", "unknown"),
])
def test_native_early_gate_failure_is_accounted_without_closing_slot(tmp_path, failure, gate, bucket):
    archive, _, manifest = setup_archive(tmp_path, 2)
    raw = {"status": "failed", "failure_class": failure, "task_success": False,
           "native_execution_verification_status": "passed",
           "levels": {"V2": {"status": gate}, "V3": {"status": "not_run"}}}
    fields = native_fields(raw)
    assert fields["native_action_count"] is None
    assert fields["task_success"] is None and not fields["native_terminal_confirmed"]
    assert primary_bucket(fields) == bucket
    archive.record("round-0000", {**receipt(manifest, 0), **fields})
    archive.record("round-0000", receipt(manifest, 1, success=True))
    metrics = archive.seal("round-0000")
    assert metrics["N_planned"] == 2 and metrics["N_closed"] == 1
    assert metrics["counts"][bucket] == 1 and metrics["physical_roots"] == 2
    assert archive.verify_seal("round-0000")["status"] == "complete"
    for change in ({"native_execution_verification_status": "failed"},
                   {"failure_class": "unrecognized_failure"},
                   {"levels": {"V2": {"status": gate}, "V3": {"status": "passed"}}}):
        with pytest.raises(ValueError, match="unsupported authoritative"):
            native_fields({**raw, **change})


def test_snapshot_preexists_dispatch_and_detects_drift(tmp_path):
    archive, workspace, manifest = setup_archive(tmp_path, 1)
    verify_agent(archive.root, manifest["agent_revision"], workspace=workspace)
    (workspace / "agent.py").write_text("VERSION = 'hot change'\n")
    with pytest.raises(ValueError, match="source drift"):
        verify_agent(archive.root, manifest["agent_revision"], workspace=workspace)
    bad = receipt(manifest, 0)
    bad["agent_bundle_hash"] = digest("different")
    with pytest.raises(ValueError, match="identity mismatch"):
        archive.record("round-0000", bad)


def test_root_branch_and_changed_case_cannot_fill_a_slot(tmp_path):
    archive, _, manifest = setup_archive(tmp_path, 1)
    row = receipt(manifest, 0)
    row["parent_attempt_id"] = "parent"
    with pytest.raises(ValueError, match="branch"):
        archive.record("round-0000", row)
    row.pop("parent_attempt_id")
    row["case_hash"] = digest({"seed": 99})
    with pytest.raises(ValueError, match="case identity"):
        archive.record("round-0000", row)


def test_seal_tamper_and_async_annotation_cannot_rewrite_outcomes(tmp_path):
    archive, _, manifest = setup_archive(tmp_path, 1)
    finish(archive, manifest, 0)
    path = archive.directory("round-0000") / "metrics.json"
    metrics = read(path)
    metrics["final_success_rate"] = 1
    path.write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="artifact changed"):
        archive.report()


def test_no_native_terminal_verdict_never_becomes_physical_failure():
    base = {"native_action_count": 20, "task_success": False}
    assert primary_bucket(base) == "unknown"
    assert primary_bucket({**base, "truncated": True}) == "truncated"
    assert primary_bucket({**base, "native_action_count": 0}) == "zero_action_error"
    assert primary_bucket({**base, "infrastructure_failure": True}) == "infrastructure_error"
    assert primary_bucket({**base, "native_terminal_confirmed": True, "recovery_attempted": True}) == "correction_still_fail"
    assert primary_bucket({**base, "native_terminal_confirmed": True, "task_success": True,
                           "truncated": True}) == "first_success"


def test_changed_panel_or_budget_is_not_paired_evidence(tmp_path):
    archive, workspace, manifest = setup_archive(tmp_path, 1)
    finish(archive, manifest, 0)
    agent = snapshot_agent(archive.root, workspace, ["agent.py"], {"model": "fixture", "v": 2})
    m1 = archive.initialize("round-0001", agent["agent_revision"], manifest["cases"],
        {**manifest["protocol"], "budget": 3600}, parent_round_id="round-0000", synthetic=True)
    archive.record("round-0001", receipt(m1, 0, True))
    assert archive.transitions("round-0001")[0]["paired_comparable"] is False


def test_harness_patch_authorized_fact_read_does_not_allow_grader_write(tmp_path):
    file = tmp_path / "src/fede/providers/schedule.py"
    file.parent.mkdir(parents=True)
    file.write_text("a = 1\n")
    proposal = {"parent_agent_revision": "parent", "scope": "offline_data_engine",
        "hypothesis": "read native predicate and world pose for evidence selection",
        "evidence_refs": ["native/state.json"], "expected_effect": "earlier recovery",
        "tests": ["fault injection"], "files": [{"path": "src/fede/providers/schedule.py",
            "base_hash": digest(file.read_bytes()), "replacement_source": "a = 2\n"}]}
    assert validate_harness_patch(proposal, tmp_path) == proposal
    proposal["files"][0]["path"] = "src/fede/grader.py"
    with pytest.raises(ValueError, match="outside permitted"):
        validate_harness_patch(proposal, tmp_path)


def test_real_round_requires_raw_receipt_hash(tmp_path):
    archive, _workspace, manifest = setup_archive(tmp_path, 1)
    real = archive.initialize("round-real", manifest["agent_revision"], manifest["cases"], manifest["protocol"])
    row = receipt(real, 0)
    with pytest.raises(ValueError, match="raw native receipt"):
        archive.record("round-real", row)
    raw = tmp_path / "native.json"
    bindings = {"agent_bundle_hash": row["agent_bundle_hash"], "budget_hash": digest("budget"),
        "program_bundle_hash": digest("program"), "case_hash": row["case_hash"],
        "protocol_hash": digest("program protocol"), "physical_episode_id": row["physical_episode_id"],
        "execution_role": row["execution_role"]}
    raw.write_text(json.dumps({**bindings, "schema": "fede.aspire.paper-attempt.v1", "task": "fixture", "seed": 0,
        "native_success": False, "steps_executed": 50, "execution_complete": True,
        "program_ok": True, "infrastructure_failure": False}))
    row.update({k: v for k, v in bindings.items() if k != "protocol_hash"})
    row["program_protocol_hash"] = bindings["protocol_hash"]
    row["infrastructure_failure"] = False
    row["truncated"] = False
    row.update(raw_receipt_path=str(raw), raw_receipt_sha256=digest(raw.read_bytes()))
    archive.record("round-real", row)
    assert archive.seal("round-real")["N_closed"] == 1
    raw.write_text("corrupted external file")
    archive.verify_seal("round-real")  # The authoritative bytes are archived.


def test_original_timeout_retry_retains_both_roots_and_one_planned_slot(tmp_path):
    archive, _, first = setup_archive(tmp_path, 1)
    manifest = archive.initialize("round-retry", first["agent_revision"], first["cases"],
        {**first["protocol"], "slot_aggregation": "last_timeout_retry_root", "max_timeout_retries": 1}, synthetic=True)
    initial = {**receipt(manifest, 0), "task_success": None, "native_terminal_confirmed": False,
               "truncated": True, "contributes_to_slot": False, "timeout_retry_index": 0}
    archive.record("round-retry", initial)
    with pytest.raises(ValueError, match="incomplete"):
        archive.seal("round-retry")
    retry = {**receipt(manifest, 0, success=True), "attempt_id": "retry-1", "physical_episode_id": "root-retry-1",
             "contributes_to_slot": True, "timeout_retry_index": 1}
    archive.record("round-retry", retry)
    with pytest.raises(ValueError, match="duplicate physical root"):
        archive.record("round-retry", {**retry, "attempt_id": "unplanned-third-root"})
    metrics = archive.seal("round-retry")
    assert metrics["N_planned"] == metrics["N_closed"] == metrics["S0"] == 1
    assert metrics["physical_roots"] == metrics["attempts"] == 2
    distributions = read(archive.directory("round-retry") / "distributions.json")
    assert distributions["execution_roles"]["round_evaluation"]["outcomes"]["truncated"] == 1


def test_terminal_success_survives_media_infra_but_provider_zero_action_is_infra():
    assert primary_bucket({"native_action_count": 8, "task_success": True,
        "native_terminal_confirmed": True, "infrastructure_failure": True}) == "first_success"
    assert primary_bucket({"native_action_count": 0, "infrastructure_failure": True}) == "infrastructure_error"
    assert primary_bucket({"native_action_count": 0, "truncated": True}) == "truncated"


def test_unknown_native_count_can_seal_without_fabricating_zero(tmp_path):
    archive, _, manifest = setup_archive(tmp_path, 2)
    unknown = {**receipt(manifest, 0), "native_action_count": None,
               "native_terminal_confirmed": False, "task_success": None, "infrastructure_failure": True}
    archive.record("round-0000", unknown)
    archive.record("round-0000", receipt(manifest, 1, success=True))
    metrics = archive.seal("round-0000")
    assert metrics["N_closed"] == 1 and metrics["N_planned"] == 2
    assert metrics["counts"]["infrastructure_error"] == 1
    assert metrics["counts"]["zero_action_error"] == 0
    assert metrics["native_action_count"] is None
    assert metrics["native_action_count_observed_subtotal"] == 50
    assert metrics["native_action_unknown_attempts"] == 1
    assert archive.report()[0]["native_action_count"] is None


def test_eal_valid_truncated_prefix_is_not_a_completed_physical_failure():
    raw = {"status": "valid", "truncated": True, "lifecycle": {"timed_out": False},
           "offline_task_outcome": {"status": "valid", "task_success": False, "truncated": True},
           "native_execution_verification_status": "passed",
           "levels": {"V3": {"measurements": {"actions": 100}}}}
    fields = native_fields(raw)
    assert fields["truncated"] is True and fields["native_terminal_confirmed"] is False
    assert fields["native_action_count"] == 100
    assert primary_bucket(fields) == "truncated"
    raw.pop("levels")
    assert native_fields(raw)["native_action_count"] is None
    assert primary_bucket(native_fields(raw)) == "truncated"


def test_supervisor_unknown_actions_keep_explicit_truncation():
    fields = native_fields({"schema": "fede.aspire.supervisor_result.v1", "native_success": None,
                           "steps_executed": None, "execution_complete": False, "truncated": True})
    assert fields["native_action_count"] is None
    assert fields["truncated"] is True
    assert primary_bucket(fields) == "truncated"


def test_supervisor_observed_prefix_is_not_an_exact_action_total(tmp_path):
    raw = {"schema": "fede.aspire.supervisor_result.v1", "native_success": None,
           "steps_executed": 7, "execution_complete": False, "infrastructure_failure": True,
           "native_action_accounting": {"kind": "observed_lower_bound", "exact": False,
                                        "observed_lower_bound": 7, "unconfirmed_tail_possible": True}}
    fields = native_fields(raw)
    assert fields["native_action_count"] is None
    assert fields["native_action_accounting"]["observed_lower_bound"] == 7
    archive, _, manifest = setup_archive(tmp_path, 1)
    archive.record("round-0000", {**receipt(manifest, 0), **fields})
    metrics = archive.seal("round-0000")
    assert metrics["native_action_count"] is None
    assert metrics["native_action_count_observed_subtotal"] == 7
    assert metrics["native_action_count_kind"] == "unknown_total"
    assert metrics["native_action_unknown_attempts"] == metrics["native_action_lower_bound_attempts"] == 1


def test_authoritative_unknown_count_round_retains_bound_raw_evidence(tmp_path):
    archive, _, template = setup_archive(tmp_path, 1)
    manifest = archive.initialize("round-real", template["agent_revision"], template["cases"], template["protocol"])
    row = receipt(manifest, 0)
    bindings = {"agent_bundle_hash": row["agent_bundle_hash"], "budget_hash": digest("budget"),
                "program_bundle_hash": digest("program"), "case_hash": row["case_hash"],
                "protocol_hash": digest("program protocol"), "physical_episode_id": row["physical_episode_id"],
                "execution_role": row["execution_role"]}
    raw = {**bindings, "schema": "fede.aspire.supervisor_result.v1", "steps_executed": 7,
           "native_success": None, "execution_complete": False, "infrastructure_failure": True,
           "native_action_accounting": {"kind": "observed_lower_bound", "exact": False, "observed_lower_bound": 7}}
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps(raw))
    row.update({k: v for k, v in bindings.items() if k != "protocol_hash"})
    row.update(native_fields(raw), program_protocol_hash=bindings["protocol_hash"], raw_receipt_path=str(raw_path),
               raw_receipt_sha256=digest(raw_path.read_bytes()))
    with pytest.raises(ValueError, match="contradicts authoritative"):
        archive.record("round-real", {**row, "native_action_count": 7})
    archive.record("round-real", row)
    metrics = archive.seal("round-real")
    assert metrics["native_action_count"] is None
    assert metrics["native_action_count_observed_subtotal"] == 7
    assert metrics["N_closed"] == 0
    assert archive.verify_seal("round-real")["status"] == "complete"
    raw["native_action_accounting"]["observed_lower_bound"] = -1
    with pytest.raises(ValueError, match="lower bound"):
        native_fields(raw)


@pytest.mark.parametrize(("count", "source", "lower_bound"), [
    (7, "contiguous_tick_span_under_frozen_one_tick_native_writer", 7),
    (7, "contiguous_tick_span_under_frozen_one_tick_native_writer_within_verified_durable_prefix", 7),
    (0, "unavailable_not_confirmed_zero", None),
    (0, "durability_verification_failed_count_unknown", None),
])
def test_eal_supervisor_count_provenance_never_becomes_exact(tmp_path, count, source, lower_bound):
    raw = {"schema": "fede.eal.supervisor_termination.v1", "status": "failed", "truncated": True,
           "offline_task_outcome": {"status": "unknown", "task_success": None, "truncated": True},
           "native_execution_verification_status": "unavailable", "native_action_count_source": source,
           "levels": {"V3": {"measurements": {"actions": count}}}}
    fields = native_fields(raw)
    assert fields["native_action_count"] is None
    assert fields["native_action_accounting"]["observed_lower_bound"] == lower_bound
    archive, _, manifest = setup_archive(tmp_path, 1)
    archive.record("round-0000", {**receipt(manifest, 0), **fields})
    metrics = archive.seal("round-0000")
    assert metrics["native_action_count"] is None
    assert metrics["native_action_count_observed_subtotal"] == (lower_bound or 0)
    assert metrics["native_action_unknown_attempts"] == 1
    assert metrics["counts"]["truncated"] == 1 and metrics["N_closed"] == 0
