"""Small independent accounting fixtures; no native physics is simulated."""
from __future__ import annotations

import json

from tools.fede.build_cap_inventory import build_inventory, digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def load(path):
    return json.loads(path.read_text())


def native(root, name, *, physical="same-root", count=3, resume=False, success=True):
    directory = root / "validation" / name / "native"
    write(directory / "request.json", {"task": "handover", "source": "pass", "physical_episode_id": physical,
        "execution_role": "recovery_validation" if resume else "program_validation", "seed": 101,
        **({"resume_from": "checkpoint.npz"} if resume else {})})
    write(directory / "result.json", {"schema": "fede.aspire.paper-attempt.v1", "task": "handover", "seed": 101,
        "physical_episode_id": physical, "initial_state_hash": "fixture-initial", "steps_executed": count,
        "native_success": success, "execution_complete": True, "wall_duration_s": 2.,
        "execution_role": "recovery_validation" if resume else "program_validation"})
    return directory


def inventory(root):
    import pyarrow.parquet as pq
    return pq.read_table(root / "reports/global_trajectory_inventory.parquet").to_pylist()


def test_planned_queue_never_becomes_100_real_roots_and_checkpoint_segments_share_logical_root(tmp_path):
    root = tmp_path / "formal"
    write(root / "production_validation/production_100_preregistered/collection_manifest.json",
          {"slots": [{"slot_id": str(i), "physical_episode_id": "future-" + str(i), "case": {"case_id": str(i)}} for i in range(100)]})
    native(root, "parent", count=3)
    native(root, "child", count=2, resume=True)
    native(root, "zero", count=0, physical="zero-root", success=False)
    summary = build_inventory(root)
    assert summary["counts"]["planned_slots"] == 100
    assert summary["counts"]["registered_worker_attempts"] == 3
    assert summary["counts"]["distinct_declared_logical_root_ids"] == 2
    assert summary["counts"]["action_segments"] == 2
    assert summary["counts"]["native_actions_observed"] == 5
    assert summary["counts"]["known_zero_action_attempts"] == 1
    zero = next(row for row in inventory(root) if row["physical_episode_id"] == "zero-root")
    assert zero["physical_start_confirmed"] is True and zero["robot_trajectory"] is False
    child = next(row for row in inventory(root) if row["attempt_kind"] == "checkpoint_reconstruction")
    assert child["fresh_logical_root_confirmed"] is False
    assert child["initialization_reset_lower_bound"] == 1


def test_imported_and_inner_logical_response_cost_is_charged_once_and_unknown_usage_stays_unknown(tmp_path):
    root = tmp_path / "formal"
    logical = root / "development/agent_rounds/round-0000/case/attempt-000/session/generation/bootstrap-000"
    response = {"request_id": "real-request", "usage": {"input_tokens": 10, "output_tokens": 4, "cached_input_tokens": 6},
                "usage_is_exact": True, "latency_s": 3.}
    write(logical / "response.json", response)
    physical = logical / "provider_requests/real-request"
    write(physical / "request.json", {"metadata": {"request_id": "real-request"}})
    write(physical / "response.json", {**response, "request_id": None})
    (physical / "lifecycle.jsonl").write_text('{"state":"running"}\n{"state":"completed"}\n')
    write(logical / "provider_requests/unknown-request/request.json", {"metadata": {"request_id": "unknown-request"}})
    write(root / "development/handover_program/session/programs/r001_fixture/bundle.json", {
        "generation_provenance": {"model_called_for_this_matrix": False, "origin_usage": response["usage"],
                                  "origin_response_path": str(logical / "response.json")}})
    summary = build_inventory(root)
    assert summary["provider_total"]["deduplicated_request_records"] == 2
    assert summary["provider_total"]["exact_input_tokens"] == 10
    assert summary["provider_total"]["exact_output_tokens"] == 4
    assert summary["provider_total"]["usage_unknown_requests"] == 1
    costs = load(root / "reports/global_costs.json")
    assert len(costs["import_reuse_edges"]) == 1
    pending = next(row for row in costs["request_ledger"] if row["request_id"] == "unknown-request")
    assert pending["input_tokens"] is None


def test_conflicting_exact_usage_for_same_request_is_reported_unknown_not_double_summed(tmp_path):
    root = tmp_path / "formal"
    for name, count in [("one", 10), ("two", 20)]:
        write(root / name / "response.json", {"request_id": "same", "usage_is_exact": True,
              "usage": {"input_tokens": count, "output_tokens": 2}})
    summary = build_inventory(root)
    assert summary["provider_total"]["deduplicated_request_records"] == 1
    assert summary["provider_total"]["exact_input_tokens"] == 0
    assert summary["provider_total"]["usage_unknown_requests"] == 1
    assert load(root / "reports/global_costs.json")["request_ledger"][0]["conflicts"]


def test_eal_missing_receipt_uses_durable_native_lower_bound_and_preserves_raw_failure(tmp_path):
    from logistics_benchmark.runtime.backends.native_edges import NativeEdgeJournal
    root = tmp_path / "formal"
    directory = root / "development/eal_short_session_v2_retry/validation/revision/case/repeat-000/native"
    write(directory / "native_request.json", {"execution_binding": {"physical_episode_id": "eal-root"}})
    path = write(directory / "result.json", {"status": "failed", "levels": {"V3": {"measurements": {"actions": 0}}}})
    original = path.read_bytes()
    with NativeEdgeJournal(directory / "native_edges.jsonl", durable_interval_s=1000.) as journal:
        for phase in ("begin", "applied", "commit"):
            journal({"schema": "logistics.native_edge.v1", "phase": phase, "physics_tick": 0, "physics_tick_end": 1})
    build_inventory(root)
    row = next(row for row in inventory(root) if row["entity_kind"] == "attempt_segment")
    assert row["native_action_count"] == 1
    assert row["native_action_count_kind"] == "observed_lower_bound"
    assert row["robot_trajectory"] is True
    assert row["task_success"] is None
    assert path.read_bytes() == original


def test_registered_missing_result_is_unknown_not_zero_or_confirmed_physical_start(tmp_path):
    root = tmp_path / "formal"
    write(root / "development/eal_isolated/validation/rev/case/repeat-000/registration.json",
          {"physical_episode_id": "registered-only"})
    summary = build_inventory(root)
    assert summary["counts"]["registered_worker_attempts"] == 1
    assert summary["counts"]["physical_start_unknown_attempts"] == 1
    row = inventory(root)[0]
    assert row["native_action_count"] is None and row["physical_start_confirmed"] is None


def test_launcher_copy_is_not_a_second_native_attempt_and_eal_task_name_does_not_change_units(tmp_path):
    root = tmp_path / "formal"
    directory = native(root, "aspire_native_challenge_v1")
    (directory.parent / "request.json").write_bytes((directory / "request.json").read_bytes())
    eal = root / "development/eal_session/validation/rev/case/repeat-000/native"
    write(eal / "native_request.json", {"task": "sorting", "execution_binding": {"physical_episode_id": "eal-root"}})
    result = {"levels": {"V3": {"measurements": {"actions": 100}}}, "execution_complete": True}
    write(eal / "native_receipt.json", result)
    write(eal / "result.json", result)
    summary = build_inventory(root)
    assert summary["counts"]["attempt_records"] == 2
    assert summary["counts"]["native_actions_observed"] is None
    assert summary["counts"]["native_actions_by_tick_domain"] == {
        "ASPIRE_environment_action_edge": 3, "EAL_native_physics_tick_edge": 100}


def test_semantic_budget_stop_erratum_overrides_only_derived_inventory(tmp_path):
    root = tmp_path / "formal"
    directory = native(root, "aspire_native_schema", success=False)
    raw = (directory / "result.json").read_bytes()
    write(root / "validation/eal_short_v1_semantic_invalidation.json", {"source_native_result_sha256": digest(raw)})
    build_inventory(root)
    row = next(row for row in inventory(root) if row["entity_kind"] == "attempt_segment")
    assert row["task_success"] is None and row["truncated"] is True
    assert row["primary_reporting_bucket"] == "truncated"
    assert (directory / "result.json").read_bytes() == raw


def test_reference_attempt_slots_and_costs_remain_unpooled_and_not_physical_reset_proof(tmp_path):
    root = tmp_path / "formal"
    for name, count in [("old", 10), ("new", 20)]:
        directory = root / "validation/aspire_reference" / name
        write(directory / "validation_result.json", {"attempt_slots_entered_by_retry_loop": 2, "status": "incomplete"})
        metadata = write(directory / "requests" / name / "request_meta.json", {"request_id": name})
        write(metadata.parent / "response_meta.json", {"object": "chat.completion", "usage": {"prompt_tokens": count, "completion_tokens": 2}})
        write(directory / "timing_summary.json", {"request_inventory": [{"request_id": name, "state": "completed",
            "duration_seconds": 3., "source_refs": [{"path": str(metadata)}]}]})
    summary = build_inventory(root)
    assert summary["counts"]["reference_retry_loop_slots"] == 4
    assert summary["counts"]["confirmed_physical_starts"] == 0
    costs = load(root / "reports/global_costs.json")
    assert costs["reference_results_pooled"] is False
    assert costs["by_scope"]["reference:old"]["exact_input_tokens"] == 10
    assert costs["by_scope"]["reference:new"]["exact_input_tokens"] == 20
    assert all(row["task_success"] is None for row in inventory(root))


def test_rebuild_same_inputs_is_deterministic_and_preserves_old_revision_when_inputs_grow(tmp_path):
    root = tmp_path / "formal"
    directory = native(root, "one")
    raw = (directory / "result.json").read_bytes()
    first = build_inventory(root)
    outputs = {path.name: path.read_bytes() for path in (root / "reports").glob("global_*")}
    again = build_inventory(root)
    assert first == again
    assert outputs == {path.name: path.read_bytes() for path in (root / "reports").glob("global_*")}
    native(root, "two", physical="new-root")
    changed = build_inventory(root)
    assert changed["inventory_revision"] != first["inventory_revision"]
    assert (root / "reports/inventory_revisions" / first["inventory_revision"][7:]).is_dir()
    assert (directory / "result.json").read_bytes() == raw


def test_qualification_plans_not_double_counted_after_dispatch_manifest_and_seed_pool_is_separate(tmp_path):
    root = tmp_path / "formal"
    directory = root / "production_validation/handover_production_v1"
    cases = [{"case_id": "qual-" + str(seed), "execution_seed": seed} for seed in (501, 502)]
    plan = write(root / "release_scopes/plan.json", {"qualification_cases": cases})
    write(directory / "preregistration.json", {"schema": "fede.production_rebind.validation.v1",
        "scope_plan_path": str(plan), "production_seed_pool": [1001, 1002], "qualification_seed_pool": [501, 502]})
    first = build_inventory(root)
    assert first["counts"]["planned_slots"] == 2
    assert first["counts"]["registered_seed_pool_entries"] == 2
    assert first["counts"]["confirmed_physical_starts"] == 0
    write(directory / "qualification/preregistration.json", {"execution_role": "program_validation",
        "slots": [{"case": case, "physical_episode_id": "future-" + case["case_id"]} for case in cases]})
    second = build_inventory(root)
    assert second["counts"]["planned_slots"] == 2
    assert second["counts"]["registered_worker_attempts"] == 0


def test_explicit_diagnostic_root_plan_is_separate_from_two_checkpoint_attempts(tmp_path):
    root = tmp_path / "formal"
    directory = root / "validation/m3_checkpoint_continuation"
    write(directory / "protocol.json", {"schema": "fede.m3.checkpoint_native_validation.v1", "planned_roots": 1,
        "planned_attempts": 2, "seed": 101})
    native(root, "m3_checkpoint_continuation/parent", count=30)
    native(root, "m3_checkpoint_continuation/continuation", count=30, resume=True)
    summary = build_inventory(root)
    assert summary["counts"]["planned_slots"] == 1
    assert summary["counts"]["attempt_records"] == 2
    assert summary["counts"]["distinct_declared_logical_root_ids"] == 1
    assert summary["counts"]["native_actions_observed"] == 60
