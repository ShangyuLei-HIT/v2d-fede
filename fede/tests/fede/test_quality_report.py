"""Quality accounting on controlled recorded fixtures; no native GPU validation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from fede.evaluation.quality import build_quality_report, write_quality_report


def _cells(tasks=("alpha",), seeds=range(5)):
    cells = []
    for task in tasks:
        for seed in seeds:
            item = f"{task}-{seed}"
            for group in ("E0", "B_prime"):
                cells.append({"cell_id": f"{item}-{group}", "item_id": item, "task": task,
                              "seed": seed, "embodiment": "aloha-agilex", "split": "quality",
                              "group": group})
    return cells


def _attempt(path, attempt_id, *, success=False, kind="initial", parent=None,
             digest=True, state=True, status="valid"):
    path.mkdir(parents=True, exist_ok=True)
    np.savez(path / "stream.npz", tick=np.arange(1, 4),
             qpos=np.array([[0., 0.], [.3, .4], [.6, .8]]),
             drive_pos=np.zeros((3, 2)), qvel=np.zeros((3, 2)), qf=np.zeros((3, 2)))
    verdict = {"hb_strict": "success" if success else "fail",
               "rt_native": "success" if success else "fail"}
    row = {"attempt_id": attempt_id, "attempt_kind": kind, "attempt_dir": str(path),
           "stream_ref": str(path / "stream.npz"), "status": status, "execution_status": status,
           "executed": True, "success": success, "verdict": verdict,
           "model_id": "recorded-deepseek-model", "cost": {"input_tokens": 100},
           "failure": None if success else {"type": "grasp_miss", "recoverable": True},
           "replay": {"status": "valid", "fresh_worker": True, "digest_match": digest,
                      "state_match": state, "verdict_match": True, "verdict": dict(verdict)}}
    if parent:
        row["parent_attempt_id"] = parent
    return row


def _media(path, attempt):
    path.mkdir(parents=True, exist_ok=True)
    references = {"video": path / "video.mp4", "hdf5": path / "data.h5", "observation_ref": path / "obs.npz"}
    for value in references.values():
        value.write_bytes(b"protocol fixture; media parser is the runner's responsibility")
    return {"status": "valid", "attempt_id": attempt["attempt_id"],
            **{key: str(value) for key, value in references.items()}}


def _row(cell, attempts=(), *, media=None, status="valid", complete=True, expert_success=True):
    if cell["group"] == "E0":
        return {**cell, "status": status, "success": expert_success, "execution_complete": complete,
                "verdict": {"hb_strict": "success" if expert_success else "fail", "rt_native": "success" if expert_success else "fail"},
                "cost": {"input_tokens": 0, "sim_seconds": 7}}
    success = any(a["success"] and a["status"] == "valid" for a in attempts)
    initial = bool(attempts and attempts[0]["success"] and attempts[0]["status"] == "valid")
    return {**cell, "status": status, "success": success, "initial_success": initial,
            "recovered": success and not initial, "attempts": list(attempts),
            "execution_complete": complete, "quality_media": media,
            "verdict": {"hb_strict": "success" if success else "fail", "rt_native": "success" if success else "fail"},
            "cost": {"input_tokens": 3, "output_tokens": 2, "sim_seconds": 4}}


def _rejected(attempt_id):
    return {"attempt_id": attempt_id, "attempt_kind": "initial", "status": "valid", "executed": False,
            "success": False, "failure": {"type": "code_contract", "recoverable": False},
            "verdict": {"hb_strict": "fail", "rt_native": "fail"},
            "replay": {"status": "not_applicable"}, "cost": {"input_tokens": 2, "ticks": 0, "sim_seconds": 0}}


def test_full_task_accounting_excludes_experts_and_distinguishes_macro_micro(tmp_path):
    cells = _cells(("alpha", "beta"))
    rows = []
    for cell in cells:
        if cell["group"] == "E0":
            rows.append(_row(cell))
            continue
        physical_invalid = cell["task"] == "beta" and cell["seed"] > 0
        status = "physics_invalid" if physical_invalid else "valid"
        attempt = _attempt(tmp_path / cell["cell_id"], cell["item_id"],
                           success=cell["seed"] == 0, status=status)
        if physical_invalid:
            attempt["failure"] = {"type": "physics_invalid", "recoverable": False}
        rows.append(_row(cell, [attempt], status=status, complete=not physical_invalid))
    result = build_quality_report(rows, cells, bootstrap_samples=100)
    assert result["collection_done"] is True
    assert result["campaign_acceptance"] is False
    assert result["status"] == "observed_not_accepted"
    assert result["counts"]["planned"] == result["counts"]["observed"] == 10
    assert result["counts"]["valid"] == 6  # Ten E0 successes cannot inflate this denominator.
    assert result["counts"]["physics_invalid_roots"] == 4
    assert result["counts"]["pending_cells"] == 0
    assert result["rates"]["valid_ultimate_success"]["macro"]["estimate"] == pytest.approx(.6)
    assert result["rates"]["valid_ultimate_success"]["micro"]["estimate"] == pytest.approx(2 / 6)
    assert all(task["planned"] == 5 for task in result["tasks"])
    assert result["cost"]["generated"]["totals"]["input_tokens"] == 30
    assert result["cost"]["calibration"]["totals"]["sim_seconds"] == 70
    assert result["models"] == {"recorded-deepseek-model": 10}
    assert result["conclusion_final"] is True


def test_itt_includes_unrecoverable_code_rejection_and_counts_branch_success_once(tmp_path):
    cells = _cells(seeds=range(2))
    generated = [c for c in cells if c["group"] != "E0"]
    parent = _attempt(tmp_path / "parent", "root")
    children = [_attempt(tmp_path / str(i), f"child-{i}", success=True, kind="recovery", parent="root") for i in (1, 2)]
    rows = [_row(c) for c in cells if c["group"] == "E0"]
    rows += [_row(generated[0], [parent, *children]), _row(generated[1], [_rejected("contract")])]
    report = build_quality_report(rows, cells, bootstrap_samples=100)
    assert report["counts"]["valid"] == 2
    assert report["counts"]["failed_roots"] == 2
    assert report["counts"]["recovered"] == 1
    assert report["counts"]["recovery_attempts"] == 2
    assert report["counts"]["nonexecuted_roots"] == 1
    assert report["rates"]["recovery_itt"]["micro"]["estimate"] == .5
    assert report["rates"]["recovery_launched"]["micro"]["estimate"] == 1
    assert report["rates"]["recovery_recoverable"]["micro"]["estimate"] == 1
    assert report["attempt_replay"]["nonexecuted_excluded"] == 1
    assert report["cost"]["generated"]["totals"]["input_tokens"] == 6  # Not 6 + child costs.


@pytest.mark.parametrize("digest,state,verdict,fresh,strict,equivalent", [
    (True, True, True, True, 1, 1), (False, True, True, True, 0, 1),
    (False, False, True, True, 0, 0), (True, True, False, True, 0, 0),
    (True, True, True, False, 0, 0)])
def test_strict_and_tolerant_replay_are_separate(tmp_path, digest, state, verdict, fresh, strict, equivalent):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root", digest=digest, state=state)
    attempt["replay"].update(verdict_match=verdict, fresh_worker=fresh)
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells, bootstrap_samples=10)
    assert report["counts"]["verified_usable"] == strict
    assert report["counts"]["state_equivalent_usable"] == equivalent
    assert attempt["replay"]["digest_match"] is digest


def test_dual_verdict_contents_must_match_even_when_boolean_claim_is_true(tmp_path):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root", success=True)
    attempt["replay"]["verdict"]["rt_native"] = "fail"
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells, bootstrap_samples=10)
    assert report["counts"]["verified_usable"] == report["counts"]["state_equivalent_usable"] == 0


@pytest.mark.parametrize("damage", ["nan", "tick_gap", "joint_limit", "missing"])
def test_objective_stream_diagnostics_reject_corruption_without_relabeling_outcome(tmp_path, damage):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root", success=True)
    path = Path(attempt["stream_ref"])
    if damage == "missing":
        path.unlink()
    elif damage == "joint_limit":
        attempt["joint_limits"] = [[0, .5], [0, 1]]
    else:
        qpos = np.zeros((3, 2))
        if damage == "nan":
            qpos[1, 0] = np.nan
        np.savez(path, tick=[1, 3, 4] if damage == "tick_gap" else [1, 2, 3], qpos=qpos, drive_pos=np.zeros((3, 2)))
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells, bootstrap_samples=10)
    assert report["counts"]["ultimate_success"] == 1
    assert report["counts"]["verified_usable"] == 0
    assert report["records"][0]["stream_quality"]["status"] in {"invalid", "unavailable"}
    assert not report["campaign_acceptance"]


def test_stream_motion_is_measured_in_joint_configuration_units(tmp_path):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root")
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells, bootstrap_samples=10)
    measured = report["records"][0]["stream_quality"]
    assert measured["duration_seconds"] == 3 / 250
    assert measured["configuration_endpoint_l2"] == measured["configuration_path_l2"] == 1
    assert measured["configuration_max_step_l2"] == .5
    assert measured["joint_limits_checked"] is False
    assert "not metres or a quality score" in measured["motion_units"]


def test_pending_cells_preserve_five_planned_denominator_and_no_final_conclusion(tmp_path):
    cells = _cells()
    attempt = _attempt(tmp_path / "attempt", "root", success=True)
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells, bootstrap_samples=10)
    assert report["collection_done"] is False and report["conclusion_final"] is False
    assert report["status"] == "partial"
    assert report["counts"]["planned"] == 5 and report["counts"]["observed"] == 1
    assert report["rates"]["valid_ultimate_success"]["micro"]["estimate"] == 1
    assert report["rates"]["ultimate_success_per_planned_root"]["micro"]["estimate"] == .2
    assert "不能作为全量质量结论" in report["conclusion"]
    assert len(report["records"]) == 5


def test_unresolved_child_keeps_failed_root_in_itt_but_blocks_conclusion(tmp_path):
    cells = _cells(seeds=[0])
    root = _attempt(tmp_path / "attempt", "root")
    child = _attempt(tmp_path / "child", "child", kind="recovery", parent="root", status="infra_error")
    report = build_quality_report([_row(cells[0]), _row(cells[1], [root, child], complete=False)], cells, bootstrap_samples=10)
    assert report["collection_done"] is True and report["campaign_acceptance"] is False
    assert report["conclusion_final"] is False
    assert report["rates"]["recovery_itt"]["n"] == 1
    assert report["rates"]["recovery_itt"]["micro"]["estimate"] == 0
    assert report["counts"]["infra_affected_roots"] == 1


def test_expert_unsolved_is_separate_from_all_task_generation_success(tmp_path):
    cells = _cells(seeds=range(2))
    rows = []
    for cell in cells:
        rows.append(_row(cell, expert_success=cell["seed"] == 0) if cell["group"] == "E0" else
                    _row(cell, [_attempt(tmp_path / cell["cell_id"], cell["item_id"], success=cell["seed"] == 1)]))
    result = build_quality_report(rows, cells, bootstrap_samples=10)
    assert result["rates"]["valid_ultimate_success"]["micro"]["estimate"] == .5
    assert result["rates"]["expert_paired_ultimate_success"]["n"] == 1
    assert result["rates"]["expert_paired_ultimate_success"]["micro"]["estimate"] == 0


def test_orphan_success_cannot_inflate_root_recovery(tmp_path):
    cells = _cells(seeds=[0])
    root = _attempt(tmp_path / "root", "root")
    child = _attempt(tmp_path / "child", "child", success=True, kind="recovery", parent="absent")
    result = build_quality_report([_row(cells[0]), _row(cells[1], [root, child])], cells, bootstrap_samples=10)
    assert result["counts"]["ultimate_success"] == result["counts"]["recovered"] == 0
    assert "recovery branch is orphaned or cyclic" in result["evidence_errors"][0]["errors"]


def test_only_complete_verified_data_can_pass_and_failed_videos_are_linked(tmp_path):
    cells = _cells(tasks=("<script>alert(1)</script>",), seeds=[0])
    root = _attempt(tmp_path / "root", "root")
    media = _media(tmp_path / "media", root)
    rows = [_row(cells[0]), _row(cells[1], [root], media=media)]
    result = build_quality_report(rows, cells, bootstrap_samples=10)
    assert result["campaign_acceptance"] is True  # Data integrity can pass for a failed trajectory.
    assert result["counts"]["complete_fail"] == 1 and result["counts"]["ultimate_success"] == 0
    files = write_quality_report(result, tmp_path / "report")
    assert set(files) == {"json", "md", "csv", "html"}
    assert json.loads(Path(files["json"]).read_text())["counts"]["planned"] == 1
    page = Path(files["html"]).read_text()
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    assert '<video controls preload="none"' in page
    assert "grasp_miss" in page and "../media/video.mp4" in page
    with Path(files["csv"]).open() as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 1 and table[0]["complete_fail"] == "1"
    assert table[0]["ultimate_success"] == "0"
    Path(media["hdf5"]).unlink()
    changed = build_quality_report(rows, cells, bootstrap_samples=10)
    assert changed["campaign_acceptance"] is False and changed["counts"]["media_usable"] == 0


def test_duplicate_or_foreign_receipts_and_multiple_groups_are_rejected(tmp_path):
    cells = _cells(seeds=[0])
    with pytest.raises(ValueError, match="duplicate observed"):
        build_quality_report([_row(cells[0]), _row(cells[0])], cells, bootstrap_samples=10)
    altered = _row(cells[0])
    altered["seed"] = 99
    with pytest.raises(ValueError, match="frozen cell identity"):
        build_quality_report([altered], cells, bootstrap_samples=10)
    with pytest.raises(ValueError, match="one generated root"):
        build_quality_report([], [*cells, {**cells[1], "cell_id": "extra", "group": "A"}], bootstrap_samples=10)


def test_billed_and_logical_token_costs_are_distinct_with_explicit_legacy_fallback(tmp_path):
    cells = _cells(seeds=range(2))
    generated = [c for c in cells if c["group"] != "E0"]
    rows = [_row(c) for c in cells if c["group"] == "E0"]
    cached = _row(generated[0], [_attempt(tmp_path / "cached", "cached")])
    cached["cost"] = {"input_tokens": 0, "output_tokens": 0,
                      "logical_input_tokens": 500, "logical_output_tokens": 40, "sim_seconds": 3}
    legacy = _row(generated[1], [_attempt(tmp_path / "legacy", "legacy")])
    rows += [cached, legacy]
    report = build_quality_report(rows, cells, bootstrap_samples=10)
    cost = report["cost"]["generated"]
    assert cost["billed_tokens"] == {"input_tokens": 3, "output_tokens": 2}
    assert cost["logical_tokens"] == {"input_tokens": 503, "output_tokens": 42}
    assert cost["logical_fallback_rows"] == 1
    assert cost["usd"] is None
    assert "lower bounds" in cost["logical_source"]


def test_declared_no_media_protocol_keeps_media_availability_visible(tmp_path):
    cells = _cells(seeds=[0])
    root = _attempt(tmp_path / "root", "root")
    report = build_quality_report([_row(cells[0]), _row(cells[1], [root])], cells,
                                  metadata={"media_required": False}, bootstrap_samples=10)
    assert report["campaign_acceptance"] is True
    assert report["media_required"] is False and report["counts"]["media_usable"] == 0


def test_expert_item_must_match_generated_seed_before_pairing():
    cells = _cells(seeds=[0])
    cells[0]["seed"] = 1
    with pytest.raises(ValueError, match="paired E0"):
        build_quality_report([], cells, bootstrap_samples=10)


def test_terminal_physics_invalid_receipt_without_stream_is_observed():
    cells = _cells(seeds=[0])
    report = build_quality_report([_row(cells[0]), _row(cells[1], status="physics_invalid", complete=False)],
                                  cells, bootstrap_samples=10)
    assert report["collection_done"] is True
    assert report["counts"]["physics_invalid_roots"] == 1
    assert report["counts"]["pending_roots"] == 0
    assert report["campaign_acceptance"] is False


def test_stream_duration_uses_recorded_media_timestep(tmp_path):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root")
    media = {"attempt_id": "root", "physics_timestep_seconds": .002}
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt], media=media)],
                                  cells, bootstrap_samples=10)
    assert report["records"][0]["stream_quality"]["duration_seconds"] == .006


def test_failed_provider_keeps_dispatched_repairs_and_usage_even_without_attempt_cost():
    cells = _cells(seeds=[0])
    failed = {**cells[1], "status": "infra_error", "execution_complete": False,
              "error": "provider failed after two gate repair responses"}
    ledger = {"reserved_calls": 3, "response_count": 2, "input_tokens": 1200,
              "output_tokens": 140, "usd": None, "source": "provider_usage.jsonl",
              "scope": "uncached dispatched requests including failed requests"}
    report = build_quality_report([_row(cells[0]), failed], cells,
                                  metadata={"provider_ledger": ledger}, bootstrap_samples=10)
    cost = report["cost"]["generated"]
    assert cost["actual_dispatches"] == 3 and cost["response_count"] == 2
    assert cost["billed_tokens"] == {"input_tokens": 1200, "output_tokens": 140}
    assert cost["totals"]["input_tokens"] == 1200
    assert cost["audited_attempt_cost"]["rows_missing_cost"] == 1
    assert cost["audited_attempt_cost"]["billed_tokens"]["input_tokens"] == 0
    assert cost["ledger_gap"]["reserved_calls_without_response"] == 1
    assert cost["ledger_gap"]["tokens_not_attributed_to_attempt_rows"]["input_tokens"] == 1200
    assert cost["logical_tokens_complete"] is False
    assert cost["usd"] is None
    assert report["collection_done"] is True and report["conclusion_final"] is False


def test_provider_ledger_is_not_added_twice_to_attempt_cost(tmp_path):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root")
    ledger = {"reserved_calls": 1, "response_count": 1, "input_tokens": 3, "output_tokens": 2}
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells,
                                  metadata={"provider_ledger": ledger}, bootstrap_samples=10)
    cost = report["cost"]["generated"]
    assert cost["billed_tokens"]["input_tokens"] == cost["totals"]["input_tokens"] == 3
    assert cost["audited_attempt_cost"]["totals"]["input_tokens"] == 3
    assert cost["ledger_gap"]["tokens_not_attributed_to_attempt_rows"] == {"input_tokens": 0, "output_tokens": 0}


def test_invalid_provider_ledger_summary_is_not_silently_trusted():
    cells = _cells(seeds=[0])
    with pytest.raises(ValueError, match="responses exceed"):
        build_quality_report([], cells, metadata={"provider_ledger": {
            "reserved_calls": 1, "response_count": 2, "input_tokens": 0, "output_tokens": 0}}, bootstrap_samples=10)


@pytest.mark.parametrize("status", ["busy", "unavailable"])
def test_live_ledger_unavailable_preserves_attempt_cost_and_unknown_dispatches(tmp_path, status):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root")
    ledger = {"status": status, "source": "provider_calls.jsonl",
              "scope": "uncached dispatched requests including failed requests"}
    report = build_quality_report([_row(cells[0]), _row(cells[1], [attempt])], cells,
                                  metadata={"provider_ledger": ledger}, bootstrap_samples=10)
    cost = report["cost"]["generated"]
    assert cost["billed_tokens"] == {"input_tokens": 3, "output_tokens": 2}
    assert cost["totals"] == cost["audited_attempt_cost"]["totals"]
    assert cost["actual_dispatches"] is None and cost["response_count"] is None
    assert cost["provider_ledger"]["status"] == status
    assert cost["ledger_gap"]["tokens_not_attributed_to_attempt_rows"] is None
    assert "provider_cost_ledger_unavailable" in report["acceptance_reasons"]


@pytest.mark.parametrize("failure_mode", ["squared_norm", "difference", "duration"])
def test_overflowing_diagnostic_does_not_abort_collection_report(tmp_path, failure_mode):
    cells = _cells(seeds=[0, 1])
    normal = _attempt(tmp_path / "normal", "normal")
    invalid = _attempt(tmp_path / "invalid", "invalid", status="physics_invalid")
    invalid["failure"] = {"type": "physics_invalid", "recoverable": False}
    magnitude = 1e200 if failure_mode == "squared_norm" else 1e308
    qpos = np.array([[0.], [magnitude], [-magnitude]]) if failure_mode != "duration" else np.zeros((3, 1))
    assert np.isfinite(qpos).all()  # The arithmetic, not the stored input, overflows.
    np.savez(invalid["stream_ref"], tick=np.arange(1, 4), qpos=qpos, drive_pos=np.zeros((3, 1)))
    media = {"physics_timestep_seconds": 1e308} if failure_mode == "duration" else None
    rows = [_row(cells[0]), _row(cells[1], [normal]), _row(cells[2]),
            _row(cells[3], [invalid], status="physics_invalid", media=media)]
    report = build_quality_report(rows, cells, metadata={"media_required": False}, bootstrap_samples=10)
    diagnostic = report["records"][1]["stream_quality"]
    assert diagnostic["status"] == "invalid"
    assert "overflow" in diagnostic["reason"] or "nonfinite derived" in diagnostic["reason"]
    assert "configuration_path_l2" not in diagnostic
    assert report["records"][0]["verified_usable"] is True
    assert report["collection_done"] is True and report["campaign_acceptance"] is False
    paths = write_quality_report(report, tmp_path / "report")
    persisted = json.loads(Path(paths["json"]).read_text())
    assert persisted["counts"]["observed"] == 2
    assert persisted["counts"]["physics_invalid_roots"] == 1


def test_budget_preexecution_is_observed_policy_stop_without_physical_evidence(tmp_path):
    cells = _cells(seeds=[0])
    stopped = {**cells[1], "status": "budget_exhausted", "executed": False, "attempts": [],
               "outcome": "complete_fail", "success": False, "execution_complete": True,
               "episode_budget": {"stopped": True, "stops": [{"resource": "model_calls"}]}}
    report = build_quality_report([_row(cells[0]), stopped], cells, bootstrap_samples=10)
    counts = report["counts"]
    assert counts["budget_exhausted_roots"] == counts["budget_preexecution_roots"] == 1
    assert counts["budget_exhausted_attempts"] == counts["physical_attempts"] == counts["valid"] == 0
    assert counts["infra_affected_roots"] == counts["execution_incomplete"] == 0
    assert report["collection_done"] is True and report["conclusion_final"] is True
    assert report["campaign_acceptance"] is False
    assert "strict_verified_usable_shortfall" in report["acceptance_reasons"]
    assert report["rates"]["ultimate_success_per_planned_root"]["n"] == 1
    assert report["rates"]["ultimate_success_per_planned_root"]["numerator"] == 0
    assert report["rates"]["valid_ultimate_success"]["n"] == 0
    paths = write_quality_report(report, tmp_path / "report")
    with Path(paths["csv"]).open() as handle:
        task = next(csv.DictReader(handle))
    assert task["budget_exhausted_roots"] == task["budget_preexecution_roots"] == "1"
    assert "budget_exhausted_roots" in Path(paths["html"]).read_text()


def test_budget_stop_after_physical_failure_preserves_valid_itt_and_acceptance(tmp_path):
    cells = _cells(seeds=[0])
    attempt = _attempt(tmp_path / "attempt", "root")
    generated = _row(cells[1], [attempt], media=_media(tmp_path / "media", attempt))
    generated["episode_budget"] = {"stopped": True, "stops": [{"resource": "sim_ticks"}]}
    report = build_quality_report([_row(cells[0]), generated], cells, bootstrap_samples=10)
    counts = report["counts"]
    assert counts["budget_exhausted_roots"] == counts["valid"] == counts["failed_roots"] == 1
    assert counts["budget_preexecution_roots"] == counts["infra_affected_roots"] == 0
    assert counts["generated_attempts"] == counts["physical_attempts"] == 1
    assert counts["budget_exhausted_attempts"] == 0  # No invented blocked recovery branch.
    assert report["records"][0]["status"] == "valid"
    assert report["rates"]["recovery_itt"]["n"] == 1
    assert report["rates"]["recovery_itt"]["numerator"] == 0
    assert report["campaign_acceptance"] is True and report["conclusion_final"] is True
