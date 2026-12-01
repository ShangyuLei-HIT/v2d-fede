from __future__ import annotations

import asyncio
import json

import pytest

from fede.evaluation.baseline import run_e1_baseline
from fede.evaluation.campaign import (
    CampaignRunner,
    build_matrix,
    fingerprint,
    group_options,
    load_split,
    summarise_matrix,
    validate_nonexecuted_failure,
)
from fede.evaluation.metrics import conditional_recovery, success_rates
from fede.evaluation.stats import cluster_bootstrap, paired_cluster_bootstrap


def _cell(group="A", seed=0, task="task", split="dev", success=True):
    identity = {"task": task, "seed": seed, "embodiment": "aloha-agilex", "split": split, "sample_idx": 0}
    cell = {**identity, "item_id": fingerprint(identity), "group": group,
            "options": group_options(group), "ablation": None}
    cell["cell_id"] = fingerprint(cell)
    return cell


def _result(success=True):
    return {"backend": "fake", "status": "valid", "initial_success": success,
            "success": success, "result": "first_success" if success else "complete_fail",
            "verdict": {"rt_native": "success" if success else "fail",
                        "hb_strict": "success" if success else "fail"},
            "replay_digest_match": True, "replay_verdict_match": True, "cost": {"input_tokens": 2}}


def test_recovery_itt_counts_roots_not_successful_branches():
    roots = [{"attempt_id": f"root{i}", "episode_id": f"ep{i}", "status": "valid",
              "attempt_kind": "initial", "verdict": {"hb_strict": "fail"},
              "failure": {"recoverable": i == 0}} for i in range(2)]
    children = [{"attempt_id": f"child{i}", "parent_attempt_id": "root0",
                 "episode_id": "ep0", "attempt_kind": "recovery", "status": "valid",
                 "verdict": {"hb_strict": "success"}} for i in range(3)]
    metrics = conditional_recovery([*roots, *children])
    assert metrics["itt"] == 0.5
    assert metrics["recovery_successes"] == 1
    assert metrics["branch_successes"] == 3
    assert metrics["recoverable_rate"] == metrics["launched_rate"] == 1
    assert conditional_recovery([])["itt"] is None


def test_macro_average_and_paired_clusters():
    episodes = [{"task": "easy", "status": "valid", "result": "first_success"}] * 9
    episodes += [{"task": "hard", "status": "valid", "result": "complete_fail"}]
    episodes += [{"task": "hard", "status": "infra_error", "result": "complete_fail"}]
    report = success_rates(episodes)
    assert report["ultimate_success_rate"] == 0.5
    assert report["micro"]["ultimate_success_rate"] == 0.9
    result = cluster_bootstrap({"easy": [1] * 9, "hard": [0]}, samples=100)
    assert result["mean"] == 0.5 and result["tasks"] == 2
    paired = paired_cluster_bootstrap({"task": [(0, 1)] * 4}, samples=50)
    assert paired["delta"] == paired["lo"] == paired["hi"] == 1


def test_split_and_matrix_keep_test_closed_and_budgets_paired():
    split = load_split()
    cells = build_matrix(split, groups=("E0", "A_k", "D"), seed_count=1)
    assert len(cells) == 6 * 2 * 3
    assert min(c["seed"] for c in cells) == 30000
    assert {c["options"]["max_attempts"] for c in cells if c["group"] != "E0"} == {7}
    with pytest.raises(ValueError, match="sealed test"):
        build_matrix(split, partitions=("test",))
    released = build_matrix(split, partitions=("test",), release=True, seed_count=1)
    assert min(c["seed"] for c in released) == 100000
    assert group_options("D", ablation="f2_off")["feedback"] == ["F0", "F1"]
    assert "F3" in group_options("D", ablation="f3_on")["feedback"]


def test_campaign_resume_preserves_failures_and_verifies_artifacts(tmp_path):
    calls = []

    async def execute(cell, directory):
        calls.append(cell["group"])
        (directory / "stream.bin").write_bytes(b"evidence")
        return _result(cell["group"] == "E0")

    cells = [_cell("A_k"), _cell("E0")]
    with CampaignRunner(tmp_path, cells, frozen={"grader": "fixed"}, backend="fake") as runner:
        report = asyncio.run(runner.run(execute))
    assert calls == ["E0", "A_k"]
    assert report["groups"]["dev/A_k"]["n"] == 1
    with CampaignRunner(tmp_path, cells, frozen={"grader": "fixed"}, backend="fake",
                        resume=True) as runner:
        asyncio.run(runner.run(execute))
    assert calls == ["E0", "A_k"]
    artifact = next(tmp_path.rglob("stream.bin"))
    artifact.write_bytes(b"tampered")
    with CampaignRunner(tmp_path, cells, frozen={"grader": "fixed"}, backend="fake",
                        resume=True) as runner, pytest.raises(ValueError, match="artifact changed"):
        asyncio.run(runner.run(execute))


def test_campaign_refuses_changed_frozen_configuration(tmp_path):
    cells = [_cell()]
    with CampaignRunner(tmp_path, cells, frozen={"model": "one"}, backend="fake"):
        pass
    with pytest.raises(ValueError, match="frozen campaign changed"):
        CampaignRunner(tmp_path, cells, frozen={"model": "two"}, backend="fake", resume=True)


def test_campaign_does_not_pass_fake_evidence_as_native(tmp_path):
    async def execute(cell, directory):
        return _result()
    with CampaignRunner(tmp_path, [_cell()], frozen={}, backend="robotwin2") as runner:
        asyncio.run(runner.run(execute))
        row = runner.rows()[0]
    assert row["status"] == "infra_error"
    assert "backend evidence mismatch" in row["error"]


def test_campaign_resume_after_cancellation_does_not_overwrite_attempt(tmp_path):
    async def cancelled(cell, directory):
        (directory / "partial.txt").write_text("keep")
        raise asyncio.CancelledError()
    with (CampaignRunner(tmp_path, [_cell()], frozen={}, backend="fake") as runner,
          pytest.raises(asyncio.CancelledError)):
        asyncio.run(runner.run(cancelled))

    async def success(cell, directory):
        return _result()
    with CampaignRunner(tmp_path, [_cell()], frozen={}, backend="fake", resume=True) as runner:
        asyncio.run(runner.run(success))
    assert next(tmp_path.rglob("partial.txt")).read_text() == "keep"
    assert len(list(tmp_path.rglob("attempt-*"))) == 2


def test_expert_denominator_paired_comparison_and_duplicate_guard():
    rows = []
    for seed in (0, 1):
        rows.append({**_cell("E0", seed), **_result(seed == 0)})
        rows.append({**_cell("A_k", seed), **_result(False)})
        rows.append({**_cell("D", seed), **_result(True)})
    report = summarise_matrix(rows, bootstrap_samples=50)
    assert report["groups"]["dev/D"]["n"] == 1
    assert report["groups"]["dev/D"]["excluded"]["expert_unsolved"] == 1
    assert report["D_minus_A_k"]["dev"]["ultimate_success_rate"]["delta"] == 1
    assert len(report["beyond_expert"]) == 1
    with pytest.raises(ValueError, match="duplicate"):
        summarise_matrix([*rows, rows[-1]], bootstrap_samples=10)


def test_baseline_generates_once_per_round_and_reuses_all_ten_seeds(tmp_path):
    generated, evaluated = [], []

    async def generate(cell, directory, *, feedback):
        generated.append((cell["round_index"], feedback))
        return {"program": f"program-{cell['round_index']}", "model_id": "test-model",
                "usage": {"input_tokens": 10}}

    async def evaluate(candidate, cell, directory):
        evaluated.append((candidate["program"], cell["seed"]))
        return _result(cell["round_index"] > 0)

    report = asyncio.run(run_e1_baseline(tmp_path, generate=generate, evaluate=evaluate,
        tasks=("test",), variants=("FB",), backend="fake", bootstrap_samples=50))
    assert len(generated) == 2
    assert len(evaluated) == 20
    assert generated[0][1] is None
    assert generated[1][1]["previous_program"] == "program-0"
    assert all(p == "program-0" for p, _ in evaluated[:10])
    assert report["task_results"][0]["accepted"]
    asyncio.run(run_e1_baseline(tmp_path, generate=generate, evaluate=evaluate,
        tasks=("test",), variants=("FB",), backend="fake", bootstrap_samples=50, resume=True))
    assert len(generated) == 2 and len(evaluated) == 20
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    assert len(protocol["seeds"]) == 10 and protocol["max_rounds"] == 5


def test_baseline_mm_feedback_is_never_silently_disabled(tmp_path):
    async def forbidden(*args, **kwargs):
        pytest.fail("must not execute missing visual provider")
    report = asyncio.run(run_e1_baseline(tmp_path, generate=forbidden, evaluate=forbidden,
        tasks=("test",), variants=("MM-FB",), backend="fake", bootstrap_samples=50))
    assert report["status"] == "partial"
    assert report["task_results"][0]["status"] == "unsupported"


def test_report_recomputes_receipts_and_writes_escaped_html(tmp_path):
    from fede.evaluation.report import report_campaign

    async def execute(cell, directory):
        (directory / "evidence.txt").write_text("immutable")
        return {**_result(), "note": "<script>bad()</script>"}
    cells = [_cell("E0"), _cell("A")]
    campaign = tmp_path / "campaign"
    with CampaignRunner(campaign, cells, frozen={}, backend="fake") as runner:
        asyncio.run(runner.run(execute))
    output = tmp_path / "report"
    report = report_campaign(campaign, output=output, bootstrap_samples=50)
    assert report["recorded_cells"] == 2 and report["status"] == "complete"
    assert (output / "report.html").exists()
    next(campaign.rglob("evidence.txt")).write_text("mutated")
    with pytest.raises(ValueError, match="changed campaign artifact"):
        report_campaign(campaign, bootstrap_samples=50)


def test_replay_mismatch_cannot_hide_by_changing_final_status():
    from fede.evaluation.report import replay_fidelity

    rows = [
        {"attempt_id": "good", "task": "a", "execution_status": "valid", "status": "valid",
         "replay": {"digest_match": True, "verdict_match": True, "fresh_worker": True}},
        {"attempt_id": "bad", "task": "a", "execution_status": "valid", "status": "infra_error",
         "replay": {"digest_match": False, "verdict_match": True, "fresh_worker": True}},
    ]
    report = replay_fidelity(rows, bootstrap_samples=50)
    assert report["eligible_attempts"] == 2
    assert report["digest"]["micro"] == 0.5
    assert not report["acceptance_passed"]
    assert report["mismatches"][0]["attempt_id"] == "bad"


def test_injected_experts_are_not_calibration_denominators():
    injected = {**_cell("E0"), **_result(), "injection_mode": "grasp_offset"}
    generated = {**_cell("A"), **_result()}
    report = summarise_matrix([injected, generated], bootstrap_samples=20)
    assert report["groups"]["dev/injection:grasp_offset"]["n"] == 1
    assert report["groups"]["dev/A"]["n"] == 0
    assert report["groups"]["dev/A"]["excluded"]["expert_not_calibrated"] == 1


def test_native_tolerance_match_preserves_false_raw_digest(tmp_path):
    from fede.evaluation.report import replay_fidelity

    async def execute(cell, directory):
        return {**_result(), "backend": "robotwin2", "replay_digest_match": False,
                "replay_state_match": True, "execution_complete": True}

    with CampaignRunner(tmp_path, [_cell("E0")], frozen={}, backend="robotwin2") as runner:
        report = asyncio.run(runner.run(execute))
        row = runner.rows()[0]
    assert report["status"] == "complete" and row["status"] == "valid"
    assert row["replay_digest_match"] is False and row["replay_state_match"] is True
    assert report["groups"]["dev/E0"]["metrics"]["replay_digest_rate"]["mean"] == 0
    assert report["groups"]["dev/E0"]["metrics"]["replay_state_equivalence_rate"]["mean"] == 1
    fidelity = replay_fidelity([{"status": "valid", "execution_status": "valid", "task": "t",
        "attempt_id": "a", "replay": {"digest_match": False, "state_match": True,
        "fresh_worker": True, "verdict_match": True,
        "state_comparison": {"atol": 1e-6, "max_abs_error": 1e-8}}}], bootstrap_samples=20)
    assert fidelity["acceptance_passed"] and not fidelity["raw_digest_acceptance_passed"]
    assert fidelity["mismatches"][0]["digest_match"] is False


def test_incomplete_child_keeps_valid_root_and_campaign_partial(tmp_path):
    from fede.evaluation.report import report_campaign

    async def incomplete(cell, directory):
        return {**_result(False), "execution_complete": False,
                "attempts": [{"attempt_id": "root", "attempt_kind": "initial", "status": "valid",
                    "verdict": {"hb_strict": "fail"}},
                    {"attempt_id": "child", "attempt_kind": "recovery", "status": "infra_error",
                     "parent_attempt_id": "root"}]}

    cells = [_cell()]
    with CampaignRunner(tmp_path, cells, frozen={}, backend="fake") as runner:
        report = asyncio.run(runner.run(incomplete))
        row = runner.rows()[0]
    assert row["status"] == "valid"
    assert report["status"] == "partial" and report["execution_incomplete_cells"] == 1
    report = report_campaign(tmp_path, bootstrap_samples=20)
    assert report["status"] == "partial"
    assert report["details"]["metrics"]["recovery"]["failed_roots"] == 1
    assert report["details"]["metrics"]["recovery"]["itt"] == 0

    async def completed(cell, directory):
        return {**_result(), "execution_complete": True}

    with CampaignRunner(tmp_path, cells, frozen={}, backend="fake", resume=True) as runner:
        report = asyncio.run(runner.run(completed, retry_infra=True))
    assert report["status"] == "complete"
    assert len(list(tmp_path.rglob("receipt.json"))) == 2


def _contract_failure():
    attempt = {"status": "valid", "execution_status": "valid", "executed": False,
               "success": False, "attempt_id": "rejected", "attempt_kind": "initial",
               "failure": {"type": "code_contract", "recoverable": False},
               "verdict": {"rt_native": "fail", "hb_strict": "fail"},
               "replay": {"status": "not_applicable"}, "outcome": "complete_fail"}
    return {**attempt, "backend": "robotwin2", "initial_success": False,
            "execution_complete": True, "attempts": [dict(attempt)],
            "replay_digest_match": None, "replay_state_match": None, "replay_verdict_match": None}


def test_code_contract_counts_failure_but_not_replay(tmp_path):
    from fede.evaluation.report import report_campaign

    async def execute(cell, directory):
        if cell["group"] == "E0":
            return {**_result(), "backend": "robotwin2"}
        return _contract_failure()

    with CampaignRunner(tmp_path, [_cell("E0"), _cell()], frozen={}, backend="robotwin2") as runner:
        report = asyncio.run(runner.run(execute))
    assert report["status"] == "complete"
    generated = report["groups"]["dev/A"]
    assert generated["n"] == 1
    assert generated["metrics"]["ultimate_success_rate"]["micro"] == 0
    assert generated["metrics"]["replay_digest_rate"]["n"] == 0
    report = report_campaign(tmp_path, bootstrap_samples=20)
    assert report["details"]["metrics"]["recovery"]["failed_roots"] == 1
    fidelity = report["details"]["replay_fidelity"]
    assert fidelity["eligible_attempts"] == 0 and fidelity["nonexecuted_code_rejections"] == 1


@pytest.mark.parametrize("mutation", ["success", "attempt_success", "stream", "fake_replay", "wrong_failure"])
def test_nonexecuted_cannot_forge_success_or_execution(tmp_path, mutation):
    result = _contract_failure()
    if mutation == "success":
        result["success"] = True
    elif mutation == "attempt_success":
        result["attempts"][0]["verdict"] = {"hb_strict": "success", "rt_native": "success"}
    elif mutation == "stream":
        result["attempts"][0]["stream_ref"] = "/fake/stream"
    elif mutation == "fake_replay":
        result["replay_digest_match"] = True
    else:
        result["attempts"][0]["failure"] = {"type": "grasp_miss"}
    async def execute(cell, directory):
        return result
    with CampaignRunner(tmp_path, [_cell()], frozen={}, backend="robotwin2") as runner:
        report = asyncio.run(runner.run(execute))
        row = runner.rows()[0]
    assert report["status"] == "partial" and row["status"] == "infra_error"


def test_rejected_recovery_preserves_feedback_cost_and_later_success(tmp_path):
    rejected = _contract_failure()["attempts"][0]
    rejected.update(attempt_kind="recovery", parent_attempt_id="root",
                    outcome="correction_still_fail", cost={"ticks": 0,
                        "prefix_replay_ticks": 0, "verification_ticks": 0,
                        "feedback_replay_ticks": 1905, "sim_seconds": 7.62})
    physical = {"status": "valid", "executed": True, "success": False,
                "attempt_id": "root", "attempt_kind": "initial",
                "verdict": {"hb_strict": "fail", "rt_native": "fail"}}
    recovered = {**physical, "attempt_id": "success", "attempt_kind": "recovery",
                 "parent_attempt_id": "root", "success": True,
                 "verdict": {"hb_strict": "success", "rt_native": "success"}}

    async def execute(cell, directory):
        if cell["group"] == "E0":
            return {**_result(), "backend": "robotwin2"}
        return {**_result(), "backend": "robotwin2", "executed": True,
                "initial_success": False, "recovered": True,
                "result": "episode_recovery_success", "execution_complete": True,
                "attempts": [physical, rejected, recovered],
                "cost": {"ticks": 10, "sim_seconds": 7.66}}

    with CampaignRunner(tmp_path, [_cell("E0"), _cell("B_prime")],
                        frozen={}, backend="robotwin2") as runner:
        report = asyncio.run(runner.run(execute))
        row = next(row for row in runner.rows() if row["group"] == "B_prime")
    assert report["status"] == "complete"
    assert row["status"] == "valid" and row["recovered"] is True
    assert row["attempts"][1]["cost"]["sim_seconds"] == 7.62
    assert row["cost"]["sim_seconds"] == 7.66
    assert report["groups"]["dev/B_prime"]["metrics"]["ultimate_success_rate"]["micro"] == 1


@pytest.mark.parametrize("change", [
    {"ticks": 1}, {"prefix_replay_ticks": 1}, {"verification_ticks": 1},
    {"feedback_replay_ticks": -1}, {"feedback_replay_ticks": 1.5},
    {"feedback_replay_ticks": True}, {"sim_seconds": 0},
    {"sim_seconds": 0.08}, {"sim_seconds": float("nan")},
    {"sim_seconds": float("inf")},
])
def test_rejected_recovery_cannot_hide_execution_in_feedback_cost(change):
    rejected = _contract_failure()["attempts"][0]
    rejected.update(attempt_kind="recovery", parent_attempt_id="root",
                    cost={"ticks": 0, "prefix_replay_ticks": 0,
                          "verification_ticks": 0, "feedback_replay_ticks": 10,
                          "sim_seconds": 0.04, **change})
    with pytest.raises(ValueError, match="invalid nonexecuted"):
        validate_nonexecuted_failure(rejected)


def test_initial_rejection_cannot_claim_parent_feedback_replay():
    rejected = _contract_failure()["attempts"][0]
    rejected["cost"] = {"feedback_replay_ticks": 10, "sim_seconds": 0.04}
    with pytest.raises(ValueError, match="invalid nonexecuted"):
        validate_nonexecuted_failure(rejected)


@pytest.mark.parametrize("status, expected", [("invalid_expert", "complete"),
    ("invalid_setup", "complete"), ("infra_error", "partial")])
def test_expert_exclusions_are_terminal_but_infra_is_retryable(tmp_path, status, expected):
    from fede.evaluation.report import report_campaign
    async def execute(cell, directory):
        return {"backend": "robotwin2", "status": status, "success": False}
    with CampaignRunner(tmp_path, [_cell("E0")], frozen={}, backend="robotwin2") as runner:
        report = asyncio.run(runner.run(execute))
    assert report["status"] == expected
    assert report_campaign(tmp_path, bootstrap_samples=20)["status"] == expected


def test_baseline_resume_retries_only_infra_and_does_not_advance_feedback(tmp_path):
    generated, evaluated = [], []
    fail = True
    async def generate(cell, directory, *, feedback):
        generated.append(cell["round_index"])
        return {"program": "fixture", "model_id": "fixture"}
    async def evaluate(candidate, cell, directory):
        evaluated.append(cell["seed"])
        if fail and cell["seed"] == 0:
            return {"backend": "fake", "status": "infra_error"}
        return _result()
    kwargs = {"generate": generate, "evaluate": evaluate, "tasks": ("fixture",),
              "variants": ("FB",), "backend": "fake", "bootstrap_samples": 20}
    assert asyncio.run(run_e1_baseline(tmp_path, **kwargs))["status"] == "partial"
    assert generated == [0] and len(evaluated) == 10
    fail = False
    assert asyncio.run(run_e1_baseline(tmp_path, resume=True, **kwargs))["status"] == "complete"
    assert generated == [0] and evaluated[10:] == [0]
    assert len(list(tmp_path.rglob("attempt-0002"))) == 1
    assert len(list(tmp_path.rglob("receipt.json"))) == 11


def test_baseline_does_not_accept_incomplete_valid_seed_evaluation(tmp_path):
    async def generate(cell, directory, *, feedback):
        return {"program": "program", "model_id": "model"}

    async def incomplete(candidate, cell, directory):
        return {**_result(), "backend": "robotwin2", "replay_digest_match": False,
                "replay_state_match": True, "execution_complete": False}

    report = asyncio.run(run_e1_baseline(tmp_path, generate=generate, evaluate=incomplete,
        tasks=("task",), variants=("Vanilla",), seeds=(0,), max_rounds=1,
        backend="robotwin2", bootstrap_samples=20))
    assert report["status"] == "partial"
    assert not report["task_results"][0]["accepted"]
    assert report["task_results"][0]["rounds"][0]["valid_seeds"] == 1
