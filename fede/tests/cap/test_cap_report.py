from cap_runtime.report import build_report


def test_report_covers_section_10_6_metrics_and_excludes_invalid_rows():
    episodes = [
        {"status": "valid", "task": "stack", "initial_success": True, "ultimate_success": True, "outcome": "first_success"},
        {"status": "valid", "task": "stack", "initial_success": False, "ultimate_success": True, "outcome": "episode_recovery_success", "recoverable": True, "recovery_attempted": True},
        {"status": "valid", "task": "place", "initial_success": False, "ultimate_success": False, "outcome": "complete_fail", "recoverable": True, "recovery_attempted": True},
        {"status": "infra_error", "task": "place", "initial_success": False, "ultimate_success": False, "outcome": "complete_fail"},
    ]
    branches = [
        {"status": "valid", "failure_type": "grasp_miss", "stage": "grasp", "checkpoint_kind": "failure_settled", "depth": 0, "outcome": "success", "sim_seconds": 1.5, "wall_seconds": 2.0, "ticks": 10, "plan_calls": 2},
        {"status": "valid", "failure_type": "timeout", "stage": "place", "checkpoint_kind": "pre_failure_block", "depth": 1, "outcome": "complete_fail", "sim_seconds": 2.5, "wall_seconds": 3.0, "ticks": 20, "plan_calls": 1},
    ]
    report = build_report(episodes, branches, bootstrap_samples=100)
    assert report["valid_episode_count"] == 3
    assert report["initial_success_rate"]["micro"]["rate"] == 1 / 3
    assert report["ultimate_success_rate"]["micro"]["rate"] == 2 / 3
    assert report["conditional_recovery_success_rate"]["itt"]["rate"] == 1 / 2
    assert report["branch_success_rate"]["overall"]["rate"] == 1 / 2
    assert report["extra_cost"]["ticks"] == 30
    assert "failure_type" in report["branch_success_rate"]["by"]


def test_report_emits_empty_metric_shapes():
    report = build_report(bootstrap_samples=50)
    assert report["schema"] == "cap.report.v2"
    assert report["valid_episode_count"] == 0
    assert report["conditional_recovery_success_rate"]["itt"]["n"] == 0
