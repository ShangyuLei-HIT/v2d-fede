from __future__ import annotations

import contextvars
import json
import shutil

import pytest

from fede.eal import timing
from tools.fede.report_workflow_timing import summarize_timing, write_report


class Clock:
    value = 1_000_000_000
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += int(seconds * 1e9)


@pytest.fixture
def clock(monkeypatch):
    value = Clock()
    monkeypatch.setattr(timing.time, "monotonic_ns", value)
    monkeypatch.setattr(timing.time, "time_ns", lambda: value.value + 1_600_000_000_000_000_000)
    return value


def test_parallel_wall_and_evaluation_throughput_are_not_summed(tmp_path, clock):
    rec = timing.TimingRecorder(tmp_path)
    a_context, b_context = contextvars.Context(), contextvars.Context()
    a = rec.span("trajectory.iteration", physical_episode_id="a", task_id="task-a", purpose="evaluation", round_id="H0")
    b = rec.span("trajectory.iteration", physical_episode_id="b", task_id="task-b", purpose="evaluation", round_id="H0")
    ah = a_context.run(a.__enter__)
    ah["metrics"].update(task_success=True, valid_for_metrics=True)
    clock.advance(1)
    bh = b_context.run(b.__enter__)
    bh["metrics"].update(task_success=False, valid_for_metrics=True)
    clock.advance(1)
    a_context.run(a.__exit__, None, None, None)
    clock.advance(1)
    b_context.run(b.__exit__, None, None, None)
    rec.close()
    report = summarize_timing([tmp_path])
    assert report["accounting"]["wall_makespan_seconds"] == 3
    assert report["phases"][0]["inclusive_worker_seconds"] == 4
    assert report["throughput"]["successful_evaluation_trajectories"] == 1
    assert report["throughput"]["completed_valid_evaluation_trajectories"] == 2
    assert report["throughput"]["completed_valid_evaluation_trajectories_per_hour"] == 2400
    assert report["throughput"]["successful_evaluation_trajectories_per_hour"] == 1200
    assert report["throughput"]["observed_evaluation_active_wall_seconds"] == 3
    assert report["phases"][0]["p50_completed_span_seconds"] == 2


def test_cpu_clock_union_is_separate_from_wall_and_not_added_per_tick(tmp_path,clock,monkeypatch):
    cpu=Clock()
    reads=[]
    def cpu_clock():
        reads.append(cpu.value)
        return cpu.value
    monkeypatch.setattr(timing.time,'process_time_ns',cpu_clock)
    outer=timing.TimingRecorder(tmp_path/'outer',context={'round_id':'H0'})
    cpu.advance(1);clock.advance(10)
    inner=timing.TimingRecorder(tmp_path/'inner',context={'round_id':'H0','task_id':'task',
        'physical_episode_id':'root','purpose':'evaluation','agent':'cap','robot':'g1_dex3'})
    for _ in range(100):
        with inner.measure('native.physics.step'):
            pass
    cpu.advance(2);clock.advance(10);outer.close()
    cpu.advance(1);clock.advance(10);inner.close()
    report=summarize_timing([tmp_path])
    assert len(reads)==4
    assert report['accounting']['observed_process_cpu_seconds']==4
    assert report['accounting']['wall_makespan_seconds']==30
    assert report['rounds'][0]['observed_process_cpu_seconds']==4
    assert report['roots'][0]['observed_process_cpu_seconds']==3
    assert report['phases'][0]['observed_process_cpu_seconds'] is None


def test_historical_cpu_time_remains_unknown(tmp_path,clock):
    with timing.TimingRecorder(tmp_path) as rec:
        with rec.span('historic'):
            clock.advance(1)
    events=[json.loads(line) for line in rec.path.read_text().splitlines()]
    for row in events:
        row.pop('process_cpu_ns',None)
        row.pop('process_cpu_seconds',None)
    rec.path.write_text(''.join(json.dumps(row)+'\n' for row in events))
    report=summarize_timing([tmp_path])
    assert report['accounting']['observed_process_cpu_seconds'] is None


def test_parent_metadata_inheritance_simulation_ratio_and_search_exclusion(tmp_path, clock):
    with timing.TimingRecorder(tmp_path, context={"campaign_id": "run"}) as rec:
        with rec.span("trajectory.iteration", physical_episode_id="search-root", purpose="search",
                      task_id="sort", round_id="H0", robot="g1_dex3") as root:
            with rec.span("native.policy"):
                with rec.measure("native.physics.step", category="native_physics") as step:
                    step["metrics"].update(actual_sim_seconds=.5, physics_ticks=500)
                    clock.advance(.1)
            with rec.span("provider.request", category="provider") as provider:
                provider["metrics"].update(network_seconds=None, model_seconds=None)
                clock.advance(.2)
            root["metrics"].update(task_success=True, valid_for_metrics=True, simulated_seconds=.5)
    report = summarize_timing([tmp_path])
    assert report["throughput"]["successful_evaluation_trajectories"] == 0
    assert report["throughput"]["search_roots_seen"] == 1
    root = report["roots"][0]
    assert root["physics_realtime_factor"] == 5
    assert root["policy_end_to_end_realtime_factor"] == pytest.approx(.5 / .3)
    child = next(row for row in report["spans"] if row["stage"] == "provider.request")
    assert child["root_id"] == "search-root" and child["task_id"] == "sort"
    assert report["accounting"]["network_seconds"] is None
    phase = next(row for row in report["phases"] if row["stage"] == "native.physics.step")
    assert phase["p50_completed_span_seconds"] is None
    assert phase["aggregate_measurement_count"] == 1


def test_unclosed_span_and_partial_tail_remain_explicit(tmp_path, clock):
    rec = timing.TimingRecorder(tmp_path)
    pending = rec.span("incomplete")
    pending.__enter__()
    clock.advance(2)
    with rec.span("last_observed_event"):
        pass
    # Read while a live outer span has not emitted an end event.
    report = summarize_timing([tmp_path])
    row = next(item for item in report["spans"] if item["stage"] == "incomplete")
    assert row["status"] == "open" and row["duration_is_lower_bound"]
    assert row["inclusive_wall_seconds"] == 2 and row["exclusive_wall_seconds"] is None
    pending.__exit__(None, None, None)
    rec.close()
    with rec.path.open("a") as stream:
        stream.write('{"partial":')
    report = summarize_timing([tmp_path])
    assert len(report["warnings"]) == 1


def test_delta_aggregation_duplicate_sources_and_csv_outputs(tmp_path, clock):
    source = tmp_path / "source"
    with timing.TimingRecorder(source, flush_interval_seconds=1) as rec:
        for _ in range(3):
            with rec.measure("readback") as value:
                value["metrics"]["bytes"] = 10
                clock.advance(1)
    duplicate = tmp_path / "copy.jsonl"
    shutil.copyfile(rec.path, duplicate)
    report = write_report([source, duplicate], tmp_path / "report")
    assert report["phases"][0]["measurement_count"] == 3
    assert report["phases"][0]["metric_totals"]["bytes"] == 30
    assert (tmp_path / "report/phases.csv").read_text().count("readback") == 1
    assert json.loads((tmp_path / "report/report.json").read_text())["schema"] == "fede.workflow_timing_report.v1"
    with pytest.raises(FileExistsError):
        write_report([source], tmp_path / "report")


def test_copied_source_directories_are_not_reported(tmp_path, clock):
    with timing.TimingRecorder(tmp_path / "full_workflow/native/timing") as rec:
        with rec.span("actual"):
            clock.advance(1)
    excluded = tmp_path / "execution_tree"
    excluded.mkdir()
    (excluded / "timing_copy.jsonl").write_text('invalid source fixture\n')
    report = summarize_timing([tmp_path])
    assert len(report["files"]) == 1 and not report["warnings"]
    assert report["coverage_status"] == "complete_for_observed_recorders"


def test_partly_unknown_simulation_clock_does_not_invent_realtime_factor(tmp_path, clock):
    with timing.TimingRecorder(tmp_path) as rec:
        with rec.span("trajectory.iteration", physical_episode_id="root", purpose="evaluation") as root:
            with rec.span("native.policy"):
                for observed in (.1, None):
                    with rec.measure("native.physics.step") as item:
                        item["metrics"]["actual_sim_seconds"] = observed
                        clock.advance(.1)
            root["metrics"].update(task_success=False, valid_for_metrics=True)
    report = summarize_timing([tmp_path])
    assert report["roots"][0]["simulation_clock_unavailable_count"] == 1
    assert report["roots"][0]["physics_realtime_factor"] is None
    assert report["roots"][0]["policy_end_to_end_realtime_factor"] is None
    phase = next(row for row in report["phases"] if row["stage"] == "native.physics.step")
    assert phase["metric_unavailable_counts"]["actual_sim_seconds"] == 1


def test_nested_cost_queue_root_latency_and_exact_round_wall_are_distinct(tmp_path, clock):
    with timing.TimingRecorder(tmp_path) as rec:
        with rec.span("workflow.round", round_id="H0"):
            clock.advance(1)
            with rec.span("trajectory.iteration", physical_episode_id="root", purpose="evaluation",
                          task_id="task") as root:
                with rec.span("resource.native_slot_wait", category="queue"):
                    clock.advance(2)
                with rec.span("provider.request"):
                    clock.advance(3)
                clock.advance(5)
                root["metrics"].update(task_success=True, valid_for_metrics=True, evaluation_completed=True)
            clock.advance(1)
    report = summarize_timing([tmp_path])
    root = report["roots"][0]
    assert root["inclusive_worker_seconds"] == 15
    assert root["inclusive_sum_has_nested_overlap"] is True
    assert root["p50_completed_span_seconds"] == 3
    assert "mixed-stage" in root["percentile_note"]
    assert root["completed_physical_root_latency_seconds"] == 10
    assert root["trajectory_attempt_elapsed_seconds"] == 10
    assert root["queue_wait_seconds"] == 2 and root["queue_wait_is_lower_bound"] is False
    task = next(row for row in report["tasks"] if row["task_id"] == "task")
    assert task["p50_completed_physical_root_latency_seconds"] == 10
    assert task["p95_completed_evaluation_physical_root_latency_seconds"] == 10
    assert report["rounds"][0]["round_wall_seconds"] == 12
    assert report["rounds"][0]["round_wall_source"] == "workflow.round"
    assert report["rounds"][0]["round_wall_is_lower_bound"] is False
    provider = next(row for row in report["phases"] if row["stage"] == "provider.request")
    assert provider["inclusive_sum_has_nested_overlap"] is False
    assert "this stage" in provider["percentile_note"]


def test_task_and_round_latency_cohorts_separate_search_verification_and_invalid(tmp_path, clock):
    with timing.TimingRecorder(tmp_path) as rec:
        for index, (purpose, seconds, valid) in enumerate([
                ("evaluation", 2, True), ("evaluation", 4, True), ("evaluation", 6, False),
                ("search", 20, True), ("skill_verification", 8, True)]):
            with rec.span("trajectory.iteration", physical_episode_id=str(index), purpose=purpose,
                          task_id="task", round_id="H0") as root:
                clock.advance(seconds)
                root["metrics"].update(task_success=valid, valid_for_metrics=valid,
                                       evaluation_completed=purpose == "evaluation")
    report = summarize_timing([tmp_path])
    for row in (report["tasks"][0], report["rounds"][0]):
        assert row["completed_physical_root_latency_count"] == 5
        assert row["p50_completed_physical_root_latency_seconds"] == 6
        assert row["p95_completed_physical_root_latency_seconds"] == pytest.approx(17.6)
        assert row["completed_evaluation_physical_root_latency_count"] == 3
        assert row["p50_completed_evaluation_physical_root_latency_seconds"] == 4
        assert row["p95_completed_evaluation_physical_root_latency_seconds"] == pytest.approx(5.8)
    assert report["throughput"]["completed_valid_evaluation_trajectories"] == 2
    assert report["rounds"][0]["round_wall_source"] == "observed_makespan_lower_bound"
    assert report["rounds"][0]["round_wall_is_lower_bound"] is True
    assert all(row["queue_wait_seconds"] is None for row in report["roots"])


def test_same_physical_id_different_purpose_cannot_share_terminal_or_physics(tmp_path, clock):
    with timing.TimingRecorder(tmp_path) as rec:
        with rec.span("trajectory.iteration", physical_episode_id="root", purpose="evaluation",
                      task_id="task", round_id="H0") as root:
            with rec.span("native.policy"):
                with rec.measure("native.physics.step") as step:
                    step["metrics"].update(actual_sim_seconds=.5, physics_ticks=500)
                    clock.advance(1)
            with rec.span("native.verify_worker_execution", purpose="native_verification") as verifier:
                with rec.measure("native.physics.step") as step:
                    step["metrics"].update(actual_sim_seconds=3, physics_ticks=3000)
                    clock.advance(2)
                verifier["metrics"].update(task_success=False, valid_for_metrics=False)
            root["metrics"].update(task_success=True, valid_for_metrics=True, evaluation_completed=True)
    report = summarize_timing([tmp_path])
    evaluation = next(row for row in report["roots"] if row["purpose"] == "evaluation")
    verification = next(row for row in report["roots"] if row["purpose"] == "native_verification")
    assert evaluation["measured_simulation_seconds"] == .5
    assert evaluation["physics_realtime_factor"] == .5
    assert evaluation["completed_physical_root_latency_seconds"] == 3
    assert verification["measured_simulation_seconds"] == 3
    assert verification["physics_realtime_factor"] == 1.5
    assert verification["task_success"] is None
    assert verification["valid_for_metrics"] is None
    assert verification["completed_physical_root_latency_seconds"] is None
    assert report["tasks"][0]["completed_physical_root_latency_count"] == 1
    assert report["throughput"]["successful_evaluation_trajectories"] == 1


def test_failed_and_live_attempt_cost_retained_without_completed_latency(tmp_path, clock):
    rec = timing.TimingRecorder(tmp_path)
    with pytest.raises(RuntimeError):
        with rec.span("trajectory.iteration", physical_episode_id="failed", purpose="evaluation", round_id="H0"):
            clock.advance(2)
            raise RuntimeError("provider result unknown")
    pending = rec.span("trajectory.iteration", physical_episode_id="live", purpose="evaluation", round_id="H0")
    pending.__enter__()
    queue = rec.span("resource.native_slot_wait", category="queue")
    queue.__enter__()
    clock.advance(3)
    with rec.span("progress.observed"):
        pass
    report = summarize_timing([tmp_path])
    failed = next(row for row in report["roots"] if row["root_id"] == "failed")
    live = next(row for row in report["roots"] if row["root_id"] == "live")
    assert failed["trajectory_attempt_elapsed_seconds"] == 2
    assert failed["trajectory_attempt_status"] == "error"
    assert failed["trajectory_attempt_duration_is_lower_bound"] is False
    assert live["trajectory_attempt_elapsed_seconds"] == 3
    assert live["trajectory_attempt_status"] == "open"
    assert live["trajectory_attempt_duration_is_lower_bound"] is True
    assert live["queue_wait_seconds"] == 3 and live["queue_wait_is_lower_bound"] is True
    assert failed["completed_physical_root_latency_seconds"] is None
    assert live["completed_physical_root_latency_seconds"] is None
    assert report["rounds"][0]["round_wall_seconds"] == 5
    assert report["rounds"][0]["completed_physical_root_latency_count"] == 0
    assert report["throughput"]["completed_valid_evaluation_trajectories"] == 0
    queue.__exit__(None, None, None)
    pending.__exit__(None, None, None)
    rec.close()
