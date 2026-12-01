"""Owned-process instrumentation seams; no Isaac or real nvidia-smi is run."""
import copy
import json
import os
import subprocess
import sys
import time

import pytest

from tools import run_eal_native_campaign as campaign


def test_exact_pid_metrics_reject_reused_identity():
    identity = campaign.process_identity(os.getpid())
    result = campaign.process_metrics(identity)
    assert result["cpu_seconds"] >= 0 and result["rss_bytes"] > 0
    assert campaign.process_metrics({**identity, "starttime": identity["starttime"] + 1}) is None


def test_gpu_memory_is_owned_pid_only_and_device_utilization_is_not_attributed(monkeypatch):
    owned = {"pid": 11, "starttime": 20, "boot_id": "test", "pgid": 11, "session": 11, "ppid": 1}
    monkeypatch.setattr(campaign, "same_process", lambda row: row == owned)
    result = campaign.attributed_gpu_sample("owned_memory", "GPU-one, 11, 128\nGPU-one, 99, 40000\nGPU-two, 11, 80\n",
                                            gpu_uuid="GPU-one", owned=[owned])
    assert result["owned_reported_memory_mib"] == 128
    assert result["excluded_unowned_or_changed_PID_rows"] == 1
    assert result["processes"] == [{"identity": owned, "memory_mib": 128.}]
    device = campaign.attributed_gpu_sample("device", "GPU-one, 95, 40128, 48000\n", gpu_uuid="GPU-one", owned=[owned])
    assert device["utilization_percent"] == 95
    assert device["attribution"] == "whole_device_not_attributable_to_this_task"
    monkeypatch.setattr(campaign, "same_process", lambda row: False)
    reused = campaign.attributed_gpu_sample("owned_memory", "GPU-one, 11, 128\n", gpu_uuid="GPU-one", owned=[owned])
    assert reused["owned_reported_memory_mib"] is None and reused["processes"] == []


def test_missing_gpu_context_is_unknown_and_not_zero(monkeypatch):
    monkeypatch.setattr(campaign, "same_process", lambda row: True)
    absent = campaign.attributed_gpu_sample("owned_memory", "", gpu_uuid="GPU-one", owned=[])
    assert absent["owned_reported_memory_mib"] is None and not absent["missing_contexts_are_zero"]
    unsupported = campaign.attributed_gpu_sample("owned_memory", "GPU-one, 11, [N/A]\n", gpu_uuid="GPU-one", owned=[{"pid": 11}])
    assert unsupported["owned_reported_memory_mib"] is None
    with pytest.raises(ValueError, match="duplicate"):
        campaign.attributed_gpu_sample("owned_memory", "GPU-one, 11, 10\nGPU-one, 11, 10\n",
                                        gpu_uuid="GPU-one", owned=[{"pid": 11}])


def test_storage_stage_sizes_do_not_follow_external_symlinks(tmp_path):
    segment = tmp_path / "segment"
    media = segment / "qualification/native/witness/bundle/media"
    media.mkdir(parents=True)
    (media / "rgb.png").write_bytes(b"1234")
    render = segment / "qualification/native/render_review"
    render.mkdir()
    (render / "frame.png").write_bytes(b"123456")
    external = tmp_path / "external"
    external.mkdir()
    (external / "unowned.bin").write_bytes(b"x" * 10000)
    (segment / "external_link").symlink_to(external, target_is_directory=True)
    result = campaign.storage_metrics(segment, deadline=time.monotonic() + 2.)
    assert result["status"] == "complete" and result["files"] == 2 and result["logical_bytes"] == 10
    assert result["by_stage"]["witness"]["logical_bytes"] == 4
    assert result["by_stage"]["render_review"]["logical_bytes"] == 6
    partial = campaign.storage_metrics(segment, deadline=time.monotonic() - 1.)
    assert partial["status"] == "partial" and partial["logical_bytes"] == 0


def test_sampler_cpu_deltas_peaks_and_pid_reuse_are_explicit(tmp_path, monkeypatch):
    clock = [100.]
    monkeypatch.setattr(campaign.time, "monotonic", lambda: clock[0])
    identity = {"pid": 11, "starttime": 20, "boot_id": "test"}
    metric = {"identity": identity, "cpu_seconds": .3, "rss_bytes": 1024, "stage": "witness_execution"}
    monkeypatch.setattr(campaign, "process_metrics", lambda _: copy.deepcopy(metric))
    sampler = campaign.PerformanceSampler(tmp_path, "qualification", deadline=200., gpu_uuid=None)
    sampler.sample([identity])
    clock[0] += 1.
    metric.update(cpu_seconds=.5, rss_bytes=2048)
    sampler.sample([identity])
    clock[0] += 1.
    metric["identity"] = {**identity, "starttime": 21}
    metric["cpu_seconds"] = .1
    sampler.sample([metric["identity"]])
    path = sampler.close(code=0, timed_out=False)
    result = campaign.verify_signed(campaign.read(path))
    assert result["cpu_seconds_observed"] == pytest.approx(.6)
    assert result["peak_owned_rss_bytes"] == 2048
    assert result["peak_owned_reported_gpu_memory_mib"] is None
    rows = [json.loads(line) for line in (tmp_path / "performance/qualification.samples.jsonl").read_text().splitlines()]
    processes = [row for row in rows if row["kind"] == "process_tree"]
    assert processes[0]["cpu_percent_one_core_100"] is None
    assert processes[1]["cpu_percent_one_core_100"] == pytest.approx(20.)
    assert result["by_observed_stage"]["witness_execution"]["samples"] == 3
    assert result["certification_input"] is False


def test_gpu_query_timeout_kills_only_owned_sampling_children(tmp_path, monkeypatch):
    actual_popen, queries = subprocess.Popen, []
    sibling = actual_popen([sys.executable, "-c", "import time;time.sleep(30)"], start_new_session=True)
    def harmless_query(command, **kwargs):
        assert command[0] == "nvidia-smi"
        process = actual_popen([sys.executable, "-c", "import time;time.sleep(30)"], **kwargs)
        queries.append(process)
        return process
    monkeypatch.setattr(campaign.subprocess, "Popen", harmless_query)
    sampler = campaign.PerformanceSampler(tmp_path, "qualification", deadline=time.monotonic() + .2, gpu_uuid="GPU-fixture")
    try:
        sampler.launch_gpu_queries([], "witness_execution")
        started = time.monotonic()
        sampler.poll_gpu()
        assert time.monotonic() - started < .6
        assert len(queries) == 2 and all(process.poll() is not None for process in queries)
        assert sibling.poll() is None
        summary = sampler.close(code=-9, timed_out=True)
        assert campaign.read(summary)["peak_owned_reported_gpu_memory_mib"] is None
    finally:
        sibling.terminate()
        sibling.wait(timeout=2.)
        for process in queries:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2.)


def test_gpu_query_cadence_does_not_repeat_on_every_cpu_sample(tmp_path, monkeypatch):
    clock, launches = [100.], []
    monkeypatch.setattr(campaign.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(campaign, "process_metrics", lambda _: None)
    sampler = campaign.PerformanceSampler(tmp_path, "qualification", deadline=200., gpu_uuid="GPU-fixture")
    monkeypatch.setattr(sampler, "launch_gpu_queries", lambda owned, stage: launches.append(clock[0]))
    for value in (100., 101., 111.9, 112., 113., 124.):
        clock[0] = value
        sampler.sample([])
    sampler.close(code=0, timed_out=False)
    assert launches == [100., 112., 124.]


def test_source_drift_blocks_before_reservation_or_native_launch(tmp_path, monkeypatch):
    row = {"item": {"item_id": "fixed_0", "task": "logistics_sorting"}, "scene": {"manifest": "fixed", "versions": {"v": "old"}}}
    plan = {"sha256": "frozen_plan", "request_budget": {"wall_seconds": 10.}}
    monkeypatch.setattr(campaign, "scene_identity", lambda *args: {"manifest": "fixed", "versions": {"v": "new"}})
    monkeypatch.setattr(campaign, "preflight_scene_identity", lambda *args:
                        ({"manifest": "fixed", "versions": {"v": "new"}}, [], []))
    monkeypatch.setattr(campaign.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("drift must not launch native"))
    with pytest.raises(campaign.FrozenSourceDrift):
        campaign.run_item(tmp_path, plan, row)
    assert not (tmp_path / "items").exists()
    block = campaign.verify_signed(campaign.read(next((tmp_path / "blocks").glob("*.json"))))
    assert block["status"] == "blocked_source_drift" and block["remaining_requests_consumed"] is False
    assert block["qualification_issued"] is False


def test_performance_summaries_are_bound_and_never_become_certification(tmp_path):
    sampler = campaign.PerformanceSampler(tmp_path, "qualification", deadline=time.monotonic() - 1., gpu_uuid=None)
    path = sampler.close(code=None, timed_out=True)
    records = [{"performance_evidence": campaign.performance_evidence(tmp_path, tmp_path)}]
    report = campaign.summarize_performance_records(tmp_path, records)
    assert report["supervision_summaries"] == 1 and report["certification_input"] is False
    assert report["whole_device_utilization_attributed_to_task"] is False
    assert report["peak_owned_rss_bytes"] is None
    path.write_text("changed summary")
    with pytest.raises(ValueError, match="summary changed"):
        campaign.summarize_performance_records(tmp_path, records)


def test_real_cpu_supervision_captures_only_its_tree_and_preserves_exit(tmp_path):
    script = "import time;buf=bytearray(8*1024*1024);end=time.monotonic()+1.1\nwhile time.monotonic()<end: pass"
    code, timed_out = campaign.supervise([sys.executable, "-c", script], tmp_path,
        time.monotonic() + 3., "CPU_workload.log", gpu_uuid=None)
    assert code == 0 and not timed_out
    summary = campaign.verify_signed(campaign.read(tmp_path / "performance/qualification.summary.json"))
    assert summary["sample_count"] >= 2 and summary["cpu_seconds_observed"] > .5
    assert summary["peak_owned_rss_bytes"] > 8 * 1024 * 1024
    assert not campaign.live_item_processes(tmp_path)
    assert summary["peak_owned_reported_gpu_memory_mib"] is None


def test_pending_gpu_query_wakes_supervisor_at_its_deadline(tmp_path, monkeypatch):
    now = time.monotonic()
    sampler = campaign.PerformanceSampler(tmp_path, "qualification", deadline=now + 10., gpu_uuid=None)
    sampler.queries = {"fake": {"deadline": now + .05}}
    assert 0 < sampler.next_poll_seconds() <= .05
    sampler.queries.clear()
    sampler.close(code=0, timed_out=False)


def test_reported_source_drift_survives_later_worker_timeout(tmp_path, monkeypatch):
    row = {"ordinal": 0, "item": {"item_id": "fixed_0", "task": "logistics_sorting"},
           "scene": {"manifest": "fixed", "versions": {"v": "frozen"}}}
    plan = {"sha256": "frozen_plan", "request_budget": {"wall_seconds": 10.}, "gpu": {"uuid": "GPU-fixture"}}
    monkeypatch.setattr(campaign, "scene_identity", lambda *args: copy.deepcopy(row["scene"]))
    monkeypatch.setattr(campaign, "preflight_scene_identity", lambda *args: (copy.deepcopy(row["scene"]), [], []))
    def interrupted(command, segment, deadline, log_name, **kwargs):
        campaign.write_new(segment / "execution_result.json", campaign.signed({
            "status": "failed", "reason": "source drift measured before interruption", "stop_campaign": True}))
        return -9, True
    monkeypatch.setattr(campaign, "supervise", interrupted)
    record = campaign.run_item(tmp_path, plan, row)
    assert record["status"] == "unknown" and record["stop_campaign"] is True
    assert record["native_initializations_actual"] is None
    assert len(list((tmp_path / "blocks").glob("source_drift_*.json"))) == 1


def test_input_preflight_is_deadline_supervised_before_any_native_reservation(tmp_path, monkeypatch):
    row = {"ordinal": 0, "item": {"item_id": "fixed_0", "task": "logistics_sorting"}, "scene": {"manifest": "fixed"}}
    plan = {"sha256": "plan", "driver": {"CPU_fixture": True}}
    actual_popen, children = subprocess.Popen, []
    def blocked_input_read(command, **kwargs):
        assert "--preflight-input" in command
        process = actual_popen([sys.executable, "-c", "import time;time.sleep(30)"], **kwargs)
        children.append(process)
        return process
    monkeypatch.setattr(campaign.subprocess, "Popen", blocked_input_read)
    started = time.monotonic()
    with pytest.raises(campaign.FrozenInputVerificationFailed):
        campaign.preflight_scene_identity(tmp_path, plan, row, started + 1.2)
    assert time.monotonic() - started < 2. and all(process.poll() is not None for process in children)
    assert not (tmp_path / "items").exists()
    block = campaign.read(next((tmp_path / "blocks").glob("source_verification_*.json")))
    assert block["status"] == "blocked_source_verification"
    assert block["remaining_requests_consumed"] is False


def test_preflight_child_checks_driver_before_reading_scene(tmp_path, monkeypatch):
    request = tmp_path / "input_request.json"
    campaign.write_new(request, {"driver": {"version": "old"}, "manifest": "scene", "task": "logistics_sorting"})
    monkeypatch.setattr(campaign, "driver_identity", lambda: {"version": "changed"})
    monkeypatch.setattr(campaign, "scene_identity", lambda *args: pytest.fail("changed driver cannot inspect native inputs"))
    assert campaign.execute_input_preflight(request, tmp_path) == 0
    result = campaign.verify_signed(campaign.read(tmp_path / "input_result.json"))
    assert result["driver"] == result["driver_after"] == {"version": "changed"}
    assert result["actual_scene"] is None


def test_observed_descendant_remains_owned_after_changing_session(tmp_path):
    pid_file, proceed = tmp_path / "child.pid", tmp_path / "proceed"
    script = ("import os,pathlib,sys,time;pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
              "while not pathlib.Path(sys.argv[2]).exists(): time.sleep(.01)\n"
              "os.setsid();time.sleep(30)")
    child = subprocess.Popen([sys.executable, "-c", script, str(pid_file), str(proceed)])
    try:
        deadline = time.monotonic() + 2.
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(.01)
        original = campaign.process_identity(child.pid)
        assert original and original["session"] != child.pid
        segment = tmp_path / "segment"
        campaign.write_new(segment / "owned_process_history.json", {"processes": [original]})
        proceed.touch()
        while campaign.process_identity(child.pid)["session"] != child.pid and time.monotonic() < deadline:
            time.sleep(.01)
        assert campaign.process_identity(child.pid)["session"] == child.pid
        assert campaign.same_process(original)
        assert campaign.process_metrics(original) is not None
        assert child.pid in {row["pid"] for row in campaign.live_item_processes(segment)}
    finally:
        child.terminate()
        child.wait(timeout=2.)
