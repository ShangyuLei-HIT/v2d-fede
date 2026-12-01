"""Offline completion/one-shot dispatch tests; no model or simulator is called."""
from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.evaluation.campaign import CampaignRunner, fingerprint, write_json
from fede.execution import file_hash
from tools.fede import run_quality_campaign as driver
from tools.fede import watch_quality_review as watcher

THREAD = "01a15e16-24dd-7a10-aa45-02cffc11ec0f"


@pytest.fixture(autouse=True)
def no_real_processes(monkeypatch):
    monkeypatch.setattr(watcher, "process_table", list)

    def forbidden(*args, **kwargs):
        pytest.fail("unit tests must not start a real Codex/model process")

    monkeypatch.setattr(watcher.subprocess, "Popen", forbidden)


@pytest.fixture
def evidence(tmp_path):
    robotwin, logistics, review = (tmp_path / name for name in ("robotwin", "logistics", "review"))
    robotwin.mkdir()
    logistics.mkdir()
    review.mkdir()
    (robotwin / "quality.lock").touch()
    (logistics / ".campaign.lock").touch()
    tasks = [f"task{index:02d}" for index in range(15)]
    cells = driver.build_cells(tasks, list(range(5)), "aloha-agilex", {"recovery": {}})
    plan = {"tasks": tasks, "cells": cells, "episodes_per_task": 5,
            "expected_generated_episodes": 75, "paired_expert_controls": 75,
            "full_task_coverage": False, "seeds": list(range(5)), "embodiment": "aloha-agilex",
            "generator": "frozen_base_cap_with_episode_recovery", "media": False,
            "configured_call_limit": 2250}
    plan["sha256"] = fingerprint(plan)
    write_json(robotwin / "quality-plan.json", plan)

    async def execute(cell, directory):
        (directory / "native-evidence.bin").write_bytes(b"recorded-fixture-evidence")
        return {"backend": "robotwin2", "status": "invalid_expert" if cell["group"] == "E0"
                else "infra_error" if cell["seed"] == 0 else "physics_invalid",
                "success": False, "execution_complete": cell["group"] == "E0"}

    for task in tasks:
        selected = [cell for cell in cells if cell["task"] == task]
        with CampaignRunner(robotwin / "tasks" / task, selected,
                            frozen={"quality_plan_sha256": plan["sha256"]}) as runner:
            asyncio.run(runner.run(execute))
    driver.report_progress(robotwin, plan, bootstrap_samples=10)
    write_json(robotwin / "status.json", {"status": "complete", "phase": "collection_finished"})
    episodes = []
    for index in range(4):
        identity = f"clear_all_slots_{index + 1:02d}"
        episode = {"id": identity, "scene_name": f"scene{index}", "repeat": 1, "gpu": 0,
                   "scope": {"complete": True, "parcel_ids": ["a", "b"], "parcel_count": 2,
                             "supply_fixtures": ["feed_trough"],
                             "sources": {"task_scene": ["a", "b"], "native": ["b", "a"]}}}
        episodes.append(episode)
        directory = logistics / identity
        directory.mkdir()
        classification = "infrastructure_incomplete" if index == 3 else "native_failure"
        result = {"spec": copy.deepcopy(episode), "classification": classification,
                  "success": False, "scope_complete": True, "per_parcel": {"a": {}, "b": {}}}
        write_json(directory / "result.json", result)
        write_json(directory / "process.json", {"pid": 987654, "returncode": 1 if index == 3 else 0})
        if index != 3:  # Driver-created infrastructure stub can lack worker finalization.
            write_json(directory / "finalization.json", {"errors": {}, "media_complete": False})
            write_json(directory / "status.json", {"status": "finished", "classification": classification})
    manifest = {"expected_episodes": 4, "episodes": episodes, "protocol": "continuous",
                "no_reset_between_parcels": True, "run_task_calls_per_episode": 1, "jobs": 1}
    write_json(logistics / "campaign.json", manifest)
    write_json(logistics / "summary.json", {"expected_episodes": 4, "finished_episodes": 4,
        "episodes": [{"id": spec["id"], "classification": "infrastructure_incomplete" if index == 3
                      else "native_failure"} for index, spec in enumerate(episodes)]})
    prompt = tmp_path / "review-prompt.txt"
    prompt.write_text("Read only the existing results and write the requested comparison reports.")
    configuration = {"robotwin_output": str(robotwin), "logistics_output": str(logistics),
                     "thread_id": THREAD, "prompt_file": str(prompt),
                     "required_outputs": [str(review / "01_findings.md"), str(review / "phase_state.json")]}
    return robotwin, logistics, review, configuration


def inspect(evidence):
    with ExitStack() as stack:
        return watcher.inspect_inputs(evidence[0], evidence[1], stack)


def test_failed_sealed_75_plus_four_episodes_are_complete_without_acceptance(evidence):
    before = {str(path): file_hash(path) for root in evidence[:2] for path in root.rglob("*") if path.is_file()}
    state = inspect(evidence)
    assert state["state"] == "ready"
    assert state["robotwin"]["terminal_cells"] == 150
    assert state["robotwin"]["receipt_statuses"]["infra_error"] == 15
    assert state["robotwin"]["incomplete_roots"] > 0
    assert state["logistics"]["terminal_episodes"] == 4
    assert state["logistics"]["limitations"][0]["id"] == "clear_all_slots_04"
    assert {str(path): file_hash(path) for root in evidence[:2] for path in root.rglob("*")
            if path.is_file()} == before


@pytest.mark.parametrize("mutation, reason", [
    ("plan", "robotwin_plan_hash_mismatch"),
    ("report", "robotwin_report_incomplete"),
    ("artifact", "robotwin_invalid_evidence"),
    ("logistics_scope", "logistics_result_scope_mismatch"),
    ("unreaped", "logistics_worker_not_reaped"),
    ("native_finalization", "missing_evidence"),
])
def test_missing_or_invalid_evidence_never_triggers(evidence, mutation, reason):
    robotwin, logistics, _, _ = evidence
    if mutation == "plan":
        value = watcher.read_object(robotwin / "quality-plan.json")
        value["expected_generated_episodes"] = 250
        write_json(robotwin / "quality-plan.json", value)
    elif mutation == "report":
        value = watcher.read_object(robotwin / "quality.json")
        value["counts"]["observed"] = 74
        write_json(robotwin / "quality.json", value)
    elif mutation == "artifact":
        next((robotwin / "tasks").rglob("native-evidence.bin")).write_bytes(b"changed")
    elif mutation == "logistics_scope":
        path = logistics / "clear_all_slots_01/result.json"
        value = watcher.read_object(path)
        value["spec"]["scope"]["parcel_ids"] = ["a"]
        write_json(path, value)
    elif mutation == "unreaped":
        write_json(logistics / "clear_all_slots_01/process.json", {"pid": 987654})
    elif mutation == "native_finalization":
        # Preserve the original test artifact and make the expected file unavailable.
        path = logistics / "clear_all_slots_01/finalization.json"
        path.rename(path.with_name("finalization.saved.json"))
    state = inspect(evidence)
    assert state["state"] == "halted"
    assert reason in state["robotwin"]["reasons"] + state["logistics"]["reasons"]


def test_active_driver_and_reader_lock_block_dispatch_and_full_hashing(evidence, monkeypatch):
    robotwin, _, _, _ = evidence
    monkeypatch.setattr(watcher, "read_receipt", lambda *args: pytest.fail("active campaign must use cheap checks"))
    with (robotwin / "quality.lock").open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = inspect(evidence)
        assert state["state"] == "waiting"
        assert "active_lock" in state["robotwin"]["reasons"]
    monkeypatch.setattr(watcher, "process_table", lambda: [(123, ["python", "tools/fede/subset_quality_campaign.py",
        "--output", str(robotwin), "--resume"], watcher.PROJECT)])
    state = inspect(evidence)
    assert state["state"] == "waiting" and state["robotwin"]["active_pids"] == [123]


def test_logistics_worker_with_final_result_is_still_active(evidence, monkeypatch):
    _, logistics, _, _ = evidence
    monkeypatch.setattr(watcher, "process_table", lambda: [(123, ["python",
        "tools/fede/run_logistics_long_horizon.py", "--worker",
        str(logistics / "clear_all_slots_04/launch.json")], watcher.PROJECT)])
    state = inspect(evidence)
    assert state["state"] == "waiting"
    assert state["logistics"]["active_pids"] == [123]


def test_resident_watchdog_referencing_resume_tool_does_not_block_completed_evaluation(evidence, monkeypatch):
    robotwin, _, _, _ = evidence
    args = ["/workspace/.venv/bin/python", "-u", "tools/fede/watch_quality_campaign.py",
            "--output", str(robotwin), "--resume-tool", "tools/fede/subset_quality_campaign.py"]
    monkeypatch.setattr(watcher, "process_table", lambda: [(3966339, args, watcher.PROJECT)])
    state = inspect(evidence)
    assert state["state"] == "ready"
    assert state["robotwin"]["active_pids"] == []


@pytest.mark.parametrize("args, expected", [
    (["python3.12", "-u", "-X", "dev", "-W", "ignore", "tools/fede/subset_quality_campaign.py",
      "--resume"], "subset_quality_campaign.py"),
    (["python", "-u", "tools/fede/watch_quality_campaign.py", "--resume-tool",
      "tools/fede/subset_quality_campaign.py"], "watch_quality_campaign.py"),
    (["python", "-m", "unrelated", "tools/fede/run_quality_campaign.py"], None),
    (["python", "-c", "print('reference')", "tools/fede/run_quality_campaign.py"], None),
    (["python", "--", "tools/fede/run_quality_campaign.py"], "run_quality_campaign.py"),
    (["bash", "wrapper.sh", "tools/fede/run_quality_campaign.py"], None),
])
def test_python_entry_identification_does_not_scan_application_arguments(args, expected):
    assert watcher.python_entry_script(args) == expected


def test_stale_report_waits_and_never_hashes_all_media(evidence, monkeypatch):
    robotwin = evidence[0]
    path = robotwin / "quality.json"
    os.utime(path, (1, 1))
    monkeypatch.setattr(watcher, "read_receipt", lambda *args: pytest.fail("stale report must block deep verification"))
    state = inspect(evidence)
    assert "robotwin_report_stale" in state["robotwin"]["reasons"]
    assert state["state"] == "halted"


def test_dry_run_never_writes_or_spawns(evidence):
    _, _, review, config = evidence
    snapshot, dispatched = watcher.check_once(review, config, dry_run=True)
    assert snapshot["would_dispatch"] is True and dispatched is False
    assert list(review.iterdir()) == []


def test_dispatch_is_once_and_existing_claim_survives_supervisor_restart(evidence, monkeypatch):
    _, _, review, config = evidence
    launches = []
    monkeypatch.setattr(watcher, "spawn_dispatch_worker", lambda root: launches.append(root) or SimpleNamespace(pid=123))
    first, dispatched = watcher.check_once(review, config)
    assert dispatched is True and first["state"] == "claimed"
    marker = watcher.read_object(review / "dispatched.json")
    assert marker["thread_id"] == THREAD and marker["prompt_sha256"]
    second, dispatched = watcher.check_once(review, config)
    assert dispatched is True and second["dispatch_id"] == first["dispatch_id"]
    assert launches == [review]
    assert "Read only" not in (review / "events.jsonl").read_text()


def test_dispatch_spawn_failure_is_visible_and_never_retried(evidence, monkeypatch):
    _, _, review, config = evidence

    def failed(root):
        raise OSError("secret-must-not-appear-in-event")

    monkeypatch.setattr(watcher, "spawn_dispatch_worker", failed)
    snapshot, dispatched = watcher.check_once(review, config)
    assert dispatched and snapshot["state"] == "failed"
    assert snapshot["reason"] == "dispatch_worker_spawn_failed"
    monkeypatch.setattr(watcher, "spawn_dispatch_worker", lambda root: pytest.fail("must not retry"))
    assert watcher.check_once(review, config)[0]["state"] == "failed"
    assert all("secret-must-not-appear" not in path.read_text() for path in review.glob("*.json*"))


def claim(evidence):
    _, _, review, config = evidence
    return watcher.claim_dispatch(review, config, inspect(evidence))


def completed_manifest(root, marker):
    for name in watcher.REVIEW_ARTIFACTS.values():
        (root / name).write_text("Evidence, comparison, and limitations from this review.")
    value = {"schema": "fede.quality.postrun_review.v1",
             "input_scope": {"robotwin_generated": 75, "expert_controls": 75,
                             "logistics_episodes": 4, "total_generated": 79},
             "input_plan_hashes": marker["input_plan_hashes"],
             "sequence": list(watcher.REVIEW_ARTIFACTS),
             "stages": {stage: {"status": "complete", "artifact": name,
                         "completed_at_unix": marker["created_at_unix"] + index}
                        for index, (stage, name) in enumerate(watcher.REVIEW_ARTIFACTS.items())}}
    write_json(root / "phase_state.json", value)
    return value


@pytest.mark.parametrize("exit_code, outputs, expected", [
    (1, True, "failed"), (0, False, "review_incomplete"), (0, True, "complete"),
])
def test_cli_wrapper_records_exit_and_requires_all_requested_reports(evidence, monkeypatch, exit_code, outputs, expected):
    _, _, review, config = evidence
    claim(evidence)
    captured = {}

    class Child:
        pid = 555
        returncode = exit_code

        def communicate(self, input):
            assert input == Path(config["prompt_file"]).read_bytes()
            (review / "final_response.md").write_text("Finished the requested comparison.")
            if outputs:
                (review / "01_findings.md").write_text("Evidence and limitations.")
                completed_manifest(review, watcher.read_object(review / "dispatched.json"))

    def popen(command, **kwargs):
        captured.update(command=command, kwargs=kwargs)
        return Child()

    monkeypatch.setattr(watcher.subprocess, "Popen", popen)
    result = watcher.dispatch_worker(review)
    assert result == (0 if expected == "complete" else 3)
    assert watcher.saved_snapshot(review)["state"] == expected
    command = captured["command"]
    assert command[:6] == ["codex", "exec", "--sandbox", "danger-full-access", "-c", 'approval_policy="never"']
    assert command[6:9] == ["resume", THREAD, "--json"]
    assert command[-1] == "-"
    assert captured["kwargs"]["stdout"] == watcher.subprocess.DEVNULL
    assert captured["kwargs"]["stderr"] == watcher.subprocess.DEVNULL
    monkeypatch.setattr(watcher.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("one-shot claim already consumed"))
    assert watcher.dispatch_worker(review) == 0


def test_changed_prompt_fails_before_starting_codex_and_halted_claim_is_visible(evidence):
    _, _, review, config = evidence
    marker = claim(evidence)
    Path(config["prompt_file"]).write_text("changed after claim")
    assert watcher.dispatch_worker(review) == 3
    snapshot = watcher.saved_snapshot(review)
    assert snapshot["state"] == "failed" and snapshot["reason"] == "prompt_changed_after_dispatch_claim"
    marker.update(state="running", worker_pid=888, created_at_unix=1)
    write_json(review / "dispatched.json", marker)
    snapshot = watcher.saved_snapshot(review)
    assert snapshot["state"] == "halted" and snapshot["worker_alive"] is False


def test_identical_waiting_snapshots_do_not_duplicate_events(evidence):
    _, _, review, _ = evidence
    state = {"state": "waiting", "robotwin": {"terminal_cells": 100}}
    assert watcher.publish_state(review, state) is True
    before = (review / "status.json").read_bytes()
    assert watcher.publish_state(review, state) is False
    assert (review / "status.json").read_bytes() == before
    assert len((review / "events.jsonl").read_text().splitlines()) == 1


def test_snapshot_cli_is_read_only_and_required_outputs_cannot_escape(tmp_path, capsys):
    missing = tmp_path / "not-created"
    assert watcher.main(["--review-output", str(missing), "--snapshot"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "not_started"
    assert not missing.exists()
    with pytest.raises(ValueError, match="inside"):
        watcher.required_paths(tmp_path, ["../escaped-report.md"])


def test_completion_manifest_requires_exact_scope_hashes_and_stage_order(tmp_path):
    marker = {"created_at_unix": 100, "required_outputs": [str(tmp_path / "phase_state.json")],
              "input_plan_hashes": {"robotwin": "frozen-robotwin", "logistics": "frozen-logistics"}}
    original = completed_manifest(tmp_path, marker)
    assert watcher.completion_manifest_valid(tmp_path, marker) is True
    for key, changed in (("schema", "wrong"), ("input_scope", {}), ("input_plan_hashes", {}),
                         ("sequence", ["RSI-Anything", "ASPIRE", "baseline", "roadmap"])):
        write_json(tmp_path / "phase_state.json", {**original, key: changed})
        assert watcher.completion_manifest_valid(tmp_path, marker) is False
    for value in (99, float("inf"), True):
        changed = copy.deepcopy(original)
        changed["stages"]["RSI-Anything"]["completed_at_unix"] = value
        (tmp_path / "phase_state.json").write_text(json.dumps(changed))
        assert watcher.completion_manifest_valid(tmp_path, marker) is False
    changed = copy.deepcopy(original)
    changed["stages"]["ASPIRE"]["status"] = "pending"
    write_json(tmp_path / "phase_state.json", changed)
    assert watcher.completion_manifest_valid(tmp_path, marker) is False


def test_old_required_outputs_do_not_satisfy_this_dispatch(tmp_path):
    report = tmp_path / "old.md"
    report.write_text("Existing output from another review.")
    os.utime(report, (1, 1))
    assert watcher.missing_outputs([str(report)], since=2) == [str(report)]
    assert watcher.missing_outputs([str(report)], since=1) == []
