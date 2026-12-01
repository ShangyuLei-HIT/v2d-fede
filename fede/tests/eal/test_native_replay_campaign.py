"""CPU selection/control-boundary tests only; never native replay evidence."""
from pathlib import Path

import pytest

from tools import run_eal_replay_campaign as driver

PATH = Path(driver.__file__)


def source_rows(count=14):
    rows, records = [], {}
    for index in range(count):
        for task in driver.TASKS:
            identity = f"{task}_{index}"
            rows.append({"ordinal": len(rows), "item": {"task": task, "item_id": identity},
                         "scene": {"scene_content_hash": identity}})
            records[identity] = {"status": "certified" if index not in (0, 2) else "failed"}
    return {"requests": rows}, records


def test_completion_order_cannot_change_first_ten_selection():
    plan, records = source_rows()
    selected, missing = driver.select_certified(plan, dict(reversed(list(records.items()))))
    assert missing == dict.fromkeys(driver.TASKS, 0)
    for task in driver.TASKS:
        assert [r["item"]["item_id"] for r, _ in selected if r["item"]["task"] == task] == [
            f"{task}_{index}" for index in (1, 3, 4, 5, 6, 7, 8, 9, 10, 11)]


def test_unfinished_earlier_request_cannot_be_skipped_for_later_certification():
    plan, records = source_rows()
    records.pop(plan["requests"][0]["item"]["item_id"])
    with pytest.raises(ValueError, match="unfinished earlier request"):
        driver.select_certified(plan, records)


def test_shortfall_is_reported_without_replacing_failed_rows():
    plan, records = source_rows(4)
    selected, missing = driver.select_certified(plan, records)
    assert len(selected) == 4 and missing == dict.fromkeys(driver.TASKS, 8)
    assert all(record["status"] == "failed" for identity, record in records.items()
               if identity.endswith(("_0", "_2")))


def test_duplicate_scene_cannot_fill_distinct_instance_quota():
    plan, records = source_rows()
    plan["requests"][6]["scene"]["scene_content_hash"] = plan["requests"][2]["scene"]["scene_content_hash"]
    with pytest.raises(ValueError, match="repeat a scene"):
        driver.select_certified(plan, records)


def test_batch_driver_cannot_select_policy_or_generator_execution():
    import ast
    tree = ast.parse(PATH.read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "run_native_attempt"]
    assert len(calls) == 1
    arguments = {item.arg: item.value for item in calls[0].keywords}
    assert ast.literal_eval(arguments["mode"]) == "replay"
    assert not {"policy", "reference", "actions"} & arguments.keys()


@pytest.mark.parametrize("task", driver.TASKS)
def test_incomplete_no_physical_attempt_cannot_count_as_failure_source(task):
    with pytest.raises(ValueError, match="lacks measured"):
        driver.physical_failure_evidence({"actions": [{}], "task_verdict": {
            "trajectory_class": "no_physical_attempt", "judgement_events": []},
            "judgement": {"status": "incomplete", "events": []}}, task)


@pytest.mark.parametrize("task", driver.TASKS)
def test_zero_action_source_cannot_count_as_physical_failure(task):
    with pytest.raises(ValueError, match="no committed native actions"):
        driver.physical_failure_evidence({"actions": []}, task)


def test_sorting_failure_sources_bind_event_or_actual_native_safety_stop():
    source = {"actions": [{}], "task_verdict": {"judgement_events": [
        {"type": "drop", "time": 1., "parcel": "parcel_1", "basis": "judgement_world"}]}}
    first = driver.physical_failure_evidence(source, "logistics_sorting")
    assert first["event_count"] == 1
    source["task_verdict"]["judgement_events"][0]["time"] = 2.
    assert driver.physical_failure_evidence(source, "logistics_sorting")["sha256"] != first["sha256"]
    source = {"actions": [{}], "error": "PhysicalTaskFailure: fallen",
              "final_boundary_state": {"physics": {"physical_failure_reason": "tilt"}}}
    assert driver.physical_failure_evidence(source, "logistics_sorting")["native_physical_failure_reason"] == "tilt"


def test_tote_failure_source_must_bind_measured_evidence_not_an_invented_event():
    event = {"kind": "drop", "level": "recoverable_failure", "source": "world_fact_judgement",
             "evidence_refs": ["observations.jsonl#sample/world_fact"]}
    source = {"actions": [{}], "judgement": {"events": [event]}}
    assert driver.physical_failure_evidence(source, "tote_exchange")["event_count"] == 1
    event["source"] = "unverified_annotation"
    with pytest.raises(ValueError, match="lacks measured"):
        driver.physical_failure_evidence(source, "tote_exchange")


@pytest.fixture
def completed_pair(tmp_path):
    q = driver.qualification
    row = {"source": {"task_success": False, "sealed_bundle_sha256": "source-bundle",
        "worker_process": {"pid": 10}}, "scene": {"versions": {"runtime": "frozen"}}}
    native = {"native_t1_certified": True, "determinism_tier": "T1_state_tolerance", "task_success": False}
    q.write_new(tmp_path / "native/result.json", native)
    q.write_new(tmp_path / "worker_result.json", q.signed({"native_t1_certified": True,
        "result_sha256": q.file_sha256(tmp_path / "native/result.json")}))
    finalizer = {"exit_code": 0, "timed_out": False}
    q.write_new(tmp_path / "native/finalization/lifecycle.json", finalizer)
    q.write_new(tmp_path / "native/lifecycle.json", {**finalizer, "process_mode": "independent_process"})
    q.write_new(tmp_path / "native/native_T1_checks.json", {"status": "pass", "checks_passed": True,
        "scope": "one_measured_independent_native_full_replay_pair", "source_bundle_sha256": "source-bundle",
        "source_process": {"pid": 10}, "replay_process": {"pid": 11}, "versions": {"runtime": "frozen"}})
    q.write_new(tmp_path / "native/native_T1_certificate.json", {"status": "pass", "native_t1_certified": True,
        "verification_lifecycle": finalizer, "checks_sha256": q.file_sha256(tmp_path / "native/native_T1_checks.json")})
    return tmp_path, row


def test_full_reproduced_failure_pair_can_pass(completed_pair):
    assert driver.completion_status(*completed_pair)["native_t1_certified"]


@pytest.mark.parametrize("relative", ["native/native_T1_checks.json", "native/native_T1_certificate.json",
                                     "native/finalization/lifecycle.json"])
def test_missing_or_truncated_completion_is_consumed_as_failed(completed_pair, relative):
    root, row = completed_pair
    (root / relative).write_text('{"unfinished":')
    result = driver.completion_status(root, row)
    assert result["status"] == "failed" and not result["native_t1_certified"]


def test_certificate_for_another_source_or_version_cannot_pass(completed_pair):
    root, row = completed_pair
    row["source"]["sealed_bundle_sha256"] = "different-source"
    assert not driver.completion_status(root, row)["native_t1_certified"]


def test_resume_rejects_budget_override(tmp_path):
    with pytest.raises(SystemExit):
        driver.main(["--output", str(tmp_path), "--resume", "--wall-seconds", "1"])


def test_compact_tote_failure_metadata_loads_real_sealed_action_stream(tmp_path):
    import json
    metadata = {"judgement": {"events": [{"kind": "drop", "level": "recoverable_failure",
        "source": "world_fact_judgement", "evidence_refs": ["observations.jsonl#s1/world_fact"]}]}}
    (tmp_path / "execution_result.json").write_text(json.dumps(metadata))
    (tmp_path / "action_edges.jsonl").write_text('{"action_index":0}\n')
    loaded = driver.source_result(tmp_path)
    assert driver.physical_failure_evidence(loaded, "tote_exchange")["event_count"] == 1
    assert "actions" not in metadata


def test_canonical_action_stream_cannot_be_replaced_by_inline_metadata(tmp_path):
    import json
    (tmp_path / "execution_result.json").write_text(json.dumps({"actions": [{"action_index":1}]}))
    (tmp_path / "action_edges.jsonl").write_text('{"action_index":0}\n')
    with pytest.raises(ValueError, match="sealed canonical actions"):
        driver.source_result(tmp_path)
