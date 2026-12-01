"""CPU gate tests only; synthetic fixtures never constitute native branch proof."""
import pytest

from tools import audit_eal_branch_campaign as driver


def source(task="logistics_sorting", kind="drop", level="recoverable_failure"):
    event = ({"type": kind, "time": 2., "level": level, "basis": "judgement_world"}
        if task == "logistics_sorting" else {"kind": kind, "start_tick": 2, "level": level,
            "source": "world_fact_judgement", "evidence_refs": ["observations.jsonl#s2/world_fact"]})
    result = {"actions": [{"action_index": 0}, {"action_index": 1}], "observations": [
        {"sample_id": f"s{i}", "local_tick": i, "physics_tick": 100 + i, "sim_time": float(i)} for i in range(3)]}
    result["task_verdict" if task == "logistics_sorting" else "judgement"] = {
        "judgement_events" if task == "logistics_sorting" else "events": [event]}
    return result, driver.q.canonical_hash(event)


@pytest.mark.parametrize("task", driver.q.TASKS)
def test_measured_failure_is_bound_to_its_actual_checkpoint(task):
    result, event = source(task)
    proof = driver.failure_boundary(result, task, 2, event, "operation")
    assert proof["physics_tick"] == 102 and proof["source_sample_id"] == "s2"
    with pytest.raises(ValueError, match="does not occur"):
        driver.failure_boundary(result, task, 1, event, "operation")


@pytest.mark.parametrize("task,kind", [("logistics_sorting", "scan_invalidated"), ("tote_exchange", "wrong_sequence")])
def test_device_failure_cannot_fill_operation_slot(task, kind):
    result, event = source(task, kind)
    assert driver.failure_boundary(result, task, 2, event, "device")["category"] == "device"
    with pytest.raises(ValueError, match="boundary class"):
        driver.failure_boundary(result, task, 2, event, "operation")


@pytest.mark.parametrize("task", driver.q.TASKS)
def test_terminal_negative_requires_measured_terminal_event(task):
    result, event = source(task)
    with pytest.raises(ValueError, match="boundary class"):
        driver.failure_boundary(result, task, 2, event, "terminal_negative")
    result, event = source(task, "robot_fall", "terminal")
    assert driver.failure_boundary(result, task, 2, event, "terminal_negative")["terminal"]


def test_script_gate_and_invented_event_hash_are_not_failure_boundaries():
    result, event = source(kind="script_gate")
    with pytest.raises(ValueError, match="not measured"):
        driver.failure_boundary(result, "logistics_sorting", 2, event, "operation")
    with pytest.raises(ValueError, match="uniquely"):
        driver.failure_boundary(result, "logistics_sorting", 2, "invented", "operation")


@pytest.mark.parametrize("boundary", [0, True, -1, 3, 1.5])
def test_branch_boundary_must_be_nonempty_committed_integer(boundary):
    result, event = source()
    with pytest.raises(ValueError, match="committed"):
        driver.failure_boundary(result, "logistics_sorting", boundary, event, "operation")


def test_unstarted_native_run_is_not_a_pass(tmp_path, monkeypatch):
    q = driver.q
    source_id = {"attempt": str(tmp_path / "source")}
    monkeypatch.setattr(driver.replay, "source_identity", lambda *a, **k: source_id)
    monkeypatch.setattr(q, "verified_certification", lambda *a, **k: {})
    q.write_new(tmp_path / "qualification.json", {})
    q.write_new(tmp_path / "actions.json", [{"hold_ticks": 1}])
    row = {"case_id": "case", "task": "tote_exchange", "category": "device", "source": source_id,
        "scene": {}, "native_output": str(tmp_path / "not_started"),
        "qualification_ref": str(tmp_path / "qualification.json"),
        "qualification_sha256": q.file_sha256(tmp_path / "qualification.json"),
        "suffix_path": str(tmp_path / "actions.json"), "suffix_actions": [{"hold_ticks": 1}]}
    result = driver.audit_case(row)
    assert result["status"] == "unverified" and not result["native_t1_certified"]


def test_regrouped_same_efforts_are_not_a_different_mechanical_suffix():
    result = {"actions": [{"applied": {"joint_efforts": [1., 2.]}, "hold_ticks": 1}] * 2}
    assert not driver.suffix_differs(result, 0, [{"joint_efforts": [1, 2], "hold_ticks": 2}], "logistics_sorting")
    assert driver.suffix_differs(result, 0, [{"joint_efforts": [1, 3], "hold_ticks": 2}], "logistics_sorting")


def test_tote_defaults_cannot_disguise_same_mechanical_continuation():
    result = {"actions": [{"applied": {"joint_positions": {"joint": .2}, "joint_velocities": {}}, "hold_ticks": 2}]}
    assert not driver.suffix_differs(result, 0, [{"joint_positions": {"joint": .2}, "hold_ticks": 2}], "tote_exchange")


@pytest.mark.parametrize("native_status,child_status", [("valid", "infra_error"), ("failed", "valid"),
                                                        ("valid", "physics_invalid")])
def test_invalid_suffix_execution_cannot_pass_from_lineage_flags(native_status, child_status):
    child = {"status": child_status, "actions": [{}, {}], "branch_lineage": {"suffix_actions": 1}}
    with pytest.raises(ValueError, match="valid new mechanical suffix"):
        driver.branch_outcome({"status": native_status}, child, "operation", 1)


def test_task_failure_with_valid_physics_can_pass_branch_outcome():
    child = {"status": "valid", "task_success": False, "actions": [{}, {}], "branch_lineage": {"suffix_actions": 1}}
    assert driver.branch_outcome({"status": "valid"}, child, "operation", 1) == 1


def test_terminal_exception_text_alone_is_not_a_successful_negative():
    child = {"status": "valid", "actions": [{}],
             "error": "AdapterError: Cannot branch from a terminal or invalid reconstructed sorting prefix"}
    with pytest.raises(ValueError, match="structured rejection"):
        driver.branch_outcome({"status": "valid"}, child, "terminal_negative", 1)
    child["replay_validation"] = {"prefix_verified": True, "snapshot_assignment": False}
    assert driver.branch_outcome({"status": "valid"}, child, "terminal_negative", 1) == 0
    child["actions"].append({})
    with pytest.raises(ValueError, match="structured rejection"):
        driver.branch_outcome({"status": "valid"}, child, "terminal_negative", 1)
