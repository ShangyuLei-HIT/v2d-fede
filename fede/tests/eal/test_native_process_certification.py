"""CPU rejection/seam tests; these fixtures never issue a native T1 certificate."""
import copy
import json
import os
import subprocess
import sys
import time

import pytest

from fede.eal.native_certification import (
    _sorting_result,
    clear_native_certificate,
    commit_native_certificate,
    finalize_native_replay,
    process_identity,
)
from fede.eal.scenes import native


def worker_evidence_fixture(root):
    from fede.eal.native_certification import capture_launcher_ancestry, record_worker_execution
    from fede.eal.recorder import BundleRecorder
    from fede.eal.scenes.contracts import file_sha256
    from fede.eal.schema import sha256

    selected = root / "selected.py"
    selected.write_text("# CPU fixture only\n")
    groups = {"test": {"files": {"workspace/selected.py": file_sha256(selected)}, "metadata": {}}}
    identity = {"groups": groups, "versions": {key: sha256(value) for key, value in groups.items()},
                "locators": {"workspace/selected.py": str(selected)}, "process": process_identity(),
                "supervisor_ancestry": capture_launcher_ancestry(process_identity())}
    native.archive_execution_identity(identity, root / "runtime_dependencies")
    settings = {"scope": "CPU fixture", "values": {"test": 1}}
    settings["sha256"] = sha256(settings)
    request = {"task": "logistics_sorting", "mode": "attempt", "expected_versions": identity["versions"],
               "expected_runtime_settings": settings["sha256"]}
    for name, document in {
        "native_request.json": request, "worker_identity.json": identity,
        "worker_identity_verification.json": {"unchanged": True, "versions": identity["versions"]},
        "source_manifest.json": {}, "source_verification.json": {"unchanged": True},
        "worker_runtime_settings.json": settings,
        "process.json": {"pid": os.getpid(), "identity": process_identity()},
        "native_physics_properties.json": {"status": "passed", "source": "active_native_physics_tensor_view",
            "state_mutation": False, "bodies": [{"prim_path": "/CPU_fixture_not_a_native_run"}], "body_count": 1},
    }.items():
        (root / name).write_text(json.dumps(document))
    recorder = BundleRecorder(root, "bundle")
    recorder.write_json("execution_result.json", {"status": "CPU_fixture_not_native"}, validate=False)
    recorder.seal()
    document = record_worker_execution(root, request, {"bundle": str(root / "bundle")})
    return document, identity["versions"]


@pytest.mark.parametrize("fault", ["failed_physics", "missing_body", "changed_settings", "changed_post_versions", "wrong_process", "missing_index"])
def test_rehashed_worker_receipt_cannot_override_failed_actual_evidence(tmp_path, fault):
    from fede.eal.native_certification import verify_worker_execution
    from fede.eal.scenes.contracts import file_sha256
    from fede.eal.schema import sha256
    document, versions = worker_evidence_fixture(tmp_path)
    assert verify_worker_execution(tmp_path, expected_versions=versions, require_worker_exit=False)["native_t1_certified"] is False
    if fault in {"failed_physics", "missing_body"}:
        name = "native_physics_properties.json"
        value = json.loads((tmp_path / name).read_text())
        value["status" if fault == "failed_physics" else "body_count"] = "failed" if fault == "failed_physics" else 2
    elif fault == "changed_settings":
        name = "worker_runtime_settings.json"
        value = {"scope": "CPU fixture", "values": {"test": 2}}
        value["sha256"] = sha256(value)
    elif fault == "changed_post_versions":
        name = "worker_identity_verification.json"
        value = {"unchanged": True, "versions": {"test": sha256("different")}}
    elif fault == "wrong_process":
        document["process"]["start_ticks"] += 1
        name = None
    else:
        document["evidence_files"].pop("source_manifest.json")
        name = None
    if name:
        (tmp_path / name).write_text(json.dumps(value))
        document["evidence_files"][name] = file_sha256(tmp_path / name)
    (tmp_path / "worker_execution_evidence.json").write_text(json.dumps(document))
    with pytest.raises(ValueError):
        verify_worker_execution(tmp_path, expected_versions=versions, require_worker_exit=False)
    assert not (tmp_path / "native_T1_certificate.json").exists()


def test_process_identity_binds_pid_start_ticks_and_boot():
    first = process_identity()
    assert first == process_identity(os.getpid())
    assert first["pid"] == os.getpid() and first["start_ticks"] > 0 and first["boot_id"]


def test_actual_bash_python_ancestry_and_reused_or_unrelated_pid_rejection(tmp_path):
    from fede.eal.native_certification import (
        capture_launcher_ancestry,
        process_still_live,
        verify_launcher_ancestry,
    )
    pid_file = tmp_path / "kit_python.pid"
    script = "import os,sys,time;open(sys.argv[1],'w').write(str(os.getpid()));time.sleep(30)"
    launcher = subprocess.Popen(["bash", "-c", '"$1" -c "$2" "$3" & wait',
        "CPU_SDK_wrapper_fixture", sys.executable, script, str(pid_file)], start_new_session=True)
    sibling = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"], start_new_session=True)
    try:
        deadline = time.monotonic() + 3.
        while (not pid_file.is_file() or not pid_file.read_text()) and time.monotonic() < deadline:
            time.sleep(.01)
        worker_pid = int(pid_file.read_text())
        parent, worker = process_identity(launcher.pid), process_identity(worker_pid)
        assert parent["pid"] != worker["pid"]
        chain = capture_launcher_ancestry(parent, worker_pid=worker_pid)
        verify_launcher_ancestry(chain, parent, worker)
        assert len(chain) == 2 and process_still_live(worker)
        with pytest.raises(ValueError, match="reused"):
            capture_launcher_ancestry({**parent, "start_ticks": parent["start_ticks"] + 1}, worker_pid=worker_pid)
        with pytest.raises(ValueError, match="not a descendant"):
            capture_launcher_ancestry(process_identity(sibling.pid), worker_pid=worker_pid)
        with pytest.raises(ValueError, match="not a descendant"):
            capture_launcher_ancestry(parent, worker_pid=sibling.pid)
        altered = copy.deepcopy(chain)
        altered[0]["parent_pid"] = sibling.pid
        with pytest.raises(ValueError, match="discontinuous"):
            verify_launcher_ancestry(altered, parent, worker)
    finally:
        native.terminate_owned_process_group(launcher, grace_s=.2)
        native.terminate_owned_process_group(sibling, grace_s=.2)
    assert not process_still_live(worker)


def test_live_worker_cannot_be_completed_only_because_launcher_reported_exit(tmp_path):
    from fede.eal.native_certification import verify_worker_execution
    document, versions = worker_evidence_fixture(tmp_path)
    with pytest.raises(ValueError, match="remains alive"):
        verify_worker_execution(tmp_path, expected_versions=versions)
    assert document["native_t1_certified"] is False


def test_outer_failure_clears_nested_provisional_tiers():
    result = {"status": "failed", "native_t1_certified": True, "determinism_tier": "T1_state_tolerance",
              "comparison": {"restore": {"determinism_tier": "T1_state_tolerance"}, "native_t1_certified": True}}
    clear_native_certificate(result, reason="process timeout")
    assert result["native_t1_certified"] is False and result["determinism_tier"] == "unverified"
    assert result["comparison"]["native_t1_certified"] is False
    assert result["comparison"]["restore"]["determinism_tier"] == "unverified"


@pytest.mark.parametrize("mode", ["replay", "branch"])
@pytest.mark.parametrize("exit_code,timed_out", [(1, False), (-9, True)])
def test_failed_worker_cannot_retain_its_own_certificate(tmp_path, monkeypatch, mode, exit_code, timed_out):
    monkeypatch.setattr(native, "load_scene", lambda path: {"task": {"id": "logistics_sorting"}})
    monkeypatch.setattr(native, "source_versions", lambda *args: {"test": "CPU fixture"})
    def supervise(command, *, output, **kwargs):
        (output / "native_receipt.json").write_text(json.dumps({"status": "valid",
            "native_t1_certified": True, "determinism_tier": "T1_state_tolerance"}))
        return exit_code, timed_out
    monkeypatch.setattr(native, "supervise_process", supervise)
    result = native.run_native_attempt(tmp_path / "scene_manifest.json", tmp_path / "output",
                                       source=tmp_path / "source", mode=mode)
    assert result["status"] == "failed" and result["native_t1_certified"] is False
    assert result["determinism_tier"] == "unverified"
    assert not (tmp_path / "output/completed_execution.json").exists()


def test_zero_exit_without_worker_identity_is_not_native_proof(tmp_path):
    from fede.eal.native_certification import postprocess_execution
    request = {"task": "logistics_sorting", "mode": "attempt", "expected_versions": {}}
    for name, value in (("native_request.json", request), ("native_receipt.json", {"status": "valid",
            "native_t1_certified": True}), ("lifecycle.json", {"exit_code": 0, "timed_out": False})):
        (tmp_path / name).write_text(json.dumps(value))
    (tmp_path / "finalization").mkdir()
    postprocess_execution(tmp_path)
    result = json.loads((tmp_path / "finalization/candidate_result.json").read_text())
    assert result["status"] == "failed" and result["native_t1_certified"] is False


@pytest.mark.parametrize("mode", ["replay", "branch"])
def test_passing_cpu_mechanical_comparison_does_not_certify(tmp_path, mode):
    source = tmp_path / "source"
    source.mkdir()
    (source / "execution_result.json").write_text("{}")
    result = {"status": "valid", "comparison": {"status": "pass"}, "bundle": str(source)}
    request = {"mode": mode, "source": str(source), "task": "logistics_sorting", "expected_versions": {}}
    finalize_native_replay(tmp_path, request, result)
    commit_native_certificate(tmp_path, request, result, finalization_lifecycle={"exit_code": 0, "timed_out": False})
    assert result["native_t1_certified"] is False
    assert result["determinism_tier"] == "unverified"
    if mode == "replay":
        assert "completed independent native" in result["native_T1_checks"]["errors"][0]


@pytest.mark.parametrize("lifecycle", [{"exit_code": -9, "timed_out": True}, {"exit_code": 1, "timed_out": False}])
def test_failed_verifier_cannot_commit_even_passing_checks(tmp_path, lifecycle):
    result = {"status": "valid", "lifecycle": {"exit_code": 0, "timed_out": False},
              "native_T1_checks": {"status": "pass", "checks_passed": True}}
    (tmp_path / "native_T1_checks.json").write_text(json.dumps(result["native_T1_checks"]))
    commit_native_certificate(tmp_path, {"mode": "replay"}, result, finalization_lifecycle=lifecycle)
    assert result["native_t1_certified"] is False
    assert json.loads((tmp_path / "native_T1_certificate.json").read_text())["status"] == "not_verified"


def test_streamed_comparison_cannot_commit_after_its_audit_bytes_change(tmp_path):
    from fede.eal.native_history_stream import AppendJsonlSequence
    capture=AppendJsonlSequence(tmp_path/'comparison_audit'/'edge_comparisons.jsonl')
    capture.append({'action_index':0,'status':'pass'})
    rows=capture.snapshot()
    checks={'status':'pass','checks_passed':True,'comparison':{'edge_comparisons':{
        'schema':'fede.eal.comparison_audit_rows.v1','path':str(rows.path),'count':len(rows),'sha256':rows.sha256}}}
    result={'status':'valid','native_execution_verification_status':'passed',
        'lifecycle':{'exit_code':0,'timed_out':False},'native_T1_checks':checks}
    (tmp_path/'native_T1_checks.json').write_text(json.dumps(checks))
    rows.path.write_text('{"action_index":0,"status":"fail"}\n')
    commit_native_certificate(tmp_path,{'mode':'replay'},result,finalization_lifecycle={'exit_code':0,'timed_out':False})
    assert result['native_t1_certified'] is False


def test_rehashed_execution_cannot_disagree_with_canonical_events(tmp_path):
    document = {"actions": [], "observations": [], "events": [], "media_delivery": []}
    for name in ("action_edges.jsonl", "observations.jsonl", "events.jsonl", "ego_delivery.jsonl"):
        (tmp_path / name).write_text("")
    (tmp_path / "execution_result.json").write_text(json.dumps(document))
    assert _sorting_result(tmp_path) == document
    changed = copy.deepcopy(document)
    changed["events"] = [{"kind": "invented"}]
    (tmp_path / "execution_result.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="canonical events"):
        _sorting_result(tmp_path)
