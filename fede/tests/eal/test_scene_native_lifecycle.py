"""CPU-only checks of bounded execution and worker-owned certification evidence."""
import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

from fede.eal.scenes.contracts import canonical_hash, file_sha256, make_qualification

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    return importlib.import_module("fede.eal.scenes." + name)

@pytest.fixture
def native():
    return module("native")


@pytest.fixture
def manifest():
    return {"task": {"id": "tote_exchange"}, **{key: canonical_hash(key) for key in
        ("scene_spec_hash", "scene_content_hash", "initialization_spec_hash")}}


def test_hard_deadline_kills_descendants_and_keeps_log(native, tmp_path):
    script = "import subprocess,sys,time; child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(100)']);open(sys.argv[1],'w').write(str(child.pid));print('started',flush=True);time.sleep(100)"
    started = time.monotonic()
    code, timed_out = native.supervise_process([sys.executable, "-c", script, str(tmp_path / "child.pid")],
        output=tmp_path, deadline=started + .7, log_name="worker.log")
    assert timed_out and code != 0 and time.monotonic() - started < 2.
    assert "started" in (tmp_path / "worker.log").read_text()
    pid = (tmp_path / "child.pid").read_text()
    state = Path("/proc") / pid / "stat"
    assert not state.exists() or state.read_text().split()[2] == "Z"
    with pytest.raises(FileExistsError):
        native.supervise_process([sys.executable, "-c", "pass"], output=tmp_path,
            deadline=time.monotonic()+1., log_name="worker.log")


def archived_worker(native, output):
    selected = output / "selected_model.pt"
    selected.write_bytes(b"frozen weights")
    groups = {"controller": {"files": {"workspace/model.pt": file_sha256(selected)}, "metadata": {}}}
    identity = {"groups": groups, "versions": {key: canonical_hash(value) for key, value in groups.items()},
                "locators": {"workspace/model.pt": str(selected)}}
    native.archive_execution_identity(identity, output / "runtime_dependencies")
    for filename, value in (("worker_identity.json", identity), ("worker_identity_verification.json",
            {"versions": identity["versions"], "unchanged": True}), ("source_verification.json", {"unchanged": True})):
        (output / filename).write_text(json.dumps(value))
    return identity


def test_runtime_archive_is_bytes_and_detects_tamper(native, tmp_path):
    identity = archived_worker(native, tmp_path)
    assert native.verify_worker_identity(tmp_path, identity["versions"]) == identity["versions"]
    (tmp_path / "selected_model.pt").unlink()
    assert native.verify_worker_identity(tmp_path, identity["versions"]) == identity["versions"]
    next((tmp_path / "runtime_dependencies/files").iterdir()).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupt"):
        native.verify_worker_identity(tmp_path, identity["versions"])


def test_parent_cannot_replace_changed_worker_versions(native, tmp_path):
    archived_worker(native, tmp_path)
    changed = {"controller": canonical_hash("different")}
    with pytest.raises(ValueError, match="versions changed"):
        native.verify_worker_identity(tmp_path, changed)


@pytest.mark.parametrize("cold_versions", ["same", "changed"])
def test_cold_worker_version_and_actual_three_initializations(native, manifest, tmp_path, monkeypatch, cold_versions):
    versions = {"controller": canonical_hash("controller")}
    monkeypatch.setattr(native, "load_scene", lambda _: manifest)
    monkeypatch.setattr(native, "source_versions", lambda *a: versions)
    monkeypatch.setattr(native, "run_render_review", lambda *a, **kw: {"status": "passed"})
    output = tmp_path / "native"
    output.mkdir()
    level = {"status": "passed", "checks": [], "measurements": {}, "evidence_refs": []}
    witness = {"status": "valid", "task_success": True, "worker_versions": versions,
        "worker_runtime_settings_hash": canonical_hash("settings"), "native_initializations": 2,
        "initial_state": {"pose": [0., 0., 0.]}, "levels": {"V2": level, "V3": level}, "witness": {}}
    cold = {**witness, "native_initializations": 1, "worker_versions": versions if cold_versions == "same" else {}}
    calls = []
    def run(*args, **kwargs):
        calls.append(kwargs)
        return copy.deepcopy(witness if len(calls) == 1 else cold)
    monkeypatch.setattr(native, "run_native_attempt", run)
    receipt = native.native_qualifier(tmp_path, output, make_qualification(manifest, qualification="certified"), timeout_s=10.)
    assert receipt["metadata"]["native_execution_counts"]["actual_initializations"] == 3
    assert receipt["versions"] == versions
    assert receipt["status"] == ("passed" if cold_versions == "same" else "failed")
    assert calls[1]["expected_versions"] == versions and calls[1]["expected_runtime_settings"] == witness["worker_runtime_settings_hash"]


def test_budget_reserves_three_and_does_not_start_third_candidate(manifest, tmp_path, monkeypatch):
    generator = module("generator")
    monkeypatch.setattr(generator, "sample_scene", lambda **kw: {})
    monkeypatch.setattr(generator, "isolated_cpu_call", lambda *a, **kw: manifest)
    calls = []
    def qualify(*a, **kw):
        calls.append(kw)
        receipt = make_qualification(manifest, qualification="certified")
        receipt.update(status="failed", failure_class="physics_unstable", metadata={"native_execution_counts":
            {"actual_initializations": 3, "witnesses_started": 1}})
        return receipt
    monkeypatch.setattr(generator, "qualify_scene", qualify)
    result = generator.build_request(output=tmp_path / "request", task="tote_exchange", seed=4,
        native_qualifier=object(), budget={"static_candidates": 4, "native_initializations": 8})
    assert len(calls) == 2 and result["native_initializations_actual"] == 6
    assert result["native_initializations_charged"] == 6 and result["failure_class"] == "budget_exhausted"


def test_uncertain_interruption_does_not_report_zero_actual_initializations(manifest, tmp_path, monkeypatch):
    generator = module("generator")
    monkeypatch.setattr(generator, "sample_scene", lambda **kw: {})
    monkeypatch.setattr(generator, "isolated_cpu_call", lambda *a, **kw: manifest)
    def qualify(*a, **kw):
        raise TimeoutError("interrupted worker")
    monkeypatch.setattr(generator, "qualify_scene", qualify)
    result = generator.build_request(output=tmp_path / "request", task="tote_exchange", seed=4, native_qualifier=object())
    assert result["native_initializations_actual"] is None and result["native_initializations_charged"] == 3


def test_explicit_cache_requires_certified_fixed_manifest(tmp_path):
    cli = module("cli")
    parser = argparse.ArgumentParser()
    cli.add_parsers(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["run", "--task", "tote_exchange", "--output", str(tmp_path), "--qualification-cache", "receipt.json"])
    with pytest.raises(ValueError, match="fixed-manifest"):
        cli._check_modes(args)
    args = parser.parse_args(["scene-qualify", "--scene-manifest", "manifest.json", "--output", str(tmp_path), "--qualification-cache", "receipt.json"])
    assert args.qualification_cache == Path("receipt.json")


def test_cache_rejects_old_receipt_without_fidelity_and_worker_settings(manifest, tmp_path, native, monkeypatch):
    monkeypatch.setitem(sys.modules, "fede.eal.scenes.native", native)
    generator = module("generator")
    helpers_path = ROOT / "tests/eal/test_scene_contracts.py"
    spec = importlib.util.spec_from_file_location("contract_test_helpers", helpers_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    receipt = helpers.certified_receipt(manifest)
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="fidelity structure"):
        generator.load_qualification(path, manifest, versions=receipt["versions"])
    with pytest.raises(ValueError, match="versions differ"):
        generator.load_qualification(path, manifest, versions={"controller": canonical_hash("changed")})


def test_runtime_settings_are_bound_before_policy_and_cannot_change(native, tmp_path, monkeypatch):
    from types import SimpleNamespace
    values = {"/app/viewport/grid/enabled": False}
    monkeypatch.setitem(sys.modules, "carb", SimpleNamespace(settings=SimpleNamespace(
        get_settings=lambda: SimpleNamespace(get=lambda key: values.get(key)))))
    original = native.capture_runtime_settings({}, tmp_path)
    native.capture_runtime_settings({"expected_runtime_settings": original["sha256"]}, tmp_path)
    values["/app/viewport/grid/enabled"] = True
    with pytest.raises(ValueError, match="changed between initializations"):
        native.capture_runtime_settings({}, tmp_path)
    assert json.loads((tmp_path / "worker_runtime_settings.json").read_text()) == original


def test_native_physics_unavailable_is_unknown_without_authored_fallback(tmp_path, monkeypatch):
    import tools.run_eal_scene_native as worker
    from fede.eal.scenes import physics_evidence
    def unsupported(world):
        raise AttributeError("native material view unavailable")
    monkeypatch.setattr(physics_evidence, "capture_native_physics", unsupported)
    result = worker.native_physics_gate(object(), tmp_path)
    assert result["failure_class"] == "feasibility_unknown" and result["levels"]["V2"]["status"] == "unknown"
    evidence = json.loads((tmp_path / "native_physics_properties.json").read_text())
    assert evidence["status"] == "unknown" and evidence["authored_fallback_used"] is False
