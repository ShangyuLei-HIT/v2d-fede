"""Synthetic CPU receipts exercise consistency checks, never native certification."""
import copy
import json

import pytest

from fede.eal.scenes.contracts import (
    CERTIFICATION_VERSION_KEYS,
    canonical_hash,
    file_sha256,
    make_qualification,
)
from fede.eal.scenes.generator import load_qualification
from fede.eal.scenes.native import archive_execution_identity


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def cache(tmp_path):
    manifest = {"task": {"id": "tote_exchange"}, **{key: canonical_hash(key) for key in
        ("scene_spec_hash", "scene_content_hash", "initialization_spec_hash")}}
    selected = tmp_path / "selected_input.bin"
    selected.write_bytes(b"synthetic CPU receipt fixture, not actual native execution")
    digest = file_sha256(selected)
    groups = {name: {"files": {"workspace/input.bin": digest}, "metadata": {}} for name in CERTIFICATION_VERSION_KEYS}
    groups["rendering"] = {"files": {"workspace/tools/render_eal_scene_review.py": digest,
        "skills/isaac-sim-rendering/scripts/look_at_camera.py": digest}, "metadata": {}}
    groups["scene_runtime"] = {"files": {}, "metadata": {key: manifest[key] for key in ("scene_content_hash", "initialization_spec_hash")}}
    identity = {"groups": groups, "versions": {name: canonical_hash(group) for name, group in groups.items()},
        "locators": {logical: str(selected) for group in groups.values() for logical in group["files"]}}
    settings = {"scope": "declared_physics_and_observation_settings_keys", "values": {"grid": False}}
    settings["sha256"] = canonical_hash(settings)
    receipt = make_qualification(manifest, qualification="certified", versions=identity["versions"])
    receipt.update(status="passed", initial_state_digest=canonical_hash({"pose": [0., 0., 0.]}))
    for level in receipt["levels"].values():
        level.update(status="passed", checks=["fixture verified"], evidence_refs=[])
    for key in ("V2", "V3"):
        receipt["levels"][key]["evidence_refs"] = ["native/witness/native_receipt.json"]
    receipt["cold_start"] = {"status": "passed", "comparison_tier": "T1_state_tolerance",
        "process_mode": "independent_process", "evidence_ref": "native/cold_comparison.json"}
    witness = {"task_success": True, "native_execution": True,
        "attempt_ref": "native/witness/bundle/attempt.json", "actions_ref": "native/witness/bundle/actions.jsonl",
        "observations_ref": "native/witness/bundle/observations.jsonl", "events_ref": "native/witness/bundle/events.jsonl",
        "media_refs": ["native/witness/bundle/frame.png"]}
    receipt["witness"] = witness
    for key, value in witness.items():
        if key.endswith("_ref"):
            dump(tmp_path / value, {})
    frame = tmp_path / witness["media_refs"][0]
    frame.write_bytes(b"fixture RGB bytes")
    for kind, count in (("witness", 2), ("cold_initialization", 1)):
        root = tmp_path / "native" / kind
        root.mkdir(parents=True, exist_ok=True)
        archive_execution_identity(identity, root / "runtime_dependencies")
        dump(root / "worker_identity.json", identity)
        dump(root / "worker_identity_verification.json", {"unchanged": True, "versions": identity["versions"]})
        dump(root / "source_verification.json", {"unchanged": True})
        dump(root / "worker_runtime_settings.json", settings)
        request = {"task": "tote_exchange", "expected_versions": identity["versions"],
            "expected_runtime_settings": settings["sha256"] if kind == "cold_initialization" else None,
            "mode": "qualification" if kind == "witness" else "initialization", "reference": kind == "witness"}
        dump(root / "native_request.json", request)
        native = {"status": "valid", "task_success": kind == "witness", "failure_class": None,
            "versions": identity["versions"], "initial_state": {"pose": [0., 0., 0.]}, "native_initializations": count,
            "levels": {key: {**copy.deepcopy(receipt["levels"][key]), "evidence_refs": []} for key in ("V2", "V3")}}
        if kind == "witness":
            native["witness"] = witness
        dump(root / "native_receipt.json", native)
        lifecycle = {"exit_code": 0, "timed_out": False}
        dump(root / "lifecycle.json", lifecycle)
        dump(root / "result.json", {**native, "lifecycle": lifecycle, "worker_versions": identity["versions"],
            "worker_runtime_settings_hash": settings["sha256"]})
        dump(root / "native_physics_properties.json", {"status": "passed"})
        if kind == "witness":
            dump(root / "witness_native_physics_properties.json", {"status": "passed"})
    from fede.eal.tote_replay import _compare
    drift, errors = {}, []
    _compare({"pose": [0., 0., 0.]}, {"pose": [0., 0., 0.]}, "world_fact", drift, errors)
    dump(tmp_path / "native/cold_comparison.json", {"status": "passed", "max_abs": drift, "errors": [],
        "comparison_tier": "T1_state_tolerance", "process_mode": "independent_process"})
    fidelity = {"status": "passed", "scene_content_hash": manifest["scene_content_hash"]}
    dump(tmp_path / "static_validation.json", {"valid": True, "scope": "procedural",
        "levels": {key: copy.deepcopy(receipt["levels"][key]) for key in ("V0", "V1")}, "fidelity": fidelity})
    render_root = tmp_path / "native/render_review"
    render_root.mkdir(parents=True)
    (render_root / "frame.png").write_bytes(b"fixture render bytes")
    dump(render_root / "render_review.json", {"status": "passed", "scope": "render_health",
        "scene_content_hash": manifest["scene_content_hash"], "tool_sha256": digest, "helper_sha256": digest,
        "views": [{"name": "overview"}],
        "frames": [{"name": "overview", "path": "frame.png", "sha256": file_sha256(render_root / "frame.png"), "measurements": {"passed": True}}]})
    dump(render_root / "request.json", {"scope": "render_health", "scene_content_hash": manifest["scene_content_hash"],
        "tool_sha256": digest, "helper_sha256": digest, "views": [{"name": "overview"}]})
    dump(tmp_path / "native/render_supervisor/lifecycle.json", {"exit_code": 0, "timed_out": False})
    receipt["metadata"] = {"fidelity": fidelity, "fidelity_evidence_ref": "static_validation.json",
        "runtime_settings_hash": settings["sha256"], "render_health": {"status": "passed", "scope": "render_health",
            "scene_content_hash": manifest["scene_content_hash"], "evidence_ref": "native/render_review/render_review.json"},
        "native_execution_counts": {"reserved_initializations": 3, "actual_initializations": 3, "witnesses_started": 1}}
    def seal():
        receipt["evidence"] = {path.relative_to(tmp_path).as_posix(): file_sha256(path) for path in tmp_path.rglob("*")
            if path.is_file() and path.name != "qualification.json"}
        dump(tmp_path / "qualification.json", receipt)
    seal()
    return tmp_path, manifest, receipt, seal


def test_consistent_certificate_fixture_is_reusable(cache):
    root, manifest, receipt, _ = cache
    assert load_qualification(root / "qualification.json", manifest, versions=receipt["versions"])["status"] == "passed"


@pytest.mark.parametrize("proof", ["witness", "cold_initialization", "render", "fidelity"])
def test_top_level_pass_cannot_override_failed_supporting_proof(cache, proof):
    root, manifest, receipt, seal = cache
    if proof in {"witness", "cold_initialization"}:
        target = root / "native" / proof / "native_receipt.json"
        value = json.loads(target.read_text())
        value.update(status="failed", task_success=False, failure_class="feasibility_unknown")
    elif proof == "render":
        target = root / "native/render_review/render_review.json"
        value = json.loads(target.read_text())
        value["status"] = "failed"
    else:
        target = root / "static_validation.json"
        value = json.loads(target.read_text())
        value["fidelity"]["status"] = "failed"
    dump(target, value)
    # Simulate an edited passed qualification preserving real failed proof bytes.
    seal()
    with pytest.raises(ValueError):
        load_qualification(root / "qualification.json", manifest, versions=receipt["versions"])


@pytest.mark.parametrize("static_manifest", [False, True])
def test_fidelity_not_applicable_is_reserved_for_verified_static_manifest(cache, static_manifest):
    root, manifest, receipt, seal = cache
    if static_manifest:
        manifest["metadata"] = {"scene_mode": "static"}
    receipt["metadata"]["fidelity"] = {"status": "not_applicable", "scope": "authored_static_regression",
        "scene_content_hash": manifest["scene_content_hash"]}
    validation = json.loads((root / "static_validation.json").read_text())
    validation.update(scope="static_original_bytes")
    dump(root / "static_validation.json", validation)
    seal()
    if static_manifest:
        assert load_qualification(root / "qualification.json", manifest, versions=receipt["versions"])["status"] == "passed"
    else:
        with pytest.raises(ValueError, match="fidelity"):
            load_qualification(root / "qualification.json", manifest, versions=receipt["versions"])


def test_changed_cold_state_cannot_be_hidden_by_a_passed_comparison(cache):
    root, manifest, receipt, seal = cache
    native = json.loads((root / "native/cold_initialization/native_receipt.json").read_text())
    native["initial_state"]["pose"][0] += 1.
    dump(root / "native/cold_initialization/native_receipt.json", native)
    result = json.loads((root / "native/cold_initialization/result.json").read_text())
    result["initial_state"] = native["initial_state"]
    dump(root / "native/cold_initialization/result.json", result)
    seal()
    with pytest.raises(ValueError, match="cannot be reproduced"):
        load_qualification(root / "qualification.json", manifest, versions=receipt["versions"])


def test_failed_render_frame_or_unbound_runtime_proof_rejects_reuse(cache):
    root, manifest, receipt, seal = cache
    value = json.loads((root / "native/render_review/render_review.json").read_text())
    value["frames"][0]["measurements"]["passed"] = False
    dump(root / "native/render_review/render_review.json", value)
    seal()
    with pytest.raises(ValueError, match="failed health"):
        load_qualification(root / "qualification.json", manifest, versions=receipt["versions"])
