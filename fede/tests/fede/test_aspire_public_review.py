"""Synthetic public-only review bindings; no provider, robot or task controller."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from tools.fede.aspire_public_review import SCHEMA, SOURCE_SCHEMA, STATIC_SCHEMA, load_public_review


def digest(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def material(tmp_path):
    root = tmp_path / "project"
    campaign = root / "runs/example"
    revision = "r007_0123456789ab"
    directory = campaign / "revisions" / revision
    attempt = directory / "train/seed_117"
    (attempt / "media").mkdir(parents=True)
    source = directory / "program.py"
    source.write_text("# generic registered repair fixture\n")
    feedback = attempt / "public_feedback.json"
    feedback.write_text(json.dumps({"calls": [{"outputs": [1.25, -.02, 0]},
        {"outputs": [{"score": .8, "mask": [[True, False]]}, {"score": .4, "mask": [[False, True]]}]}]}))
    result = attempt / "result.json"
    result.write_text(json.dumps({"execution_complete": True, "infrastructure_failure": False,
                                 "native_success": False, "error": {"message": "public guard failed"}}))
    image = attempt / "media/after.png"
    image.write_bytes(b"synthetic image bytes; decoding not needed for hash checks")
    ref = lambda path: {"path": str(path.relative_to(root)), "sha256": digest(path)}
    review = {"schema": SCHEMA, "scope": "external arithmetic claim", "revision_id": revision, "seed": 117,
              "source": ref(source), "public_feedback": ref(feedback), "result": {
                  **ref(result), "execution_complete": True, "terminal_error": {"message": "public guard failed"}},
              "public_returns": [{"pointer": "/calls/0/outputs", "role": "public vector", "value": [1.25, -.02, 0]},
                                 {"pointer": "/calls/1/outputs", "role": "selected scores only",
                                  "value": [{"output_index": 1, "score": .4}]}],
              "reconstruction": {"claim": "REVIEWER_INFERENCE_NOT_VERIFIED"},
              "retention_context": {"fresh_image": str(image.relative_to(root)), "fresh_image_sha256": digest(image)},
              "secondary_state_issue": {}, "limitations": ["Not collision truth"]}
    path = campaign / "diagnostic_evidence/review.json"
    path.parent.mkdir()
    target = {"source_path": str(source), "source_sha256": digest(source),
              "source_tool_protocol": {"grasping": "old"}, "current_tool_protocol": {"grasping": "new"}}
    return {"root": root, "campaign": campaign, "source": source, "feedback": feedback, "public_feedback": feedback,
            "result": result, "image": image, "review": review, "path": path, "target": target}


def run(material, *, write=True, **kwargs):
    if write:
        material["path"].write_text(json.dumps(material["review"]))
    return load_public_review(str(material["path"].relative_to(material["root"])), digest(material["path"]),
                              project_root=material["root"], campaign_roots=[material["campaign"]],
                              repair_targets=[material["target"]], **kwargs)


def test_exact_binding_selected_score_scope_and_external_epistemic_status(material):
    before = copy.deepcopy(material["review"])
    body, receipt = run(material)
    assert body["kind"] == "external_public_review"
    assert body["evidence_id"] == "external-review:" + digest(material["path"])[7:]
    assert body["review"] == before
    assert "not model-observed facts" in body["epistemic_status"]
    assert receipt["derivations_or_physical_claims_verified"] is False
    assert receipt["verified_public_returns"][0]["scope"] == "exact_value_at_pointer"
    assert "mask arrays and other fields not compared" in receipt["verified_public_returns"][1]["scope"]
    assert len(receipt["references"]) == 4
    assert body["tool_protocol_provenance"]["source_tool_protocol"] == {"grasping": "old"}
    body["tool_protocol_provenance"]["source_tool_protocol"]["grasping"] = "mutated"
    assert material["target"]["source_tool_protocol"]["grasping"] == "old"
    assert material["review"] == before


def test_review_file_sha_is_required_before_json_consumption(material):
    run(material)
    with pytest.raises(ValueError, match="document hash mismatch"):
        load_public_review(material["path"], "0" * 64, project_root=material["root"],
                           campaign_roots=[material["campaign"]], repair_targets=[material["target"]])


@pytest.mark.parametrize("reference", ["source", "public_feedback", "result"])
def test_referenced_file_tampering_is_rejected(material, reference):
    material[reference].write_text(material[reference].read_text() + " ")
    with pytest.raises(ValueError, match="file hash mismatch"):
        run(material)


def test_current_repair_match_requires_exact_path_and_hash(material):
    material["target"]["source_path"] = str(material["source"].parent / "another.py")
    with pytest.raises(ValueError, match="current repair target"):
        run(material)


@pytest.mark.parametrize("seed", [100, 126, True])
def test_nontraining_seed_rejected(material, seed):
    material["review"]["seed"] = seed
    with pytest.raises(ValueError, match="training seed"):
        run(material)


@pytest.mark.parametrize("partition", ["heldout", "selection", "test", "host"])
def test_forbidden_partition_never_opened(material, partition, monkeypatch):
    forbidden = material["feedback"].parents[2] / partition / "seed_117/public_feedback.json"
    material["review"]["public_feedback"]["path"] = str(forbidden)
    original = Path.read_bytes

    def guarded(path):
        assert path != forbidden, "forbidden file must not be opened"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(ValueError, match="allowed program/train artifact"):
        run(material)


def test_symlink_escape_and_outside_campaign_are_rejected(material, tmp_path):
    outside = tmp_path / "other/revisions" / material["review"]["revision_id"] / "train/seed_117/public_feedback.json"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(material["feedback"].read_bytes())
    material["feedback"].unlink()
    material["feedback"].symlink_to(outside)
    with pytest.raises(ValueError, match="outside explicit training"):
        run(material)


@pytest.mark.parametrize("value", [[1.25, -.02, 1], [1.25, -.02, False]])
def test_false_numeric_quote_or_bool_numeric_coercion_rejected(material, value):
    material["review"]["public_returns"][0]["value"] = value
    with pytest.raises(ValueError, match="quoted value mismatch"):
        run(material)


@pytest.mark.parametrize("subset", [[{"output_index": 1, "score": .9}],
                                   [{"output_index": 8, "score": .4}],
                                   [{"output_index": 1, "score": .4}] * 2])
def test_score_subset_is_verified_not_treated_as_whole_mask(material, subset):
    material["review"]["public_returns"][1]["value"] = subset
    with pytest.raises(ValueError, match="selected score mismatch"):
        run(material)


def test_bad_pointer_and_result_verdict_cannot_be_certified(material):
    material["review"]["public_returns"][0]["pointer"] = "/calls/99/outputs"
    with pytest.raises(ValueError, match="does not resolve"):
        run(material)
    material["review"]["public_returns"][0]["pointer"] = "/calls/0/outputs"
    material["review"]["result"]["execution_complete"] = False
    with pytest.raises(ValueError, match="result value mismatch"):
        run(material)


def test_schema_unknown_fields_and_size_are_not_silently_accepted(material):
    material["review"]["unknown"] = "not in v1"
    with pytest.raises(ValueError, match="schema"):
        run(material)
    del material["review"]["unknown"]
    with pytest.raises(ValueError, match="character budget"):
        run(material, max_chars=20)
    with pytest.raises(ValueError, match="between 1 and 32000"):
        run(material, max_chars=32001)


@pytest.mark.parametrize("bad_json", ['{"schema":1,"schema":2}', '{"value":NaN}'])
def test_duplicate_keys_and_nonfinite_json_rejected(material, bad_json):
    material["path"].write_text(bad_json)
    with pytest.raises(ValueError, match="duplicate|nonfinite"):
        run(material, write=False)


def test_actual_archived_public_review_is_accepted_when_available(tmp_path):
    root = Path(__file__).resolve().parents[2]
    campaign = root / "runs/fede/aspire_handover_finegrasp_empty_replay_20261024"
    path = campaign / "diagnostic_evidence/final_public_audit/receiver_geometry_evidence.json"
    if not path.exists():
        pytest.skip("optional immutable public review fixture unavailable")
    review = json.loads(path.read_text())
    source = root / review["source"]["path"]
    body, receipt = load_public_review(path, digest(path), project_root=root, campaign_roots=[campaign],
        repair_targets=[{"source_path": str(source), "source_sha256": digest(source)}])
    assert body["review"] == review
    assert len(receipt["verified_public_returns"]) == 6
    assert "selected_output" in receipt["verified_public_returns"][3]["scope"]


def test_generic_source_review_preserves_payload_and_reports_actual_schema(material):
    material["review"]["schema"] = SOURCE_SCHEMA
    material["review"]["reconstruction"] = {"claim": "Recorded replacement grasp state is discarded"}
    body, receipt = run(material)
    assert body["review"] == material["review"]
    assert receipt["review_schema"] == SOURCE_SCHEMA
    assert body["evidence_id"] == "external-review:" + digest(material["path"])[7:]
    assert receipt["current_repair_match"]["source_sha256"] == digest(material["source"])
    assert receipt["derivations_or_physical_claims_verified"] is False


@pytest.fixture
def static_material(tmp_path):
    from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession

    root = tmp_path / "static_project"
    campaign = root / "runs/static_fixture"
    session = TaskDebugSession(campaign / "learning", TaskDebugProtocol("two_arm_handover"))
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2) + "\n")
    def data_hash(value):
        return "sha256:" + hashlib.sha256(value.encode()).hexdigest()
    versions = []
    for index in range(2):
        source = f"print('synthetic registered source {index}')"
        generation = campaign / "generation" / f"call_{index:03d}"
        proposal = {"program": source, "hypothesis": "Synthetic static fixture, never executed"}
        error = {"type": "ValueError", "error": "synthetic static rejection", "physical_execution_started": False}
        if index:
            contract_receipt = {"schema": "fede.aspire.retention-contract.v1", "passed": False,
                "physical_execution_started": False, "status": "extraction_rejected",
                "source_sha256": data_hash(source), "source_artifact_sha256": data_hash(source + "\n"),
                "spec_sha256": "sha256:" + "1" * 64, "suite_sha256": "sha256:" + "2" * 64,
                "cases": [], "error": {"type": "ValueError", "message": "synthetic forbidden call"}}
            write(generation / "retention_contract_receipt.json", contract_receipt)
            error = {"type": "RetentionContractRejected", "error": contract_receipt["error"],
                     "receipt_sha256": digest(generation / "retention_contract_receipt.json"),
                     "physical_execution_started": False}
        write(generation / "proposal.json", proposal)
        write(generation / "static_error.json", error)
        hypothesis = {**proposal, "static_validation": {"passed": False, "error": error}}
        if index:
            hypothesis["retention_contract_validation"] = {
                "passed": False, "receipt_sha256": error["receipt_sha256"],
                "spec_sha256": contract_receipt["spec_sha256"], "suite_sha256": contract_receipt["suite_sha256"]}
        registered = session.add_revision(source, hypothesis)
        directory = campaign / "revisions" / registered.revision_id
        directory.mkdir(parents=True)
        (directory / "program.py").write_text(source + "\n")
        write(directory / "proposal.json", hypothesis)
        write(directory / "provenance.json", {"generation": str(generation), "source_sha256": digest(directory / "program.py")})
        write(directory / "static_error.json", error)
        if index:
            write(directory / "retention_contract_receipt.json", contract_receipt)
        versions.append({"revision_id": registered.revision_id, "directory": directory,
                         "generation": generation, "source": directory / "program.py"})
    latest = versions[-1]
    file_ref = lambda p: {"path": str(p), "sha256": digest(p)}
    review = {"schema": STATIC_SCHEMA, "scope": "Synthetic static registration binding only",
        "revision_id": latest["revision_id"], "seed": 101, "source": file_ref(latest["source"]),
        "public_feedback": file_ref(latest["directory"] / "static_error.json"),
        "result": file_ref(latest["generation"] / "static_error.json"),
        "public_returns": [{"pointer": "/physical_execution_started", "role": "public validator flag", "value": False}],
        "reconstruction": {}, "retention_context": {}, "secondary_state_issue": {},
        "limitations": ["No native result or controller execution"]}
    path = campaign / "diagnostic_evidence/review.json"
    path.parent.mkdir()
    return {"root": root, "campaign": campaign, "versions": versions, "review": review, "path": path,
            "source": latest["source"], "session": session,
            "target": {"source_path": str(latest["source"]), "source_sha256": digest(latest["source"])}}


def test_static_second_call_binds_registration_and_own_error(static_material):
    body, receipt = run(static_material)
    assert body["kind"] == "external_static_failure_review"
    binding = receipt["static_source_binding"]
    assert binding["revision_id"] == static_material["versions"][1]["revision_id"]
    assert binding["generation"].endswith("generation/call_001")
    assert binding["registered_policy_attempts_for_revision"] == 0
    assert len(binding["references"]) == 9
    assert {row["kind"] for row in binding["references"]} >= {
        "static_protocol", "static_registration", "static_provenance", "static_generation_contract"}
    assert "independently checked" in receipt["registration_scope"]


def test_legacy_static_call_zero_format_is_still_accepted(static_material):
    old = static_material["versions"][0]
    review = static_material["review"]
    review["revision_id"] = old["revision_id"]
    review["source"] = {"path": str(old["source"]), "sha256": digest(old["source"])}
    old_ref = {"path": str(old["generation"] / "static_error.json"),
               "sha256": digest(old["generation"] / "static_error.json")}
    review["public_feedback"] = old_ref
    review["result"] = dict(old_ref)
    static_material["target"] = {"source_path": str(old["source"]), "source_sha256": digest(old["source"])}
    body, receipt = run(static_material)
    assert body["review"] == review
    assert receipt["static_source_binding"]["generation"].endswith("call_000")
    assert len(receipt["static_source_binding"]["references"]) == 7


@pytest.mark.parametrize("field", ["public_feedback", "result"])
def test_static_error_cannot_point_to_other_round_even_with_valid_file_hash(static_material, field):
    wrong = static_material["versions"][0]["generation"] / "static_error.json"
    static_material["review"][field] = {"path": str(wrong), "sha256": digest(wrong)}
    with pytest.raises(ValueError, match="allowed program/train artifact"):
        run(static_material)


@pytest.mark.parametrize("artifact", ["registration", "protocol", "source", "provenance", "revision_proposal",
    "generation_proposal", "revision_error", "generation_error", "revision_receipt", "generation_receipt"])
def test_static_source_chain_tampering_is_rejected(static_material, artifact):
    current = static_material["versions"][1]
    directory, generation = current["directory"], current["generation"]
    paths = {"registration": static_material["campaign"] / "learning/revisions" / (current["revision_id"] + ".json"),
             "protocol": static_material["campaign"] / "learning/protocol.json", "source": current["source"],
             "provenance": directory / "provenance.json", "revision_proposal": directory / "proposal.json",
             "generation_proposal": generation / "proposal.json", "revision_error": directory / "static_error.json",
             "generation_error": generation / "static_error.json", "revision_receipt": directory / "retention_contract_receipt.json",
             "generation_receipt": generation / "retention_contract_receipt.json"}
    path = paths[artifact]
    if artifact == "source":
        path.write_text("tampered\n")
        static_material["review"]["source"]["sha256"] = digest(path)
        static_material["target"]["source_sha256"] = digest(path)
    else:
        data = json.loads(path.read_text())
        if artifact == "registration":
            data["hypothesis"]["hypothesis"] = "tampered"
        elif artifact == "protocol":
            data["protocol"]["task"] = "tampered"
        elif artifact == "provenance":
            data["generation"] = str(static_material["versions"][0]["generation"])
        elif artifact.endswith("proposal"):
            data["hypothesis"] = "tampered"
        elif artifact.endswith("error"):
            data["error"] = "tampered"
        else:
            data["source_sha256"] = "sha256:" + "0" * 64
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        run(static_material)


@pytest.mark.parametrize("physical", ["artifact", "registration", "selection_directory"])
def test_static_review_rejects_any_registered_or_started_policy_attempt(static_material, physical):
    current = static_material["versions"][1]
    if physical == "registration":
        static_material["session"].record_episode(current["revision_id"], 101, success=False)
    elif physical == "artifact":
        path = current["directory"] / "train/seed_101/request.json"
        path.parent.mkdir(parents=True)
        path.write_text('{}')
    else:
        (current["directory"] / "selection").mkdir()
    with pytest.raises(ValueError, match="physical attempt|physical episode"):
        run(static_material)


def test_static_source_mismatch_skips_only_after_registered_provenance_is_checked(static_material):
    static_material["target"]["source_sha256"] = "sha256:" + "9" * 64
    body, receipt = run(static_material, policy="matching_source_only")
    assert body is None and receipt["status"] == "skipped_source_mismatch"
    assert receipt["static_source_binding"]["generation"].endswith("call_001")
    current = static_material["versions"][1]
    path = current["directory"] / "provenance.json"
    data = json.loads(path.read_text())
    data["generation"] = str(current["directory"] / "host/call_001")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="generation provenance"):
        run(static_material, policy="matching_source_only")


def test_static_provenance_outside_campaign_is_rejected_before_error_open(static_material, monkeypatch):
    current = static_material["versions"][1]
    forbidden = static_material["root"] / "host/generation/call_001"
    path = current["directory"] / "provenance.json"
    value = json.loads(path.read_text())
    value["generation"] = str(forbidden)
    path.write_text(json.dumps(value))
    original = Path.read_bytes
    def guarded(candidate):
        assert not candidate.is_relative_to(forbidden)
        return original(candidate)
    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(ValueError, match="generation provenance"):
        run(static_material)


def test_generic_source_review_cannot_bypass_document_hash_or_public_pointer(material):
    material["review"]["schema"] = SOURCE_SCHEMA
    run(material)
    with pytest.raises(ValueError, match="document hash mismatch"):
        load_public_review(material["path"], "0" * 64, project_root=material["root"],
                           campaign_roots=[material["campaign"]], repair_targets=[material["target"]])
    material["review"]["public_returns"][0]["value"] = [999, -.02, 0]
    with pytest.raises(ValueError, match="quoted value mismatch"):
        run(material)


def test_matching_source_policy_applies_current_review_and_skips_only_changed_source(material):
    body, receipt = run(material, policy="matching_source_only")
    assert body is not None and receipt["status"] == "applied" and receipt["injected"] is True
    material["target"]["source_sha256"] = "sha256:" + "1" * 64
    body, receipt = run(material, policy="matching_source_only")
    assert body is None and receipt["status"] == "skipped_source_mismatch"
    assert receipt["injected"] is False and receipt["current_repair_match"] is None
    assert receipt["review_source"]["source_sha256"] == digest(material["source"])
    assert receipt["current_repair_sources"][0]["source_sha256"] == "sha256:" + "1" * 64
    assert len(receipt["references"]) == 4 and len(receipt["verified_public_returns"]) == 2
    assert "REVIEWER_INFERENCE_NOT_VERIFIED" not in json.dumps(receipt)


@pytest.mark.parametrize("corruption", ["source", "public_feedback", "result", "image", "quote", "verdict", "schema"])
def test_mismatched_source_cannot_hide_review_corruption(material, corruption):
    material["target"]["source_sha256"] = "sha256:" + "1" * 64
    if corruption in {"source", "public_feedback", "result", "image"}:
        material[corruption].write_bytes(material[corruption].read_bytes() + b"tampered")
    elif corruption == "quote":
        material["review"]["public_returns"][0]["value"] = [9, 9, 9]
    elif corruption == "verdict":
        material["review"]["result"]["execution_complete"] = False
    else:
        material["review"]["unknown"] = True
    with pytest.raises(ValueError, match="hash mismatch|quoted value mismatch|result value mismatch|schema"):
        run(material, policy="matching_source_only")


def test_matching_source_policy_still_requires_document_hash_and_valid_current_targets(material):
    run(material)
    with pytest.raises(ValueError, match="document hash mismatch"):
        load_public_review(material["path"], "0" * 64, project_root=material["root"],
                           campaign_roots=[material["campaign"]], repair_targets=[], policy="matching_source_only")
    with pytest.raises(ValueError, match="requires validated current repair targets"):
        load_public_review(material["path"], digest(material["path"]), project_root=material["root"],
                           campaign_roots=[material["campaign"]], repair_targets=[], policy="matching_source_only")
    with pytest.raises(ValueError, match="policy must be"):
        run(material, policy="ignore_errors")
