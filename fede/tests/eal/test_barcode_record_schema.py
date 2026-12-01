"""Scanner and replay producers must seal through the canonical schema gate."""

import copy
import json
import math

import pytest

from fede.eal.recorder import BundleRecorder, read_finalized
from fede.eal.replay import ReplayReport as RuntimeReplayReport
from fede.eal.schema import (
    BarcodeReadRecord,
    ReplayReport,
    SchemaError,
    contract_for,
    validate_document,
)
from fede.eal.tasks import ToteTerminal, get_task_spec


def _terminal_evidence():
    terminal = ToteTerminal(get_task_spec())
    camera = {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1],
              "width": 640, "height": 480, "fx": 500, "fy": 500, "cx": 320, "cy": 240}
    corners = [[-.05, -.05, 1], [.05, -.05, 1], [.05, .05, 1], [-.05, .05, 1]]
    label = {"entity_id": "loaded_tote", "surface_prim_path": "/World/Label",
             "normal_world": [0, 0, -1], "corners_world": corners, "barcode_value": "LOADED-001"}
    hits = [{"prim_path": "/World/Label", "distance_m": math.dist(point, [0, 0, 0])}
            for point in [[0, 0, 1], *corners]]
    args = {"transaction_id": "exchange_1", "entity_id": "loaded_tote", "camera": camera,
            "label": label, "first_hits": hits, "sim_time": 1.,
            "observation_ref": "observations.jsonl#sample_1"}
    assert terminal.read_label(**args)["accepted"]
    hits[0] = {"prim_path": "", "distance_m": 0.}  # A genuine failed native-ray read shape.
    assert not terminal.read_label(**{**args, "sim_time": 1.1})["accepted"]
    return terminal.evidence


def test_actual_terminal_evidence_seals_without_losing_measurements(tmp_path):
    rows = _terminal_evidence()
    recorder = BundleRecorder(tmp_path, "scanner")
    for row in rows:
        contract = contract_for(row)
        assert isinstance(contract, BarcodeReadRecord)
        assert contract.to_dict() == validate_document(row)
        recorder.append_jsonl("terminal_reads.jsonl", row)
    marker = recorder.seal()
    assert read_finalized(recorder.final_path)["manifest_sha256"] == marker["manifest_sha256"]
    archived = [json.loads(line) for line in (recorder.final_path / "terminal_reads.jsonl").read_text().splitlines()]
    assert archived == [validate_document(row) for row in rows]
    assert archived[0]["measurement"]["label"]["barcode_value"] == "LOADED-001"
    assert len(archived[0]["measurement"]["first_hits"]) == 5
    assert archived[1]["measurement"]["first_hits"][0] == {"prim_path": "", "distance_m": 0.}


@pytest.mark.parametrize("fault", [
    "unknown_schema", "unknown_field", "missing_measurement", "missing_camera", "unknown_measurement",
    "bad_accepted_type", "nan_measurement", "missing_ray", "bad_corner", "image_claim", "empty_id",
    "acceptance_contradiction", "escaped_observation", "unknown_reason", "negative_time", "zero_focal",
])
def test_invalid_scanner_evidence_is_rejected_before_append(tmp_path, fault):
    row = copy.deepcopy(_terminal_evidence()[0])
    if fault == "unknown_schema":
        row["schema"] = "fede.eal.barcode_read.v2"
    elif fault == "unknown_field":
        row["force_success"] = True
    elif fault == "missing_measurement":
        del row["measurement"]
    elif fault == "missing_camera":
        del row["measurement"]["camera"]
    elif fault == "unknown_measurement":
        row["measurement"]["unsupported"] = 1
    elif fault == "bad_accepted_type":
        row["accepted"] = "true"
    elif fault == "nan_measurement":
        row["measurement"]["range_m"] = math.nan
    elif fault == "missing_ray":
        row["measurement"]["first_hits"].pop()
    elif fault == "bad_corner":
        row["measurement"]["label"]["corners_world"][0].pop()
    elif fault == "image_claim":
        row["image_decoding_verified"] = True
    elif fault == "empty_id":
        row["transaction_id"] = ""
    elif fault == "acceptance_contradiction":
        row["reasons"] = ["occluded"]
    elif fault == "escaped_observation":
        row["observation_ref"] = "../observations.jsonl#sample_1"
    elif fault == "unknown_reason":
        row.update(accepted=False, reasons=["made_up"])
    elif fault == "negative_time":
        row["sim_time"] = -1
    elif fault == "zero_focal":
        row["measurement"]["camera"]["fx"] = 0
    recorder = BundleRecorder(tmp_path, "invalid")
    with pytest.raises(SchemaError):
        recorder.append_jsonl("terminal_reads.jsonl", row)
    assert not (recorder.path / "terminal_reads.jsonl").exists()


@pytest.mark.parametrize("backend", [None, "fake", "isaac"])
def test_current_replay_report_all_fields_and_nullable_backends_seal(tmp_path, backend):
    runtime = RuntimeReplayReport("source", "sha256:stream", "sha256:actions", "sha256:blob",
                                  source_backend=backend, replay_backend=backend)
    document = runtime.to_dict()
    assert validate_document(document) == document
    contract = contract_for(document)
    assert isinstance(contract, ReplayReport)
    for key, value in document.items():
        assert contract.to_dict()[key] == value
    recorder = BundleRecorder(tmp_path, "replay")
    recorder.write_json("replay.json", document)
    recorder.seal()
    assert read_finalized(recorder.final_path)


@pytest.mark.parametrize("field", ["source_backend", "replay_backend"])
def test_replay_backend_identity_is_string_or_null(field):
    document = RuntimeReplayReport("source", "stream", "actions", "blob").to_dict()
    document[field] = {"name": "fake"}
    with pytest.raises(SchemaError):
        validate_document(document)
