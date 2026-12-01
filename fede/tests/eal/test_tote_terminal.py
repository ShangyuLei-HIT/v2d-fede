from __future__ import annotations

import copy
import math

import pytest

from fede.eal.tasks import evaluate_tote_exchange, get_task_spec
from fede.eal.tasks.tote_terminal import ToteTerminal
from test_tote_exchange import fixture, state


def inputs(entity="loaded_tote"):
    camera = {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1],
              "width": 640, "height": 480, "fx": 500, "fy": 500, "cx": 320, "cy": 240}
    label = {"entity_id": entity, "surface_prim_path": "/World/Label",
             "normal_world": [0, 0, -1],
             "corners_world": [[-0.05, -0.05, 1], [0.05, -0.05, 1],
                               [0.05, 0.05, 1], [-0.05, 0.05, 1]]}
    hits = [{"prim_path": "/World/Label", "distance_m": math.dist(point, [0, 0, 0])}
            for point in [[0, 0, 1], *label["corners_world"]]]
    return {"transaction_id": "transaction", "entity_id": entity, "camera": camera,
            "label": label, "first_hits": hits, "sim_time": 1, "observation_ref": "observations.jsonl#sample_10"}


def test_scanning_all_three_labels_then_confirming_produces_compatible_receipts():
    terminal = ToteTerminal(get_task_spec())
    for entity in ("target_slot", "loaded_tote", "spare_tote_01"):
        assert terminal.read_label(**inputs(entity))["accepted"]
    scan = terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=1.1)
    assert scan["accepted"]
    assert len(scan["read_evidence_refs"]) == 3
    confirm = terminal.confirm(transaction_id="transaction", new_bin_id="spare_tote_01",
                               scan_receipt_id=scan["receipt_id"], sim_time=1.2)
    assert confirm["accepted"] and confirm["source"] == "terminal"
    assert terminal.evidence[0]["image_decoding_verified"] is False
    assert "measurement" not in terminal.read_label(**{**inputs(), "sim_time": 1.3})
    scan["accepted"] = False
    assert terminal.receipt_snapshot()[0]["accepted"]  # Caller cannot change terminal history.


@pytest.mark.parametrize("fault,reason", [
    ("occlusion", "occluded"), ("facing", "label_facing_away"),
    ("range", "outside_range"), ("fov", "outside_camera"),
    ("pixels", "insufficient_pixel_size"), ("wrong_id", "identity_mismatch"),
    ("ray_distance", "ray_distance_mismatch"), ("behind", "behind_camera"),
])
def test_geometry_rejections_cannot_be_overridden_by_a_success_boolean(fault, reason):
    terminal = ToteTerminal(get_task_spec())
    data = inputs()
    data["label"]["accepted"] = True
    if fault == "occlusion":
        data["first_hits"][2]["prim_path"] = "/World/Obstruction"
    elif fault == "facing":
        data["label"]["normal_world"] = [0, 0, 1]
    elif fault == "range":
        data["camera"]["max_range_m"] = 0.5
    elif fault == "fov":
        data["camera"]["cx"] = -100
    elif fault == "pixels":
        data["camera"]["fx"] = 10
    elif fault == "wrong_id":
        data["label"]["entity_id"] = "other_tote"
    elif fault == "ray_distance":
        data["first_hits"][0]["distance_m"] = 0.2
    elif fault == "behind":
        data["camera"]["quaternion_xyzw"] = [0, 1, 0, 0]
    result = terminal.read_label(**data)
    assert not result["accepted"] and reason in result["reasons"]
    assert not terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=1)["accepted"]


def test_missing_ray_evidence_and_nonfinite_state_are_rejected():
    for change in ("missing", "nan"):
        terminal = ToteTerminal(get_task_spec())
        data = inputs()
        if change == "missing":
            data["first_hits"].pop()
        else:
            data["camera"]["position"][0] = math.nan
        with pytest.raises(ValueError):
            terminal.read_label(**data)


def test_reads_are_transaction_scoped_and_expire():
    terminal = ToteTerminal(get_task_spec(), max_read_age_seconds=1)
    for entity in ("target_slot", "loaded_tote", "spare_tote_01"):
        terminal.read_label(**inputs(entity))
    assert not terminal.scan_exchange(transaction_id="other", new_bin_id="spare_tote_01", sim_time=1.1)["accepted"]
    assert not terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=2.1)["accepted"]


def test_failed_rescan_invalidates_old_read():
    terminal = ToteTerminal(get_task_spec())
    for entity in ("target_slot", "loaded_tote", "spare_tote_01"):
        terminal.read_label(**inputs(entity))
    blocked = inputs("spare_tote_01")
    blocked["first_hits"][0]["prim_path"] = "/World/Blocker"
    terminal.read_label(**blocked)
    scan = terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=1.1)
    assert not scan["accepted"]


def test_registration_cannot_use_unknown_or_foreign_scan():
    terminal = ToteTerminal(get_task_spec())
    for entity in ("target_slot", "loaded_tote", "spare_tote_01"):
        terminal.read_label(**inputs(entity))
    scan = terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=1.1)
    for tid, new, ref in (("other", "spare_tote_01", scan["receipt_id"]),
                          ("transaction", "spare_tote_02", scan["receipt_id"]),
                          ("transaction", "spare_tote_01", "unknown")):
        assert not terminal.confirm(transaction_id=tid, new_bin_id=new, scan_receipt_id=ref, sim_time=1.2)["accepted"]


def test_terminal_clock_cannot_be_backdated():
    terminal = ToteTerminal(get_task_spec())
    terminal.read_label(**inputs())
    with pytest.raises(ValueError):
        terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=0.5)


def test_registration_is_idempotent_and_transaction_identity_is_immutable():
    terminal = ToteTerminal(get_task_spec())
    for entity in ("target_slot", "loaded_tote", "spare_tote_01", "spare_tote_02"):
        terminal.read_label(**inputs(entity))
    scan = terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=1.1)
    confirm_args = dict(transaction_id="transaction", new_bin_id="spare_tote_01",
                        scan_receipt_id=scan["receipt_id"], sim_time=1.2)
    first = terminal.confirm(**confirm_args)
    repeated = terminal.confirm(**confirm_args)
    assert repeated["accepted"] and repeated["idempotent"]
    assert repeated["registration_id"] == first["registration_id"]
    assert len(terminal.registration_snapshot()) == 1
    other = terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_02", sim_time=1.3)
    conflict = terminal.confirm(transaction_id="transaction", new_bin_id="spare_tote_02",
                                scan_receipt_id=other["receipt_id"], sim_time=1.4)
    assert not conflict["accepted"]
    assert "registered_transaction_identity_conflict" in conflict["reasons"]
    assert len(terminal.registration_snapshot()) == 1


def test_native_geometry_terminal_receipts_feed_the_same_eal_judge_contract():
    spec, samples = fixture()
    terminal = ToteTerminal(spec)
    for entity in ("target_slot", "loaded_tote", "spare_tote_01"):
        terminal.read_label(**{**inputs(entity), "sim_time": 1.4})
    scan = terminal.scan_exchange(transaction_id="transaction", new_bin_id="spare_tote_01", sim_time=1.4)
    confirm = terminal.confirm(transaction_id="transaction", new_bin_id="spare_tote_01",
                               scan_receipt_id=scan["receipt_id"], sim_time=1.5)
    for row in samples[14:]:
        state(row)["terminal_receipts"] = [copy.deepcopy(scan)]
        if row["sim_time"] >= 1.5:
            state(row)["terminal_receipts"].append(copy.deepcopy(confirm))
    result = evaluate_tote_exchange(samples, spec)
    assert result["task_success"] and result["conditions"]["exchange_registered"]
