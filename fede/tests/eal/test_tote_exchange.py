from __future__ import annotations

import copy
import math

import pytest

from fede.eal.tasks import TOTE_VARIANTS, evaluate_tote_exchange, get_task_spec, list_tasks, validate_scene_binding


def fixture():
    spec = get_task_spec()
    spec["regions"] = {
        "target_slot": {"center_xyz": [0, 0, 1], "half_extents_xyz": [0.03, 0.03, 0.02]},
        "old_tote_destination": {"center_xyz": [1, 0, 1], "half_extents_xyz": [0.1, 0.1, 0.02]},
    }
    spec["bin_geometry"] = {name: {"interior_half_extents": [0.3, 0.2, 0.2]}
                            for name in ["loaded_tote", *spec["goal"]["spare_bin_ids"]]}
    spec["product_geometry"] = {name: {"half_extents": [0.04, 0.04, 0.04]}
                                for name in spec["goal"]["product_ids"]}

    def tote(position, support, held=False):
        return {"position": position, "quaternion_xyzw": [0, 0, 0, 1],
                "linear_velocity": [0, 0, 0], "angular_velocity": [0, 0, 0],
                "support_id": support, "held_by": ["left_gripper", "right_gripper"] if held else []}

    samples = []
    for tick in range(17):
        old = tote([0, 0, 1], "target_slot") if tick == 0 else (
            tote([0.2, 0, 1.1], None, True) if tick == 1 else tote([1, 0, 1], "old_tote_destination"))
        spare = tote([2, 0, 1], "spare_stack") if tick < 2 else (
            tote([1.4, 0, 1.1], None, True) if tick == 2 else tote([0, 0, 1], "target_slot"))
        bins = {"loaded_tote": old, "spare_tote_01": spare,
                "spare_tote_02": tote([3, 0, 1], "spare_stack"),
                "spare_tote_03": tote([4, 0, 1], "spare_stack")}
        products = {f"product_{i + 1:02d}": {
            "position": [old["position"][0] + (-0.1 if i < 2 else 0.1),
                         -0.08 if i % 2 else 0.08, old["position"][2]],
            "quaternion_xyzw": [0, 0, 0, 1], "damaged": False, "recoverable": True,
        } for i in range(4)}
        receipts = []
        if tick >= 14:
            receipts.append(receipt("scan", "scan_1", 1.4))
        if tick >= 15:
            receipts.append(receipt("confirm", "confirm_1", 1.5))
        samples.append({
            "sample_id": f"sample_{tick}", "attempt_id": "attempt", "branch_epoch": 0,
            "local_tick": tick, "physics_tick": tick * 24, "sim_time": tick / 10,
            "source_fidelity": "full", "availability": {"world_fact": True},
            "robot_observable": {"proprio": {}},
            "world_fact": {"physics_valid": True, "robot_fallen": False, "tote_exchange": {
                "schema": "fede.eal.tote_exchange.world.v1", "bins": bins,
                "products": products, "terminal_receipts": receipts,
            }},
        })
    return spec, samples


def receipt(kind, rid, time):
    return {"receipt_id": rid, "type": kind, "sim_time": time,
            "source": "scanner" if kind == "scan" else "terminal", "accepted": True,
            "terminal_id": "terminal", "slot_id": "target_slot", "old_bin_id": "loaded_tote",
            "new_bin_id": "spare_tote_01", "transaction_id": "exchange_1",
            "evidence_ref": "terminal.jsonl#" + rid,
            **({"scan_receipt_id": "scan_1"} if kind == "confirm" else {})}


def state(row):
    return row["world_fact"]["tote_exchange"]


def test_registry_has_four_independent_pending_variants():
    specs = list_tasks()
    assert len(specs) == 4
    assert {s["variant"] for s in specs} == set(TOTE_VARIANTS)
    assert all(s["acceptance_status"] == "native_validation_pending" for s in specs)
    specs[0]["goal"]["product_ids"].clear()
    assert get_task_spec()["goal"]["product_ids"]
    with pytest.raises(ValueError):
        get_task_spec("unknown")


def test_scene_task_binding_checks_real_authored_geometry_without_claiming_native_execution():
    spec, samples = fixture()
    initial = state(samples[0])
    manifest = {"variant": "base", "task_spec": spec,
                **{key: copy.deepcopy(spec[key]) for key in ("regions", "bin_geometry", "product_geometry")}}
    for category in ("bins", "products"):
        manifest[category] = [{"id": name, "position_xyz": data["position"],
                               "rotation_xyzw": data["quaternion_xyzw"]}
                              for name, data in initial[category].items()]
    result = validate_scene_binding(manifest)
    assert result["valid"] and not result["native_execution_verified"]
    manifest["products"][0]["position_xyz"][2] = 0
    assert not validate_scene_binding(manifest)["valid"]


def test_scene_binding_rejects_missing_or_unbound_manifest():
    assert not validate_scene_binding({"variant": "base"})["valid"]
    assert not validate_scene_binding({"variant": "base", "task_spec": None})["valid"]


def test_complete_exchange_passes_all_four_conditions_without_claiming_native_validation():
    spec, samples = fixture()
    original = copy.deepcopy(samples)
    result = evaluate_tote_exchange(samples, spec)
    assert result["task_success"] and result["clean_success"]
    assert all(result["conditions"].values())
    assert result["native_execution_verified"] is False
    assert samples == original  # No world facts copied into the policy observation.
    assert result == evaluate_tote_exchange(samples, spec)
    assert all(e["observability"] == "privileged" for e in result["events"])


def test_two_spilled_products_can_be_recovered_and_complete_exchange():
    spec, samples = fixture()
    for row in samples[2:5]:
        for name in ("product_01", "product_02"):
            state(row)["products"][name]["position"][2] = 0.04
    result = evaluate_tote_exchange(samples, spec)
    assert result["task_success"] and result["recovered_success"]
    assert not result["clean_success"]
    kinds = [event["kind"] for event in result["events"]]
    assert kinds.count("drop") == kinds.count("product_recovered") == 2
    assert not any(e["level"] == "terminal" for e in result["events"])


def test_unrecovered_product_is_recoverable_and_cannot_be_hidden_by_container_label():
    spec, samples = fixture()
    for row in samples[2:]:
        product = state(row)["products"]["product_01"]
        product["position"][2] = 0.04
        product["container_id"] = "loaded_tote"
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"] and result["recoverable"]
    assert result["unrecovered_product_ids"] == ["product_01"]


def test_containment_checks_whole_product_not_just_its_center():
    spec, samples = fixture()
    for row in samples[2:]:
        state(row)["products"]["product_01"]["position"][0] = 1.29
    result = evaluate_tote_exchange(samples, spec)
    assert not result["conditions"]["loaded_tote_delivered_products_conserved"]


@pytest.mark.parametrize("fault", ["wrong_old_destination", "empty_not_carried", "old_not_carried",
                                    "replacement_moving", "replacement_wrong_yaw", "replacement_tilted",
                                    "replacement_wrong_support", "replacement_still_held"])
def test_physical_gate_cannot_be_bypassed_by_successful_terminal_receipts(fault):
    spec, samples = fixture()
    if fault == "old_not_carried":
        state(samples[1])["bins"]["loaded_tote"]["held_by"] = []
    if fault == "empty_not_carried":
        state(samples[2])["bins"]["spare_tote_01"]["held_by"] = []
    for row in samples[3:]:
        spare = state(row)["bins"]["spare_tote_01"]
        if fault == "wrong_old_destination":
            state(row)["bins"]["loaded_tote"]["support_id"] = "wrong_destination"
        elif fault == "replacement_moving":
            spare["linear_velocity"][0] = 0.03
        elif fault == "replacement_wrong_yaw":
            spare["quaternion_xyzw"] = [0, 0, math.sin(0.2), math.cos(0.2)]
        elif fault == "replacement_tilted":
            spare["quaternion_xyzw"] = [math.sin(0.2), 0, 0, math.cos(0.2)]
        elif fault == "replacement_wrong_support":
            spare["support_id"] = "wrong_slot"
        elif fault == "replacement_still_held":
            spare["held_by"] = ["left_gripper"]
    assert not evaluate_tote_exchange(samples, spec)["task_success"]


def test_replacement_must_originate_in_designated_spare_stack():
    spec, samples = fixture()
    state(samples[0])["bins"]["spare_tote_01"]["support_id"] = "elsewhere"
    result = evaluate_tote_exchange(samples, spec)
    assert result["status"] == "infrastructure_incomplete"


@pytest.mark.parametrize("field", ["slot_id", "old_bin_id", "new_bin_id", "transaction_id",
                                    "scan_receipt_id", "source", "evidence_ref"])
def test_confirm_receipt_identity_and_scan_link_are_checked(field):
    spec, samples = fixture()
    for row in samples[15:]:
        state(row)["terminal_receipts"][1][field] = "wrong" if field != "evidence_ref" else ""
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"]
    assert result["recoverable"]


def test_early_confirmation_is_rejected_but_later_confirmation_can_recover():
    spec, samples = fixture()
    for row in samples[3:]:
        state(row)["terminal_receipts"] = [receipt("scan", "scan_1", 0.3), receipt("confirm", "early", 0.3)]
    before = evaluate_tote_exchange(samples, spec)
    assert not before["task_success"]
    for row in samples[15:]:
        state(row)["terminal_receipts"].append(receipt("confirm", "later", 1.5))
    after = evaluate_tote_exchange(samples, spec)
    assert after["task_success"]
    assert after["recovered_success"] and not after["clean_success"]
    assert any(e["kind"] == "wrong_sequence" for e in after["events"])


def test_accepted_scan_without_confirmation_does_not_complete_record():
    spec, samples = fixture()
    for row in samples:
        state(row)["terminal_receipts"] = state(row)["terminal_receipts"][:1]
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"]
    assert not result["conditions"]["exchange_registered"]


@pytest.mark.parametrize("fault", ["missing_product", "nonfinite_pose", "sampling_gap", "wrong_attempt",
                                    "wrong_epoch", "reversed_time", "missing_world_availability",
                                    "physics_invalid", "future_receipt", "mutated_receipt", "removed_receipt",
                                    "duplicate_sample", "invalid_quaternion"])
def test_missing_or_corrupt_evidence_never_becomes_a_success(fault):
    spec, samples = fixture()
    if fault == "missing_product":
        del state(samples[-1])["products"]["product_01"]
    elif fault == "nonfinite_pose":
        state(samples[-1])["bins"]["loaded_tote"]["position"][0] = math.nan
    elif fault == "sampling_gap":
        del samples[7]
    elif fault == "wrong_attempt":
        samples[-1]["attempt_id"] = "foreign"
    elif fault == "wrong_epoch":
        samples[-1]["branch_epoch"] = 1
    elif fault == "reversed_time":
        samples[-1]["sim_time"] = 0.5
    elif fault == "missing_world_availability":
        samples[-1]["availability"].clear()
    elif fault == "physics_invalid":
        samples[-1]["world_fact"]["physics_valid"] = False
    elif fault == "future_receipt":
        for row in samples[14:]:
            state(row)["terminal_receipts"][0]["sim_time"] = 2
    elif fault == "mutated_receipt":
        state(samples[-1])["terminal_receipts"][0]["accepted"] = False
    elif fault == "removed_receipt":
        state(samples[-1])["terminal_receipts"].pop(0)
    elif fault == "duplicate_sample":
        samples[-1]["sample_id"] = samples[-2]["sample_id"]
    elif fault == "invalid_quaternion":
        state(samples[-1])["bins"]["loaded_tote"]["quaternion_xyzw"] = [0, 0, 0, 0]
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"]
    assert result["status"] == "infrastructure_incomplete"
    assert result["evidence_errors"]


@pytest.mark.parametrize("fault", ["fallen", "damaged", "unreachable"])
def test_real_irrecoverable_failures_count_as_policy_failure(fault):
    spec, samples = fixture()
    for row in samples[5:]:
        if fault == "fallen":
            row["world_fact"]["robot_fallen"] = True
        else:
            state(row)["products"]["product_01"]["damaged" if fault == "damaged" else "recoverable"] = fault == "damaged"
    result = evaluate_tote_exchange(samples, spec)
    assert result["status"] == "failed"
    assert result["termination_recommended"] and not result["recoverable"]


def test_final_pose_only_and_unbound_scene_cannot_be_accepted():
    spec, samples = fixture()
    assert not evaluate_tote_exchange(samples[-1:], spec)["task_success"]
    assert not evaluate_tote_exchange(samples, get_task_spec())["task_success"]
    assert evaluate_tote_exchange([], spec)["status"] == "infrastructure_incomplete"


def test_post_confirmation_disturbance_revokes_record_and_requires_new_confirm():
    spec, samples = fixture()
    state(samples[-1])["bins"]["spare_tote_01"]["linear_velocity"] = [0.1, 0, 0]
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"]
    assert not result["conditions"]["exchange_registered"]


def test_products_need_settling_evidence_after_recovery_before_registration():
    spec, samples = fixture()
    for row in samples[2:14]:
        state(row)["products"]["product_01"]["position"][2] = 0.04
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"]
    assert not result["conditions"]["loaded_tote_delivered_products_conserved"]


def test_incomplete_evidence_events_keep_unique_ids_when_multiple_samples_are_missing():
    spec, samples = fixture()
    del samples[6:10]
    result = evaluate_tote_exchange(samples, spec)
    ids = [event["event_id"] for event in result["events"]]
    assert len(ids) == len(set(ids))
