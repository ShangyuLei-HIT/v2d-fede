"""Adversarial accounting tests; generated measurements are not native evidence."""
from __future__ import annotations

import copy
import math

import pytest

from fede.eal.scenes.contracts import validate_scene_spec
from fede.eal.scenes.tote import sample_scene
from fede.eal.scenes.tote_full_shelf import prepare_full_shelf_spec, full_shelf_binding_report
from fede.eal.tasks.tote_exchange import evaluate_tote_exchange, validate_scene_binding
from fede.eal.tasks.tote_terminal import ToteTerminal


def full_fixture():
    scene = prepare_full_shelf_spec(sample_scene(seed=20261025, profile="randomized", split="test"))
    native = scene["task_binding"]["native_manifest"]
    spec = native["task_spec"]
    lookup = {b["id"]: b for b in native["bins"]}
    samples = []
    for tick in range(18):
        bins = {}
        for target in spec["goal"]["targets"]:
            old, spare = target["old_bin_id"], target["spare_bin_ids"][0]
            for identity, position, support, carried in (
                (old, lookup[old]["position_xyz"] if tick == 0 else (
                    [lookup[old]["position_xyz"][0], -.5, 1.5] if tick == 1 else
                    spec["regions"][target["destination_id"]]["center_xyz"]),
                 target["slot_id"] if tick == 0 else (None if tick == 1 else target["destination_id"]), tick == 1),
                (spare, lookup[spare]["position_xyz"] if tick < 2 else (
                    [lookup[spare]["position_xyz"][0], -.5, 1.5] if tick == 2 else
                    spec["regions"][target["slot_id"]]["center_xyz"]),
                 target["reserve_id"] if tick < 2 else (None if tick == 2 else target["slot_id"]), tick == 2),
            ):
                yaw = spec["regions"][target["slot_id"]].get("yaw_rad", 0) if identity == spare and tick >= 3 else 0
                bins[identity] = {"position": list(position),
                    "quaternion_xyzw": lookup[identity]["rotation_xyzw"][:] if tick == 0 else [0, 0, math.sin(yaw / 2), math.cos(yaw / 2)],
                    "linear_velocity": [0, 0, 0], "angular_velocity": [0, 0, 0],
                    "support_id": support, "held_by": ["left", "right"] if carried else []}
        products = {}
        for item in native["products"]:
            owner = item["belongs_to"]
            local = item["position_local_xyz"]
            yaw = math.atan2(2 * bins[owner]["quaternion_xyzw"][3] * bins[owner]["quaternion_xyzw"][2],
                             1 - 2 * bins[owner]["quaternion_xyzw"][2] ** 2)
            products[item["id"]] = {"position": [bins[owner]["position"][0] + math.cos(yaw) * local[0] - math.sin(yaw) * local[1],
                bins[owner]["position"][1] + math.sin(yaw) * local[0] + math.cos(yaw) * local[1],
                bins[owner]["position"][2] + local[2]], "quaternion_xyzw": bins[owner]["quaternion_xyzw"][:],
                "damaged": False, "recoverable": True}
        receipts = []
        for index, target in enumerate(spec["goal"]["targets"]):
            common = {"terminal_id": "terminal", "slot_id": target["slot_id"],
                      "old_bin_id": target["old_bin_id"], "new_bin_id": target["spare_bin_ids"][0],
                      "transaction_id": f"transaction_{index}", "accepted": True}
            if tick >= 14:
                receipts.append({**common, "receipt_id": f"scan_{index}", "type": "scan", "source": "scanner",
                                 "sim_time": 1.4, "evidence_ref": f"terminal.jsonl#scan_{index}"})
            if tick >= 15:
                receipts.append({**common, "receipt_id": f"confirm_{index}", "type": "confirm", "source": "terminal",
                    "sim_time": 1.5, "evidence_ref": f"terminal.jsonl#confirm_{index}", "scan_receipt_id": f"scan_{index}"})
        samples.append({"sample_id": f"sample_{tick}", "attempt_id": "attempt", "branch_epoch": 0,
            "local_tick": tick, "sim_time": tick / 10, "source_fidelity": "full",
            "availability": {"world_fact": True}, "world_fact": {"physics_valid": True,
                "robot_fallen": False, "tote_exchange": {"schema": "fede.eal.tote_exchange.world.v1",
                    "bins": bins, "products": products, "terminal_receipts": receipts}}})
    return scene, native, spec, samples


def test_full_shelf_has_complete_immutable_inventory_capacity_and_preserves_upper_heights():
    original = sample_scene(seed=42)
    frozen = copy.deepcopy(original)
    scene = prepare_full_shelf_spec(original)
    assert original == frozen
    validate_scene_spec(scene)
    native = scene["task_binding"]["native_manifest"]
    report = full_shelf_binding_report(native)
    assert report["valid"] and report["target_count"] == report["spare_count"] == report["destination_capacity"] == 8
    assert report["old_tote_delivery_capacity"] == 8
    assert report["source_reserve_tote_count"] == 3
    assert report["replacement_tote_count"] == 8
    assert report["replacement_tote_count"] - report["source_reserve_tote_count"] == 5
    assert not report["native_execution_verified"] and not report["reachability_verified"]
    assert native["inventory_layout"]["shelf_slots"] == original["task_binding"]["native_manifest"]["inventory_layout"]["shelf_slots"]
    assert validate_scene_binding(native)["valid"]


def test_dispatch_rows_command_opposite_physical_tote_and_label_frames():
    from scipy.spatial.transform import Rotation
    from fede.eal.tiago_procedural_reference import label_geometry

    scene = prepare_full_shelf_spec(sample_scene(seed=20261025, profile="randomized", split="test"))
    native = scene["task_binding"]["native_manifest"]
    entities = {row["entity_id"]: row for row in scene["entities"]}
    measured_label = {"label_local_pose": {"position": [0., -.202, .02], "normal_local": [0., -1., 0.]}}
    for i, target in enumerate(native["task_spec"]["goal"]["targets"]):
        region = native["regions"][target["destination_id"]]
        rotation = Rotation.from_quat(entities[region["id"]]["orientation"])
        assert rotation.as_euler("xyz")[2] == pytest.approx(math.atan2(math.sin(region["yaw_rad"]), math.cos(region["yaw_rad"])))
        label = label_geometry(measured_label, placement=region)
        support_front = Rotation.from_euler("z", region["support_yaw_rad"]).apply([0., -1., 0.])
        expected = -support_front if i % 4 >= 2 else support_front
        assert label["normal"] == pytest.approx(expected)
        assert [label["position"][j] - region["center_xyz"][j] for j in range(2)] == pytest.approx((expected * .202)[:2])


def test_common_final_boundary_requires_all_eight_current_successes():
    _, _, spec, samples = full_fixture()
    result = evaluate_tote_exchange(samples, spec)
    assert result["task_success"], result["evidence_errors"]
    assert result["completed_target_count"] == 8
    assert not result["native_execution_verified"]
    old = spec["goal"]["targets"][0]["old_bin_id"]
    samples[-1]["world_fact"]["tote_exchange"]["bins"][old]["support_id"] = None
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"] and result["completed_target_count"] == 7


def test_product_from_other_tote_cannot_be_substituted_or_lost():
    _, _, spec, samples = full_fixture()
    product = spec["goal"]["targets"][0]["product_ids"][0]
    for row in samples[3:]:
        row["world_fact"]["tote_exchange"]["products"][product]["position"][2] = .01
    result = evaluate_tote_exchange(samples, spec)
    assert not result["task_success"] and product in result["unrecovered_product_ids"]


def test_duplicate_spare_and_duplicate_global_receipt_are_rejected():
    _, _, spec, samples = full_fixture()
    bad_spec = copy.deepcopy(spec)
    bad_spec["goal"]["targets"][1]["spare_bin_ids"] = bad_spec["goal"]["targets"][0]["spare_bin_ids"][:]
    with pytest.raises(ValueError, match="partitions"):
        evaluate_tote_exchange(samples, bad_spec)
    samples[-1]["world_fact"]["tote_exchange"]["terminal_receipts"].append(
        copy.deepcopy(samples[-1]["world_fact"]["tote_exchange"]["terminal_receipts"][0]))
    result = evaluate_tote_exchange(samples, spec)
    assert result["status"] == "infrastructure_incomplete"


def test_terminal_binds_assigned_spare_to_slot_and_blocks_cross_slot_scan():
    _, _, spec, _ = full_fixture()
    terminal = ToteTerminal(spec)
    target = spec["goal"]["targets"][3]
    receipt = terminal.scan_exchange(transaction_id="exchange_4", new_bin_id=target["spare_bin_ids"][0], sim_time=0)
    assert receipt["slot_id"] == target["slot_id"] and receipt["old_bin_id"] == target["old_bin_id"]
    assert not receipt["accepted"]  # no physical reads yet
    with pytest.raises(ValueError, match="one frozen exchange"):
        terminal.scan_exchange(transaction_id="wrong_slot", new_bin_id=target["spare_bin_ids"][0],
                               slot_id=spec["goal"]["targets"][0]["slot_id"], sim_time=1)


def test_lift_home_is_final_condition_and_does_not_invalidate_raised_registration():
    _, _, spec, samples = full_fixture()
    spec["required_elevation_home"] = True
    for row in samples:
        row["world_fact"]["elevation_stations"] = {"shelf_lift": {
            "position_m": .65, "velocity_m_s": 0., "valid": True}}
    raised = evaluate_tote_exchange(samples, spec)
    assert not raised["task_success"] and raised["completed_target_count"] == 8
    samples[-1]["world_fact"]["elevation_stations"]["shelf_lift"]["position_m"] = 0.
    lowered = evaluate_tote_exchange(samples, spec)
    assert lowered["task_success"] and lowered["elevation_station_home"]
    del samples[-1]["world_fact"]["elevation_stations"]
    assert evaluate_tote_exchange(samples, spec)["status"] == "infrastructure_incomplete"


def test_added_capacity_and_lift_are_reserved_before_random_clutter():
    from fede.eal.scenes.tote_lift import prepare_elevation_spec, elevation_sweep_report
    from fede.eal.scenes.clutter import _overlaps
    original = sample_scene(seed=20261025, split="test")
    scene = prepare_full_shelf_spec(prepare_elevation_spec(original))
    validate_scene_spec(scene)
    native = scene["task_binding"]["native_manifest"]
    assert native["inventory_layout"]["shelf_slots"] == original["task_binding"]["native_manifest"]["inventory_layout"]["shelf_slots"]
    assert native["task_spec"]["required_elevation_home"]
    assert scene["task_binding"]["elevation_station_sweep"]["valid"]
    # Reproduce the real native blocker: source reserve pallet under one
    # rotated deck corner. The authored sweep must reject it before launch.
    broken = copy.deepcopy(scene)
    pallet = next(f for f in broken["task_binding"]["native_manifest"]["fixtures"] if f["id"] == "ReservePallet")
    pallet["position_xyz"][1] += .95
    assert any(c["fixture_id"] == "ReservePallet" for c in elevation_sweep_report(broken)["collisions"])
    for item in scene["entities"]:
        if item["geometry"].get("simready_clutter"):
            assert not any(_overlaps(item["geometry"]["bounds_xy"], bounds, .25)
                           for bounds in scene["task_binding"]["additional_clutter_reservations"])
