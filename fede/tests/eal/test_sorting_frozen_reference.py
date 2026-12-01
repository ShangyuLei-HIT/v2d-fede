"""A short qualification must not clear unrelated inventory before its target."""
import copy

import pytest

from fede.eal.schema import sha256
from fede.eal.sorting_reference import build_reference_order
from tools.run_eal_sorting_native import build_requested_reference_order


def inputs(horizon="short"):
    inventory = ["parcel_target", "base", "upper", "parcel_020"]
    spec = {"schema": "fede.eal.scene_spec.v1", "task": {"id": "logistics_sorting"},
            "inventory": {"target_entity_ids": inventory}, "task_binding": {"packing": {
                "schema": "fede.eal.sorting_packing.v1", "parcels": {
                    name: {"support_entity_id": "base" if name == "upper" else "feed_bed"}
                    for name in inventory}}}}
    runtime = {name: {"mass_kg": index + 1.} for index, name in enumerate(reversed(inventory))}
    selected = ["parcel_020"] if horizon == "short" else inventory
    work = {"schema": "fede.eal.comparison_work_order.v1", "task": "logistics_sorting",
            "horizon": horizon, "initial_inventory_ids": sorted(inventory),
            "targets": [{"target_id": name, "entity_id": name} for name in selected],
            "target_count": len(selected)}
    return spec, runtime, work


def test_short_reference_selects_frozen_target_without_aliasing_or_clearing_other_parcels():
    spec, runtime, work = inputs()
    before = copy.deepcopy((spec, runtime, work))
    receipt = build_requested_reference_order(spec, runtime, work)
    assert receipt["order"] == ["parcel_020"]
    assert "parcel_target" not in receipt["order"]
    assert receipt["full_inventory_order"] == ["parcel_target", "upper", "base", "parcel_020"]
    assert receipt["work_order_hash"] == sha256(work)
    assert receipt["order_sha256"] == sha256(["parcel_020"])
    assert receipt["selected_target_count"] == 1 and receipt["inventory_count"] == 4
    assert (spec, runtime, work) == before


def test_long_reference_keeps_every_frozen_target_and_support_dependencies():
    spec, runtime, work = inputs("long")
    work["targets"].reverse()
    receipt = build_requested_reference_order(spec, runtime, work)
    assert receipt["order"] == ["parcel_target", "upper", "base", "parcel_020"]
    assert set(receipt["order"]) == set(work["initial_inventory_ids"])
    assert receipt["selected_target_count"] == 4


def test_short_reference_does_not_expand_target_into_support_graph_children():
    spec, runtime, work = inputs()
    work["targets"] = [{"target_id": "base", "entity_id": "base"}]
    assert build_requested_reference_order(spec, runtime, work)["order"] == ["base"]


@pytest.mark.parametrize("fault", ["missing_targets", "empty_targets", "missing_entity", "missing_target_id",
    "missing_physical_target", "duplicate_entity", "duplicate_target_id", "wrong_count",
    "short_multiple", "long_missing", "inventory_missing", "inventory_duplicate"])
def test_invalid_frozen_target_roster_fails_before_reference_controls(fault):
    spec, runtime, work = inputs("long" if fault == "long_missing" else "short")
    if fault == "missing_targets":
        work.pop("targets")
    elif fault == "empty_targets":
        work["targets"] = []
    elif fault == "missing_entity":
        work["targets"][0].pop("entity_id")
    elif fault == "missing_target_id":
        work["targets"][0].pop("target_id")
    elif fault == "missing_physical_target":
        work["targets"][0]["entity_id"] = "absent"
    elif fault == "duplicate_entity":
        work["targets"].append({"target_id": "other", "entity_id": "parcel_020"})
        work["target_count"] = 2
    elif fault == "duplicate_target_id":
        work["targets"].append({"target_id": "parcel_020", "entity_id": "upper"})
        work["target_count"] = 2
    elif fault == "wrong_count":
        work["target_count"] = 2
    elif fault == "short_multiple":
        work["targets"].append({"target_id": "upper", "entity_id": "upper"})
        work["target_count"] = 2
    elif fault == "long_missing":
        work["targets"].pop()
        work["target_count"] -= 1
    elif fault == "inventory_missing":
        work["initial_inventory_ids"].pop()
    else:
        work["initial_inventory_ids"].append("parcel_020")
    before = copy.deepcopy((spec, runtime, work))
    with pytest.raises(ValueError, match="sorting reference work order"):
        build_requested_reference_order(spec, runtime, work)
    assert (spec, runtime, work) == before


def test_no_work_order_retains_legacy_full_inventory_order_and_receipt():
    spec, runtime, _ = inputs()
    assert build_requested_reference_order(spec, runtime) == build_reference_order(spec, runtime)
    assert build_requested_reference_order({}, runtime) == build_reference_order({}, runtime)
