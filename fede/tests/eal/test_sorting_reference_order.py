"""CPU ordering contracts: retain all parcels and remove dependents first."""
import copy
import json

import pytest

from fede.eal.schema import sha256
from fede.eal.sorting_reference import build_reference_order


def graph_spec(order, supports):
    return {"schema": "fede.eal.scene_spec.v1", "task": {"id": "logistics_sorting"},
            "inventory": {"target_entity_ids": list(order)}, "task_binding": {"packing": {
                "schema": "fede.eal.sorting_packing.v1", "parcels": {
                    identity: {"support_entity_id": support} for identity, support in supports.items()}}}}


def test_multilevel_dependencies_precede_support_with_stable_original_order():
    spec = graph_spec(["base", "free", "middle", "top"],
        {"base": "feed_bed", "free": "feed_bed", "middle": "base", "top": "middle"})
    runtime = {key: {"mass_kg": index + 1.} for index, key in enumerate(sorted(spec["inventory"]["target_entity_ids"]))}
    before = copy.deepcopy((spec, runtime))
    receipt = build_reference_order(spec, runtime)
    assert receipt["order"] == ["top", "middle", "base", "free"]
    assert (spec, runtime) == before
    assert receipt["inventory_count"] == len(runtime)
    assert receipt["packing_proof_status"] == "passed" and not receipt["native_feasibility_verified"]
    assert receipt["support_graph_sha256"] == sha256(receipt["support_graph"])
    assert receipt["order_sha256"] == sha256(receipt["order"])


def test_mapping_serialization_order_cannot_reorder_reference_queue():
    spec = graph_spec(["base", "upper_b", "free", "upper_a"],
        {"base": "feed_bed", "free": "feed_bed", "upper_a": "base", "upper_b": "base"})
    runtime = {key: {} for key in reversed(spec["inventory"]["target_entity_ids"])}
    receipt = build_reference_order(spec, runtime)
    assert receipt["order"] == ["upper_b", "upper_a", "base", "free"]
    assert build_reference_order(json.loads(json.dumps(spec, sort_keys=True)),
                                 json.loads(json.dumps(runtime, sort_keys=True))) == receipt


@pytest.mark.parametrize("fault", ["runtime_missing", "runtime_extra", "target_duplicate", "target_not_array",
    "graph_missing", "graph_extra", "unknown_support", "missing_support", "self_cycle", "cycle", "disconnected_cycle"])
def test_incomplete_or_cyclic_inventory_rejected_without_mutating_runtime(fault):
    spec = graph_spec(["base", "upper", "free"], {"base": "feed_bed", "upper": "base", "free": "feed_bed"})
    runtime = {key: {"mass_kg": 1.} for key in spec["inventory"]["target_entity_ids"]}
    parcels = spec["task_binding"]["packing"]["parcels"]
    if fault == "runtime_missing":
        runtime.pop("free")
    elif fault == "runtime_extra":
        runtime["extra"] = {"mass_kg": 2.}
    elif fault == "target_duplicate":
        spec["inventory"]["target_entity_ids"].append("base")
    elif fault == "target_not_array":
        spec["inventory"]["target_entity_ids"] = "base,upper,free"
    elif fault == "graph_missing":
        parcels.pop("free")
    elif fault == "graph_extra":
        parcels["extra"] = {"support_entity_id": "feed_bed"}
    elif fault == "unknown_support":
        parcels["upper"]["support_entity_id"] = "unselected_parcel"
    elif fault == "missing_support":
        parcels["upper"].pop("support_entity_id")
    elif fault == "self_cycle":
        parcels["upper"]["support_entity_id"] = "upper"
    elif fault == "cycle":
        parcels["base"]["support_entity_id"] = "upper"
    else:
        parcels["upper"]["support_entity_id"] = "free"
        parcels["free"]["support_entity_id"] = "upper"
    before = copy.deepcopy(runtime)
    with pytest.raises((TypeError, ValueError)):
        build_reference_order(spec, runtime)
    assert runtime == before


def test_missing_procedural_graph_cannot_silently_downgrade_to_legacy():
    spec = graph_spec(["base"], {"base": "feed_bed"})
    spec["task_binding"].pop("packing")
    with pytest.raises(ValueError, match="missing.*packing"):
        build_reference_order(spec, {"base": {}})
    spec["schema"] = "fede.eal.static_scene_spec.v1"
    spec["task_binding"]["packing"] = None
    with pytest.raises(ValueError, match="packing"):
        build_reference_order(spec, {"base": {}})


@pytest.mark.parametrize("static", [False, True])
def test_legacy_and_static_keep_actual_entry_order_without_claiming_graph_proof(static):
    runtime = {"parcel_009": {}, "parcel_target": {}, "parcel_003": {}}
    spec = {"schema": "fede.eal.static_scene_spec.v1", "task": {"id": "logistics_sorting"},
            "inventory": {"target_entity_ids": sorted(runtime)}, "task_binding": {}} if static else {}
    receipt = build_reference_order(spec, runtime)
    assert receipt["order"] == list(runtime)
    assert receipt["packing_proof_status"] == "not_available"
    assert receipt["support_graph"] is None and receipt["support_graph_sha256"] is None
    assert receipt["packing_sha256"] is None and receipt["native_feasibility_verified"] is False


def test_nonordering_packing_fields_are_still_hash_bound():
    spec = graph_spec(["base"], {"base": "feed_bed"})
    first = build_reference_order(spec, {"base": {}})
    spec["task_binding"]["packing"]["parcels"]["base"]["packed_source_position"] = [1., 2., 3.]
    changed = build_reference_order(spec, {"base": {}})
    assert changed["order"] == first["order"]
    assert changed["support_graph_sha256"] == first["support_graph_sha256"]
    assert changed["packing_sha256"] != first["packing_sha256"]


def test_real_seed_23001_full_inventory_after_compiler_json_roundtrip(tmp_path):
    from fede.eal.scenes.compiler import write_json
    from fede.eal.scenes.sorting import sample_scene
    spec = sample_scene(seed=23001, profile="randomized")
    path = tmp_path / "isaac_manifest.json"
    write_json(path, spec["task_binding"]["native_manifest"])
    runtime = json.loads(path.read_text())["objects"]
    before = copy.deepcopy(runtime)
    targets = spec["inventory"]["target_entity_ids"]
    assert len(targets) == 25 and next(iter(runtime)) == "parcel_002"
    assert list(runtime)[-1] == "parcel_target" and targets[0] == "parcel_target"
    receipt = build_reference_order(spec, runtime)
    assert receipt["order"][:6] == ["parcel_target", "parcel_002", "parcel_021", "parcel_003", "parcel_022", "parcel_004"]
    assert len(receipt["order"]) == len(set(receipt["order"])) == 25
    assert set(receipt["order"]) == set(runtime) == set(targets)
    supports = spec["task_binding"]["packing"]["parcels"]
    edges = [(upper, row["support_entity_id"]) for upper, row in supports.items() if row["support_entity_id"] in runtime]
    assert len(edges) == 5
    assert all(list(runtime).index(support) < list(runtime).index(upper) for upper, support in edges)
    assert all(receipt["order"].index(upper) < receipt["order"].index(support) for upper, support in edges)
    assert runtime == before  # All physical mass/geometry fields are untouched.
