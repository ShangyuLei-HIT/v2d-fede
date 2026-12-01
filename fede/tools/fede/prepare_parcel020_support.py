#!/usr/bin/env python3
"""Version a supported background mailer initial pose for parcel020 dev RSI.

Only prephysics placement of parcel_021 changes. The target, robot, geometry,
mass, contact parameters, native stability thresholds and task predicates stay
identical. This is a new development world with explicit parent identities.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.schema import sha256
from fede.eal.scenes.contracts import scene_spec_hash
from fede.eal.scenes.sorting_packing import load_geometry, overlaps, support_height
from fede.eal.scenes.tote import transform_point


def centered_support_spec(original, *, support_id="parcel_003"):
    spec = copy.deepcopy(original)
    binding = spec["task_binding"]
    packing = binding["packing"]["parcels"]
    record = packing["parcel_021"]
    if record["support_entity_id"] != "parcel_003":
        raise ValueError("unexpected background mailer support")
    _, _, originals = load_geometry(binding["source"])
    support = next(shape for shape in originals[support_id]
                   if shape.path.endswith("/Collision"))
    support = support.translated(packing[support_id]["translation_source_m"])
    anchor = np.asarray(record["source_position"])
    xy = np.asarray(packing[support_id]["packed_source_position"][:2])
    offset = np.r_[xy - anchor[:2], 0.]
    moved = [shape.translated(offset) for shape in originals["parcel_021"]]
    top = support_height(moved, support)
    offset[2] = top + record["clearance_m"] - min(shape.minimum[2] for shape in moved)
    moved = [shape.translated(offset) for shape in originals["parcel_021"]]
    for identity, placement in packing.items():
        if identity == "parcel_021":
            continue
        for other in originals[identity]:
            other = other.translated(placement["translation_source_m"])
            if any(overlaps(shape, other) for shape in moved):
                raise ValueError("centered mailer overlaps " + identity)
    before = copy.deepcopy(record)
    packed = anchor + offset
    record.update(packed_source_position=packed.tolist(), translation_source_m=offset.tolist(),
                  support_top_z_source_m=top, support_entity_id=support_id,
                  support_collision_prim=support.path)
    position = transform_point(packed.tolist(), binding["station_transforms"]["feed_trough"])
    next(row for row in spec["entities"] if row["entity_id"] == "parcel_021")["position"] = position
    native = binding["native_manifest"]
    native["objects"]["parcel_021"]["initial_position"] = position[:]
    parcel = next(row for row in native["logistics_cycle"]["parcels"] if row["id"] == "parcel_021")
    parcel.update(initial_position=position[:], nominal_center_ws_map_m=position[:])
    # Split participates in the sampler's seed derivation. Preserve sampled
    # provenance; the enclosing focused campaign explicitly declares dev use.
    return spec, {"before": before, "after": copy.deepcopy(record),
                  "native_stability_verified": False, "changed_entity": "parcel_021",
                  "target_parcel020_unchanged": next(r for r in original["entities"] if r["entity_id"] == "parcel_020") ==
                      next(r for r in spec["entities"] if r["entity_id"] == "parcel_020")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--support-entity", default="parcel_003", choices=("parcel_003", "parcel_004"))
    args = parser.parse_args()
    from fede.eal.comparison import validate_plan
    from fede.eal.scenes.catalog import compilation_inputs
    from fede.eal.scenes.compiler import compile_scene
    from fede.eal.scenes.generator import write_new_json

    output = args.output.absolute()
    if not output.resolve().is_relative_to(Path("/workspace")):
        raise ValueError("scene outputs require Public storage")
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.source_config.read_text())
    preparation = Path(source["preparation"])
    plan = validate_plan(json.loads((preparation / "plan.json").read_text()))
    parent_hash = plan["plan_hash"]
    material = json.loads(Path(source["materialization"]).read_text())
    target_preparation = output / "preparation"
    target_preparation.mkdir(exist_ok=False)
    shutil.copytree(preparation / "scene_specs", target_preparation / "scene_specs")
    lineages = []
    for deployment in plan["deployments"]:
        if deployment["scene_id"] != "logistics_sorting_s01":
            continue
        old_package = Path(material["deployments"][deployment["deployment_id"]])
        old_package = old_package if old_package.is_dir() else old_package.parent
        original = json.loads((old_package / "scene_spec.json").read_text())
        spec, lineage = centered_support_spec(original, support_id=args.support_entity)
        spec["initialization"]["stability_extension"] = {
            "maximum_seconds": 10., "increment_seconds": .5}
        files, configs = compilation_inputs()
        spec["task_binding"].update(source_files=files, config_files=configs)
        destination = output / "scene_deployments" / deployment["deployment_id"]
        compile_scene(spec, destination)
        compiled = json.loads((destination / "scene_spec.json").read_text())
        if not lineage["target_parcel020_unchanged"]:
            raise ValueError("target placement changed")
        (target_preparation / deployment["deployment_spec_ref"]).write_text(json.dumps(compiled, indent=2) + "\n")
        deployment["deployment_spec_hash"] = scene_spec_hash(compiled)
        material["deployments"][deployment["deployment_id"]] = str(destination.resolve())
        lineage.update(deployment_id=deployment["deployment_id"], source_package=str(old_package.resolve()),
                       scope="prephysics_initial_placement_only", native_state_setters=False,
                       task_predicates_changed=False, source_scene_spec_hash=scene_spec_hash(original),
                       scene_spec_hash=scene_spec_hash(compiled))
        write_new_json(destination / "initial_support_lineage.json", lineage)
        lineages.append(lineage)
        if deployment["robot"] == "g1_dex3":
            scene = next(s for s in plan["scenes"] if s["scene_id"] == "logistics_sorting_s01")
            scene["scene_spec_hash"] = scene_spec_hash(compiled)
            (target_preparation / scene["scene_spec_ref"]).write_text(json.dumps(compiled, indent=2) + "\n")
    scene_hash = next(s["scene_spec_hash"] for s in plan["scenes"] if s["scene_id"] == "logistics_sorting_s01")
    plan["config"]["split"] = "dev"
    for row in plan["deployments"]:
        if row["scene_id"] == "logistics_sorting_s01":
            row["scene_spec_hash"] = scene_hash
    for row in plan["episodes"]:
        if row["scene_id"] == "logistics_sorting_s01":
            row["scene_spec_hash"] = scene_hash
    plan["plan_hash"] = sha256({k: v for k, v in plan.items() if k != "plan_hash"})
    validate_plan(plan)
    write_new_json(target_preparation / "plan.json", plan)
    material["plan_hash"] = plan["plan_hash"]
    write_new_json(output / "materialization.json", material)
    focused_source = {"preparation": str(target_preparation.resolve()),
                      "materialization": str((output / "materialization.json").resolve()),
                      "integrations": {"aspire": {"upstream_boundary": source["integrations"]["aspire"]["upstream_boundary"]}}}
    write_new_json(output / "source_config.json", focused_source)
    write_new_json(output / "support_correction.json", {"parent_plan_hash": parent_hash,
        "plan_hash": plan["plan_hash"], "new_development_condition": True,
        "predicate_changes": False, "lineages": lineages})
    print(json.dumps({"source_config": str(output / "source_config.json"), "plan_hash": plan["plan_hash"]}))


if __name__ == "__main__":
    main()
