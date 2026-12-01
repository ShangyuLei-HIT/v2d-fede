"""G1 sorting scene sampling with explicit local conveyor and scanner frames."""

from __future__ import annotations

import copy
import json
import math

from .catalog import base_spec, entity, load_source, optional_asset_allowed
from .geometry import quaternion_multiply, wxyz_to_xyzw, xyzw_to_wxyz
from .tote import quat, sample_station, station_quat, transform_point


def sample_scene(
    *,
    seed,
    robot="g1_dex3",
    profile="randomized",
    split="dev",
    candidate_index=0,
    repetition=0,
    source_root=None,
):
    source, original = load_source("logistics_sorting", source_root)
    spec, streams, params = base_spec(
        "logistics_sorting",
        robot,
        seed,
        profile,
        split,
        candidate_index,
        repetition,
        source,
        original,
    )
    native = spec["task_binding"]["native_manifest"]
    semantics = json.loads((source / "semantics.json").read_text())
    semantic = {e["id"]: e for e in semantics["entities"]}
    task = json.loads((source / "task_scene.json").read_text())
    layout, geometry, inventory = (
        streams.rng(n) for n in ("layout", "fixture_geometry", "inventory")
    )
    stations = spec["task_binding"]["station_transforms"]
    paths = spec["task_binding"]["station_paths"] = {}
    source_hash = spec["task_binding"]["source"]["stage_sha256"]
    for identity in ("feed_trough", "belt_platform", "reject_tray"):
        baseline = semantic[identity]
        bounds = baseline["bounds_ws_map_m"]
        pivot = [(bounds[0][i] + bounds[1][i]) * 0.5 for i in range(2)] + [0.0]
        stations[identity] = sample_station(layout, geometry, params, pivot, height=identity == "reject_tray")
        paths["/World/Fixtures/" + identity] = identity
        position = transform_point(baseline["reference_anchor_ws_map_m"], stations[identity])
        role = {
            "feed_trough": "supply_fixture",
            "belt_platform": "conveyor",
            "reject_tray": "reject_region",
        }[identity]
        spec["entities"].append(
            entity(
                identity,
                role,
                "/World/Fixtures/" + identity,
                position,
                quat(stations[identity]["yaw"]),
                source_hash,
                geometry={"deform_static": True, "station": identity, "source_bounds": bounds},
            )
        )
    from .sorting_fixtures import sample_families

    sample_families(spec, geometry)
    from .sorting_heights import sample_heights

    sample_heights(spec, streams, params)
    for item in spec["entities"]:
        identity = item["entity_id"]
        item["position"] = transform_point(semantic[identity]["reference_anchor_ws_map_m"], stations[identity])
        item["orientation"] = station_quat(stations[identity])
    count = inventory.randint(
        max(1, math.ceil(len(native["objects"]) * params["inventory_fraction"][0])),
        len(native["objects"]),
    )
    selected = list(native["objects"])[:count]
    removed = set(native["objects"]) - set(selected)
    spec["task_binding"]["disabled_prims"] = [
        "/World/Parcels/" + identity for identity in sorted(removed)
    ]
    native["objects"] = {identity: native["objects"][identity] for identity in selected}
    native["logistics_cycle"]["parcels"] = [
        p for p in native["logistics_cycle"]["parcels"] if p["id"] in selected
    ]
    from .sorting_packing import pack_parcels

    packing = pack_parcels(selected, spec["task_binding"]["source"])
    spec["task_binding"]["packing"] = packing
    for p in native["logistics_cycle"]["parcels"]:
        identity = p["id"]
        obj = native["objects"][identity]
        p["initial_position"] = transform_point(
            packing["parcels"][identity]["packed_source_position"], stations["feed_trough"]
        )
        yaw = stations["feed_trough"]["yaw"] + float(p.get("yaw_rad", 0.0))
        # The source meshes already contain their authored parcel yaw. Its
        # rigid-body quaternion is the separate native initial-pose contract;
        # applying yaw_rad again rotates the baked shape and joint offsets twice.
        orientation = quaternion_multiply(
            station_quat(stations["feed_trough"]),
            wxyz_to_xyzw(p["initial_quaternion"]),
        )
        p["yaw_rad"] = yaw
        p["initial_quaternion"] = xyzw_to_wxyz(orientation)
        p["nominal_center_ws_map_m"] = p["initial_position"][:]
        obj.update(
            initial_position=p["initial_position"], initial_quaternion_wxyz=p["initial_quaternion"]
        )
        paths["/World/Parcels/" + identity] = "feed_trough"
        spec["entities"].append(
            entity(
                identity,
                "parcel",
                obj["prim_path"],
                p["initial_position"],
                orientation,
                source_hash,
                dynamic=True,
                mass=p["mass_kg"],
                geometry={
                    "dimensions": p["dimensions_m"],
                    "parcel_root": "/World/Parcels/" + identity,
                    "pose_policy": "authored_body_pose_then_station_delta",
                },
            )
        )
        spec["inventory"]["barcodes"][identity] = p["barcode_value"]
    belt = native["logistics_cycle"]["conveyor"]
    station = stations["belt_platform"]
    origin = transform_point(station["pivot"], station)

    def local_point(point):
        world = transform_point(point, station)
        c, s = math.cos(station["yaw"]), math.sin(station["yaw"])
        dx, dy = world[0] - origin[0], world[1] - origin[1]
        return [c * dx + s * dy, -s * dx + c * dy, world[2] - origin[2]]

    belt["frame"] = {"position": origin, "quaternion_xyzw": quat(station["yaw"])}
    belt["local_bounds"] = [local_point(p) for p in belt["bounds"]]
    belt["local_direction"] = list(belt["direction"])
    # Keep the existing exit displacement relative to the authored belt; do not
    # weaken its geometric full-parcel retirement predicate.
    exit_point = [station["pivot"][0], belt["exit_coordinate"], 0.0]
    belt["local_exit_coordinate"] = local_point(exit_point)[1]
    c, s = math.cos(station["yaw"]), math.sin(station["yaw"])
    belt["direction"] = [-s, c, 0.0]
    scanner = native["logistics_cycle"]["camera"]
    scanner["scan_frame"] = copy.deepcopy(belt["frame"])
    scanner["local_scan_bounds"] = [local_point(p) for p in scanner["scan_bounds"]]
    scanner["position"] = transform_point(scanner["position"], station)
    scanner["quaternion_xyzw"] = quat(station["yaw"])
    reject = native["logistics_cycle"]["reject_area"]
    rs = stations["reject_tray"]
    reject["frame"] = {
        "position": transform_point(rs["pivot"], rs),
        "quaternion_xyzw": quat(rs["yaw"]),
    }
    reject["position"] = transform_point(reject["position"], rs)
    reject["local_bounds"] = [[p[i] - rs["pivot"][i] for i in range(3)] for p in reject["bounds"]]
    spec["entities"].append(
        entity(
            "scanner",
            "scanner",
            scanner["prim_path"],
            scanner["position"],
            scanner["quaternion_xyzw"],
            source_hash,
            geometry={
                "nonphysical_region": True,
                "scan_frame": scanner["scan_frame"],
                "local_scan_bounds": scanner["local_scan_bounds"],
            },
        )
    )
    # Existing warehouse extras are optional; floor and required equipment are
    # always retained. Every active extra gets an explicit catalog identity.
    distractors = streams.rng("distractors")
    for identity, record in sorted(native.get("semantic_entities", {}).items()):
        path = record["prim_path"]
        if not path.startswith("/World/Fixtures/") or identity in stations or identity == "floor":
            continue
        if (
            not optional_asset_allowed(identity, split)
            or distractors.random() >= params["distractor_probability"]
        ):
            spec["task_binding"]["disabled_prims"].append(path)
        elif identity in semantic:
            item = semantic[identity]
            spec["entities"].append(
                entity(
                    identity,
                    "distractor",
                    path,
                    item["reference_anchor_ws_map_m"],
                    [0.0, 0.0, 0.0, 1.0],
                    source_hash,
                    geometry={"source_bounds": item["bounds_ws_map_m"]},
                )
            )
    task["movable_entities"] = selected
    for key, value in list(task.items()):
        if key.startswith("object_") and isinstance(value, dict):
            task[key] = {k: v for k, v in value.items() if k in selected}
    task["logistics_cycle"] = copy.deepcopy(native["logistics_cycle"])
    spec["task_binding"]["task_scene"] = task
    spec["role_bindings"] = {
        "supply_fixture": ["feed_trough"],
        "task_parcels": selected,
        "conveyor": ["belt_platform"],
        "scanner": ["scanner"],
        "reject_region": ["reject_tray"],
    }
    spec["inventory"]["target_entity_ids"] = selected[:]
    spec["visual"]["fixture_material_policy"] = "preserve_source_PBR"
    spec["streams"]["appearance"]["enabled"] = False
    spec["visual"]["lighting_multiplier"] = streams.rng("lighting").uniform(0.9, 1.1)
    spec["initialization"]["robot"]["spawn"] = task["robot_start"][:]
    from .clutter import sample_clutter

    sample_clutter(spec, streams)
    return spec
