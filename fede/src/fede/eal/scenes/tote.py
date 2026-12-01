"""Parameter sampling for the installed TIAGo tote task; no USD mutation or I/O output."""

from __future__ import annotations

import copy
import math

from .catalog import base_spec, entity, load_source, optional_asset_allowed


def quat(yaw):
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def station_quat(station):
    """Station rotation in xyzw order: local X pitch followed by world Z yaw."""
    from .geometry import quaternion_multiply

    pitch = float(station.get("pitch_rad", 0.0))
    if pitch == 0.0:
        return quat(station["yaw"])
    return quaternion_multiply(
        quat(station["yaw"]), [math.sin(pitch / 2), 0.0, 0.0, math.cos(pitch / 2)]
    )


def transform_point(point, station):
    """Rigid station placement; natural-size imported meshes are never warped."""
    pivot = station["pivot"]
    local = [point[i] - pivot[i] for i in range(3)]
    if any(abs(float(value)) > 1e-12 for value in station["extent_delta"]):
        raise ValueError(
            "nonrigid fixture span randomization is unsupported by the fidelity profile"
        )
    pitch = float(station.get("pitch_rad", 0.0))
    if pitch != 0.0:
        cp, sp = math.cos(pitch), math.sin(pitch)
        local[1], local[2] = cp * local[1] - sp * local[2], sp * local[1] + cp * local[2]
    local[2] += station["height_delta"]
    c, s = math.cos(station["yaw"]), math.sin(station["yaw"])
    return [
        pivot[0] + station["translation"][0] + c * local[0] - s * local[1],
        pivot[1] + station["translation"][1] + s * local[0] + c * local[1],
        pivot[2] + local[2],
    ]


def sample_station(rng_layout, rng_geometry, parameters, pivot, *, height=True):
    distance = parameters["translation_m"]
    if parameters["fixture_extent_delta_m"] != 0:
        raise ValueError("high-fidelity profiles cannot stretch imported fixture meshes")
    maximum = parameters["support_height_delta_m"]
    rise = rng_geometry.uniform(maximum * 0.25, maximum) if height else 0.0
    design = "precision_shim" if rise < 0.012 else "leveling_pad"
    return {
        "pivot": list(pivot),
        "translation": [rng_layout.uniform(-distance, distance) for _ in range(2)],
        "yaw": rng_layout.uniform(-parameters["yaw_rad"], parameters["yaw_rad"]),
        "extent_delta": [0.0, 0.0],
        "stretch_half_width": [0.2, 0.2],
        "height_delta": rise,
        "geometry_family": design if height else "natural_fixture",
        "support_design": design if height else "none",
        "geometry_policy": "rigid_source_geometry_with_parametric_metal_support",
    }


def sample_scene(
    *,
    seed,
    robot="pal_tiago_dual",
    profile="randomized",
    split="dev",
    candidate_index=0,
    repetition=0,
    source_root=None,
):
    source, original = load_source("tote_exchange", source_root)
    spec, streams, params = base_spec(
        "tote_exchange", robot, seed, profile, split, candidate_index, repetition, source, original
    )
    native = spec["task_binding"]["native_manifest"]
    layout, geometry, inventory = (
        streams.rng(n) for n in ("layout", "fixture_geometry", "inventory")
    )
    distractors = streams.rng("distractors")
    from .fixture_skus import sample_dispatch_family

    family = sample_dispatch_family(native, geometry, params, profile=profile, split=split)
    if family is not None:
        spec["task_binding"]["fixture_sku"] = family
    stations = spec["task_binding"]["station_transforms"]
    fixture_map = {f["id"]: f for f in native["fixtures"]}
    for name, fixture in (
        ("shelf", "TargetRack"),
        ("destination", "DispatchTable"),
        ("reserve", "ReservePallet"),
        ("terminal", "WMSCart"),
    ):
        pivot = fixture_map[fixture]["position_xyz"][:2] + [0.0]
        stations[name] = sample_station(
            layout, geometry, params, pivot, height=name in {"shelf", "destination"}
        )
    # Stable physical identities belong to slots; task roles are assigned only
    # here, using the inventory stream, never by a second native RNG.
    slots = native.get("inventory_layout", {}).get("shelf_slots", [])
    if slots:
        candidates = sorted(s["id"] for s in slots if s["task_candidate"])
        chosen = inventory.choice(candidates)
        role_order = ["loaded_tote"] + native["inventory_layout"]["other_loaded_role_ids"]
        assignment = dict(zip(role_order, [chosen] + [s for s in candidates if s != chosen]))
        assignment.update(
            zip(
                native["inventory_layout"]["empty_role_ids"],
                sorted(s["id"] for s in slots if not s["task_candidate"]),
            )
        )
        lookup = {s["id"]: s for s in slots}
        for b in native["bins"]:
            if b["id"] in assignment:
                slot = lookup[assignment[b["id"]]]
                b.update(
                    position_xyz=slot["center_xyz"][:],
                    physical_tote_id=slot["physical_tote_id"],
                    shelf_slot_id=slot["id"],
                    code=slot["tote_code"],
                )
        selected = lookup[chosen]
        native["regions"]["target_slot"].update(
            center_xyz=selected["center_xyz"][:], code=selected["slot_code"]
        )
        native["scan_contract"].update(
            location_code=selected["slot_code"], loaded_tote_code=selected["tote_code"]
        )
        native["inventory_selection"] = {
            "schema": "fede.eal.tote_inventory_selection.v1",
            "episode_seed": seed,
            "algorithm": "named_inventory_stream_v2",
            "candidate_slot_ids": candidates,
            "selected_slot_id": chosen,
            "selected_physical_tote_id": selected["physical_tote_id"],
            "selected_tote_code": selected["tote_code"],
            "selected_location_code": selected["slot_code"],
            "role_to_slot": assignment,
            "native_execution_verified": False,
        }
    bins = {b["id"]: b for b in native["bins"]}
    # Retain the lower layer, independently choose how many upper goods exist.
    product_count = inventory.randint(
        max(1, math.ceil(len(native["products"]) * params["inventory_fraction"][0])),
        len(native["products"]),
    )
    removed = native["products"][product_count:]
    native["products"] = native["products"][:product_count]
    spec["task_binding"]["disabled_prims"].extend(p["prim_path"] for p in removed)
    native["task_spec"]["goal"]["product_ids"] = [p["id"] for p in native["products"]]
    bins["loaded_tote"]["expected_product_ids"] = native["task_spec"]["goal"]["product_ids"][:]
    native["product_geometry"] = {
        k: v
        for k, v in native["product_geometry"].items()
        if k in native["task_spec"]["goal"]["product_ids"]
    }
    native["task_spec"]["product_geometry"] = copy.deepcopy(native["product_geometry"])
    for p in native["products"] + native.get("inventory_products", []):
        if "position_local_xyz" in p:
            p["position_xyz"] = [
                bins[p["belongs_to"]]["position_xyz"][i] + p["position_local_xyz"][i]
                for i in range(3)
            ]
            p["physical_product_id"] = (
                bins[p["belongs_to"]].get("physical_tote_id", p["belongs_to"])
                + "_"
                + p.get("parcel_index", p["id"])
            )
    station_paths = {}
    optional_presence = {}
    for f in native["fixtures"]:
        ident = f["id"]
        group = (
            "shelf"
            if ident in {"TargetRack", "DenseShelfDeck0", "DenseShelfDeck1"}
            else (
                "destination"
                if ident == "DispatchTable"
                else "reserve"
                if ident == "ReservePallet"
                else "terminal"
                if ident in {"WMSCart", "Monitor", "Keyboard"}
                else None
            )
        )
        if group is None:
            # Whole stacks are selected together; deleting their support alone
            # must never create an unsupported top object.
            optional_id = (
                "StockColumn" + ident.rsplit("_", 1)[-1] if ident.startswith("Stock_") else ident
            )
            if optional_id not in optional_presence:
                optional_presence[optional_id] = (
                    optional_asset_allowed(optional_id, split)
                    and distractors.random() < params["distractor_probability"]
                )
            keep = optional_presence[optional_id]
            if not keep:
                spec["task_binding"]["disabled_prims"].append(f["prim_path"])
                continue
            group = "distractor_" + optional_id
            if group not in stations:
                stations[group] = sample_station(
                    layout, geometry, params, f["position_xyz"][:2] + [0.0], height=False
                )
        station_paths[f["prim_path"]] = group
        f["position_xyz"] = transform_point(f["position_xyz"], stations[group])
        f["yaw_degrees"] = f.get("yaw_degrees", 0.0) + math.degrees(stations[group]["yaw"])
    native["fixtures"] = [
        f
        for f in native["fixtures"]
        if f["prim_path"] not in spec["task_binding"]["disabled_prims"]
    ]
    for b in native["bins"]:
        group = "reserve" if b["id"].startswith("spare_tote_") else "shelf"
        b["position_xyz"] = transform_point(b["position_xyz"], stations[group])
        b["rotation_xyzw"] = quat(stations[group]["yaw"])
        station_paths[b["prim_path"]] = group
    for p in native["products"] + native.get("inventory_products", []):
        group = "reserve" if p["belongs_to"].startswith("spare_tote_") else "shelf"
        # Goods keep their rigid dimensions and exact local offsets in the tote.
        owner = bins[p["belongs_to"]]
        local = p.get("position_local_xyz", [0.0, 0.0, 0.0])
        yaw = stations[group]["yaw"]
        c, s = math.cos(yaw), math.sin(yaw)
        p["position_xyz"] = [
            owner["position_xyz"][0] + c * local[0] - s * local[1],
            owner["position_xyz"][1] + s * local[0] + c * local[1],
            owner["position_xyz"][2] + local[2],
        ]
        p["rotation_xyzw"] = quat(yaw)
        station_paths[p["prim_path"]] = group
    for key, group in (
        ("target_slot", "shelf"),
        ("old_tote_destination", "destination"),
        ("spare_stack", "reserve"),
        ("terminal", "terminal"),
    ):
        r = native["regions"][key]
        if family and family["family_id"] != "source" and key == "old_tote_destination":
            label_anchor = [family["preplacement_fixture"]["position_xyz"][0],
                            r["label_surface_world_y_m"], r["center_xyz"][2]]
            r["label_surface_world_xy_m"] = transform_point(label_anchor, stations[group])[:2]
        r["center_xyz"] = transform_point(r["center_xyz"], stations[group])
        if "physical_support_center_xyz" in r:
            r["physical_support_center_xyz"] = transform_point(
                r["physical_support_center_xyz"], stations[group]
            )
        # A rotated label is an oriented surface; its former world-y scalar
        # cannot represent it. The compiler measures label_local_pose from USD.
        r.pop("label_surface_world_y_m", None)
        r["yaw_rad"] = stations[group]["yaw"]
        station_paths[r["prim_path"]] = group
    for slot in slots:
        slot["center_xyz"] = transform_point(slot["center_xyz"], stations["shelf"])
        slot["support_height_m"] += stations["shelf"]["height_delta"]
        slot["yaw_rad"] = stations["shelf"]["yaw"]
    native["task_spec"]["regions"] = copy.deepcopy(native["regions"])
    native["seed"] = seed
    native["procedural_scene"] = {
        "profile": profile,
        "seed_policy_version": "seed_policy_v2",
        "candidate_index": candidate_index,
        "qualified": False,
    }
    spec["task_binding"]["station_paths"] = station_paths
    source_hash = spec["task_binding"]["source"]["stage_sha256"]
    for f in native["fixtures"]:
        role = (
            "shelf"
            if f["id"] == "TargetRack"
            else "fixture"
            if f["id"]
            in {
                "DispatchTable",
                "ReservePallet",
                "WMSCart",
                "Monitor",
                "Keyboard",
                "DenseShelfDeck0",
                "DenseShelfDeck1",
            }
            else "distractor"
        )
        spec["entities"].append(
            entity(
                f["id"],
                role,
                f["prim_path"],
                f["position_xyz"],
                quat(math.radians(f["yaw_degrees"])),
                (family["asset"]["geometry"]["asset_sha256"]
                 if family and family["family_id"] != "source" and f["id"] == "DispatchTable"
                 else source_hash),
                geometry={
                    "source_dimensions": f.get("dimensions_xyz"),
                    "deform_static": True,
                    "station": station_paths[f["prim_path"]],
                    **({"fixture_sku": family["family_id"],
                        "natural_dimensions": f["dimensions_xyz"]}
                       if family and f["id"] == "DispatchTable" else {}),
                },
            )
        )
    for b in native["bins"]:
        spec["entities"].append(
            entity(
                b["id"],
                "tote",
                b["prim_path"],
                b["position_xyz"],
                b["rotation_xyzw"],
                source_hash,
                dynamic=True,
                mass=b["mass_kg"],
                geometry={
                    "half_extents": b["half_extents_xyz"],
                    "physical_id": b.get("physical_tote_id", b["id"]),
                },
            )
        )
        spec["inventory"]["barcodes"][b["id"]] = b["code"]
    for p in native["products"] + native.get("inventory_products", []):
        spec["entities"].append(
            entity(
                p["id"],
                "goods",
                p["prim_path"],
                p["position_xyz"],
                p["rotation_xyzw"],
                source_hash,
                dynamic=True,
                mass=p["mass_kg"],
                geometry={
                    "half_extents": p["half_extents_xyz"],
                    "physical_id": p.get("physical_product_id", p["id"]),
                },
            )
        )
        spec["inventory"]["owners"][p["id"]] = p["belongs_to"]
    for key in ("target_slot", "old_tote_destination", "terminal"):
        r = native["regions"][key]
        role = {"old_tote_destination": "destination"}.get(key, key)
        spec["entities"].append(
            entity(
                key,
                role,
                r["prim_path"],
                r["center_xyz"],
                quat(r["yaw_rad"]),
                source_hash,
                geometry={
                    "half_extents": r["half_extents_xyz"],
                    "nonphysical_region": True,
                    **({"deform_static": True, "station": "terminal"} if key == "terminal" else {}),
                },
            )
        )
        spec["inventory"]["barcodes"][key] = r.get("code", key)
    spec["role_bindings"] = {
        "target_slot": ["target_slot"],
        "loaded_tote": ["loaded_tote"],
        "target_goods": native["task_spec"]["goal"]["product_ids"],
        "old_tote_destination": ["old_tote_destination"],
        "spare_totes": native["task_spec"]["goal"]["spare_bin_ids"],
        "terminal": ["terminal"],
    }
    spec["inventory"]["target_entity_ids"] = spec["role_bindings"]["target_goods"][:]
    spec["visual"]["fixture_material_policy"] = "preserve_source_PBR"
    spec["streams"]["appearance"]["enabled"] = False
    spec["visual"]["lighting_multiplier"] = streams.rng("lighting").uniform(0.9, 1.1)
    spawn = streams.rng("robot_initial")
    native["robot"]["position_xyz"][0] += spawn.uniform(
        -params["translation_m"], params["translation_m"]
    )
    spec["initialization"]["robot"] = copy.deepcopy(native["robot"])
    from .clutter import sample_clutter

    sample_clutter(spec, streams)
    return spec
