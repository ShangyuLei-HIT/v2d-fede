"""Source-owned common service geometry and reproducible clutter reservations."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path


RECIPE_PATH = Path(__file__).resolve().parents[4] / "configs/eal/tote_service_layout_v1.json"


def _clutter_identity(spec):
    return {e["entity_id"]: (e["asset_id"], e["asset_sha256"], e["physics"],
            e["geometry"]["dimensions_m"]) for e in spec["entities"]
            if e["geometry"].get("simready_clutter")}


def prepare_service_layout_spec(spec):
    """Move whole fixed tables, retain original rack/cargo, then replay clutter.

    The six pinned world presets retain their measured reservation rectangles.
    A preset is valid only for its exact original inventory and table frames.
    Unknown seeds receive a declared geometric reservation; their feasibility
    must be checked independently rather than inheriting the preset evidence.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ..common_access_workstations import expected_geometry
    from .catalog import digest
    from .clutter import _footprint
    from .tote_access import original_inventory_fingerprint
    from .tote_lift import elevation_sweep_report, resample_reserved_clutter

    s = copy.deepcopy(spec)
    binding = s["task_binding"]
    assembly = binding["common_access_workstations"]
    if "service_layout_recipe" in assembly:
        return s
    if "test_service_layout_candidate" in assembly:
        raise ValueError("an existing experimental service layout cannot be silently translated twice")
    recipe = json.loads(RECIPE_PATH.read_text())
    native = binding["native_manifest"]
    original_inventory = original_inventory_fingerprint(native)
    original_clutter = _clutter_identity(s)
    is_long = bool(native["task_spec"]["goal"].get("targets"))
    # The historical presets include the removed lift's station translations
    # and clutter reservations. A floor-only world must calculate its own
    # reservations instead of borrowing those measurements by seed alone.
    has_elevation = bool(binding.get("elevation_station"))
    preset = recipe["presets_by_episode_seed"].get(str(s["episode_seed"])) if has_elevation else None
    tables = [c for c in assembly["workstations"] if c["kind"] == "dispatch_table"]
    if preset is not None:
        if preset["long_task"] != is_long or preset["original_inventory_sha256"] != original_inventory:
            raise ValueError("service reservation preset no longer matches its frozen world inventory")
        other_fixtures = [f for f in native["fixtures"]
                          if f["id"] not in {"DispatchTable", "FullShelfDispatchTable"}]
        if (preset["clutter_identity_asset_physics_dimensions_sha256"] != digest(original_clutter)
                or preset["non_dispatch_fixed_fixtures_sha256"] != digest(other_fixtures)):
            raise ValueError("service reservation preset clutter or fixed fixture identities differ")
        expected = {c["station_id"]: c for c in preset["dispatch_table_frames_before_service_layout"]}
        if set(expected) != {c["station_id"] for c in tables}:
            raise ValueError("service reservation preset table roster differs")
        for c in tables:
            p = expected[c["station_id"]]
            if (not np.allclose(c["center_xy_m"], p["center_xy_before_service_layout_m"], atol=1e-12, rtol=0.)
                    or c["dimensions_xy_m"] != p["dimensions_xy_m"]
                    or c["yaw_rad"] != p["yaw_rad"] or c["top_z_m"] != p["top_z_m"]):
                raise ValueError("service reservation preset table frame differs")
    entities = {e["entity_id"]: e for e in s["entities"]}
    fixtures = {f["id"]: f for f in native["fixtures"]}
    regions = copy.deepcopy(native["regions"])
    reservations = binding.setdefault("additional_clutter_reservations", [])
    for c in tables:
        north = (recipe["main_table_north_m"] if c["station_id"] == "DispatchTable"
                 else -recipe["auxiliary_table_south_m"])
        delta = np.array([0., north, 0.])
        c["center_xy_m"] = (np.asarray(c["center_xy_m"]) + delta[:2]).tolist()
        geometry = expected_geometry(c)
        fixtures[c["station_id"]]["position_xyz"] = geometry["position_xyz"][:]
        fixtures[c["station_id"]]["derived_geometry"]["parameters"] = copy.deepcopy(c)
        entity = entities[c["station_id"]]
        entity["position"] = geometry["position_xyz"][:]
        entity["geometry"]["common_access_workstation"] = copy.deepcopy(c)
        entity["asset_sha256"] = digest(c)
        for region in regions.values():
            if region.get("support_prim_path") != c["root_prim_path"]:
                continue
            region["center_xyz"] = (np.asarray(region["center_xyz"]) + delta).tolist()
            for key in ("physical_support_center_xyz", "label_surface_world_xyz"):
                if key in region:
                    region[key] = (np.asarray(region[key]) + delta).tolist()
            if not is_long and region["id"] == native["task_spec"]["goal"]["destination_id"]:
                local_xy = recipe["short_placement_table_local_xy"]
                xy = np.asarray(c["center_xy_m"]) + Rotation.from_euler("z", c["yaw_rad"]).apply([*local_xy, 0.])[:2]
                region["center_xyz"] = [*xy.tolist(), region["center_xyz"][2]]
            if region["id"] in entities:
                entities[region["id"]]["position"] = region["center_xyz"][:]
        reservations.append(_footprint(geometry["position_xyz"], geometry["dimensions_xyz"], c["yaw_rad"]))
    native["regions"] = regions
    native["task_spec"]["regions"] = copy.deepcopy(regions)
    for replacement in assembly["replacements"]:
        replacement["config"] = copy.deepcopy(next(c for c in assembly["workstations"]
            if c["station_id"] == replacement["entity_id"]))
    if preset is not None:
        service = copy.deepcopy(preset["service_reservations"])
    else:
        # An explicit broad authored corridor for unmeasured worlds. It changes
        # placement of clutter, never its identity or the robot/task boundaries.
        radius = recipe["service_reservation_radius_m"]
        destinations = {t["destination_id"] for t in native["task_spec"]["goal"].get("targets", [])}
        destinations.add(native["task_spec"]["goal"]["destination_id"])
        service = []
        for identity in sorted(destinations):
            region = regions[identity]
            angle = region.get("yaw_rad", 0.)
            front = np.array([math.sin(angle), -math.cos(angle)])
            point = np.asarray(region["center_xyz"][:2])
            cloud = np.asarray([point, point + recipe["unknown_seed_service_far_reservation_m"] * front])
            service.append({"region_id": identity, "bounds_world_xy": [
                (cloud.min(0)-radius).tolist(), (cloud.max(0)+radius).tolist()],
                "loaded_radius_with_stop_and_map_guard_m": radius})
    for row in service:
        reservations.append(copy.deepcopy(row["bounds_world_xy"]))
    assembly["service_layout_recipe"] = {"schema": recipe["schema"], "recipe_sha256": digest(recipe),
        "preset_matches_frozen_world": preset is not None,
        "main_north_m": recipe["main_table_north_m"], "auxiliary_south_m": recipe["auxiliary_table_south_m"],
        "short_placement_table_local_xy": recipe["short_placement_table_local_xy"][:],
        "service_reservations": service, "native_qualified": False}
    if not has_elevation:
        assembly["service_layout_recipe"]["layout_context"] = "floor_only_no_elevation"
        assembly["service_layout_recipe"]["legacy_elevation_presets_used"] = False
    resample_reserved_clutter(s, phase="common_service_layout_v1")
    if original_clutter != _clutter_identity(s):
        raise ValueError("service layout must preserve every original clutter identity/asset/physics/dimension")
    if original_inventory != original_inventory_fingerprint(native):
        raise ValueError("service layout changed the original rack or registered goods")
    if has_elevation:
        sweep = elevation_sweep_report(s)
        if not sweep["valid"]:
            raise ValueError("service layout intersects the frozen machine sweep: " + str(sweep["collisions"]))
        binding["elevation_station_sweep"] = sweep
    return s
