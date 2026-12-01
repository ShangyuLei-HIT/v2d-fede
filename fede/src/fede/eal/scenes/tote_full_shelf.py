"""Frozen full-shelf inventory and physical capacity for continuous exchanges.

This is initial scene construction. It never changes an executing episode and
does not certify reachability or completion from authored geometry.
"""
from __future__ import annotations

import copy
import math

from .catalog import entity


def prepare_full_shelf_spec(spec):
    """Return a fresh eight-slot scene with one distinct spare per original.

    Five reserve totes and three pallets are cloned from existing physical
    ingredients. A second dispatch table gives eight separate placement cells.
    Original shelf heights, products and physical identities are preserved.
    """
    spec = copy.deepcopy(spec)
    if spec["task"]["id"] != "tote_exchange":
        raise ValueError("full-shelf construction requires the tote task")
    binding = spec["task_binding"]
    native = binding["native_manifest"]
    if native["task_spec"]["goal"].get("targets"):
        return spec
    # Narrow dispatch SKUs sampled for a single exchange cannot accommodate
    # four simultaneous tote footprints. Long scenes use the installed source
    # table at its natural dimensions, with the same sampled rigid transform.
    from .catalog import ROOT, load_source
    from .tote import transform_point, quat

    _, source_native = load_source("tote_exchange", ROOT / binding["source"]["path"])
    source_table = next(f for f in source_native["fixtures"] if f["id"] == "DispatchTable")
    station = binding["station_transforms"]["destination"]
    # Keep the south-side loaded parking stroke clear of the installed WMS
    # cart. This is a rigid physical fixture translation, with its existing
    # marker and supports transformed through the same station frame.
    station["translation"][1] += .25
    restored_table = copy.deepcopy(source_table)
    restored_table["position_xyz"] = transform_point(source_table["position_xyz"], station)
    restored_table["yaw_degrees"] = source_table.get("yaw_degrees", 0.) + math.degrees(station["yaw"])
    native["fixtures"] = [restored_table if f["id"] == "DispatchTable" else f for f in native["fixtures"]]
    restored_region = copy.deepcopy(source_native["regions"]["old_tote_destination"])
    restored_region["center_xyz"] = transform_point(restored_region["center_xyz"], station)
    restored_region["yaw_rad"] = station["yaw"]
    restored_region.pop("label_surface_world_y_m", None)
    native["regions"]["old_tote_destination"] = restored_region
    old_family = binding.pop("fixture_sku", None)
    for record in spec["entities"]:
        if record["entity_id"] == "DispatchTable":
            record.update(position=restored_table["position_xyz"], orientation=quat(station["yaw"]),
                          asset_sha256=binding["source"]["stage_sha256"])
            record["geometry"] = {"source_dimensions": source_table["dimensions_xyz"],
                                  "deform_static": True, "station": "destination"}
        elif record["entity_id"] == "old_tote_destination":
            record.update(position=restored_region["center_xyz"], orientation=quat(station["yaw"]))
    bins = {b["id"]: b for b in native["bins"]}
    # The installed source workcell intentionally contains only three empty
    # reserve totes.  A full eight-slot exchange needs one replacement for
    # every physical shelf slot; record that expansion explicitly instead of
    # silently turning the source inventory into an eight-tote scene.
    source_spare_ids = sorted(
        b["id"] for b in bins.values() if b["id"].startswith("spare_tote_")
    )
    if len(source_spare_ids) != 3:
        raise ValueError("full-shelf source scene must contain exactly three reserve totes")
    shelf = sorted((b for b in bins.values() if b.get("shelf_slot_id")),
                   key=lambda b: b["shelf_slot_id"])
    if len(shelf) != 8:
        raise ValueError("full-shelf benchmark requires eight physical originals")
    entities = {e["entity_id"]: e for e in spec["entities"]}
    fixtures = {f["id"]: f for f in native["fixtures"]}
    regions = native["regions"]
    additions = []
    clones = []

    def clone_entity(identity, template, position, role):
        original = entities[template]
        path = original["prim_path"].rsplit("/", 1)[0] + "/" + identity
        additions.append(entity(identity, role, path, position, original["orientation"],
                                original["asset_sha256"],
                                dynamic=original["physics"]["dynamic"],
                                mass=original["physics"].get("mass_kg"),
                                geometry=copy.deepcopy(original["geometry"])))
        additions[-1]["geometry"].pop("deform_static", None)
        clones.append({"source_prim_path": original["prim_path"], "prim_path": path})
        return path

    # Preserve source table geometry; four disjoint tote footprints fit on each.
    table = fixtures["DispatchTable"]
    # The auxiliary table's north service edge otherwise meets the WMS cart.
    # The industrial hall has a continuous native floor beyond the open front
    # of the source workcell; no floor or original rack geometry is moved.
    second_position = [table["position_xyz"][0], -4.25, table["position_xyz"][2]]
    path = clone_entity("FullShelfDispatchTable", "DispatchTable", second_position, "fixture")
    second = copy.deepcopy(table)
    second.update(id="FullShelfDispatchTable", prim_path=path, position_xyz=second_position)
    native["fixtures"].append(second)
    # Reuse the source table's real leveling-pad construction at the same
    # sampled height. Moving only the cloned root would leave its feet above
    # the floor whenever the source dispatch station has positive shims.
    auxiliary_station = copy.deepcopy(station)
    auxiliary_station["translation"] = [
        second_position[axis] - source_table["position_xyz"][axis] for axis in range(2)]
    binding["station_transforms"]["full_shelf_auxiliary_dispatch"] = auxiliary_station
    additions[-1]["geometry"].update(deform_static=True, station="full_shelf_auxiliary_dispatch")
    # Reserve locations are separate supports, so removing one stack cannot
    # invalidate support inference for a neighbouring replacement.
    pallet = fixtures["ReservePallet"]
    supports = [pallet]
    for index, xy in enumerate(((-4.15, -1.35), (-2.8, -3.4), (-4.15, -3.4)), 2):
        identity = f"FullShelfReserve{index}"
        position = [*xy, pallet["position_xyz"][2]]
        path = clone_entity(identity, "ReservePallet", position, "fixture")
        row = copy.deepcopy(pallet)
        row.update(id=identity, prim_path=path, position_xyz=position)
        native["fixtures"].append(row)
        supports.append(row)
    template = bins["spare_tote_01"]
    for index in range(4, 9):
        identity = f"spare_tote_{index:02d}"
        row = copy.deepcopy(template)
        path = clone_entity(identity, "spare_tote_01", template["position_xyz"], "tote")
        row.update(id=identity, prim_path=path, physical_tote_id=identity,
                   code="TOTE-SPARE-TOTE-" + f"{index:02d}")
        native["bins"].append(row)
        bins[identity] = row
        native["bin_geometry"][identity] = copy.deepcopy(native["bin_geometry"]["spare_tote_01"])
    additions_by_id = {e["entity_id"]: e for e in additions}
    spare_ids = [f"spare_tote_{i:02d}" for i in range(1, 9)]
    reserve_by_spare = {}
    # Two vertically stacked totes per support, each stack below 1.2 m.
    half_z = template["half_extents_xyz"][2]
    for index, identity in enumerate(spare_ids):
        support = supports[index // 2]
        support_top = support["position_xyz"][2] + support["dimensions_xyz"][2] / 2
        position = [support["position_xyz"][0], support["position_xyz"][1],
                    support_top + half_z + index % 2 * (2 * half_z - .004)]
        bins[identity]["position_xyz"] = position
        # North stacks face north, south stacks face south. Both actual tote
        # bodies and their attached code surfaces rotate; facing all four
        # stacks south blocks the north pair behind the south pallets.
        rotation = [0., 0., 1., 0.] if index // 2 < 2 else [0., 0., 0., 1.]
        bins[identity]["rotation_xyzw"] = rotation
        record = entities.get(identity, additions_by_id.get(identity))
        record.update(position=position, orientation=rotation[:])
        reserve = f"full_shelf_reserve_{index // 2 + 1:02d}"
        if reserve not in regions:
            regions[reserve] = {"id": reserve, "prim_path": support["prim_path"],
                                "support_prim_path": support["prim_path"],
                                "center_xyz": [*position[:2], support_top],
                                "half_extents_xyz": [.45, .59, .02], "yaw_rad": 0.}
        reserve_by_spare[identity] = reserve
    products = native["products"] + native.get("inventory_products", [])
    native["products"], native["inventory_products"] = products, []
    native["product_geometry"] = {
        p["id"]: {"half_extents": p["half_extents_xyz"]} for p in products}
    slot_by_id = {s["id"]: s for s in native["inventory_layout"]["shelf_slots"]}
    targets = []
    source_hash = binding["source"]["stage_sha256"]
    for index, old in enumerate(shelf):
        slot = slot_by_id[old["shelf_slot_id"]]
        slot_id = slot["id"]
        regions[slot_id] = {"id": slot_id,
            "prim_path": "/World/Task/Regions/" + slot_id,
            "support_prim_path": slot["support_prim_path"],
            "center_xyz": slot["center_xyz"][:], "half_extents_xyz": [.055, .045, .025],
            "yaw_rad": slot.get("yaw_rad", 0.), "code": slot["slot_code"]}
        clones.append({"source_prim_path": regions["target_slot"]["prim_path"],
                       "prim_path": regions[slot_id]["prim_path"]})
        support = table if index < 4 else second
        cell = index % 4
        support_yaw = math.radians(support.get("yaw_degrees", 0.))
        dx, dy = (-.4 if cell % 2 == 0 else .4), (-.28 if cell // 2 == 0 else .28)
        center = [support["position_xyz"][0] + math.cos(support_yaw) * dx - math.sin(support_yaw) * dy,
                  support["position_xyz"][1] + math.sin(support_yaw) * dx + math.cos(support_yaw) * dy,
                  regions["old_tote_destination"]["center_xyz"][2]]
        # The two rows are approached from opposite physical table edges.
        # This is also the commanded tote orientation: its actual local code
        # surface faces that edge after placement, and scan planning resolves
        # the measured label through this same region transform.
        yaw = support_yaw + (math.pi if cell // 2 else 0.)
        destination = f"full_shelf_destination_{index + 1:02d}"
        regions[destination] = {"id": destination,
            "prim_path": "/World/Task/Regions/" + destination,
            "support_prim_path": support["prim_path"],
            "center_xyz": center, "half_extents_xyz": [.035, .035, .025],
            "yaw_rad": yaw, "support_yaw_rad": support_yaw,
            "code": f"DISPATCH-FULL-{index + 1:02d}"}
        for identity, role in ((slot_id, "target_slot"), (destination, "destination")):
            region = regions[identity]
            additions.append(entity(identity, role, region["prim_path"], region["center_xyz"],
                                    [0., 0., math.sin(region["yaw_rad"] / 2), math.cos(region["yaw_rad"] / 2)],
                                    source_hash, geometry={"half_extents": region["half_extents_xyz"],
                                                          "nonphysical_region": True}))
        replacement = spare_ids[index]
        targets.append({"slot_id": slot_id, "old_bin_id": old["id"],
                        "destination_id": destination, "reserve_id": reserve_by_spare[replacement],
                        "terminal_id": "terminal", "spare_bin_ids": [replacement],
                        "product_ids": [p["id"] for p in products if p["belongs_to"] == old["id"]]})
    native["task_spec"]["goal"].update(targets=targets, spare_bin_ids=spare_ids,
                                          product_ids=[p["id"] for p in products])
    native["task_spec"]["full_shelf_old_tote_delivery"] = {
        "schema": "fede.eal.old_tote_delivery.v1",
        "region_ids": [t["destination_id"] for t in targets],
        "capacity": len(targets),
        "assignment": {t["old_bin_id"]: t["destination_id"] for t in targets},
        "sequential": True,
        "native_execution_verified": False,
    }
    for key in ("regions", "bin_geometry", "product_geometry"):
        native["task_spec"][key] = copy.deepcopy(native[key])
    native["inventory_layout"].update(
        reserve_tote_count=8,
        source_reserve_tote_count=len(source_spare_ids),
        replacement_tote_count=len(spare_ids),
        cloned_replacement_tote_count=len(spare_ids) - len(source_spare_ids),
        old_tote_delivery_count=len(targets),
    )
    native["scan_contract"]["spare_codes"] = {i: bins[i]["code"] for i in spare_ids}
    binding["full_shelf"] = {"schema": "fede.eal.full_shelf_assembly.v1", "clones": clones,
                            "native_reachability_verified": False,
                            "target_count": 8, "continuous_episode": True,
                            "dispatch_selection": {"family_id": "source", "reason": "eight_tote_physical_capacity",
                                                   "single_target_sampled_family": old_family.get("family_id") if old_family else None},
                            "capacity_service_layout": {
                                "original_dispatch_y_shift_m": .25,
                                "auxiliary_dispatch_world_y_m": -4.25,
                                "opposite_dispatch_rows": True,
                                "north_reserve_totes_face_north": True,
                                "native_access_verified": False},
                            # Each target's dispatch cell is an authored,
                            # independently labelled delivery space for the
                            # removed tote.  The cells are used sequentially;
                            # no state is teleported between exchanges.
                            "old_tote_delivery": {
                                "schema": "fede.eal.old_tote_delivery.v1",
                                "region_ids": [t["destination_id"] for t in targets],
                                "capacity": len(targets),
                                "assignment": {
                                    t["old_bin_id"]: t["destination_id"] for t in targets
                                },
                                "sequential": True,
                                "native_execution_verified": False,
                            }}
    spec["entities"].extend(additions)
    spec["role_bindings"].update(target_slot=[t["slot_id"] for t in targets],
        loaded_tote=[t["old_bin_id"] for t in targets], target_goods=[p["id"] for p in products],
        old_tote_destination=[t["destination_id"] for t in targets], spare_totes=spare_ids)
    spec["inventory"]["target_entity_ids"] = [p["id"] for p in products]
    # The legacy designated-slot entity is an alias of one physical shelf slot.
    spec["inventory"]["barcodes"].pop("target_slot", None)
    for identity in spare_ids:
        spec["inventory"]["barcodes"][identity] = bins[identity]["code"]
    for t in targets:
        spec["inventory"]["barcodes"][t["slot_id"]] = regions[t["slot_id"]]["code"]
    from .clutter import _footprint
    from .tote_lift import resample_reserved_clutter

    reservations = binding.setdefault("additional_clutter_reservations", [])
    for fixture in native["fixtures"]:
        if fixture["id"].startswith("FullShelf") or fixture["id"] == "DispatchTable":
            reservations.append(_footprint(fixture["position_xyz"], fixture["dimensions_xyz"],
                                          math.radians(fixture.get("yaw_degrees", 0.))))
    # Protect the actual front service corridors as well as pallet/table
    # footprints. All other static fixtures remain present and are checked by
    # the public route preflight and native contacts; only seeded clutter is
    # resampled before initial construction.
    for support_index, support in enumerate(supports):
        direction = 1. if support_index < 2 else -1.
        center = support["position_xyz"]
        endpoints = [[center[0], center[1] + direction * distance] for distance in (.7, 1.65)]
        reservations.append([[min(p[axis] for p in endpoints) - .83 for axis in range(2)],
                             [max(p[axis] for p in endpoints) + .83 for axis in range(2)]])
    for target in targets:
        region = regions[target["destination_id"]]
        front = [math.sin(region["yaw_rad"]), -math.cos(region["yaw_rad"])]
        endpoints = [[region["center_xyz"][axis] + front[axis] * distance for axis in range(2)]
                     for distance in (.7, 1.65)]
        reservations.append([[min(p[axis] for p in endpoints) - .83 for axis in range(2)],
                             [max(p[axis] for p in endpoints) + .83 for axis in range(2)]])
    resample_reserved_clutter(spec, phase=("full_shelf_capacity_and_elevation_v1"
        if binding.get("elevation_station") else "full_shelf_capacity_floor_only_v1"))
    if binding.get("elevation_station"):
        from .tote_lift import elevation_sweep_report

        report = elevation_sweep_report(spec)
        if not report["valid"]:
            raise ValueError("full-shelf equipment blocks elevation sweep: " + str(report["collisions"]))
        binding["elevation_station_sweep"] = report
    return spec


def full_shelf_binding_report(native):
    """Check authored capacity and identity; keep runtime reach unqualified."""
    from .tote_floor_reach import validate_floor_projection
    # A compiled manifest contains measured float32 USD poses; the authoring
    # input geometry hash is checked before compilation, while this report
    # validates capacity and the frozen requested/selected identity partition.
    projection = validate_floor_projection(native["task_spec"])
    selected_goal = native["task_spec"]["goal"]
    goal = projection["requested_goal"] if projection else selected_goal
    targets = goal.get("targets", [])
    errors = []
    layout = native.get("inventory_layout", {})
    if len(layout.get("shelf_slots", [])) != 8:
        errors.append("eight_physical_shelf_slots_required")
    # A source scene has three reserve totes; the long benchmark must expose
    # eight distinct replacement identities after authoring the five missing
    # physical totes.  This catches the old single-task scene accidentally
    # being reused as the long task.
    if layout.get("source_reserve_tote_count") != 3:
        errors.append("three_source_reserve_totes_required")
    if layout.get("replacement_tote_count") != 8:
        errors.append("eight_replacement_totes_required")
    if layout.get("cloned_replacement_tote_count") != 5:
        errors.append("five_cloned_replacement_totes_required")
    delivery = native.get("task_spec", {}).get("full_shelf_old_tote_delivery")
    if delivery is None:
        # The assembly metadata is kept on the outer binding by the compiler;
        # callers that only have the native manifest still get a conservative
        # identity check below.
        delivery = native.get("full_shelf_old_tote_delivery")
    for key in ("slot_id", "old_bin_id", "destination_id"):
        if len({t[key] for t in targets}) != 8:
            errors.append("eight_distinct_" + key + "_required")
    spares = [s for t in targets for s in t["spare_bin_ids"]]
    if len(spares) != 8 or len(set(spares)) != 8:
        errors.append("eight_distinct_spares_required")
    products = [p for t in targets for p in t["product_ids"]]
    if set(products) != set(goal["product_ids"]) or len(products) != len(set(products)):
        errors.append("product_ownership_not_a_partition")
    delivery_ids = [t.get("old_tote_delivery_id", t.get("destination_id")) for t in targets]
    if len(delivery_ids) != 8 or len(set(delivery_ids)) != 8:
        errors.append("eight_distinct_old_tote_delivery_spaces_required")
    if delivery is not None:
        expected = [t.get("destination_id") for t in targets]
        if delivery.get("capacity") != 8 or delivery.get("region_ids") != expected:
            errors.append("old_tote_delivery_capacity_or_assignment_mismatch")
        assignment = delivery.get("assignment", {})
        if assignment != {t.get("old_bin_id"): t.get("destination_id") for t in targets}:
            errors.append("old_tote_delivery_identity_mismatch")
    bins = {b["id"]: b for b in native["bins"]}
    fixtures = {f["prim_path"]: f for f in native["fixtures"]}
    occupied = []
    for target in targets:
        region = native["regions"].get(target["destination_id"])
        if region is None or target["old_bin_id"] not in bins:
            errors.append("destination_or_original_missing")
            continue
        support = fixtures.get(region["support_prim_path"])
        if support is None:
            errors.append("destination_physical_support_missing")
            continue
        yaw = math.radians(support.get("yaw_degrees", 0.))
        delta = [region["center_xyz"][i] - support["position_xyz"][i] for i in range(2)]
        local = [math.cos(yaw) * delta[0] + math.sin(yaw) * delta[1],
                 -math.sin(yaw) * delta[0] + math.cos(yaw) * delta[1]]
        half = bins[target["old_bin_id"]]["half_extents_xyz"]
        tolerance = region["half_extents_xyz"]
        if any(abs(local[i]) + half[i] + tolerance[i] > support["dimensions_xyz"][i] / 2
               for i in range(2)):
            errors.append("destination_footprint_exceeds_physical_support")
        footprint = [half[i] + tolerance[i] for i in range(2)]
        for previous in occupied:
            if (previous["support"] == region["support_prim_path"]
                    and all(abs(local[i] - previous["center"][i]) < footprint[i] + previous["half"][i]
                            for i in range(2))):
                errors.append("destination_footprints_overlap")
        occupied.append({"support": region["support_prim_path"], "center": local, "half": footprint})
    return {"schema": "fede.eal.full_shelf_binding.v1", "valid": not errors,
            "errors": errors, "target_count": len(targets), "spare_count": len(set(spares)),
            "destination_capacity": len({t["destination_id"] for t in targets}),
            "old_tote_delivery_capacity": len(set(delivery_ids)),
            "source_reserve_tote_count": layout.get("source_reserve_tote_count"),
            "replacement_tote_count": layout.get("replacement_tote_count"),
            "blockers": [{"code": reason} for reason in errors] +
                        [{"code": "all_shelf_levels_reachability_not_qualified"}],
            "native_execution_verified": False, "reachability_verified": False,
            **({"evaluation_scope":projection["evaluation_scope"],
                "selected_target_count":len(projection["selected_targets"]),
                "requested_target_count":len(targets),"skipped_targets":projection["skipped_targets"]}
               if projection else {})}


def compile_full_shelf(stage, spec, destination):
    """Materialize frozen clones and missing logical regions before placement."""
    assembly = spec["task_binding"].get("full_shelf")
    if not assembly:
        return
    from pathlib import Path
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    from PIL import Image, ImageDraw, ImageFont
    import qrcode
    from logistics_benchmark.tools.isaac_scene_geometry import preview_material

    layer = stage.GetRootLayer()
    for row in assembly["clones"]:
        if stage.GetPrimAtPath(row["prim_path"]):
            raise ValueError("full-shelf clone identity already exists")
        if not Sdf.CopySpec(layer, row["source_prim_path"], layer, row["prim_path"]):
            raise ValueError("full-shelf physical ingredient clone failed")
    native = spec["task_binding"]["native_manifest"]
    for region in native["regions"].values():
        if not stage.GetPrimAtPath(region["prim_path"]):
            UsdGeom.Xform.Define(stage, region["prim_path"])
            bounds = UsdGeom.Cube.Define(stage, region["prim_path"] + "/LogicalBounds")
            bounds.CreateSizeAttr(2.)
            bounds.AddScaleOp().Set(Gf.Vec3d(*region["half_extents_xyz"]))
            bounds.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    # Regenerate visible code textures, so added labels agree with the scanner's
    # authored identity instead of merely mutating a private attribute.
    output = Path(destination) / "labels"
    output.mkdir(exist_ok=True)
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 46) if font_path.exists() else ImageFont.load_default()
    for item in native["bins"]:
        if item["id"] not in {"spare_tote_04", "spare_tote_05", "spare_tote_06", "spare_tote_07", "spare_tote_08"}:
            continue
        code = item["code"]
        picture = Image.new("RGB", (768, 384), (244, 242, 228))
        ImageDraw.Draw(picture).text((28, 20), code, font=font, fill=(15, 20, 25))
        picture.paste(qrcode.make(code).convert("RGB").resize((248, 248), Image.Resampling.NEAREST), (260, 108))
        picture.save(output / (code + ".png"))
        material = preview_material(stage, "/World/Looks/Code_" + code.replace("-", "_"),
                                    (1., 1., 1.), texture="labels/" + code + ".png")
        label = stage.GetPrimAtPath(item["prim_path"] + "/ToteCode")
        if not label:
            raise ValueError("cloned reserve tote has no physical code surface")
        label.CreateAttribute("eal:barcode", Sdf.ValueTypeNames.String).Set(code)
        UsdShade.MaterialBindingAPI.Apply(label).Bind(material)
