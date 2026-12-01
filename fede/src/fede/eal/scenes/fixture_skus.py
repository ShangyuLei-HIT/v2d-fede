"""Hash-bound natural-size packing-table candidates; no global native approval.

Standard profiles select distinct catalog dimensions before per-scene native
qualification. The legacy development profile remains available. Geometry,
normals, UVs and vendor collision
approximations remain authored by the selected asset. Only a unit-conversion
wrapper and rigid placement are authored here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

SKUS = {
    "packing_c01": "SM_HeavyDutyPackingTable_C01_01",
    "packing_c02": "SM_HeavyDutyPackingTable_C02_01",
}


FROZEN_PHYSICS_SHA256 = {
    "packing_c01": "sha256:52c35a1bfd6623c51a7977c72c7747b6e9344fabca6ee2a10f043ed7bfb6b30e",
    "packing_c02": "sha256:7c7348b37d7be04eafabcaf20f1f5a05c7a9c0633bc1ba7048ff4fae2ba005c5",
}


def sha256(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bounds(stage, prim):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True
    )
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return [list(box.GetMin()), list(box.GetMax())]


def _top_plane_polygon(stage, mesh):
    """Read a connected top triangle/quad patch; reject holes and nonmanifolds.

    1e-4 source units (1 micrometre for these centimetre assets) only merges
    authored float noise. It is not a task tolerance or a native contact bound.
    """
    from collections import Counter, defaultdict

    from pxr import Gf, UsdGeom

    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    points = [matrix.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()]
    top = max(p[2] for p in points)
    inds = list(mesh.GetFaceVertexIndicesAttr().Get())
    offset = 0
    edges = Counter()
    coords = {}
    face_area = 0.0
    face_count = 0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        face = [points[i] for i in inds[offset : offset + n]]
        offset += n
        if len(face) < 3 or any(abs(p[2] - top) >= 1e-4 for p in face):
            continue
        area = (
            abs(
                sum(
                    face[i][0] * face[(i + 1) % len(face)][1]
                    - face[(i + 1) % len(face)][0] * face[i][1]
                    for i in range(len(face))
                )
            )
            / 2
        )
        if area <= 1e-5:
            continue
        face_area += area
        face_count += 1
        keys = [(round(p[0], 4), round(p[1], 4)) for p in face]
        for key, p in zip(keys, face):
            coords[key] = list(p)
        for i, a in enumerate(keys):
            b = keys[(i + 1) % len(keys)]
            if a != b:
                edges[tuple(sorted((a, b)))] += 1
    if not face_count or any(n > 2 for n in edges.values()):
        raise ValueError("no manifold planar top surface")
    graph = defaultdict(list)
    for (a, b), n in edges.items():
        if n == 1:
            graph[a].append(b)
            graph[b].append(a)
    if not graph or any(len(v) != 2 for v in graph.values()):
        raise ValueError("top support boundary is not a simple closed loop")
    start = min(graph)
    loop = [start]
    previous = None
    current = start
    while True:
        nxt = next(v for v in graph[current] if v != previous)
        if nxt == start:
            break
        if nxt in loop:
            raise ValueError("self intersecting support boundary")
        loop.append(nxt)
        previous, current = current, nxt
    if len(loop) != len(graph):
        raise ValueError("multiple support boundaries or hole")
    polygon = [coords[k] for k in loop]
    polygon_area = (
        abs(
            sum(
                polygon[i][0] * polygon[(i + 1) % len(polygon)][1]
                - polygon[(i + 1) % len(polygon)][0] * polygon[i][1]
                for i in range(len(polygon))
            )
        )
        / 2
    )
    if abs(polygon_area - face_area) > max(1e-4, polygon_area * 1e-6):
        raise ValueError("support triangle area does not match its boundary")
    turns = []
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % len(polygon)]
        c = polygon[(i + 2) % len(polygon)]
        v = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(v) > 1e-7:
            turns.append(v > 0)
    if turns and any(turns) and not all(turns):
        raise ValueError("nonconvex support needs dedicated binding")
    return polygon, top


def inspect_sku(asset_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(asset_path))
    if str(UsdGeom.GetStageUpAxis(stage)) != "Z":
        raise ValueError("SKU must be Z-up")
    mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    top_path = "/RootNode/Geometry/M_HeavyDutyPackingTable_C01_TableTop"
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(top_path))
    if not mesh or not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError("SKU support must have authored collision")
    polygon, top = _top_plane_polygon(stage, mesh)
    bb = _bounds(stage, stage.GetDefaultPrim())
    scale = lambda p: [float(v) * mpu for v in p]
    return {
        "sku_root": str(stage.GetDefaultPrim().GetPath()),
        "meters_per_unit": mpu,
        "asset_sha256": sha256(asset_path),
        "bounds_m": [scale(p) for p in bb],
        "dimensions_m": scale([bb[1][i] - bb[0][i] for i in range(3)]),
        "support_mesh": top_path,
        "support_top_m": top * mpu,
        "support_polygon_m": [scale(p) for p in polygon],
        "collision_profiles": [
            {
                "path": str(p.GetPath()),
                "approximation": str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()),
            }
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI)
        ],
    }


def _inside_convex(point, polygon):
    signs = []
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % len(polygon)]
        cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        if abs(cross) > 1e-9:
            signs.append(cross > 0)
    return bool(signs) and (all(signs) or not any(signs))


def destination_binding(native, geometry):
    """Derive target/label from real support while preserving task tolerances."""
    original = native["regions"]["old_tote_destination"]
    fixture = next(f for f in native["fixtures"] if f["id"] == "DispatchTable")
    if abs(float(fixture.get("yaw_degrees", 0))) > 1e-12:
        raise ValueError("apply SKU before procedural station yaw/translation")
    lower, upper = geometry["bounds_m"]
    center = [(lower[i] + upper[i]) / 2 for i in range(3)]
    polygon = [
        [p[0] - center[0], p[1] - center[1], p[2] - lower[2]] for p in geometry["support_polygon_m"]
    ]
    front = min(p[1] for p in polygon)
    outer = native["bin_geometry"]["loaded_tote"]["outer_half_extents"]
    margin = float(original["support_front_margin_m"])
    old_top = fixture["position_xyz"][2] + fixture["dimensions_xyz"][2] / 2
    clearance = original["center_xyz"][2] - old_top - outer[2]
    local = [
        0.0,
        front + outer[1] + margin,
        geometry["support_top_m"] - lower[2] + outer[2] + clearance,
    ]
    # Include the entire frozen success-region xy tolerance plus tote footprint.
    half = original["half_extents_xyz"]
    corners = [
        [local[0] + sx * (outer[0] + half[0]), local[1] + sy * (outer[1] + half[1])]
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]
    if not all(_inside_convex(p, polygon) for p in corners):
        raise ValueError(
            "whole tote plus unchanged task acceptance region does not fit actual planar support"
        )
    old_front = fixture["position_xyz"][1] - fixture["dimensions_xyz"][1] / 2
    label_offset = original["label_surface_world_y_m"] - old_front
    target = [
        fixture["position_xyz"][0] + local[0],
        fixture["position_xyz"][1] + local[1],
        local[2],
    ]
    result = copy.deepcopy(original)
    result.update(
        center_xyz=target,
        label_surface_world_y_m=fixture["position_xyz"][1] + lower[1] - center[1] + label_offset,
    )
    return {
        "region": result,
        "support_polygon_local_m": polygon,
        "center_local_m": local,
        "preserved_target_half_extents_xyz": half[:],
        "preserved_front_margin_m": margin,
        "preserved_contact_clearance_m": clearance,
        "preserved_label_front_offset_m": label_offset,
        "whole_tote_and_acceptance_region_inside_support": True,
        "scan_and_exit": {
            "sorting_scanner": "not_applicable_tote_destination",
            "conveyor_exit": "not_applicable_tote_destination",
            "tote_marker": "rigidly_repositioned_preserving_code_size_and_material",
        },
    }


def verify_asset_closure(asset_path, expected_files):
    """Verify every USD/MDL/texture byte from the frozen per-SKU catalog."""
    root = Path(asset_path).parent
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if not expected_files or set(expected_files) != actual:
        raise ValueError("SKU dependency closure file set changed")
    for relative, expected in expected_files.items():
        path = root / relative
        if path.resolve().is_relative_to(root.resolve()) is False or sha256(path) != expected:
            raise ValueError("SKU dependency bytes changed: " + relative)
    return True


def replace_destination(stage, native, asset_path, *, expected_files):
    """Replace only DispatchTable plus its region placement in a writable overlay.

    Caller must use an isolated overlay/copy, update source identity/closure/maps,
    and obtain fresh V1-V4/native/render/T1 witnesses before any production use.
    """
    from pxr import Gf, Sdf, UsdGeom

    verify_asset_closure(asset_path, expected_files)
    if sha256(asset_path) not in FROZEN_PHYSICS_SHA256.values():
        raise ValueError("SKU root bytes differ from the reviewed catalog")
    geometry = inspect_sku(asset_path)
    binding = destination_binding(native, geometry)
    fixture = next(f for f in native["fixtures"] if f["id"] == "DispatchTable")
    table = stage.GetPrimAtPath(fixture["prim_path"])
    if not table:
        raise ValueError("missing DispatchTable")
    old_children = [str(p.GetPath()) for p in table.GetChildren()]
    for path in old_children:
        stage.OverridePrim(path).SetActive(False)
    lower, upper = geometry["bounds_m"]
    center = [(lower[i] + upper[i]) / 2 for i in range(3)]
    table_center = [
        fixture["position_xyz"][0],
        fixture["position_xyz"][1],
        geometry["dimensions_m"][2] / 2,
    ]
    xform = UsdGeom.Xformable(table)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(*table_center))
    wrapper = UsdGeom.Xform.Define(stage, str(table.GetPath()) + "/NaturalSKU")
    wrapper.AddTranslateOp().Set(Gf.Vec3d(-center[0], -center[1], -center[2]))
    wrapper.AddScaleOp().Set(Gf.Vec3f(geometry["meters_per_unit"]))
    asset = UsdGeom.Xform.Define(stage, str(wrapper.GetPath()) + "/Asset")
    layer_path = stage.GetRootLayer().realPath
    reference = os.path.relpath(asset_path, Path(layer_path).parent) if layer_path else str(asset_path)
    asset.GetPrim().GetReferences().AddReference(reference)
    table.CreateAttribute("eal:fixture_sku_sha256", Sdf.ValueTypeNames.String).Set(
        geometry["asset_sha256"]
    )
    original = native["regions"]["old_tote_destination"]
    region = stage.GetPrimAtPath(original["prim_path"])
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(region)
    delta = [binding["region"]["center_xyz"][i] - original["center_xyz"][i] for i in range(3)]
    # Region wrapper contains its marker; move them together without recreating UVs.
    parent = UsdGeom.XformCache().GetLocalToWorldTransform(region.GetParent())
    world = Gf.Matrix4d(matrix)
    t = world.ExtractTranslation()
    world.SetRow(3, Gf.Vec4d(t[0] + delta[0], t[1] + delta[1], t[2] + delta[2], 1))
    rx = UsdGeom.Xformable(region)
    rx.ClearXformOpOrder()
    rx.AddTransformOp().Set(world * parent.GetInverse())
    # The task target follows the usable planar top. Its printed marker follows
    # the actual physical front, including the source label's 2 mm offset.
    label = stage.GetPrimAtPath(original["prim_path"] + "/LocationLabel")
    if not label:
        raise ValueError("missing physical destination barcode marker")
    desired_label_dy = (
        binding["region"]["label_surface_world_y_m"] - original["label_surface_world_y_m"]
    )
    lx = UsdGeom.Xformable(label)
    local = lx.GetLocalTransformation()
    parent_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(label.GetParent())
    correction = parent_matrix.GetInverse().TransformDir(
        Gf.Vec3d(0, desired_label_dy - delta[1], 0)
    )
    t = local.ExtractTranslation()
    local.SetRow(3, Gf.Vec4d(t[0] + correction[0], t[1] + correction[1], t[2] + correction[2], 1))
    lx.ClearXformOpOrder()
    lx.AddTransformOp().Set(local)
    updated = copy.deepcopy(native)
    changed = next(f for f in updated["fixtures"] if f["id"] == "DispatchTable")
    changed.update(
        asset=Path(asset_path).stem,
        position_xyz=table_center,
        dimensions_xyz=geometry["dimensions_m"],
        fixture_sku_sha256=geometry["asset_sha256"],
    )
    updated["regions"]["old_tote_destination"] = binding["region"]
    updated["task_spec"]["regions"] = copy.deepcopy(updated["regions"])
    record = {
        "geometry": geometry,
        "binding": binding,
        "disabled_old_children": old_children,
        "new_asset_prim": str(asset.GetPath()),
        "region_rigid_delta_m": delta,
        "native_certified": False,
        "map_rebuild_required": True,
        "visual_review_required": True,
    }
    return updated, record


def fingerprints(stage, root):
    """Exact mesh buffers, material inputs and physics opinions relative to root."""
    from pxr import Usd

    root = stage.GetPrimAtPath(root)
    base = str(root.GetPath())
    result = {}
    for p in Usd.PrimRange(root):
        rel = str(p.GetPath())[len(base) :]
        attrs = {
            a.GetName(): str(a.Get()).replace(base, "<ROOT>")
            for a in p.GetAttributes()
            if a.HasAuthoredValueOpinion()
        }
        # References only remap relationship/connection paths, not values.
        rels = {
            r.GetName(): [str(t).replace(base, "<ROOT>") for t in r.GetTargets()]
            for r in p.GetRelationships()
        }
        conns = {
            a.GetName(): [str(t).replace(base, "<ROOT>") for t in a.GetConnections()]
            for a in p.GetAttributes()
            if a.HasAuthoredConnections()
        }
        result[rel] = {
            "type": p.GetTypeName(),
            "apis": p.GetAppliedSchemas(),
            "attrs": attrs,
            "rels": rels,
            "connections": conns,
        }
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def compare_original_opinions(raw, stage, target_root):
    """Check every original opinion and winning binding after rigid composition.

    Additional portable nodes are allowed. Original MDL, mesh buffers, physics,
    metadata and connections must remain exact. This checks structure, not
    portable/MDL pixel equivalence or native cooked collision behavior.
    """
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    source_root = raw.GetDefaultPrim().GetPath()
    target_root = Sdf.Path(target_root)
    errors = []

    def mapped(path):
        return path.ReplacePrefix(source_root, target_root)

    def same_value(before, after):
        if isinstance(before, Sdf.AssetPath):
            if not isinstance(after, Sdf.AssetPath) or before.path != after.path:
                return False
            if before.resolvedPath or after.resolvedPath:
                return (bool(before.resolvedPath) and bool(after.resolvedPath)
                        and Path(before.resolvedPath).resolve() == Path(after.resolvedPath).resolve())
            return True  # Bare SDK MDL identifiers are separately closed and hash-bound.
        if isinstance(before, Sdf.Path):
            return mapped(before) == after
        if isinstance(before, dict):
            return isinstance(after, dict) and set(before) == set(after) and all(
                same_value(before[k], after[k]) for k in before)
        if isinstance(before, (str, int, float, bool)) or before is None:
            return before == after
        numeric = np.asarray(before)
        if numeric.dtype.kind in "buifc":
            return bool(np.array_equal(numeric, np.asarray(after)))
        try:
            if len(before) != len(after):
                return False
            return all(same_value(a, b) for a, b in zip(before, after))
        except TypeError:
            return bool(np.array_equal(before, after))

    count = 0
    for original in Usd.PrimRange(raw.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        count += 1
        path = mapped(original.GetPath())
        current = stage.GetPrimAtPath(path)
        if not current or not current.IsActive() or current.GetTypeName() != original.GetTypeName():
            errors.append("original_prim_missing_or_type_changed:" + str(path))
            continue
        if current.GetAppliedSchemas() != original.GetAppliedSchemas():
            errors.append("original_schema_changed:" + str(path))
        for attribute in original.GetAttributes():
            if not (attribute.HasAuthoredValueOpinion() or attribute.HasAuthoredConnections()):
                continue
            target = current.GetAttribute(attribute.GetName())
            if not target or target.GetTypeName() != attribute.GetTypeName():
                errors.append("original_attribute_missing:" + str(path) + "." + attribute.GetName())
                continue
            if attribute.GetTimeSamples() != target.GetTimeSamples() or any(
                not same_value(attribute.Get(time), target.Get(time))
                for time in [Usd.TimeCode.Default(), *attribute.GetTimeSamples()]
            ):
                errors.append("original_attribute_changed:" + str(target.GetPath()))
            if [mapped(p) for p in attribute.GetConnections()] != target.GetConnections():
                errors.append("original_connection_changed:" + str(target.GetPath()))
            for key, value in attribute.GetAllAuthoredMetadata().items():
                if not same_value(value, target.GetAllAuthoredMetadata().get(key)):
                    errors.append("original_attribute_metadata_changed:" + str(target.GetPath()) + ":" + key)
        if original.IsA(UsdShade.Shader):
            authored = {
                a.GetName() for a in original.GetAttributes()
                if a.HasAuthoredValueOpinion() or a.HasAuthoredConnections()
            }
            for attribute in current.GetAttributes():
                if (attribute.GetName().startswith(("inputs:", "info:"))
                        and attribute.GetName() not in authored
                        and (attribute.HasAuthoredValueOpinion() or attribute.HasAuthoredConnections())):
                    errors.append("original_shader_parameter_added:" + str(attribute.GetPath()))
        for relationship in original.GetRelationships():
            target = current.GetRelationship(relationship.GetName())
            if not target or [mapped(p) for p in relationship.GetTargets()] != target.GetTargets():
                errors.append("original_relationship_changed:" + str(path) + "." + relationship.GetName())
                continue
            for key, value in relationship.GetAllAuthoredMetadata().items():
                if not same_value(value, target.GetAllAuthoredMetadata().get(key)):
                    errors.append("original_relationship_metadata_changed:" + str(target.GetPath()) + ":" + key)
        if original.IsA(UsdGeom.Mesh):
            for purpose in ("", "full", "preview"):
                old = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial(materialPurpose=purpose)[0]
                new = UsdShade.MaterialBindingAPI(current).ComputeBoundMaterial(materialPurpose=purpose)[0]
                if bool(old) != bool(new) or (old and mapped(old.GetPath()) != new.GetPath()):
                    errors.append("original_winning_material_changed:" + str(path) + ":" + purpose)
    return {"status": "failed" if errors else "passed", "errors": errors,
            "checked_original_prims": count, "scope": "exact_original_authored_opinions_and_bindings"}


def sample_dispatch_family(native, rng, parameters, *, profile, split):
    """Choose a real catalog SKU before station placement; no USD authoring here."""
    from .catalog import CONFIG_ROOT, digest

    families = parameters.get("dispatch_table_families")
    if families is None:
        return None  # Existing profiles consume exactly their previous RNG draws.
    catalog = json.loads((CONFIG_ROOT / "fixture_skus.experimental.json").read_text())
    if profile not in catalog["enabled_profiles"] or split not in catalog["allowed_splits"]:
        raise ValueError("fixture family candidates are unavailable for this profile or split")
    if profile in {"clean", "randomized", "stress"} and not catalog.get("standard_candidate_generation_enabled", False):
        raise ValueError("standard fixture family candidate generation is disabled")
    if (not isinstance(families, list) or not families or len(families) != len(set(families))
            or set(families) - {"source", *catalog["assets"]}):
        raise ValueError("invalid finite DispatchTable SKU family")
    selected = rng.choice(families)
    record = {"schema": "fede.eal.dispatch_fixture_family.v1", "entity_id": "DispatchTable",
              "family_id": selected, "candidate_families": list(families),
              "catalog_sha256": digest(catalog), "stream": "fixture_geometry",
              "selection_order": "before_station_transforms", "native_qualified": False}
    if selected == "source":
        return record
    entry = copy.deepcopy(catalog["assets"][selected])
    asset = Path(entry["asset_directory"]) / entry["root_usd"]
    verify_asset_closure(asset, entry["files"])
    geometry = entry["geometry"]
    if geometry["asset_sha256"] != sha256(asset) or geometry["asset_sha256"] != FROZEN_PHYSICS_SHA256[selected]:
        raise ValueError("SKU measurement and frozen root bytes disagree")
    binding = destination_binding(native, geometry)
    fixture = next(f for f in native["fixtures"] if f["id"] == "DispatchTable")
    fixture.update(asset=asset.stem,
                   position_xyz=[*fixture["position_xyz"][:2], geometry["dimensions_m"][2] / 2],
                   dimensions_xyz=copy.deepcopy(geometry["dimensions_m"]),
                   fixture_sku_sha256=geometry["asset_sha256"],
                   derived_geometry={"kind": "natural_size_catalog_SKU", "family_id": selected,
                                     "uniform_unit_scale": geometry["meters_per_unit"],
                                     "nonrigid_scaling": False})
    native["regions"]["old_tote_destination"] = copy.deepcopy(binding["region"])
    native["task_spec"]["regions"] = copy.deepcopy(native["regions"])
    record.update(asset=entry, binding=binding, preplacement_fixture=copy.deepcopy(fixture),
                  preplacement_region=copy.deepcopy(binding["region"]))
    return record


def capture_dispatch_family(stage, spec, destination, dependencies, mapping):
    """Close new raw asset bytes, assemble, and add a portable PBR output.

    The original template closure has already been validated independently.
    This assembly becomes the separately identified pre-randomization baseline.
    """
    import re
    import shutil
    import sys

    from pxr import Gf, Sdf, Usd, UsdShade, UsdUtils

    from .catalog import ROOT, digest, file_hash
    from .compiler import _asset_logical, write_json

    selected = spec["task_binding"].get("fixture_sku")
    if not selected or selected["family_id"] == "source":
        return None
    entry = selected["asset"]
    source_root = Path(entry["asset_directory"])
    asset = source_root / entry["root_usd"]
    verify_asset_closure(asset, entry["files"])
    actual_geometry = inspect_sku(asset)
    if actual_geometry != entry["geometry"]:
        raise ValueError("independent SKU geometry measurement differs from SceneSpec")
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(asset))
    if set(map(str, unresolved)) - {"OmniPBR.mdl"}:
        raise ValueError("unknown SKU dependency: " + str(unresolved))
    discovered = {Path(layer.realPath).resolve() for layer in layers if layer.realPath}
    discovered.update(Path(path).resolve() for path in assets)
    declared = {(source_root / relative).resolve() for relative in entry["files"]}
    if not discovered <= declared:
        raise ValueError("SKU USD dependencies leave the frozen asset directory")
    # The source closure already conservatively captures the SDK MDL tree.
    # Prove its required builtin is present, rather than relying on the host.
    builtin = "/isaac-sim/kit/mdl/core/Base/OmniPBR.mdl"
    if "OmniPBR.mdl" in unresolved and builtin not in mapping:
        raise ValueError("SKU builtin MDL is absent from the independently captured SDK closure")
    captured = []
    for relative, expected in sorted(entry["files"].items()):
        path = source_root / relative
        logical = _asset_logical(path)
        target = destination / logical
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if file_hash(target) != expected:
            raise ValueError("SKU changed during dependency capture")
        mapping[str(path.absolute())] = logical
        record = {"logical_path": logical, "sha256": expected,
                  "kind": "usd_layer" if path.suffix in {".usd", ".usda", ".usdc"} else "asset",
                  "source_path": str(path.absolute()), "storage_commitment": "self_contained_export"}
        captured.append(record)
        dependencies.append(record)
    mdl_modules = []
    for path in sorted(declared):
        if path.suffix != ".mdl":
            continue
        contents = path.read_text()
        imports = set(re.findall(r'(?:using|import)\s+::([\w]+)', contents))
        if imports - {"OmniPBR", "tex", "state", "base"} or ("OmniPBR" in imports and builtin not in mapping):
            raise ValueError("SKU MDL imports are outside the frozen SDK/standard-library closure")
        resources = re.findall(r'texture_2d\s*\(\s*"([^"]+)"', contents)
        for relative in resources:
            if (path.parent / relative).resolve() not in declared:
                raise ValueError("MDL resource leaves frozen SKU closure: " + relative)
        original_spelling = source_root / path.relative_to(source_root.resolve())
        mdl_modules.append({"logical_path": _asset_logical(original_spelling), "sha256": file_hash(path),
                            "imports": sorted(imports), "texture_resources": resources})
    source = ROOT / spec["task_binding"]["source"]["path"]
    native = json.loads((source / "manifest.json").read_text())
    if digest(native) != spec["task_binding"]["source"]["manifest_sha256"]:
        raise ValueError("template native manifest changed after sampling")
    local_asset = destination / _asset_logical(asset)
    updated, receipt = replace_destination(stage, native, local_asset, expected_files=entry["files"])
    fixture = next(f for f in updated["fixtures"] if f["id"] == "DispatchTable")
    for key in ("position_xyz", "dimensions_xyz", "fixture_sku_sha256"):
        if fixture[key] != selected["preplacement_fixture"][key]:
            raise ValueError("SKU fixture materialization disagrees with frozen SceneSpec: " + key)
    if updated["regions"]["old_tote_destination"] != selected["preplacement_region"]:
        raise ValueError("SKU task binding materialization disagrees with frozen SceneSpec")
    original_stage = Usd.Stage.Open(str(local_asset))
    raw_fingerprint = fingerprints(original_stage, "/RootNode")
    if raw_fingerprint != fingerprints(stage, receipt["new_asset_prim"]):
        raise ValueError("SKU mesh/PBR/physics opinions changed during rigid composition")
    library_path = str(ROOT / "assets/real2sim/logistics_sorting_benchmark/src")
    if library_path not in sys.path:
        sys.path.insert(0, library_path)
    from logistics_benchmark.tools.isaac_scene_assets import Library

    library = Library(destination, Path(spec["task_binding"]["fidelity_assets"]["assets_root"]))
    previews = []
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath(receipt["new_asset_prim"]))):
        if not prim.IsA(UsdShade.Material):
            continue
        shader = next((p for p in prim.GetChildren() if p.IsA(UsdShade.Shader)), None)
        if shader is None:
            raise ValueError("SKU material has no original shader")
        inputs = {a.GetName()[7:]: a.Get() for a in shader.GetAttributes() if a.GetName().startswith("inputs:")}
        module = shader.GetAttribute("info:mdl:sourceAsset").Get()
        module_path = Path(module.resolvedPath) if module and module.resolvedPath else None
        contents = module_path.read_text() if module_path and module_path.is_file() else ""
        if contents:
            for key, relative in re.findall(r'(\w+)\s*:\s*texture_2d\s*\(\s*"([^"]+)"', contents):
                inputs.setdefault(key, Sdf.AssetPath(str(module_path.parent / relative)))
        for key in ("reflection_roughness_constant", "metallic_constant"):
            match = re.search(r'(?m)^\s*' + key + r'\s*:\s*([-+0-9.eE]+)', contents)
            if match:
                inputs.setdefault(key, float(match[1]))
        color = re.search(r'(?m)^\s*diffuse_color_constant\s*:\s*color\(([^)]+)\)', contents)
        if color:
            inputs.setdefault("diffuse_color_constant", tuple(float(v) for v in color[1].split(',')))
        library.preview_from_inputs(stage, prim.GetPath(), inputs, local_asset)
        def vector(name, default, inputs=inputs, contents=contents):
            if name in inputs:
                return tuple(inputs[name])
            match = re.search(r'(?m)^\s*' + name + r'\s*:\s*float2\(([^)]+)\)', contents)
            return tuple(float(v) for v in match[1].split(',')) if match else default

        def scalar(name, default, inputs=inputs, contents=contents):
            if name in inputs:
                return float(inputs[name])
            match = re.search(r'(?m)^\s*' + name + r'\s*:\s*([-+0-9.eE]+)', contents)
            return float(match[1]) if match else default

        def boolean(name, default, inputs=inputs, contents=contents):
            if name in inputs:
                return bool(inputs[name])
            match = re.search(r'(?m)^\s*' + name + r'\s*:\s*(true|false)', contents)
            return match[1] == "true" if match else default

        projected = boolean("project_uvw", False)
        scale, translation, angle = vector("texture_scale", (1., 1.)), vector("texture_translate", (0., 0.)), scalar("texture_rotate", 0.)
        transform = UsdShade.Shader.Define(stage, str(prim.GetPath()) + "/SourceUVTransform")
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*scale))
        transform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*translation))
        transform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(angle)
        transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
            UsdShade.Shader(stage.GetPrimAtPath(str(prim.GetPath()) + "/ST")).ConnectableAPI(), "result")
        # Ar resolves a runs/ symlink to its storage path. Use the package's
        # resolved root on both sides before authoring a logical reference;
        # otherwise rename from .partial would strand the portable textures.
        for child in prim.GetChildren():
            if child.GetName() not in {"ColorTexture", "NormalTexture", "ORMTexture", "OpacityTexture", "RoughnessTexture"}:
                continue
            attribute = child.GetAttribute("inputs:file")
            value = attribute.Get()
            if not value or not value.resolvedPath:
                raise ValueError("new portable SKU texture cannot resolve before sealing")
            logical = Path(value.resolvedPath).resolve().relative_to(destination.resolve()).as_posix()
            if logical not in {item["logical_path"] for item in captured}:
                raise ValueError("portable SKU texture escapes the captured original closure")
            attribute.Set(Sdf.AssetPath(logical))
            texture = UsdShade.Shader(child)
            texture.GetInput("st").ConnectToSource(transform.ConnectableAPI(), "result")
            if child.GetName() == "NormalTexture":
                signs = [-1. if boolean("flip_tangent_u", False) else 1.,
                         -1. if boolean("flip_tangent_v", True) else 1., 1.]
                texture.GetInput("scale").Set(Gf.Vec4f(*(2. * v for v in signs), 1.))
                texture.GetInput("bias").Set(Gf.Vec4f(*(-v for v in signs), 0.))
        previews.append({"material": str(prim.GetPath()), "source_UV_scale": list(scale),
                         "source_UV_translation": list(translation), "source_UV_rotation_degrees": angle,
                         "source_normal_flip_U": boolean("flip_tangent_u", False),
                         "source_normal_flip_V": boolean("flip_tangent_v", True),
                         "source_project_uvw": projected,
                         "source_world_or_object": boolean("world_or_object", False),
                         "portable_scope": "texture-backed visible approximation; original MDL is the authoritative RTX surface",
                         "pixel_equivalence": "not_established",
                         "projection_approximation": "authored_st_fallback" if projected else "source_st_transform",
                         "remaining_differences": ["full MDL tint, desaturation, bump and roughness mixing are not reproduced",
                                                   "procedural object/world projection is not baked into mesh UVs"]})
    original_opinions = compare_original_opinions(original_stage, stage, receipt["new_asset_prim"])
    if original_opinions["status"] != "passed":
        raise ValueError("SKU original opinions changed: " + "; ".join(original_opinions["errors"][:8]))
    receipt.update(original_opinions=original_opinions,
                   family_id=selected["family_id"], template=spec["task_binding"]["source"],
                   raw_asset_fingerprint=raw_fingerprint, raw_authored_opinions_preserved=True,
                   portable_PBR_added_from_original_inputs=previews, raw_dependencies=captured,
                   mdl_closure={"modules": mdl_modules, "sdk_builtin": mapping[builtin],
                                "standard_library_imports": ["base", "state", "tex"]},
                   original_template_baseline_ref="source_template.usda",
                   assembled_baseline_ref="source_baseline.usda")
    write_json(destination / "fixture_sku_assembly.json", receipt)
    return receipt


def synchronize_dispatch_geometry(stage, spec, native):
    """Read final support and marker geometry; never synthesize collision truth."""
    from pxr import Gf, UsdGeom

    selected = spec["task_binding"].get("fixture_sku")
    if not selected or selected["family_id"] == "source":
        return
    fixture = next(item for item in native["fixtures"] if item["id"] == "DispatchTable")
    region = native["regions"]["old_tote_destination"]
    root = fixture["prim_path"] + "/NaturalSKU/Asset"
    geometry = selected["asset"]["geometry"]
    top = stage.GetPrimAtPath(root + geometry["support_mesh"][len("/RootNode"):])
    cache = UsdGeom.XformCache()
    top_matrix = cache.GetLocalToWorldTransform(top)
    mesh = UsdGeom.Mesh(top)
    vertices = [top_matrix.Transform(Gf.Vec3d(*point)) for point in mesh.GetPointsAttr().Get()]
    table_matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(fixture["prim_path"]))
    region_matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(region["prim_path"]))
    label = UsdGeom.Mesh(stage.GetPrimAtPath(region["prim_path"] + "/LocationLabel"))
    label_matrix = cache.GetLocalToWorldTransform(label.GetPrim())
    points = [label_matrix.Transform(Gf.Vec3d(*point)) for point in label.GetPointsAttr().Get()]
    center = sum(points, Gf.Vec3d(0.0)) / len(points)
    normal = Gf.Cross(points[1] - points[0], points[2] - points[0]).GetNormalized()
    inverse = region_matrix.GetInverse()
    local_matrix = label_matrix * inverse
    quaternion = local_matrix.ExtractRotationQuat()
    region.update(label_surface_world_xyz=list(center),
                  label_local_pose={"position": list(inverse.Transform(center)),
                                    "normal_local": list(inverse.TransformDir(normal).GetNormalized()),
                                    "quaternion_xyzw": [*quaternion.GetImaginary(), quaternion.GetReal()]})
    fixture.update(natural_dimensions_xyz=geometry["dimensions_m"],
                   measured_bounds_world=_bounds(stage, stage.GetPrimAtPath(fixture["prim_path"])))
    native["fixture_family_geometry"] = {
        "schema": "fede.eal.dispatch_fixture_geometry.v1", "family_id": selected["family_id"],
        "support_mesh_prim": str(top.GetPath()), "support_top_world_z_m": max(float(p[2]) for p in vertices),
        "table_matrix_row_convention": [list(row) for row in table_matrix],
        "region_center_in_table_frame": list(table_matrix.GetInverse().Transform(region_matrix.ExtractTranslation())),
        "label_world_center_xyz": list(center), "label_world_normal_xyz": list(normal),
        "native_qualified": False, "collision_cooking": "not_run",
    }


def validate_dispatch_geometry(stage, spec, manifest, root):
    """Independent reopened USD proof for the new family; no native promotion."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from .compiler import _asset_logical
    from .tote import transform_point

    selected = spec["task_binding"].get("fixture_sku")
    if not selected:
        return {"status": "not_applicable", "errors": []}
    errors = []
    if manifest["metadata"].get("fixture_family") != selected:
        errors.append("fixture family metadata differs from frozen SceneSpec")
    if selected["family_id"] == "source":
        return {"status": "failed" if errors else "passed", "family_id": "source", "errors": errors}
    root = Path(root)
    native = json.loads((root / manifest["sidecars"]["native_manifest"]).read_text())
    assembly = json.loads((root / "fixture_sku_assembly.json").read_text())
    snapshot = json.loads((root / "source_snapshot.json").read_text())
    if snapshot.get("assembly_ingredients", {}).get("fixture_sku") != selected:
        errors.append("source snapshot omits or changes the selected SKU")
    expected = selected["asset"]
    asset = Path(expected["asset_directory"]) / expected["root_usd"]
    local_asset = root / _asset_logical(asset)
    verify_asset_closure(local_asset, expected["files"])
    original_opinions = compare_original_opinions(
        Usd.Stage.Open(str(local_asset)), stage, "/World/Fixtures/DispatchTable/NaturalSKU/Asset")
    errors.extend(original_opinions["errors"])
    if inspect_sku(local_asset) != expected["geometry"]:
        errors.append("closed raw SKU differs from frozen natural geometry")
    recorded = {item["logical_path"]: item["sha256"] for item in manifest["dependencies"]}
    for relative, digest in expected["files"].items():
        if recorded.get(_asset_logical(Path(expected["asset_directory"]) / relative)) != digest:
            errors.append("new SKU dependency not in complete manifest closure: " + relative)
    if assembly["raw_dependencies"] != snapshot["assembly_ingredients"]["closure"]:
        errors.append("assembly and source snapshot closure disagree")
    region = native["regions"]["old_tote_destination"]
    frozen = selected["preplacement_region"]
    for key in ("half_extents_xyz", "support_front_margin_m", "code", "support_prim_path"):
        if region[key] != frozen[key] or spec["task_binding"]["native_manifest"]["regions"]["old_tote_destination"][key] != frozen[key]:
            errors.append("original destination task semantics changed: " + key)
    for key in ("outer_half_extents", "interior_half_extents"):
        if native["bin_geometry"]["loaded_tote"][key] != spec["task_binding"]["native_manifest"]["bin_geometry"]["loaded_tote"][key]:
            errors.append("original tote dimensions changed: " + key)
    copied = copy.deepcopy(native)
    synchronize_dispatch_geometry(stage, spec, copied)
    if copied["fixture_family_geometry"] != native.get("fixture_family_geometry"):
        errors.append("support/marker sidecar differs from independently measured USD")
    if copied["regions"]["old_tote_destination"] != region:
        errors.append("destination local marker binding differs from actual USD")
    measured_fixture = next(item for item in copied["fixtures"] if item["id"] == "DispatchTable")
    authored_fixture = next(item for item in native["fixtures"] if item["id"] == "DispatchTable")
    for key in ("natural_dimensions_xyz", "measured_bounds_world"):
        if measured_fixture[key] != authored_fixture.get(key):
            errors.append("native fixture dimensions differ from independent measurement: " + key)
    cameras = json.loads((root / "camera_calibration.json").read_text())
    for camera in native["cameras"].values():
        actual_camera = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(camera["prim_path"]))
        calibration = cameras[camera["prim_path"]]
        if not np.allclose(actual_camera, calibration["world_matrix_usd_row_vector"], atol=2e-6, rtol=0):
            errors.append("camera calibration matrix differs from independent USD")
        if camera["eye_xyz"] != calibration["position"] or camera.get("quaternion_xyzw") != calibration["quaternion_xyzw"]:
            errors.append("native camera metadata differs from actual calibration")
    binding = selected["binding"]
    actual = copied["fixture_family_geometry"]
    expected_xy = spec["task_binding"]["native_manifest"]["regions"]["old_tote_destination"]["label_surface_world_xy_m"]
    if not np.allclose(actual["label_world_center_xyz"][:2], expected_xy, atol=2e-6, rtol=0):
        errors.append("SceneSpec marker xy differs from actual moved physical label")
    outer = native["bin_geometry"]["loaded_tote"]["outer_half_extents"]
    clearance = region["center_xyz"][2] - actual["support_top_world_z_m"] - outer[2]
    if abs(clearance - binding["preserved_contact_clearance_m"]) > 2e-6:
        errors.append("region/tote clearance differs from the original contact recipe")
    half = region["half_extents_xyz"]
    local = actual["region_center_in_table_frame"]
    polygon = binding["support_polygon_local_m"]
    if abs(local[1] - outer[1] - min(p[1] for p in polygon) - binding["preserved_front_margin_m"]) > 2e-6:
        errors.append("actual support front margin differs from original task")
    if not all(_inside_convex([local[0] + sx * (outer[0] + half[0]),
                              local[1] + sy * (outer[1] + half[1])], polygon)
               for sx in (-1, 1) for sy in (-1, 1)):
        errors.append("tote plus unchanged acceptance region leaves actual top support")
    baseline = Usd.Stage.Open(str(root / "source_baseline.usda"))
    path = region["prim_path"] + "/LocationLabel"
    label = UsdGeom.Mesh(baseline.GetPrimAtPath(path))
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(label.GetPrim())
    old_points = [matrix.Transform(Gf.Vec3d(*point)) for point in label.GetPointsAttr().Get()]
    predicted = np.mean([transform_point(point, spec["task_binding"]["station_transforms"]["destination"])
                         for point in old_points], axis=0)
    if not np.allclose(predicted, actual["label_world_center_xyz"], atol=2e-6, rtol=0):
        errors.append("physical destination marker did not follow SKU and station rigid placement")
    top = stage.GetPrimAtPath(actual["support_mesh_prim"])
    if not top.HasAPI(UsdPhysics.CollisionAPI):
        errors.append("actual top has no authored support collider")
    return {"status": "failed" if errors else "passed", "family_id": selected["family_id"],
            "errors": errors, "measurements": {"support_clearance_m": clearance,
                "original_front_margin_m": binding["preserved_front_margin_m"],
                "natural_dimensions_m": expected["geometry"]["dimensions_m"],
                "raw_dependency_files": len(expected["files"]), "full_tote_and_acceptance_region_inside_support": not errors},
            "native_qualified": False}
