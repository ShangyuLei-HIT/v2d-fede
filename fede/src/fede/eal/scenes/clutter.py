"""Seeded, natural-size SimReady clutter with real static contact geometry.

Sampling is CPU-only. Compilation checks original bytes and adds portable PBR
outputs to localized assets without changing their meshes, UVs or source files.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
from pathlib import Path

from .catalog import CONFIG_ROOT, ROOT, digest, entity, file_hash
from .geometry import yaw_quaternion


def _overlaps(a, b, clearance=0.0):
    return all(a[0][i] < b[1][i] + clearance and b[0][i] < a[1][i] + clearance for i in range(2))


def _footprint(position, dimensions, yaw):
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    half = [
        (c * dimensions[0] + s * dimensions[1]) / 2,
        (s * dimensions[0] + c * dimensions[1]) / 2,
    ]
    return [[position[i] - half[i] for i in range(2)], [position[i] + half[i] for i in range(2)]]


def _reservations(spec, catalog):
    from .tote import transform_point

    base = catalog["reservations"][spec["task"]["id"]]
    if base["source_stage_sha256"] != spec["task_binding"]["source"]["stage_sha256"]:
        raise ValueError("clutter reservations do not match installed scene")
    binding = spec["task_binding"]
    family = binding.get("fixture_sku", {}).get("family_id", "source")
    replacement = (
        next(f for f in binding["native_manifest"]["fixtures"] if f["id"] == "DispatchTable")
        if family != "source"
        else None
    )
    result = []
    for row in base["bounds"]:
        path = row["prim_path"]
        if replacement and path == replacement["prim_path"]:
            # The SKU's already-transformed natural center/span replaces the
            # template AABB. Applying station motion again would double it.
            result.append(
                _footprint(
                    replacement["position_xyz"],
                    replacement["dimensions_xyz"],
                    math.radians(replacement["yaw_degrees"]),
                )
            )
            continue
        if any(path == p or path.startswith(p + "/") for p in binding["disabled_prims"]):
            continue
        corners = list(itertools.product(*zip(*row["bounds"])))
        station = binding["station_paths"].get(path)
        if station:
            corners = [transform_point(p, binding["station_transforms"][station]) for p in corners]
        result.append(
            [
                [min(p[i] for p in corners) for i in range(2)],
                [max(p[i] for p in corners) for i in range(2)],
            ]
        )
    native = binding["native_manifest"]
    spawn = (
        native["robot"]["position_xyz"]
        if spec["task"]["id"] == "tote_exchange"
        else spec["initialization"]["robot"]["spawn"]
    )
    result.append([[spawn[i] - 1.1 for i in range(2)], [spawn[i] + 1.1 for i in range(2)]])
    result.extend(binding.get("additional_clutter_reservations", []))
    return result, base["floor_bounds_xy"]


def sample_clutter(spec, streams):
    """Every procedural profile includes at least three fresh asset categories."""
    catalog = json.loads((CONFIG_ROOT / "clutter_catalog.json").read_text())
    rng = streams.rng("distractors")
    entries = [e for e in catalog["entries"] if e["split"] == spec["split"]]
    groups = {e["category"]: e for e in entries}
    count = rng.randint(*catalog["profile_counts"][spec["constraints"]["profile"]])
    categories = rng.sample(sorted(groups), min(count, len(groups)))
    categories += [rng.choice(sorted(groups)) for _ in range(count - len(categories))]
    # Large objects get their bounded placement search before small infill.
    chosen = sorted(
        enumerate(categories), key=lambda p: -math.prod(groups[p[1]]["dimensions_m"][:2])
    )
    occupied, floor = _reservations(spec, catalog)
    placed, rejected = [], []
    for index, category in chosen:
        asset = groups[category]
        accepted = None
        for trial in range(192):
            yaw = rng.uniform(-math.pi, math.pi)
            position = [rng.uniform(floor[0][i], floor[1][i]) for i in range(2)] + [0.0]
            box = _footprint(position, asset["dimensions_m"], yaw)
            if any(
                box[0][i] < floor[0][i] + 0.12 or box[1][i] > floor[1][i] - 0.12 for i in range(2)
            ):
                continue
            if any(_overlaps(box, other, 0.25) for other in occupied):
                continue
            accepted = position, yaw, box, trial
            break
        if accepted is None:
            rejected.append({"category": category, "attempts": 192})
            continue
        position, yaw, box, trial = accepted
        identity = f"clutter_{index:03d}_{category}"
        item = entity(
            identity,
            "distractor",
            "/World/Clutter/" + identity,
            position,
            yaw_quaternion(yaw),
            asset["sha256"],
            geometry={
                "simready_clutter": True,
                "catalog_asset_id": asset["asset_id"],
                "category": category,
                "dimensions_m": asset["dimensions_m"],
                "bounds_xy": box,
                "yaw_rad": yaw,
                "placement_trials": trial + 1,
                "scale_policy": "native_metres_per_unit_only",
            },
        )
        item["asset_id"] = asset["asset_id"]
        item["asset_version"] = "SimReady_Warehouse_01"
        item["physics"].update(
            collision="original_visible_triangle_meshes",
            friction_source="clutter_contact_material",
            static_friction=0.8,
            dynamic_friction=0.6,
            restitution=0.0,
        )
        placed.append(item)
        occupied.append(box)
    if len({e["geometry"]["category"] for e in placed}) < 3:
        from .errors import SceneConstraintRejected

        raise SceneConstraintRejected("clutter placement could not fit three categories in finite budget")
    spec["entities"].extend(sorted(placed, key=lambda e: e["entity_id"]))
    spec["role_bindings"]["distractors"] = sorted(
        e["entity_id"] for e in spec["entities"] if e["task_role"] == "distractor"
    )
    selected = {e["asset_id"] for e in placed}
    spec["task_binding"]["clutter"] = {
        "schema": "fede.eal.clutter_selection.v1",
        "catalog_sha256": digest(catalog),
        "assets_root": catalog["assets_root"],
        "assets": [e for e in entries if e["asset_id"] in selected],
        "requested_count": count,
        "placed_count": len(placed),
        "rejected": rejected,
        "floor_bounds_xy": floor,
        "collision_policy": catalog["collision_policy"],
        "loaded_route_verified": False,
    }


def compile_clutter(stage, destination, spec, dependencies):
    """Materialize selected assets; static triangle collisions retain open spaces."""
    import sys

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    # The run tree may be a symlink. Use one physical anchor for USD-resolved
    # texture paths and wrapper paths so renaming .partial keeps them portable.
    destination = Path(destination).resolve()
    binding = spec["task_binding"].get("clutter")
    if not binding:
        return
    module = str(ROOT / "assets/real2sim/logistics_sorting_benchmark/src")
    if module not in sys.path:
        sys.path.insert(0, module)
    from logistics_benchmark.tools.isaac_scene_assets import Library

    assets_root = Path(binding["assets_root"])
    library = Library(destination, assets_root.parent)
    selected = {}
    archived = {row["logical_path"] for row in dependencies}
    repairs = []
    for asset in binding["assets"]:
        for relative, expected in asset["dependencies"].items():
            original = assets_root / relative
            if file_hash(original) != expected:
                raise ValueError("clutter source bytes changed: " + relative)
        record = library.import_warehouse(asset["asset_id"])
        # Archive conservative MDL material closures, including UDIM tile sets.
        for relative, expected in asset["dependencies"].items():
            original = assets_root / relative
            logical = "assets/warehouse/" + relative
            local = destination / logical
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.exists():
                shutil.copyfile(original, local)
            if file_hash(local) != expected:
                raise ValueError("localized clutter bytes differ: " + relative)
            if logical not in archived:
                dependencies.append(
                    {
                        "logical_path": logical,
                        "source_path": str(original),
                        "sha256": expected,
                        "kind": "usd_layer"
                        if original.suffix in {".usd", ".usda", ".usdc"}
                        else "asset",
                        "storage_commitment": "self_contained_export",
                    }
                )
                archived.add(logical)
        wrapper = destination / record["local_reference"]
        derived = Usd.Stage.Open(str(wrapper))
        repairs.extend(repair_uvs(derived, asset["asset_id"]))
        # Builtin shader resources must resolve to archived SDK bytes. Original
        # dependency layers remain byte-identical; these are wrapper overrides.
        for prim in derived.Traverse():
            for attr in prim.GetAttributes():
                if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                    continue
                value = attr.Get()
                if not value or not value.path:
                    continue
                if "/" not in value.path and value.path.endswith(".mdl"):
                    matches = list(
                        (destination / "dependencies/fs/isaac-sim/kit/mdl").rglob(value.path)
                    )
                    if len(matches) != 1:
                        raise ValueError("archived shader module ambiguous/missing: " + value.path)
                    attr.Set(Sdf.AssetPath(os.path.relpath(matches[0], wrapper.parent)))
        derived.GetRootLayer().Save()
        selected[asset["asset_id"]] = asset, record
    material = UsdShade.Material.Define(stage, "/World/Looks/ClutterContact")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.8)
    physics.CreateDynamicFrictionAttr(0.6)
    physics.CreateRestitutionAttr(0.0)
    for item in spec["entities"]:
        if not item["geometry"].get("simready_clutter"):
            continue
        asset, record = selected[item["asset_id"]]
        path = item["prim_path"]
        root = UsdGeom.Xform.Define(stage, path)
        root.AddTranslateOp().Set(Gf.Vec3d(*item["position"]))
        root.AddRotateZOp().Set(math.degrees(item["geometry"]["yaw_rad"]))
        units = UsdGeom.Xform.Define(stage, path + "/Units")
        units.AddScaleOp().Set(Gf.Vec3f(*([asset["meters_per_unit"]] * 3)))
        offset = UsdGeom.Xform.Define(stage, path + "/Units/Origin")
        lo, hi = asset["native_bounds"]
        offset.AddTranslateOp().Set(Gf.Vec3d(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
        model = UsdGeom.Xform.Define(stage, path + "/Units/Origin/Model").GetPrim()
        model.GetReferences().AddReference(record["local_reference"])
        for prim in Usd.PrimRange(model):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        root.GetPrim().CreateAttribute("eal:clutter_category", Sdf.ValueTypeNames.String).Set(
            item["geometry"]["category"]
        )
    (destination / "clutter_repairs.json").write_text(
        json.dumps(repairs, indent=2, sort_keys=True) + "\n"
    )


def repaired_uv_values(mesh, uv):
    """Repair only nonfinite UV corners from the same mesh's finite neighbours.

    Existing finite coordinates and geometry are immutable. Face context chooses
    among seam alternatives; a vertex without any finite UV uses the nearest
    finite geometric vertex. Unsupported encodings fail rather than lose texture.
    """
    import numpy as np

    values = np.asarray(uv.Get(), dtype=np.float32)
    if np.all(np.isfinite(values)):
        return values, 0
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("invalid UV tuple shape: " + str(uv.GetAttr().GetPath()))
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    mapping = np.asarray(uv.GetIndices(), dtype=int) if uv.IsIndexed() else np.arange(len(values))
    interpolation = str(uv.GetInterpolation())
    if interpolation == "faceVarying":
        corner_uv = mapping
    elif interpolation in {"vertex", "varying"}:
        corner_uv = mapping[indices]
    elif interpolation == "uniform":
        corner_uv = np.repeat(mapping, counts)
    else:
        raise ValueError("nonfinite UV has unsupported interpolation: " + interpolation)
    if len(indices) != len(corner_uv) or np.any(corner_uv < 0) or np.any(corner_uv >= len(values)):
        raise ValueError("UV index mapping differs from mesh topology")
    finite_values = np.all(np.isfinite(values), axis=1)
    good = finite_values[corner_uv]
    if not good.any():
        raise ValueError("asset has no finite UV reference")
    corners = values[corner_uv]
    result = values.copy()
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    ends = np.cumsum(counts)
    starts = np.r_[0, ends[:-1]]
    for entry in np.flatnonzero(~finite_values):
        uses = np.flatnonzero(corner_uv == entry)
        replacement = np.array([0.0, 0.0], dtype=np.float32)
        if len(uses):
            corner = uses[0]
            face = np.searchsorted(ends, corner, side="right")
            context = corners[starts[face] : ends[face]][good[starts[face] : ends[face]]]
            candidates = np.flatnonzero((indices == indices[corner]) & good)
            if not len(candidates):
                finite_corners = np.flatnonzero(good)
                distances = np.linalg.norm(
                    points[indices[finite_corners]] - points[indices[corner]], axis=1
                )
                candidates = finite_corners[
                    np.isclose(distances, distances.min(), atol=1e-9, rtol=0)
                ]
            choice = candidates[0]
            if len(context):
                choice = candidates[
                    np.argmin(np.linalg.norm(corners[candidates] - context.mean(axis=0), axis=1))
                ]
            replacement = corners[choice]
        # Unreferenced bad entries cannot affect rendering. For referenced
        # tuples preserve every already-finite component, even within a bad pair.
        bad = ~np.isfinite(values[entry])
        result[entry, bad] = replacement[bad]
    return result, int((~finite_values).sum())


def repair_uvs(stage, asset_id):
    from pxr import UsdGeom, Vt

    repairs = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        for uv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
            if str(uv.GetTypeName()) not in {"texCoord2f[]", "float2[]"} or uv.Get() is None:
                continue
            values, changed = repaired_uv_values(UsdGeom.Mesh(prim), uv)
            if changed:
                uv.Set(Vt.Vec2fArray.FromNumpy(values))
                repairs.append(
                    {
                        "asset_id": asset_id,
                        "prim": str(prim.GetPath()),
                        "primvar": uv.GetPrimvarName(),
                        "repaired_uv_values": changed,
                        "total_uv_values": len(values),
                        "method": "finite_neighbour_uv_v1",
                        "finite_source_coordinates_unchanged": True,
                        "geometry_unchanged": True,
                    }
                )
    return repairs


def _validate_source_materials(raw, stage, model_path, root):
    """Preserve the winning material and original MDL opinions under relocation.

    Additional portable shading nodes are allowed. They cannot override original
    shader parameters, connections or the material that wins on a source mesh.
    """
    import numpy as np
    from pxr import Sdf, UsdGeom, UsdShade

    errors = []
    source_root = raw.GetDefaultPrim().GetPath()
    target_root = Sdf.Path(model_path)
    package = Path(root).resolve()

    def mapped(path):
        return path.ReplacePrefix(source_root, target_root)

    def anchored(value, attribute):
        if value.resolvedPath:
            return Path(value.resolvedPath).resolve()
        stack = attribute.GetPropertyStack()
        return Path(Sdf.ComputeAssetPathRelativeToLayer(stack[0].layer, value.path)).resolve()

    def same_asset(before, after, source_attr, target_attr):
        if not isinstance(after, Sdf.AssetPath):
            return False
        if not before.path:
            return not after.path
        target = anchored(after, target_attr)
        if not target.is_relative_to(package):
            return False
        if (
            "/" not in before.path
            and before.path.endswith(".mdl")
            and (
                not before.resolvedPath
                or Path(before.resolvedPath).is_relative_to("/isaac-sim/kit/mdl")
            )
        ):
            installed = list(Path("/isaac-sim/kit/mdl").rglob(before.path))
            return (
                len(installed) == 1
                and target.is_file()
                and target.is_relative_to(package / "dependencies/fs/isaac-sim/kit/mdl")
                and file_hash(target) == file_hash(installed[0])
            )
        return anchored(before, source_attr) == target

    def same_value(source_attr, target_attr):
        before, after = source_attr.Get(), target_attr.Get()
        if isinstance(before, Sdf.AssetPath):
            return same_asset(before, after, source_attr, target_attr)
        if source_attr.GetTypeName() == Sdf.ValueTypeNames.AssetArray:
            return (
                after is not None
                and len(before or []) == len(after)
                and all(
                    same_asset(a, b, source_attr, target_attr) for a, b in zip(before or [], after)
                )
            )
        return bool(np.array_equal(before, after))

    for original in raw.Traverse():
        current = stage.GetPrimAtPath(mapped(original.GetPath()))
        if original.IsA(UsdGeom.Mesh):
            old = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial()[0]
            new = (
                UsdShade.MaterialBindingAPI(current).ComputeBoundMaterial()[0] if current else None
            )
            if not old or not new or mapped(old.GetPath()) != new.GetPath():
                errors.append(
                    "clutter_source_material_binding_changed:" + str(mapped(original.GetPath()))
                )
        if not any(
            original.IsA(kind) for kind in (UsdShade.Material, UsdShade.Shader, UsdShade.NodeGraph)
        ):
            continue
        if not current or original.GetTypeName() != current.GetTypeName():
            errors.append("clutter_source_shading_node_missing:" + str(mapped(original.GetPath())))
            continue
        authored = {
            a.GetName()
            for a in original.GetAttributes()
            if a.HasAuthoredValueOpinion() or a.HasAuthoredConnections()
        }
        for attribute in original.GetAttributes():
            target = current.GetAttribute(attribute.GetName())
            if attribute.HasAuthoredValueOpinion() and (
                not target
                or attribute.GetTypeName() != target.GetTypeName()
                or not same_value(attribute, target)
            ):
                errors.append(
                    "clutter_source_shader_value_changed:" + str(mapped(attribute.GetPath()))
                )
            if attribute.HasAuthoredConnections() and (
                not target
                or [mapped(p) for p in attribute.GetConnections()] != target.GetConnections()
            ):
                errors.append(
                    "clutter_source_shader_connection_changed:" + str(mapped(attribute.GetPath()))
                )
        if original.IsA(UsdShade.Shader):
            for attribute in current.GetAttributes():
                if (
                    attribute.GetName().startswith(("inputs:", "info:"))
                    and attribute.GetName() not in authored
                    and (attribute.HasAuthoredValueOpinion() or attribute.HasAuthoredConnections())
                ):
                    errors.append(
                        "clutter_source_shader_parameter_added:" + str(attribute.GetPath())
                    )
        for relationship in original.GetRelationships():
            target = current.GetRelationship(relationship.GetName())
            if not target or [mapped(p) for p in relationship.GetTargets()] != target.GetTargets():
                errors.append(
                    "clutter_source_shading_relationship_changed:"
                    + str(mapped(relationship.GetPath()))
                )
    return errors


def validate_clutter(stage, spec, root):
    """Reopen archived raw assets and check shape, scale, UV and contact fidelity."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    from .compiler import _repair_visual_proxy_leaks_and_normals

    binding = spec["task_binding"].get("clutter")
    if not binding:
        return {"status": "not_applicable", "errors": []}
    errors, rows = [], []
    assets = {e["asset_id"]: e for e in binding["assets"]}
    items = [e for e in spec["entities"] if e["geometry"].get("simready_clutter")]
    archived_catalog = Path(root) / "source_inputs/configs/fede/eal/scenes/clutter_catalog.json"
    if archived_catalog.is_file():
        catalog = json.loads(archived_catalog.read_text())
        registered = {e["asset_id"]: e for e in catalog["entries"]}
        if binding.get("catalog_sha256") != digest(catalog):
            errors.append("clutter_catalog_identity_changed")
        for asset in assets.values():
            if registered.get(asset["asset_id"]) != asset or asset.get("split") != spec["split"]:
                errors.append(
                    "clutter_asset_differs_from_frozen_split_catalog:" + asset["asset_id"]
                )
    if len({e["geometry"]["category"] for e in items}) < 3:
        errors.append("clutter_requires_three_categories")
    cache = UsdGeom.XformCache()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    for item in items:
        asset = assets[item["asset_id"]]
        if item["geometry"]["category"] != asset.get("category"):
            errors.append("clutter_category_differs_from_physical_asset:" + item["entity_id"])
        prim = stage.GetPrimAtPath(item["prim_path"])
        if not prim:
            errors.append("clutter_missing:" + item["entity_id"])
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        orientation = item["orientation"]
        expected_pose = Gf.Matrix4d().SetRotate(
            Gf.Quatd(orientation[3], Gf.Vec3d(*orientation[:3]))
        )
        expected_pose.SetTranslateOnly(Gf.Vec3d(*item["position"]))
        if not np.allclose(matrix, expected_pose, atol=2e-5, rtol=0):
            errors.append("clutter_pose_changed:" + item["entity_id"])
        bounds = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        actual = np.array([bounds.GetMin(), bounds.GetMax()])
        expected = item["geometry"]["bounds_xy"]
        # Rotating a union of separated mesh bounds can produce a tighter box
        # than rotating the original aggregate AABB. The sampled reservation
        # must enclose the actual shape; per-mesh metrics are checked below.
        if (
            np.any(actual[0, :2] < np.asarray(expected)[0] - 2e-5)
            or np.any(actual[1, :2] > np.asarray(expected)[1] + 2e-5)
        ) or not np.allclose(actual[:, 2], [0, asset["dimensions_m"][2]], atol=2e-5, rtol=0):
            errors.append("clutter_native_dimensions_changed:" + item["entity_id"])
        raw = Usd.Stage.Open(str(Path(root) / "assets/warehouse" / asset["relative_path"]))
        raw.SetEditTarget(raw.GetSessionLayer())
        _repair_visual_proxy_leaks_and_normals(raw)
        lo, hi = asset["native_bounds"]
        origin = Gf.Matrix4d().SetTranslate(
            Gf.Vec3d(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])
        )
        units = Gf.Matrix4d().SetScale(asset["meters_per_unit"])
        model_path = item["prim_path"] + "/Units/Origin/Model"
        errors.extend(_validate_source_materials(raw, stage, model_path, root))
        checked = 0
        for source in raw.Traverse():
            if not source.IsA(UsdGeom.Mesh):
                continue
            suffix = str(source.GetPath())[len(str(raw.GetDefaultPrim().GetPath())) :]
            target = stage.GetPrimAtPath(model_path + suffix)
            if not target or not target.IsA(UsdGeom.Mesh):
                errors.append("clutter_mesh_missing:" + model_path + suffix)
                continue
            before, after = UsdGeom.Mesh(source), UsdGeom.Mesh(target)
            for attribute in (
                "GetPointsAttr",
                "GetFaceVertexCountsAttr",
                "GetFaceVertexIndicesAttr",
                "GetNormalsAttr",
            ):
                if not np.array_equal(
                    getattr(before, attribute)().Get(), getattr(after, attribute)().Get()
                ):
                    errors.append("clutter_mesh_changed:" + str(target.GetPath()))
            expected_transform = cache.GetLocalToWorldTransform(source) * origin * units * matrix
            if not np.allclose(
                cache.GetLocalToWorldTransform(target), expected_transform, atol=2e-5, rtol=0
            ):
                errors.append("clutter_part_transform_changed:" + str(target.GetPath()))
            if before.GetNormalsInterpolation() != after.GetNormalsInterpolation():
                errors.append("clutter_normals_interpolation_changed:" + str(target.GetPath()))
            old_linear = np.asarray(cache.GetLocalToWorldTransform(source))[:3, :3]
            new_linear = np.asarray(cache.GetLocalToWorldTransform(target))[:3, :3]
            scales = np.linalg.svd(np.linalg.solve(old_linear, new_linear), compute_uv=False)
            if not np.allclose(scales, asset["meters_per_unit"], atol=2e-5, rtol=0):
                errors.append("clutter_nonphysical_scale:" + str(target.GetPath()))
            if not np.allclose(
                new_linear,
                old_linear @ np.asarray(matrix)[:3, :3] * asset["meters_per_unit"],
                atol=2e-5,
                rtol=0,
            ):
                errors.append("clutter_part_orientation_changed:" + str(target.GetPath()))
            for uv in UsdGeom.PrimvarsAPI(source).GetPrimvars():
                if str(uv.GetTypeName()) not in {"texCoord2f[]", "float2[]"} or uv.Get() is None:
                    continue
                expected_uv, _ = repaired_uv_values(before, uv)
                actual_uv = UsdGeom.PrimvarsAPI(target).GetPrimvar(uv.GetPrimvarName())
                if (
                    not actual_uv
                    or not np.array_equal(expected_uv, actual_uv.Get())
                    or not np.array_equal(uv.GetIndices(), actual_uv.GetIndices())
                    or uv.GetInterpolation() != actual_uv.GetInterpolation()
                ):
                    errors.append("clutter_UV_changed:" + str(target.GetPath()))
            collision = UsdPhysics.CollisionAPI(target)
            approximation = UsdPhysics.MeshCollisionAPI(target)
            material = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial("physics")[0]
            if (
                not target.HasAPI(UsdPhysics.CollisionAPI)
                or collision.GetCollisionEnabledAttr().Get() is not True
                or approximation.GetApproximationAttr().Get() != "none"
                or not material
                or not material.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
            ):
                errors.append("clutter_physics_missing:" + str(target.GetPath()))
            elif any(
                not math.isclose(
                    getattr(UsdPhysics.MaterialAPI(material.GetPrim()), attribute)().Get(),
                    expected_value,
                    abs_tol=1e-6,
                    rel_tol=0,
                )
                for attribute, expected_value in [
                    ("GetStaticFrictionAttr", 0.8),
                    ("GetDynamicFrictionAttr", 0.6),
                    ("GetRestitutionAttr", 0.0),
                ]
            ):
                errors.append("clutter_contact_material_changed:" + str(target.GetPath()))
            cursor = target
            while cursor and not cursor.IsPseudoRoot():
                if (
                    cursor.HasAPI(UsdPhysics.RigidBodyAPI)
                    and UsdPhysics.RigidBodyAPI(cursor).GetRigidBodyEnabledAttr().Get() is not False
                ):
                    errors.append("clutter_is_not_static:" + str(target.GetPath()))
                    break
                cursor = cursor.GetParent()
            checked += 1
        rows.append(
            {
                "entity_id": item["entity_id"],
                "meshes_checked": checked,
                "collision": "static_original_triangles",
                "natural_dimensions_m": asset["dimensions_m"],
            }
        )
    return {
        "status": "failed" if errors else "passed",
        "errors": sorted(set(errors)),
        "entities": rows,
        "scope": "archived_geometry_UV_units_and_authored_collision_only",
        "native_contacts_verified": False,
        "loaded_route_verified": False,
    }
