"""Independent industrial visual-structure audit of a compiled USD scene.

This module opens USD without starting Kit. It verifies actual visible geometry,
material graphs, texture bytes, installed SimReady provenance and preservation
under procedural changes. It cannot replace native rendering and visual review.
A missing proof is unknown, never inferred from a large mesh/triangle count.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

SCHEMA = "fede.eal.scene_fidelity.v1"
DEFAULT_ASSETS_ROOT = Path("/workspace/simready-assets")
TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".dds", ".hdr", ".bmp"}


def _sha(path):
    with Path(path).open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def _array_hash(value):
    import numpy as np

    array = np.asarray(value)
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": "sha256:" + hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _visible(prim, UsdGeom):
    return (
        prim.IsA(UsdGeom.Imageable)
        and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
        and UsdGeom.Imageable(prim).ComputePurpose() in ("default", "render")
    )


def _material_graph(material, Sdf, UsdShade):
    """Only inspect connected shading nodes, not unused materials in a subtree."""
    result = {
        "path": str(material.GetPath()) if material else None,
        "default_surface": False,
        "preview_surface": False,
        "shader_ids": [],
        "textures": [],
        "missing_assets": [],
    }
    if not material:
        return result
    result["default_surface"] = material.GetSurfaceOutput().HasConnectedSource()
    queue = [
        out.GetConnectedSource()[0].GetPrim()
        for out in material.GetOutputs()
        if out.HasConnectedSource()
    ]
    visited, textures, ids = set(), {}, set()
    while queue:
        prim = queue.pop()
        if str(prim.GetPath()) in visited:
            continue
        visited.add(str(prim.GetPath()))
        shader = UsdShade.Shader(prim)
        if shader:
            identity = shader.GetIdAttr().Get()
            if identity:
                ids.add(str(identity))
        for attr in prim.GetAttributes():
            value = attr.Get()
            values = (
                [value]
                if isinstance(value, Sdf.AssetPath)
                else (
                    list(value)
                    if attr.GetTypeName() == Sdf.ValueTypeNames.AssetArray and value
                    else []
                )
            )
            for asset in values:
                if not asset.path:
                    continue
                resolved = asset.resolvedPath
                tile_paths = []
                if '<UDIM>' in asset.path:
                    # USD asset patterns deliberately have no single resolved
                    # file. Verify every concrete tile in the anchored layer.
                    layers = attr.GetPropertyStack()
                    anchored = (Sdf.ComputeAssetPathRelativeToLayer(layers[0].layer, asset.path)
                                if layers else asset.path)
                    pattern = Path(anchored)
                    tile_paths = sorted(pattern.parent.glob(pattern.name.replace('<UDIM>', '[1-9][0-9][0-9][0-9]')))
                if tile_paths:
                    for tile in tile_paths:
                        textures[str(tile)] = {'path': asset.path.replace('<UDIM>', tile.stem.split('.')[-1]),
                                               'resolved_path': str(tile), 'sha256': _sha(tile)}
                elif not resolved or not Path(resolved).is_file():
                    result["missing_assets"].append(asset.path)
                elif Path(resolved).suffix.lower() in TEXTURE_SUFFIXES:
                    textures[resolved] = {
                        "path": asset.path,
                        "resolved_path": resolved,
                        "sha256": _sha(resolved),
                    }
        connectable = UsdShade.ConnectableAPI(prim)
        if connectable:
            for port in list(connectable.GetInputs()) + list(connectable.GetOutputs()):
                if port.HasConnectedSource():
                    queue.append(port.GetConnectedSource()[0].GetPrim())
    result.update(
        shader_ids=sorted(ids),
        preview_surface="UsdPreviewSurface" in ids,
        textures=sorted(textures.values(), key=lambda x: x["path"]),
    )
    result["missing_assets"] = sorted(set(result["missing_assets"]))
    return result


def _mesh_record(prim, UsdGeom):
    import numpy as np

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    errors, uv_records = [], []
    if points.ndim != 2 or points.shape[1:] != (3,) or not np.all(np.isfinite(points)):
        errors.append("invalid_points")
    if (
        counts.ndim != 1
        or indices.ndim != 1
        or not len(counts)
        or np.any(counts < 3)
        or int(counts.sum()) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(points))
    ):
        errors.append("invalid_topology")
    normals = mesh.GetNormalsAttr().Get()
    if normals is not None and len(normals):
        values = np.asarray(normals)
        if values.ndim != 2 or values.shape[1:] != (3,) or not np.all(np.isfinite(values)):
            errors.append("invalid_normals")
        elif np.any(np.linalg.norm(values, axis=1) < 1e-6):
            errors.append("zero_normals")
    for uv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        if str(uv.GetTypeName()) not in {"texCoord2f[]", "texCoord2d[]", "float2[]", "double2[]"}:
            continue
        raw = uv.Get()
        if raw is None:
            continue
        values = np.asarray(raw)
        flattened = uv.ComputeFlattened()
        interpolation = str(uv.GetInterpolation())
        expected = {
            "constant": 1,
            "uniform": len(counts),
            "vertex": len(points),
            "varying": len(points),
            "faceVarying": len(indices),
        }.get(interpolation)
        if (
            values.ndim != 2
            or values.shape[1:] != (2,)
            or not np.all(np.isfinite(values))
            or flattened is None
            or expected is None
            or len(flattened) != expected
        ):
            errors.append("invalid_uv:" + uv.GetPrimvarName())
        uv_records.append(
            {
                "name": uv.GetPrimvarName(),
                "interpolation": interpolation,
                "values": _array_hash(raw),
                "indices": _array_hash(uv.GetIndices() or []),
            }
        )
    return {
        "prim_path": str(prim.GetPath()),
        "points": len(points),
        "faces": len(counts),
        "triangles": int(sum(max(0, int(x) - 2) for x in counts)),
        "authored_normals": len(normals) if normals is not None else 0,
        "normal_interpolation": str(mesh.GetNormalsInterpolation()),
        "uv": uv_records,
        "errors": errors,
        "signatures": {
            "points": _array_hash(mesh.GetPointsAttr().Get()),
            "counts": _array_hash(counts),
            "indices": _array_hash(indices),
            "normals": _array_hash(normals if normals is not None else []),
        },
    }


def _asset_provenance(manifest, root, assets_root):
    """Compare localized original dependency bytes against installed source bytes."""
    records, unmatched, errors = [], [], []
    warehouse = assets_root / "PhysicalAI-SimReady-Warehouse-01"
    materials = assets_root / "PhysicalAI-SimReady-Materials-package"
    for item in manifest["dependencies"]:
        source = item.get("source_path", "")
        installed, family = None, None
        for marker, location, name in (
            ("/assets/warehouse/", warehouse, "Warehouse-01"),
            ("/PhysicalAI-SimReady-Warehouse-01/", warehouse, "Warehouse-01"),
            ("/assets/materials/", materials, "Materials-v0.2.0"),
            ("/PhysicalAI-SimReady-Materials-package/", materials, "Materials-v0.2.0"),
        ):
            if marker in source:
                installed = location / source.split(marker, 1)[1]
                family = name
                break
        if installed is None:
            continue
        if not installed.is_file():
            unmatched.append(
                {"logical_path": item["logical_path"], "installed_path": str(installed)}
            )
            continue
        current = _sha(installed)
        copied = _sha(root / item["logical_path"])
        if current != copied or copied != item["sha256"]:
            errors.append("installed_asset_bytes_differ:" + item["logical_path"])
        records.append(
            {
                "logical_path": item["logical_path"],
                "installed_source": str(installed),
                "sha256": copied,
                "family": family,
                "matches_installed": current == copied,
            }
        )
    documents = {}
    for path in (
        assets_root / "README.md",
        assets_root / "warehouse-manifest.json",
        warehouse / "README.md",
        assets_root / "PhysicalAI-SimReady-Materials/README.md",
        assets_root / "PhysicalAI-SimReady-Materials/LICENSE.md",
    ):
        if path.is_file():
            documents[str(path)] = _sha(path)
    return {
        "assets_root": str(assets_root),
        "warehouse_revision": "c7fe115cb79c7ddbd0532630d7768b5736b0ecc4",
        "materials_release": "v0.2.0",
        "documents": documents,
        "matched_files": records,
        "missing_installed_sources": unmatched,
        "errors": errors,
    }


def _source_stage(manifest, spec, root, Usd):
    """Open only the canonical captured baseline, never a mutable alias."""
    baseline = "source_baseline.usda"
    if (manifest.get("metadata", {}).get("source_baseline_ref") != baseline
            or baseline not in manifest["files"]):
        return None, ["canonical_captured_baseline_unavailable"]
    stage = Usd.Stage.Open(str(root / baseline))
    return (stage, []) if stage else (None, ["captured_baseline_not_composed"])


def audit_scene(path, *, assets_root=DEFAULT_ASSETS_ROOT):
    """Return a separate structural fidelity report; never mutate scene files."""
    import numpy as np
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from .contracts import validate_scene_manifest, verify_manifest_files

    path = Path(path).absolute()
    if path.is_dir():
        path /= "scene_manifest.json"
    root, assets_root = path.parent, Path(assets_root).absolute()
    manifest = validate_scene_manifest(json.loads(path.read_text()))
    report = {
        "schema": SCHEMA,
        "status": "unknown",
        "scene_content_hash": manifest["scene_content_hash"],
        "scope": "industrial_visual_structure",
        "render_quality": "not_run",
        "checks": [],
        "measurements": {},
        "asset_provenance": {},
        "entities": [],
        "meshes": [],
        "errors": [],
        "unknowns": [],
        "evidence_refs": [],
        "limitations": [
            "CPU USD checks do not establish photographic realism or native render quality",
            "AABB agreement alone does not prove grasp/contact surface or internal cavity correctness",
        ],
    }
    errors, unknowns = report["errors"], report["unknowns"]
    try:
        verify_manifest_files(manifest, root)
    except (ValueError, OSError) as exc:
        errors.append("scene_closure_invalid:" + str(exc))
        report["status"] = "failed"
        return report
    spec = json.loads((root / manifest["scene_spec_path"]).read_text())
    stage = Usd.Stage.Open(str(root / manifest["root_usd"]))
    if not stage:
        errors.append("root_stage_not_composed")
        report["status"] = "failed"
        return report
    if "inventory_mass_readback" in manifest["sidecars"]:
        from .validation import _validate_inventory_mass_readback

        try:
            totals = _validate_inventory_mass_readback(stage, spec, json.loads(
                (root / manifest["sidecars"]["inventory_mass_readback"]).read_text()))
            report["inventory_mass"] = {"status": "passed", "source": "authored_USD_not_native_tensor",
                                        "inventory_totals": totals}
            report["checks"].append("final_inventory_mass_and_registered_ownership")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append("inventory_mass_readback_invalid:" + str(exc))
    from .clutter import validate_clutter

    report["clutter"] = validate_clutter(stage, spec, root)
    errors.extend(report["clutter"]["errors"])
    from .industrial_environment import validate_environment

    report["industrial_environment"] = validate_environment(stage, spec)
    errors.extend(report["industrial_environment"]["errors"])
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0 or str(UsdGeom.GetStageUpAxis(stage)) != "Z":
        errors.append("stage_units_not_metres_z_up")
    provenance = _asset_provenance(manifest, root, assets_root)
    report["asset_provenance"] = provenance
    errors.extend(provenance["errors"])
    if not provenance["matched_files"]:
        unknowns.append("installed_SimReady_provenance_missing")
    if provenance["missing_installed_sources"]:
        unknowns.append("some_installed_SimReady_sources_unavailable")
    baseline, baseline_errors = _source_stage(manifest, spec, root, Usd)
    unknowns.extend(baseline_errors)
    if spec["task"]["id"] == "logistics_sorting":
        from .sorting_fixtures import validate_families

        frozen_catalog = root / "source_inputs/configs/fede/eal/scenes/sorting_fixture_modules.json"
        report["functional_fixture_families"] = validate_families(
            stage, baseline, spec,
            catalog=json.loads(frozen_catalog.read_text()) if frozen_catalog.is_file() else None)
        errors.extend(report["functional_fixture_families"]["errors"])
        from .sorting_heights import validate_heights

        height_record = root / "height_reassembly.json"
        report["functional_heights"] = validate_heights(
            stage, baseline, spec, json.loads(height_record.read_text()) if height_record.is_file() else None)
        errors.extend(report["functional_heights"]["errors"])
    transforms = UsdGeom.XformCache()
    source_transforms = UsdGeom.XformCache()
    source_native = spec.get("task_binding", {}).get("native_manifest", {})
    report["baseline_geometry_provenance"] = {
        "source": spec.get("task_binding", {}).get("source", {}),
        "fixture_variants": [
            {
                key: item[key]
                for key in ("id", "asset", "dimensions_xyz", "derived_geometry")
                if key in item
            }
            for item in source_native.get("fixtures", [])
        ],
        "package_variants": [
            {key: item[key] for key in ("id", "source_asset", "half_extents_xyz") if key in item}
            for item in source_native.get("products", [])
        ],
        "scope": "Hash-bound installed task variants; source SKU dimensions are retained, not claimed to be all unscaled catalog originals",
        "procedural_width_depth_families": "unsupported",
        "new_changes": "rigid station poses, measured-footprint metal supports, inventory and lighting",
    }
    if spec.get("task_binding", {}).get("functional_fixture_families"):
        report["baseline_geometry_provenance"].update(
            procedural_width_depth_families=spec["task_binding"]["functional_fixture_families"],
            new_changes="constant-cross-section end modules, rigid end-component relocation, original meshes preserved; native qualification pending")
    family = spec.get("task_binding", {}).get("fixture_sku")
    if family:
        from .fixture_skus import validate_dispatch_geometry

        report["fixture_family"] = validate_dispatch_geometry(stage, spec, manifest, root)
        errors.extend(report["fixture_family"]["errors"])
        report["baseline_geometry_provenance"].update(
            procedural_width_depth_families={"DispatchTable": {
                "selected": family["family_id"], "candidates": family["candidate_families"],
                "scope": "natural-size two-SKU destination fixture only; other equipment families unverified",
                "native_qualified": False}},
            new_changes="hash-bound natural DispatchTable SKU assembly, rigid station poses, supports, inventory and lighting")
        if family["family_id"] != "source":
            assembly = json.loads((root / "fixture_sku_assembly.json").read_text())
            report["fixture_material_scope"] = {
                "authoritative_RTX": "original_MDL_and_authored_inputs_preserved",
                "portable_surface": "visible_texture_backed_approximation",
                "pixel_equivalence": "not_established",
                "render_review": "required_not_run",
                "materials": assembly["portable_PBR_added_from_original_inputs"],
            }
            report["limitations"].append(
                "Natural SKU portable fallback is not pixel-equivalent to original MDL; projected UV and full MDL processing require native render review")
    counts, materials, mesh_records = Counter(), {}, {}
    tex_hashes, visible_proxy, visible_primitives = set(), [], []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsActive() or not _visible(prim, UsdGeom) or not prim.IsA(UsdGeom.Gprim):
            continue
        key = str(prim.GetPath())
        counts["visible_" + str(prim.GetTypeName())] += 1
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        mkey = str(material.GetPath()) if material else "unbound"
        if mkey not in materials:
            materials[mkey] = _material_graph(material, Sdf, UsdShade)
        shading = materials[mkey]
        if not material:
            errors.append("visible_geometry_unbound_material:" + key)
        elif not shading["default_surface"] or not shading["preview_surface"]:
            errors.append("portable_PBR_surface_missing:" + key)
        errors.extend("unresolved_material_asset:" + p for p in shading["missing_assets"])
        tex_hashes.update(t["sha256"] for t in shading["textures"])
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            counts["visible_collision_geometry"] += 1
            parts = [p.lower() for p in key.split("/")]
            if any(
                p in {"collision", "collisions", "collider", "colliders", "proxy"}
                or p.endswith("_col")
                for p in parts
            ):
                visible_proxy.append(key)
        if not prim.IsA(UsdGeom.Mesh):
            visible_primitives.append(key)
            continue
        record = _mesh_record(prim, UsdGeom)
        record["material"] = mkey
        record["texture_count"] = len(shading["textures"])
        mesh_records[key] = record
        counts["visible_triangles"] += record["triangles"]
        if shading["textures"] and not record["uv"]:
            record["errors"].append("textured_mesh_missing_UV")
        errors.extend(reason + ":" + key for reason in record["errors"])
        if baseline:
            source_prim = baseline.GetPrimAtPath(key)
            if source_prim and source_prim.IsA(UsdGeom.Mesh):
                source = _mesh_record(source_prim, UsdGeom)
                old_linear = np.asarray(source_transforms.GetLocalToWorldTransform(source_prim))[
                    :3, :3
                ]
                new_linear = np.asarray(transforms.GetLocalToWorldTransform(prim))[:3, :3]
                scales = np.linalg.svd(np.linalg.solve(old_linear, new_linear), compute_uv=False)
                record["relative_source_metric_scales"] = list(map(float, scales))
                if not np.allclose(scales, [1.0, 1.0, 1.0], atol=2e-5, rtol=0.0):
                    errors.append("procedural_transform_changes_source_dimensions:" + key)
                if source["uv"] != record["uv"]:
                    errors.append("source_UV_arrays_changed:" + key)
                if any(
                    source["signatures"][name] != record["signatures"][name]
                    for name in ("counts", "indices")
                ):
                    errors.append("source_mesh_topology_changed_without_component_proof:" + key)
                old_points = np.asarray(
                    UsdGeom.Mesh(source_prim).GetPointsAttr().Get(), dtype=float
                )
                new_points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                if old_points.shape != new_points.shape or not np.allclose(
                    old_points, new_points, atol=2e-5, rtol=0.0
                ):
                    counts["modified_local_meshes"] += 1
                    record["local_points_changed"] = True
                    # Arbitrary point warps are not a verified industrial component family.
                    errors.append("nonrigid_mesh_change_lacks_industrial_component_proof:" + key)
                    if (
                        source["signatures"]["normals"] == record["signatures"]["normals"]
                        and record["authored_normals"]
                    ):
                        errors.append("modified_mesh_retains_source_normals:" + key)
                source_material = UsdShade.MaterialBindingAPI(source_prim).ComputeBoundMaterial()[0]
                source_graph = _material_graph(source_material, Sdf, UsdShade)
                old_textures = {t["sha256"] for t in source_graph["textures"]}
                new_textures = {t["sha256"] for t in shading["textures"]}
                barcode = prim.GetAttribute("eal:barcode").Get()
                semantic_rebind = (
                    barcode in set(spec.get("inventory", {}).get("barcodes", {}).values())
                    and bool(new_textures)
                    and str(material.GetPath()).endswith("/Code_" + str(barcode).replace("-", "_"))
                )
                if semantic_rebind:
                    record["semantic_texture_rebind"] = {
                        "barcode": barcode,
                        "reason": "sampled physical identity requires its encoded label",
                    }
                if not old_textures <= new_textures and not semantic_rebind:
                    record["lost_source_texture_hashes"] = sorted(old_textures - new_textures)
                    errors.append("source_PBR_texture_graph_lost:" + key)
                    counts["mesh_material_regressions"] += 1
    errors.extend("visible_collision_proxy:" + key for key in visible_proxy)
    if not counts["visible_Mesh"] or not counts["visible_triangles"]:
        errors.append("scene_has_no_visible_mesh_geometry")
    if not tex_hashes:
        errors.append("scene_has_no_visible_texture_backed_materials")
    bbox = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        ["default", "render", "proxy", "guide"],
        useExtentsHint=False,
        ignoreVisibility=True,
    )

    def extent(prim):
        value = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        return np.asarray([value.GetMin(), value.GetMax()], dtype=float)

    for entity in manifest["entities"]:
        prim = stage.GetPrimAtPath(entity["prim_path"])
        children = list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        visuals = [p for p in children if p.IsA(UsdGeom.Gprim) and _visible(p, UsdGeom)]
        colliders = [
            p
            for p in children
            if p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
        ]
        body = {
            "entity_id": entity["entity_id"],
            "prim_path": entity["prim_path"],
            "visible_meshes": sum(p.IsA(UsdGeom.Mesh) for p in visuals),
            "visible_triangles": sum(
                mesh_records.get(str(p.GetPath()), {}).get("triangles", 0) for p in visuals
            ),
            "collision_shapes": len(colliders),
        }
        if visuals and colliders:
            vb, cb = (
                np.asarray([extent(p) for p in visuals]),
                np.asarray([extent(p) for p in colliders]),
            )
            visual_bounds = np.stack([vb[:, 0].min(axis=0), vb[:, 1].max(axis=0)])
            collision_bounds = np.stack([cb[:, 0].min(axis=0), cb[:, 1].max(axis=0)])
            body.update(
                visual_bounds_m=visual_bounds.tolist(),
                collision_bounds_m=collision_bounds.tolist(),
                collision_visual_boundary_error_m=float(
                    np.max(np.abs(visual_bounds - collision_bounds))
                ),
            )
            # Record a conservative mismatch; do not treat matching AABBs as surface equivalence.
            dimensions = visual_bounds[1] - visual_bounds[0]
            if np.any(
                np.abs(visual_bounds - collision_bounds) > np.maximum(0.03, dimensions * 0.15)
            ):
                errors.append("collision_visual_envelope_mismatch:" + entity["entity_id"])
        report["entities"].append(body)
    report["checks"] = [
        "scene_dependency_bytes",
        "installed_SimReady_provenance",
        "visible_mesh_topology",
        "normal_and_UV_arrays",
        "connected_PBR_and_texture_graph",
        "source_material_preservation",
        "nonrigid_mesh_change_proof",
        "rigid_source_dimension_preservation",
        "visible_collision_proxy_exclusion",
        "collision_visual_envelopes",
    ]
    report["measurements"] = {
        **dict(counts),
        "bound_materials": len(materials),
        "visible_texture_hashes": len(tex_hashes),
        "installed_source_files": len(provenance["matched_files"]),
        "visible_primitive_paths": visible_primitives,
        "visible_proxy_paths": visible_proxy,
    }
    report["meshes"] = list(mesh_records.values())
    report["materials"] = list(materials.values())
    report["errors"] = sorted(set(errors))
    report["unknowns"] = sorted(set(unknowns))
    report["status"] = "failed" if errors else "unknown" if unknowns else "passed"
    # Absolute output paths are never part of frozen audit identity.
    prefixes = (str(root), str(root.resolve()))

    def logical(value):
        if isinstance(value, dict):
            return {key: logical(item) for key, item in value.items()}
        if isinstance(value, list):
            return [logical(item) for item in value]
        if isinstance(value, str):
            for prefix in prefixes:
                if value.startswith(prefix + "/"):
                    return value[len(prefix) + 1 :]
        return value

    return logical(report)


def sealed_fidelity_report(report):
    """Stable content-bound audit payload, excluding its own scene content hash."""
    return {key: value for key, value in report.items() if key != "scene_content_hash"}


def write_fidelity_report(scene_manifest, output, *, assets_root=DEFAULT_ASSETS_ROOT):
    """Publish diagnostic report and provenance separately from the frozen scene."""
    from .generator import write_new_json

    report = audit_scene(scene_manifest, assets_root=assets_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_new_json(output / "fidelity_report.json", report)
    write_new_json(output / "asset_provenance.json", report["asset_provenance"])
    return report
