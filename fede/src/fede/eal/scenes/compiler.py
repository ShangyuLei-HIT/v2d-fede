"""Deterministic USD materialization and content closure for both EAL tasks.

The sampled spec is the only source of stochastic choices. Source stages are
read-only, and a failed build remains in its own .partial directory.
"""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
from pathlib import Path

from .catalog import ROOT, digest, file_hash
from .contracts import (
    initialization_spec_hash,
    scene_content_hash,
    scene_spec_hash,
    validate_scene_manifest,
    validate_scene_spec,
)
from .tote import transform_point


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def require_tote_without_elevation(spec, stage=None):
    """Reject new lift-bearing tote builds; historical packages remain readable.

    This checks declarations before output creation, and the composed source
    and final stage independently. It never edits an existing USD or contract.
    Robot torso/leg articulations are unrelated to this removed workcell lift.
    """
    if spec.get("task", {}).get("id") != "tote_exchange":
        return
    binding = spec.get("task_binding", {})
    native = binding.get("native_manifest", {})
    task = native.get("task_spec", {})
    if task.get("floor_target_projection"):
        from .tote_floor_reach import validate_floor_projection
        validate_floor_projection(task,native)
    if task.get("floor_target_projection", {}).get("status") == "no_eligible_targets":
        raise ValueError("No eligible G1 floor targets; no native episode may be compiled")
    if (binding.get("elevation_station") or native.get("elevation_stations")
            or task.get("required_elevation_home") or task.get("required_elevation_guides_open")
            or spec.get("initialization", {}).get("video_machine_initial_states")):
        raise ValueError("New tote scenes must not contain an elevation platform or elevation task requirements")
    for record in spec.get("entities", []):
        path = str(record.get("prim_path", ""))
        if (record.get("geometry", {}).get("mechanical_elevation_station")
                or path == "/World/Task/Elevation" or path.startswith("/World/Task/Elevation/")):
            raise ValueError("New tote scenes must not contain elevation platform geometry")
    if stage is not None:
        for prim in stage.TraverseAll():
            path = str(prim.GetPath())
            if path == "/World/Task/Elevation" or path.startswith("/World/Task/Elevation/"):
                raise ValueError("New tote source/final USD contains removed elevation platform geometry: " + path)


def compile_initial_joint_state(stage, spec, destination):
    """Persist the frozen G1 stance before a delivered USD can start physics.

    Link transforms alone do not initialize reduced-coordinate PhysX joints.
    This is initial construction of the candidate stage, never an execution
    state setter. Use the spec's coordinates rather than a profile idle pose.
    """
    if spec["embodiment"]["id"] != "g1_dex3":
        return None
    import struct
    import sys

    module_root = str(ROOT / "assets/real2sim/logistics_sorting_benchmark/src")
    added = module_root not in sys.path
    if added:
        sys.path.insert(0, module_root)
    try:
        from logistics_benchmark.runtime.backends.isaac_initial_state import author_initial_joint_state

        robot = spec["task_binding"]["native_manifest"]["robot"]
        receipt = author_initial_joint_state(stage, robot)
    finally:
        if added:
            sys.path.remove(module_root)
    if receipt["status"] != "authored":
        raise ValueError("G1 delivery requires declared source initial joint coordinates")
    for record in receipt["joints"].values():
        prim = stage.GetPrimAtPath(record["prim_path"])
        actual = prim.GetAttribute("state:angular:physics:position").Get()
        velocity = prim.GetAttribute("state:angular:physics:velocity").Get()
        expected = struct.unpack("f", struct.pack("f", record["position_degrees"]))[0]
        if actual != expected or velocity != 0.:
            raise ValueError("Authored native initial joint state readback differs from frozen coordinates")
        record.update(authored_position_degrees=actual, authored_velocity_degrees_s=velocity,
                      native_dtype="float32")
    receipt.update(
        scope="initial_construction_only_not_native_task_qualification",
        source_robot_manifest_sha256=digest(robot),
        initializer_sha256=file_hash(Path(module_root) / "logistics_benchmark/runtime/backends/isaac_initial_state.py"),
    )
    write_json(Path(destination) / "native_initial_joint_state.json", receipt)
    return receipt


def compile_inventory_mass_readback(stage, spec, destination):
    """Read authored body masses without changing a body or its inventory."""
    from .tote_mass import MASS_PROVENANCE_SCHEMA, prepare_mass_provenance

    native = spec["task_binding"]["native_manifest"]
    declared = native.get("mass_provenance", {})
    if declared.get("schema") != MASS_PROVENANCE_SCHEMA:
        return None
    if declared != prepare_mass_provenance(spec)["task_binding"]["native_manifest"]["mass_provenance"]:
        raise ValueError("Final inventory mass provenance differs from frozen items")
    import struct
    from pxr import UsdPhysics

    if UsdPhysics.GetStageKilogramsPerUnit(stage) != 1.:
        raise ValueError("Inventory mass readback requires native kilogram units")
    bodies = {}
    for collection in ("bins", "products", "inventory_products"):
        for item in native.get(collection, []):
            prim = stage.GetPrimAtPath(item["prim_path"])
            if (not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                    or UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False):
                raise ValueError("Inventory mass requires its active native rigid root: " + item["id"])
            attribute = UsdPhysics.MassAPI(prim).GetMassAttr()
            actual = attribute.Get()
            try:
                expected = struct.unpack("f", struct.pack("f", item["mass_kg"]))[0]
            except (OverflowError, struct.error) as exc:
                raise ValueError("Inventory mass cannot be represented by the native float32 attribute") from exc
            if (not attribute.HasAuthoredValueOpinion() or str(attribute.GetTypeName()) != "float"
                    or actual is None or not math.isfinite(actual) or actual <= 0 or actual != expected):
                raise ValueError("Authored inventory mass differs from frozen source: " + item["id"])
            bodies[item["id"]] = {"prim_path": item["prim_path"], "native_collection": collection,
                "declared_mass_kg": item["mass_kg"], "authored_mass_kg": actual,
                "attribute_type": "float", "native_dtype": "float32"}
    bins = {}
    for identity, item in declared["bin_mass_ledger"].items():
        cargo = math.fsum(bodies[p]["authored_mass_kg"] for p in item["product_ids"])
        empty = bodies[identity]["authored_mass_kg"]
        bins[identity] = {"empty_mass_kg": empty, "cargo_mass_kg": cargo,
            "gross_mass_kg": math.fsum([empty, cargo]), "product_ids": item["product_ids"][:],
            "initially_spilled_product_ids": item["initially_spilled_product_ids"][:]}
    empty_total = math.fsum(item["empty_mass_kg"] for item in bins.values())
    cargo_total = math.fsum(bodies[p]["authored_mass_kg"] for p in declared["product_mass_ledger"])
    receipt = {"schema": "fede.eal.tote_authored_mass_readback.v1",
        "source": "independent_USD_MassAPI_authored_attribute_readback",
        "declared_ledger_sha256": digest(declared), "mass_unit": "kg", "measured_real": False,
        "native_tensor_readback": False, "cargo_semantics": declared["cargo_semantics"],
        "body_masses": bodies, "bin_mass_ledger": bins,
        "inventory_totals": {"bin_count": len(bins), "product_count": len(declared["product_mass_ledger"]),
            "empty_bin_mass_kg": empty_total, "cargo_mass_kg": cargo_total,
            "gross_mass_kg": math.fsum([empty_total, cargo_total])}}
    write_json(Path(destination) / "inventory_mass_readback.json", receipt)
    return receipt


def _asset_logical(path):
    return "dependencies/fs/" + Path(path).absolute().as_posix().lstrip("/")


def _copy_dependencies(stage, destination):
    """Copy original bytes, including sublayers, textures and shader libraries.

    Original tree relationships are retained. The compiled root is a derived
    flattened layer, whose asset paths are changed to package-relative paths.
    """
    from pxr import Sdf, UsdUtils

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(stage.GetRootLayer().identifier)
    sdk_mdl = Path("/isaac-sim/kit/mdl")
    sdk_known = {"OmniPBR.mdl": sdk_mdl / "core/Base/OmniPBR.mdl"}
    unknown = [p for p in unresolved if p not in sdk_known]
    if unknown:
        raise FileNotFoundError("unresolved scene dependencies: " + ", ".join(unknown))
    paths = {Path(layer.realPath).absolute() for layer in layers if layer.realPath}
    paths.update(Path(p).absolute() for p in assets)
    # MDL import dependencies are not exposed by OpenUSD. Freeze the installed
    # SDK shader tree and complete local material directories as an explicit
    # conservative closure, instead of pretending USD traversal saw imports.
    if unresolved:
        paths.update(p.absolute() for p in sdk_mdl.rglob("*") if p.is_file())
    for path in list(paths):
        if path.suffix == ".mdl":
            paths.update(p.absolute() for p in path.parent.rglob("*") if p.is_file())
    mapping, records = {}, []
    for path in sorted(paths):
        if not path.is_file():
            raise FileNotFoundError(path)
        logical = _asset_logical(path)
        target = destination / logical
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        mapping[str(path)] = logical
        records.append(
            {
                "logical_path": logical,
                "sha256": file_hash(target),
                "kind": "usd_layer" if path.suffix in {".usd", ".usda", ".usdc"} else "asset",
                "source_path": str(path),
                "storage_commitment": "self_contained_export",
            }
        )
    # OpenUSD numbers flattened prototypes by instance-cache insertion order,
    # which is process-dependent. Expand instances in a private session layer
    # before flattening so equal inputs emit equal USD bytes across workers.
    from pxr import Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        while True:
            instances = [prim for prim in stage.Traverse() if prim.IsInstance()]
            if not instances:
                break
            for prim in instances:
                prim.SetInstanceable(False)
    flat = stage.Flatten()
    compiled = destination / "scene.usda"
    flat.Export(str(compiled))
    from pxr import Usd

    result = Usd.Stage.Open(str(compiled))
    for prim in result.TraverseAll():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() not in {Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray}:
                continue
            value = attr.Get()
            if value is None:
                continue
            values = [value] if attr.GetTypeName() == Sdf.ValueTypeNames.Asset else list(value)
            replaced = []
            for asset in values:
                if not asset.path:
                    replaced.append(asset)
                    continue
                raw = asset.resolvedPath or asset.path
                if raw in sdk_known:
                    raw = str(sdk_known[raw])
                if not Path(raw).is_absolute():
                    candidate = (Path(stage.GetRootLayer().realPath).parent / raw).absolute()
                    raw = str(candidate)
                logical = mapping.get(str(Path(raw).absolute()))
                if logical is None:
                    raise FileNotFoundError(f"unindexed compiled asset: {asset.path}")
                replaced.append(Sdf.AssetPath(logical))
            attr.Set(replaced[0] if attr.GetTypeName() == Sdf.ValueTypeNames.Asset else replaced)
    result.GetRootLayer().Save()
    return result, records, mapping


def _matrix(position, orientation):
    from pxr import Gf

    q = Gf.Quatd(float(orientation[3]), Gf.Vec3d(*orientation[:3]))
    matrix = Gf.Matrix4d().SetRotate(q)
    matrix.SetTranslateOnly(Gf.Vec3d(*position))
    return matrix


def _set_world_pose(stage, prim, position, orientation):
    from pxr import UsdGeom

    parent = prim.GetParent()
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(parent)
    local = _matrix(position, orientation) * parent_world.GetInverse()
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(local)


def _engineering_materials(stage, destination, spec, dependencies):
    """Localize a frozen installed PBR baseline without changing collision laws."""
    import sys

    from pxr import Sdf, Usd, UsdGeom, UsdShade

    asset_spec = spec["task_binding"]["fidelity_assets"]
    source_root = Path(asset_spec["material_package_root"])
    for relative, expected in asset_spec["files"].items():
        if file_hash(source_root / relative) != expected:
            raise ValueError("installed fidelity material changed: " + relative)
    library_path = str(ROOT / "assets/real2sim/logistics_sorting_benchmark/src")
    if library_path not in sys.path:
        sys.path.insert(0, library_path)
    from logistics_benchmark.tools.isaac_scene_assets import Library
    from logistics_benchmark.tools.isaac_scene_geometry import preview_material

    library = Library(destination, Path(asset_spec["assets_root"]))
    for name, relative in asset_spec["materials"].items():
        material = library.import_material(stage, name, relative)
        original = Usd.Stage.Open(str(source_root / "Materials" / relative))
        inputs = {
            a.GetName()[7:]: a.Get()
            for a in original.GetDefaultPrim().GetAttributes()
            if a.GetName().startswith("inputs:")
        }

        def texture(key, inputs=inputs):
            value = inputs.get(key)
            if not value:
                return None
            resolved = Path(value.resolvedPath)
            return (Path("assets/materials") / resolved.relative_to(source_root)).as_posix()

        preview_material(
            stage,
            str(material.GetPath()),
            color=inputs.get("base_color", (0.5, 0.5, 0.5)),
            roughness=inputs.get("specular_roughness", 0.5),
            metallic=inputs.get("base_metalness", 0.0),
            texture=texture("base_color_texture_file"),
            normal_texture=texture("geometry_normal_texture_file"),
            roughness_texture=texture("specular_roughness_texture_file"),
        )
    for relative, expected in asset_spec["files"].items():
        logical = "assets/materials/" + relative
        if file_hash(destination / logical) != expected:
            raise ValueError("localized fidelity material differs: " + relative)
        dependencies.append(
            {
                "logical_path": logical,
                "source_path": str(source_root / relative),
                "sha256": expected,
                "kind": "usd_layer"
                if Path(relative).suffix in (".usd", ".usda", ".usdc")
                else "asset",
                "storage_commitment": "self_contained_export",
            }
        )
    import numpy as np
    from pxr import Gf, UsdPhysics, Vt

    for prim in list(stage.Traverse()):
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Cube) or not path.startswith("/World/Environment/"):
            continue
        family = (
            "EngineeringConcrete"
            if "Floor" in path
            else "EngineeringWallPaint"
            if "Wall" in path
            else None
        )
        if family is None:
            continue
        half = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2) / 2
        points = np.asarray(
            [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)],
            dtype=float,
        )
        faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        world = np.asarray([matrix.Transform(Gf.Vec3d(*p)) for p in points])
        indices, normals, uv = [], [], []
        for face in faces:
            normal = np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])
            normal /= np.linalg.norm(normal)
            projection = [axis for axis in range(3) if axis != int(np.argmax(np.abs(normal)))]
            indices.extend(face)
            normals.extend([normal.tolist()] * 4)
            uv.extend([[float(world[i, a]) for a in projection] for i in face])
        prim.SetTypeName("Mesh")
        mesh = UsdGeom.Mesh(prim)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material.Get(stage, "/World/Looks/" + family)
        )


def _support_contacts(stage, prim):
    """Locate separate authored ground-contact patches before lifting a fixture."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    cache, samples = UsdGeom.XformCache(), []
    for child in Usd.PrimRange(prim):
        matrix = cache.GetLocalToWorldTransform(child)
        if child.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(child).GetPointsAttr().Get()
            if points:
                m = np.asarray(matrix)
                samples.extend((np.asarray(points) @ m[:3, :3] + m[3, :3]).tolist())
        elif child.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(child).GetSizeAttr().Get() or 2) / 2
            samples.extend(
                [
                    list(matrix.Transform(Gf.Vec3d(x, y, z)))
                    for x in (-half, half)
                    for y in (-half, half)
                    for z in (-half, half)
                ]
            )
    if not samples:
        return []
    points = np.asarray(samples)
    bottom = float(points[:, 2].min())
    if bottom > 0.08 or bottom < -0.03:
        return []  # Shelves/monitors have their own structural parent support.
    low = np.unique(np.round(points[points[:, 2] <= bottom + 0.003], 6), axis=0)
    pending, groups = set(range(len(low))), []
    while pending:
        component, queue = [], [pending.pop()]
        while queue:
            index = queue.pop()
            component.append(index)
            neighbors = {i for i in pending if np.linalg.norm(low[i, :2] - low[index, :2]) < 0.11}
            pending.difference_update(neighbors)
            queue.extend(sorted(neighbors))
        groups.append(low[component])
    return [
        {
            "center": [*map(float, (g[:, :2].min(axis=0) + g[:, :2].max(axis=0)) / 2), bottom],
            "footprint": list(map(float, np.maximum(np.ptp(g[:, :2], axis=0) + 0.012, 0.06))),
        }
        for g in groups
        if len(g) >= 2
    ]


def _beveled_support_mesh(stage, path, dimensions, center, material):
    """Machine support plate with chamfered edges, face normals and metric UVs."""
    import itertools

    import numpy as np
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    half = np.asarray(dimensions, dtype=float) / 2
    bevel = min(0.002, float(half.min()) * 0.35)
    vertices, lookup = [], {}
    for signs in itertools.product((-1, 1), repeat=3):
        for axis in range(3):
            xyz = np.asarray(signs) * (half - bevel)
            xyz[axis] = signs[axis] * half[axis]
            lookup[(signs, axis)] = len(vertices)
            vertices.append(xyz)
    faces = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            face = []
            for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
                signs = [0, 0, 0]
                signs[axis] = sign
                signs[other[0]] = a
                signs[other[1]] = b
                face.append(lookup[(tuple(signs), axis)])
            faces.append(face)
    for free in range(3):
        first, second = [i for i in range(3) if i != free]
        for a, b in itertools.product((-1, 1), repeat=2):
            signs1 = [0, 0, 0]
            signs1[first] = a
            signs1[second] = b
            signs1[free] = -1
            signs2 = signs1[:]
            signs2[free] = 1
            faces.append(
                [
                    lookup[(tuple(signs1), first)],
                    lookup[(tuple(signs1), second)],
                    lookup[(tuple(signs2), second)],
                    lookup[(tuple(signs2), first)],
                ]
            )
    for signs in itertools.product((-1, 1), repeat=3):
        faces.append([lookup[(signs, axis)] for axis in range(3)])
    indices, counts, normals, uv = [], [], [], []
    for face in faces:
        triangle = np.asarray([vertices[i] for i in face[:3]])
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        normal /= np.linalg.norm(normal)
        if float(np.dot(normal, np.mean([vertices[i] for i in face], axis=0))) < 0:
            face.reverse()
            normal = -normal
        projection = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
        counts.append(len(face))
        indices.extend(face)
        normals.extend([normal.tolist()] * len(face))
        uv.extend([[float(vertices[i][a] / 0.25) for a in projection] for i in face])
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = np.asarray(vertices) + np.asarray(center)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    ).Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    mesh.GetPrim().CreateAttribute("eal:industrial_component", Sdf.ValueTypeNames.String).Set(
        "chamfered_steel_support_v1"
    )
    return mesh


def _deform_static(stage, prim, station):
    """Rigidly place real assets; add measured-footprint support hardware below."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    if station.get("support_design") == "full_range_height_reassembly":
        from .sorting_heights import reassemble_height

        return reassemble_height(stage, prim, station)

    if any(abs(float(value)) > 1e-12 for value in station["extent_delta"]):
        raise ValueError("imported industrial meshes cannot use nonrigid span warps")
    rise = float(station["height_delta"])
    if not 0 <= rise <= 0.065:
        raise ValueError("support component height is outside the frozen 0–65 mm range")
    contacts = _support_contacts(stage, prim) if rise else []
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    q = (
        Gf.Quatd(math.cos(station["yaw"] / 2), Gf.Vec3d(0, 0, math.sin(station["yaw"] / 2)))
        * matrix.ExtractRotationQuat()
    )
    orientation = [*q.GetImaginary(), q.GetReal()]
    _set_world_pose(stage, prim, transform_point(matrix.ExtractTranslation(), station), orientation)
    material = UsdShade.Material.Get(stage, "/World/Looks/EngineeringSupportSteel")
    if contacts and not material:
        raise ValueError("frozen engineering support steel material missing")
    for index, contact in enumerate(contacts):
        if max(contact["footprint"]) > 0.6:
            raise ValueError("ground patch needs a designed support frame, not an oversized shim")
        path = str(prim.GetPath()) + "/ProceduralSupport_" + str(index)
        support = UsdGeom.Xform.Define(stage, path).GetPrim()
        top = transform_point(contact["center"], station)
        _set_world_pose(stage, support, [top[0], top[1], contact["center"][2]], orientation)
        support.CreateAttribute("eal:support_height_m", Sdf.ValueTypeNames.Double).Set(rise)
        support.CreateAttribute("eal:source_contact_xyz", Sdf.ValueTypeNames.Double3).Set(
            Gf.Vec3d(*contact["center"])
        )
        width, depth = contact["footprint"]
        if rise < 0.012:
            _beveled_support_mesh(
                stage, path + "/PrecisionShim", [width, depth, rise], [0, 0, rise / 2], material
            )
        else:
            plate = min(0.005, rise * 0.2)
            _beveled_support_mesh(
                stage, path + "/BasePlate", [width, depth, plate], [0, 0, plate / 2], material
            )
            _beveled_support_mesh(
                stage, path + "/TopPlate", [width, depth, plate], [0, 0, rise - plate / 2], material
            )
            # A chamfered square steel pedestal preserves a broad load path;
            # its dimensions are derived from the original foot patch.
            _beveled_support_mesh(
                stage,
                path + "/LoadPedestal",
                [width * 0.7, depth * 0.7, rise - 2 * plate],
                [0, 0, rise / 2],
                material,
            )


def _repair_visual_proxy_leaks_and_normals(stage):
    """Hide unbound robot collision proxies and repair only undefined normals."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    repaired, hidden = [], []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if (
            str(prim.GetPath()).startswith("/World/Robot/")
            and prim.HasAPI(UsdPhysics.CollisionAPI)
            and prim.IsA(UsdGeom.Gprim)
            and not UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        ):
            UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            hidden.append(str(prim.GetPath()))
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        authored = mesh.GetNormalsAttr().Get()
        if authored is None or not len(authored):
            continue
        normals = np.asarray(authored).copy()
        zero = np.linalg.norm(normals, axis=1) < 1e-6
        if not np.any(zero):
            continue
        points = np.asarray(mesh.GetPointsAttr().Get())
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        interpolation = str(mesh.GetNormalsInterpolation())
        sums = np.zeros_like(normals)
        offset = 0
        for face_index, count in enumerate(counts):
            face = indices[offset : offset + count]
            normal = np.zeros(3)
            for j in range(1, count - 1):
                normal += np.cross(
                    points[face[j]] - points[face[0]], points[face[j + 1]] - points[face[0]]
                )
            norm = float(np.linalg.norm(normal))
            if norm > 1e-12:
                normal /= norm
                targets = (
                    range(offset, offset + count)
                    if interpolation == "faceVarying"
                    else face
                    if interpolation in ("vertex", "varying")
                    else [face_index]
                )
                for target in targets:
                    if target < len(sums):
                        sums[target] += normal
            offset += count
        for index in np.where(zero)[0]:
            norm = float(np.linalg.norm(sums[index]))
            if norm > 1e-12:
                normals[index] = sums[index] / norm
            else:
                # Isolated zero-area CAD vertices have no geometric normal.
                # Remove authored normals; renderer derives valid face normals.
                mesh.GetNormalsAttr().Clear()
                break
        else:
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        repaired.append(str(prim.GetPath()))
    return {"hidden_robot_collision_proxies": hidden, "repaired_undefined_normal_meshes": repaired}


def _bounds(cache, prim):
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return [list(box.GetMin()), list(box.GetMax())]


def measure_entities(stage, spec):
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        ["default", "render", "proxy", "guide"],
        useExtentsHint=False,
        ignoreVisibility=True,
    )
    transforms = UsdGeom.XformCache()
    measured = []
    for entity in spec["entities"]:
        prim = stage.GetPrimAtPath(entity["prim_path"])
        if not prim or not prim.IsActive():
            raise ValueError(f"missing active scene entity: {entity['entity_id']}")
        matrix = transforms.GetLocalToWorldTransform(prim)
        q = matrix.ExtractRotationQuat()
        colliders = []
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if (
                child.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get() is not False
            ):
                colliders.append(
                    {"prim_path": str(child.GetPath()), "bounds": _bounds(cache, child)}
                )
        measured.append(
            {
                "entity_id": entity["entity_id"],
                "task_role": entity["task_role"],
                "prim_path": entity["prim_path"],
                "position": list(matrix.ExtractTranslation()),
                "orientation": [*q.GetImaginary(), q.GetReal()],
                "bounds": _bounds(cache, prim),
                "collision": colliders,
                "dynamic": entity["physics"]["dynamic"],
            }
        )
    return measured


def _cameras(stage):
    from pxr import UsdGeom

    result = {}
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Camera):
            continue
        camera = UsdGeom.Camera(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        q = matrix.ExtractRotationQuat()
        result[str(prim.GetPath())] = {
            "position": list(matrix.ExtractTranslation()),
            "quaternion_xyzw": [*q.GetImaginary(), q.GetReal()],
            "world_matrix_usd_row_vector": [list(row) for row in matrix],
            "focal_length_mm": camera.GetFocalLengthAttr().Get(),
            "horizontal_aperture_mm": camera.GetHorizontalApertureAttr().Get(),
            "vertical_aperture_mm": camera.GetVerticalApertureAttr().Get(),
            "clipping_range_m": list(camera.GetClippingRangeAttr().Get()),
            "depth_model": "distance_to_image_plane",
        }
    return result


def _map(stage, spec, destination):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        ["default", "render", "proxy", "guide"],
        useExtentsHint=False,
        ignoreVisibility=True,
    )
    dynamic = {entity["prim_path"] for entity in spec["entities"] if entity["physics"]["dynamic"]}
    records, ground_bounds, robot_bounds, ground_collision = [], [], [], []
    # Map is conservative and private. All heights up to the complete loaded
    # envelope participate; high shelving is not silently filtered at 2 m.
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (
            not prim.HasAPI(UsdPhysics.CollisionAPI)
            or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False
        ):
            continue
        box = _bounds(cache, prim)
        if not all(math.isfinite(x) for corner in box for x in corner):
            raise ValueError("invalid active collider bounds: " + path)
        if path.startswith("/World/Robot"):
            robot_bounds.append({"prim_path": path, "bounds": box})
            continue
        if any(path == p or path.startswith(p + "/") for p in dynamic):
            continue
        ancestors, cursor = [], prim
        while cursor and not cursor.IsPseudoRoot():
            ancestors.append(cursor)
            cursor = cursor.GetParent()
        if any(
            p.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False
            and UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get() is not True
            for p in ancestors
        ):
            continue
        if any(p.GetName().lower() in {"floor", "ground", "groundplane"}
               or p.GetAttribute("eal:structural_role").Get() == "ground" for p in ancestors):
            ground_bounds.append(box)
            ground_collision.append({"prim_path": path, "bounds": box, "role": "ground",
                                     "classification_source": "frozen_compiler_ground_classification"})
            if prim.GetName().startswith("Pit") and prim.GetName().endswith("Base"):
                # A recessed equipment cassette is not navigable floor. Its
                # entire footprint remains conservatively blocked even when
                # the working surface is exactly flush with the ground.
                records.append({"prim_path": path, "bounds": box, "role": "floor_aperture"})
            continue
        if box[1][2] <= 0.0:
            continue
        records.append({"prim_path": path, "bounds": box})
    corners = [corner for r in records for corner in r["bounds"]]
    corners.extend(corner for box in ground_bounds for corner in box)
    lo = np.min(corners, axis=0)[:2] - 0.75 if corners else np.array([-5.0, -5.0])
    hi = np.max(corners, axis=0)[:2] + 0.75 if corners else np.array([5.0, 5.0])
    resolution = 0.05
    shape = np.ceil((hi - lo) / resolution).astype(int)[::-1]
    occupancy = np.zeros(shape, dtype=np.uint8)
    for record in records:
        box = np.array(record["bounds"])
        lower = np.floor((box[0, :2] - lo) / resolution - 1e-9).astype(int)
        upper = np.ceil((box[1, :2] - lo) / resolution + 1e-9).astype(int)
        occupancy[
            max(0, lower[1]) : min(shape[0], upper[1] + 1),
            max(0, lower[0]) : min(shape[1], upper[0] + 1),
        ] = 1
    # NavigationMap uses T_map_px to map [column, row, 1] to world metres.
    # Its inverse is the world-to-pixel projection used for raster queries.
    matrix = np.array(
        [
            [resolution, 0, lo[0]],
            [0, resolution, lo[1]],
            [0, 0, 1],
        ]
    )
    np.savez_compressed(destination / "map.npz", occupancy=occupancy, T_map_px=matrix)
    payload = {
        "resolution_m": resolution,
        "origin_xy": lo.tolist(),
        "bounds_xy": (
            [
                np.min(np.asarray(ground_bounds)[:, 0], axis=0)[:2].tolist(),
                np.max(np.asarray(ground_bounds)[:, 1], axis=0)[:2].tolist(),
            ]
            if ground_bounds
            else [lo.tolist(), hi.tolist()]
        ),
        "shape": shape.tolist(),
        "T_map_px": matrix.tolist(),
        "permission": "validator_private",
        "method": "actual_active_collision_world_aabb_conservative",
        "height_band": "all_non_ground_static_colliders",
        "collision": records,
        "ground_collision": ground_collision,
        "loaded_route_verified": False,
    }
    if robot_bounds:
        rb = np.asarray([item["bounds"] for item in robot_bounds])
        minimum, maximum = rb[:, 0].min(axis=0), rb[:, 1].max(axis=0)
        dimensions = maximum - minimum
        payload["robot_collision_envelope"] = {
            "status": "measured_authored_initial_pose",
            "source": "active_USD_collision_geometry",
            "bounds_m": [minimum.tolist(), maximum.tolist()],
            "dimensions_m": dimensions.tolist(),
            "circumscribed_radius_m": float(np.linalg.norm(dimensions[:2] / 2)),
            "collider_paths": [item["prim_path"] for item in robot_bounds],
            "folded_arm_footprint_verified": False,
            "loaded_swept_footprint_verified": False,
            "scope": "authored initial pose only; not a folded-arm or loaded navigation certificate",
        }
    write_json(destination / "map_geometry.json", payload)
    return payload


def _native_sidecars(stage, spec, destination, measured, mapping, map_geometry):
    from pxr import UsdGeom

    native = copy.deepcopy(spec["task_binding"]["native_manifest"])
    if spec["task_binding"].get("robot_assembly"):
        native["robot"] = json.loads((destination / "robot_assembly/native_robot.json").read_text())
    lookup = {e["entity_id"]: e for e in measured}
    cameras = _cameras(stage)
    source = ROOT / spec["task_binding"]["source"]["path"]
    if spec["task"]["id"] == "tote_exchange":
        for item in native["bins"] + native["products"] + native.get("inventory_products", []):
            actual = lookup[item["id"]]
            item.update(position_xyz=actual["position"], rotation_xyzw=actual["orientation"])
        for f in native["fixtures"]:
            actual = lookup[f["id"]]
            f["position_xyz"] = actual["position"]
            f["dimensions_xyz"] = [
                actual["bounds"][1][i] - actual["bounds"][0][i] for i in range(3)
            ]
        for region in native["regions"].values():
            region["rotation_xyzw"] = [
                0.0,
                0.0,
                math.sin(region.get("yaw_rad", 0.0) / 2),
                math.cos(region.get("yaw_rad", 0.0) / 2),
            ]
        physical_goal = native["task_spec"].get("floor_target_projection", {}).get("requested_goal", native["task_spec"]["goal"])
        slot_regions = ([native["regions"][t["slot_id"]] for t in physical_goal["targets"]]
                        if spec["task_binding"].get("full_shelf") else [native["regions"]["target_slot"]])
        labeled_regions = slot_regions + ([native["regions"]["old_tote_destination"]]
                                         if spec["task_binding"].get("common_access_workstations") else [])
        for item in native["bins"] + labeled_regions:
            label_path = item["prim_path"] + (
                "/LocationLabel" if item in labeled_regions else "/ToteCode"
            )
            label = stage.GetPrimAtPath(label_path)
            if label:
                cache = UsdGeom.XformCache()
                matrix = (
                    cache.GetLocalToWorldTransform(label)
                    * cache.GetLocalToWorldTransform(
                        stage.GetPrimAtPath(item["prim_path"])
                    ).GetInverse()
                )
                q = matrix.ExtractRotationQuat()
                points = UsdGeom.Mesh(label).GetPointsAttr().Get()
                if points and len(points) >= 3:
                    from pxr import Gf

                    corners = [matrix.Transform(Gf.Vec3d(*point)) for point in points]
                    normal = Gf.Cross(
                        corners[1] - corners[0], corners[2] - corners[0]
                    ).GetNormalized()
                    center = sum(corners, Gf.Vec3d(0.0)) / len(corners)
                    item["label_local_pose"] = {
                        "position": list(center),
                        "normal_local": list(normal),
                        "corners_local_xyz": [list(point) for point in corners],
                        "surface_prim_path": label_path,
                        "quaternion_xyzw": [*q.GetImaginary(), q.GetReal()],
                    }
        from .fixture_skus import synchronize_dispatch_geometry

        synchronize_dispatch_geometry(stage, spec, native)
        if spec["task_binding"].get("common_access_workstations"):
            from .tote_access import validate_common_access_geometry

            access_report = validate_common_access_geometry(stage, spec, native)
            write_json(destination / "common_access_geometry.json", access_report)
            if not access_report["valid"]:
                raise ValueError("common access physical geometry differs from frozen task: " + str(access_report["errors"]))
        if spec["task_binding"].get("fixture_sku"):
            for name, camera in native["cameras"].items():
                calibration = cameras[camera["prim_path"]]
                camera.update(eye_xyz=calibration["position"],
                              quaternion_xyzw=calibration["quaternion_xyzw"],
                              calibration_ref="camera_calibration.json")
                if name == "task":
                    camera["target_xyz"] = list(native["regions"]["target_slot"]["center_xyz"])
        native["task_spec"]["regions"] = copy.deepcopy(native["regions"])
        native["reference_geometry"] = {
            "procedural": True,
            "stations": spec["task_binding"]["station_transforms"],
            "regions": copy.deepcopy(native["regions"]),
        }
        retained = {e["entity_id"] for e in measured}
        if isinstance(native.get("physical_mapping"), dict):
            native["physical_mapping"] = {
                k: v
                for k, v in native["physical_mapping"].items()
                if k in retained or k in native["regions"]
            }
        robot_asset = native["robot"].get("asset_reference")
        if robot_asset and not (destination / robot_asset).is_file():
            absolute = os.path.normpath(str(source / robot_asset))
            if absolute in mapping:
                native["robot"]["asset_reference"] = mapping[absolute]
            else:
                # The inherited source may use an equivalent symlink spelling.
                resolved = Path(absolute).resolve()
                match = next((v for k, v in mapping.items() if Path(k).resolve() == resolved), None)
                if not match:
                    raise FileNotFoundError("robot asset absent from captured closure")
                native["robot"]["asset_reference"] = match
        native["source_scene"] = "dependencies/source_provenance.json"
        native["source_snapshot"] = "source_snapshot.json"
        native["stage_sha256"] = file_hash(destination / "scene.usda").split(":", 1)[1]
        native["integrity"] = {"scope": "procedural_compiled_content", "native_qualified": False}
        write_json(destination / "manifest.json", native)
        grouped = {}
        entity_paths = sorted(
            (
                (e["prim_path"], e["entity_id"])
                for e in spec["entities"]
                if not e["physics"]["dynamic"]
            ),
            key=lambda item: len(item[0]),
            reverse=True,
        )
        for collider in map_geometry["collision"]:
            path = collider["prim_path"]
            identity = next(
                (
                    identity
                    for prefix, identity in entity_paths
                    if path == prefix or path.startswith(prefix + "/")
                ),
                path,
            )
            grouped.setdefault(identity, []).append(collider)
        obstacles = []
        for identity, colliders in sorted(grouped.items()):
            lower = [min(c["bounds"][0][axis] for c in colliders) for axis in range(3)]
            upper = [max(c["bounds"][1][axis] for c in colliders) for axis in range(3)]
            for axis in range(3):
                if upper[axis] - lower[axis] < 1e-6:
                    lower[axis] -= 0.001
                    upper[axis] += 0.001
            obstacles.append(
                {
                    "id": identity,
                    "center_xyz": [(a + b) / 2 for a, b in zip(lower, upper)],
                    "dimensions_xyz": [b - a for a, b in zip(lower, upper)],
                    "yaw_degrees": 0.0,
                    "bounds_world": [lower, upper],
                    "collision_prim_paths": [c["prim_path"] for c in colliders],
                    "geometry_source": "actual_active_static_collision_world_aabb_conservative",
                }
            )
        write_json(
            destination / "navigation.json",
            {
                "schema": "fede.eal.navigation.v1",
                "permission": "validator_private",
                "bounds_xy": map_geometry["bounds_xy"],
                "obstacles": obstacles,
                "spawn_xyz": native["robot"]["position_xyz"],
                "waypoints": {k: v["center_xyz"] for k, v in native["regions"].items()},
                "map": "map.npz",
                "collision_geometry_ref": "map_geometry.json",
                "robot_collision_envelope": map_geometry.get("robot_collision_envelope"),
                "loaded_route_verified": False,
                "loaded_swept_footprint": {
                    "status": "unknown",
                    "reason": "requires actual carried geometry, arm configuration and native swept-path validation",
                },
            },
        )
    else:
        task = copy.deepcopy(spec["task_binding"]["task_scene"])
        for identity, obj in native["objects"].items():
            actual = lookup[identity]
            obj.update(
                initial_position=actual["position"],
                initial_quaternion_wxyz=[actual["orientation"][3], *actual["orientation"][:3]],
                collision_prims=[c["prim_path"] for c in actual["collision"]],
                bounds_ws_map_m=actual["bounds"],
            )
        scan = native["logistics_cycle"]["camera"]
        calibration = cameras[scan["prim_path"]]
        scan.update(
            position=calibration["position"], quaternion_xyzw=calibration["quaternion_xyzw"]
        )
        scan["intrinsics"] = {
            **scan.get("intrinsics", {}),
            **{
                k: calibration[k]
                for k in ("focal_length_mm", "horizontal_aperture_mm", "vertical_aperture_mm")
            },
        }
        for parcel in native["logistics_cycle"]["parcels"]:
            actual = lookup[parcel["id"]]
            parcel.update(
                initial_position=actual["position"],
                nominal_center_ws_map_m=actual["position"],
                bounds_ws_map_m=actual["bounds"],
            )
        task["logistics_cycle"] = copy.deepcopy(native["logistics_cycle"])
        from pxr import Gf, Usd, UsdPhysics

        belt = native["logistics_cycle"]["conveyor"]
        frame_matrix = _matrix(belt["frame"]["position"], belt["frame"]["quaternion_xyzw"])
        frame_inverse = frame_matrix.GetInverse()
        bbox = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True
        )
        surfaces = {}
        for name, path in (
            ("belt_surface", belt["surface_velocity_prim"]),
            ("belt_entry_plate", belt["entry_platform_prim"]),
        ):
            prim = stage.GetPrimAtPath(path)
            corners = []
            for child in Usd.PrimRange(prim):
                if not child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                box = bbox.ComputeWorldBound(child)
                # Transform the collider's exact cached bounding box corners,
                # not its already axis-aligned world enclosure, into belt space.
                box_range = box.GetRange()
                matrix = box.GetMatrix() * frame_inverse
                corners.extend(
                    matrix.Transform(Gf.Vec3d(x, y, z))
                    for x in (box_range.GetMin()[0], box_range.GetMax()[0])
                    for y in (box_range.GetMin()[1], box_range.GetMax()[1])
                    for z in (box_range.GetMin()[2], box_range.GetMax()[2])
                )
            if not corners:
                raise ValueError("missing conveyor support collision")
            local_bounds = [
                [min(p[i] for p in corners) for i in range(3)],
                [max(p[i] for p in corners) for i in range(3)],
            ]
            world_bounds = _bounds(bbox, prim)
            surfaces[name] = {
                "frame": copy.deepcopy(belt["frame"]),
                "local_bounds": local_bounds,
                "bounds": world_bounds,
                "top_z_m": world_bounds[1][2],
            }
        native["support_surfaces"] = surfaces
        task["support_surfaces"] = copy.deepcopy(surfaces)
        semantic_source = json.loads((source / "semantics.json").read_text())
        old = {e["id"]: e for e in semantic_source["entities"]}
        entities = []
        for actual in measured:
            ident = actual["entity_id"]
            row = copy.deepcopy(
                old.get(ident, {"id": ident, "category": actual["task_role"], "label": ident})
            )
            row.update(
                prim_path=actual["prim_path"],
                reference_anchor_ws_map_m=actual["position"],
                bounds_ws_map_m=actual["bounds"],
                active=True,
            )
            row.pop("glb_node_indices", None)
            entities.append(row)
        semantic_source["entities"] = entities
        native["semantic_entities"] = {
            e["id"]: {
                "prim_path": e["prim_path"],
                "bounds_ws_map_m": e["bounds_ws_map_m"],
                "reference_anchor_ws_map_m": e["reference_anchor_ws_map_m"],
            }
            for e in entities
        }
        native["fixture_collision_prims"] = {
            e["entity_id"]: [c["prim_path"] for c in e["collision"]]
            for e in measured
            if not e["dynamic"]
        }
        native["stage_sha256"] = file_hash(destination / "scene.usda").split(":", 1)[1]
        native["validation_status"] = "procedural_static_only_native_pending"
        for name, data in (
            ("isaac_manifest.json", native),
            ("task_scene.json", task),
            ("semantics.json", semantic_source),
            (
                "physics_mapping.json",
                {"objects": native["objects"], "fixtures": native["fixture_collision_prims"]},
            ),
            ("parcel_manifest.json", native["logistics_cycle"]["parcels"]),
            (
                "world_static.json",
                {
                    "schema_version": 1,
                    "logistics_cycle": native["logistics_cycle"],
                    "static_entities": list(native["fixture_collision_prims"]),
                },
            ),
        ):
            write_json(destination / name, data)
    write_json(destination / "camera_calibration.json", cameras)
    return native


def compile_scene(spec, output):
    """Compile once to a fresh directory and return its immutable manifest."""
    require_tote_without_elevation(spec)
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    spec = validate_scene_spec(spec)
    from .catalog import compilation_inputs

    source_files, config_files = compilation_inputs()
    if (
        spec["task_binding"].get("source_files") != source_files
        or spec["task_binding"].get("config_files") != config_files
    ):
        raise ValueError("compiler Python/config inputs differ from the frozen SceneSpec")
    output = Path(output).absolute()
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(output if output.exists() else partial)
    partial.mkdir(parents=True)
    write_json(partial / "scene_spec.json", spec)
    captured = {}
    for relative, expected in source_files.items():
        source_path = (
            ROOT / relative
            if relative.startswith(("assets/", "src/"))
            else Path(__file__).parent / relative
        )
        target = partial / "source_inputs" / source_path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target)
        if file_hash(target) != expected:
            raise ValueError("compilation source changed during capture: " + relative)
        captured[target.relative_to(partial).as_posix()] = expected
    for relative, expected in config_files.items():
        target = partial / "source_inputs" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
        if file_hash(target) != expected:
            raise ValueError("compilation configuration changed during capture: " + relative)
        captured[target.relative_to(partial).as_posix()] = expected
    write_json(
        partial / "source_snapshot.json",
        {
            "schema": "fede.eal.procedural_source_snapshot.v1",
            "source": spec["task_binding"]["source"],
            "files": source_files,
            "config_files": config_files,
            "captured_files": captured,
            "scope": "exact immutable dirty-checkout compilation Python/configuration bytes",
        },
    )
    source = ROOT / spec["task_binding"]["source"]["path"]
    if file_hash(source / "scene.usda") != spec["task_binding"]["source"]["stage_sha256"]:
        raise ValueError("source stage changed after sampling")
    stage = Usd.Stage.Open(str(source / "scene.usda"))
    if not stage:
        raise ValueError("source USD did not compose")
    require_tote_without_elevation(spec, stage)
    declared = spec["task_binding"]["native_manifest"]
    if (
        declared.get("meters_per_unit", declared.get("frame", {}).get("meters_per_unit", 1.0))
        != 1.0
    ):
        raise ValueError("source manifest is not in metres")
    stage, dependencies, mapping = _copy_dependencies(stage, partial)
    observed_dependencies = {d["source_path"]: d["sha256"] for d in dependencies}
    if digest(observed_dependencies) != spec["task_binding"]["source"]["dependency_catalog_sha256"]:
        raise ValueError("source dependency closure differs from frozen asset catalog")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    family = spec["task_binding"].get("fixture_sku")
    assembly = None
    if family and family["family_id"] != "source":
        stage.GetRootLayer().Export(str(partial / "source_template.usda"))
        from .fixture_skus import capture_dispatch_family

        assembly = capture_dispatch_family(stage, spec, partial, dependencies, mapping)
        snapshot_path = partial / "source_snapshot.json"
        snapshot = json.loads(snapshot_path.read_text())
        snapshot["assembly_ingredients"] = {
            "fixture_sku": family, "closure": assembly["raw_dependencies"],
            "template_baseline_ref": "source_template.usda",
            "assembled_baseline_ref": "source_baseline.usda",
        }
        write_json(snapshot_path, snapshot)
    stage.GetRootLayer().Export(str(partial / "source_baseline.usda"))
    from .embodiments import compile_robot_assembly
    compile_robot_assembly(stage, spec, partial, dependencies, mapping)
    initial_joint_state = compile_initial_joint_state(stage, spec, partial)
    write_json(
        partial / "dependencies/source_provenance.json",
        {"source": spec["task_binding"]["source"], "parents": dependencies},
    )
    _engineering_materials(stage, partial, spec, dependencies)
    if spec["task"]["id"] == "tote_exchange":
        from .tote_access import compile_common_access

        workstations = compile_common_access(stage, spec)
        if workstations:
            write_json(partial / "common_access_workstations.json", workstations)
        from .tote_full_shelf import compile_full_shelf

        compile_full_shelf(stage, spec, partial)
    if spec["task"]["id"] == "logistics_sorting":
        from .sorting_fixtures import compile_families

        write_json(partial / "sorting_fixture_modules.json", compile_families(stage, spec))
    for path in spec["task_binding"]["disabled_prims"]:
        prim = stage.GetPrimAtPath(path)
        if prim:
            prim.SetActive(False)
    height_assemblies = []
    for entity in spec["entities"]:
        if entity["geometry"].get("deform_static"):
            assembled = _deform_static(
                stage,
                stage.GetPrimAtPath(entity["prim_path"]),
                spec["task_binding"]["station_transforms"][entity["geometry"]["station"]],
            )
            if assembled:
                height_assemblies.append(assembled)
    if height_assemblies:
        from .floor_apertures import apply_floor_apertures

        apertures = [row["floor_aperture"] for row in height_assemblies if row["floor_aperture"]]
        floor_report = apply_floor_apertures(stage, apertures) if apertures else {"status": "not_needed"}
        write_json(partial / "height_reassembly.json", {"assemblies": height_assemblies, "floor": floor_report})
    from .floor_collision import normalize_static_floor_colliders

    write_json(partial / "floor_collision_representation.json", normalize_static_floor_colliders(stage))
    for entity in spec["entities"]:
        if (
            entity["geometry"].get("deform_static")
            or entity["task_role"] == "distractor"
            or entity["entity_id"] == "scanner"
        ):
            continue
        prim = stage.GetPrimAtPath(entity["prim_path"])
        root_path = entity["geometry"].get("parcel_root", entity["prim_path"])
        root = stage.GetPrimAtPath(root_path)
        if root_path != entity["prim_path"]:
            cache = UsdGeom.XformCache()
            local = (
                cache.GetLocalToWorldTransform(prim)
                * cache.GetLocalToWorldTransform(root).GetInverse()
            )
            target = local.GetInverse() * _matrix(entity["position"], entity["orientation"])
            q = target.ExtractRotationQuat()
            _set_world_pose(
                stage, root, list(target.ExtractTranslation()), [*q.GetImaginary(), q.GetReal()]
            )
        else:
            _set_world_pose(stage, prim, entity["position"], entity["orientation"])
    native = spec["task_binding"]["native_manifest"]
    if spec["task"]["id"] == "tote_exchange":
        robot = native["robot"]
        _set_world_pose(
            stage,
            stage.GetPrimAtPath(robot["prim_path"]),
            robot["position_xyz"],
            robot["rotation_xyzw"],
        )
        # Barcode identity follows the physical tote/slot. Rebind its existing
        # encoded material; updating only a private attribute would be invalid.
        physical_goal = native["task_spec"].get("floor_target_projection", {}).get("requested_goal", native["task_spec"]["goal"])
        slot_regions = ([native["regions"][t["slot_id"]] for t in physical_goal["targets"]]
                        if spec["task_binding"].get("full_shelf") else [native["regions"]["target_slot"]])
        for item in native["bins"] + slot_regions:
            label = stage.GetPrimAtPath(
                item["prim_path"]
                + ("/LocationLabel" if item in slot_regions else "/ToteCode")
            )
            if label:
                label.CreateAttribute("eal:barcode", Sdf.ValueTypeNames.String).Set(item["code"])
                material = UsdShade.Material.Get(
                    stage, "/World/Looks/Code_" + item["code"].replace("-", "_")
                )
                if material:
                    UsdShade.MaterialBindingAPI.Apply(label).Bind(material)
        for slot in native.get("inventory_layout", {}).get("shelf_slots", []):
            prim = stage.GetPrimAtPath("/World/Inventory/SlotLabels/" + slot["id"])
            if prim:
                station = spec["task_binding"]["station_transforms"]["shelf"]
                old_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
                q = (
                    Gf.Quatd(
                        math.cos(station["yaw"] / 2), Gf.Vec3d(0, 0, math.sin(station["yaw"] / 2))
                    )
                    * old_matrix.ExtractRotationQuat()
                )
                _set_world_pose(
                    stage,
                    prim,
                    transform_point(old_matrix.ExtractTranslation(), station),
                    [*q.GetImaginary(), q.GetReal()],
                )
                selected = (bool(spec["task_binding"].get("full_shelf"))
                            or slot["id"] == native["inventory_selection"]["selected_slot_id"])
                UsdGeom.Imageable(prim).CreateVisibilityAttr(
                    UsdGeom.Tokens.invisible if selected else UsdGeom.Tokens.inherited
                )
                from pxr import UsdPhysics

                backing = stage.GetPrimAtPath(str(prim.GetPath()) + "/Backing/Shape")
                if backing:
                    UsdPhysics.CollisionAPI(backing).CreateCollisionEnabledAttr(not selected)
        if spec["task_binding"].get("full_shelf"):
            # The single-target alias shares one shelf location. The eight
            # physical slot labels above remain the only active slot surfaces.
            alias = stage.GetPrimAtPath(native["regions"]["target_slot"]["prim_path"] + "/LocationLabel")
            if alias:
                UsdGeom.Imageable(alias).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                from pxr import UsdPhysics

                for child in Usd.PrimRange(alias):
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
        camera = native["cameras"].get("task")
        if camera:
            target = native["regions"]["target_slot"]["center_xyz"]
            eye = [target[0] + 1.3, target[1] - 2.4, 2.15]
            matrix = (
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
                .GetInverse()
            )
            UsdGeom.Xformable(stage.GetPrimAtPath(camera["prim_path"])).MakeMatrixXform().Set(
                matrix
            )
    if spec["task_binding"].get("common_access_workstations"):
        from .tote_access import synchronize_common_access_marker

        write_json(partial / "common_access_marker_attachment.json", synchronize_common_access_marker(stage, spec))
    from .clutter import compile_clutter

    compile_clutter(stage, partial, spec, dependencies)
    from .industrial_environment import compile_environment

    write_json(partial / "industrial_environment.json", compile_environment(stage, spec))
    # Real SimReady material bindings and their texture graphs remain intact.
    visual_repairs = _repair_visual_proxy_leaks_and_normals(stage)
    write_json(partial / "visual_repairs.json", visual_repairs)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            attribute = UsdLux.LightAPI(prim).GetIntensityAttr()
            value = attribute.Get()
            if value is not None:
                attribute.Set(value * spec["visual"].get("lighting_multiplier", 1.0))
    require_tote_without_elevation(spec, stage)
    stage.GetRootLayer().Save()
    measured = measure_entities(stage, spec)
    map_geometry = _map(stage, spec, partial)
    native = _native_sidecars(stage, spec, partial, measured, mapping, map_geometry)
    inventory_mass = compile_inventory_mass_readback(stage, spec, partial)
    write_json(
        partial / "scene_geometry.json",
        {
            "entities": measured,
            "bindings": spec["role_bindings"],
            "inventory": spec["inventory"],
            "units": spec["units"],
        },
    )
    write_json(partial / "initialization.json", spec["initialization"])
    files = {
        p.relative_to(partial).as_posix(): file_hash(p)
        for p in sorted(partial.rglob("*"))
        if p.is_file()
    }
    sidecars = {
        name: name + ".json"
        for name in ("scene_geometry", "camera_calibration", "map_geometry", "initialization")
    }
    sidecars["native_manifest"] = (
        "manifest.json" if spec["task"]["id"] == "tote_exchange" else "isaac_manifest.json"
    )
    if initial_joint_state is not None:
        sidecars["native_initial_joint_state"] = "native_initial_joint_state.json"
    if inventory_mass is not None:
        sidecars["inventory_mass_readback"] = "inventory_mass_readback.json"
    manifest = {
        "schema": "fede.eal.scene_manifest.v1",
        "scene_spec_hash": scene_spec_hash(spec),
        "scene_content_hash": scene_content_hash(files),
        "initialization_spec_hash": initialization_spec_hash(spec["initialization"]),
        "task": spec["task"],
        "embodiment": spec["embodiment"],
        "root_usd": "scene.usda",
        "scene_spec_path": "scene_spec.json",
        "files": files,
        "entities": measured,
        "sidecars": sidecars,
        "dependencies": dependencies,
        "units": spec["units"],
        "bindings": spec["role_bindings"],
        "metadata": {
            "native_qualification": "not_certified",
            "compiler": "usd_overlay_v1",
            "source_baseline_ref": "source_baseline.usda",
            "source": spec["task_binding"]["source"],
            **({"fixture_family": family} if family else {}),
            **({"source_template_ref": "source_template.usda",
                "fixture_sku_assembly_ref": "fixture_sku_assembly.json"} if assembly else {}),
        },
    }
    validate_scene_manifest(manifest)
    # A provisional manifest exists only in the private candidate directory.
    # Fidelity evidence excludes the content hash and output path, preventing a
    # circular hash while retaining deterministic, independently checkable bytes.
    write_json(partial / "scene_manifest.json", manifest)
    from .fidelity import audit_scene, sealed_fidelity_report

    fidelity = audit_scene(partial / "scene_manifest.json")
    (partial / "fidelity").mkdir()
    write_json(partial / "fidelity/audit.json", sealed_fidelity_report(fidelity))
    if fidelity["status"] != "passed":
        raise ValueError(
            "industrial fidelity gate rejected scene: "
            + "; ".join((fidelity["errors"] + fidelity["unknowns"])[:8])
        )
    files["fidelity/audit.json"] = file_hash(partial / "fidelity/audit.json")
    manifest["files"] = files
    manifest["scene_content_hash"] = scene_content_hash(files)
    manifest["sidecars"]["fidelity"] = "fidelity/audit.json"
    manifest["metadata"]["fidelity_scope"] = "industrial_visual_structure"
    validate_scene_manifest(manifest)
    write_json(partial / "scene_manifest.json", manifest)
    # Compiler checks bytes/structure; an independent reopen validator is run by
    # the lifecycle before qualification. It never promotes geometry to native.
    if compilation_inputs() != (source_files, config_files):
        raise ValueError("compilation Python/config inputs changed before publication")
    os.rename(partial, output)
    return manifest
