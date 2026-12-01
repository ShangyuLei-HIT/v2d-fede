"""Dimensioned additions to the authored sorting fixtures, without mesh warps.

Extensions sweep the original eight-vertex collision cross section. Original
meshes, UVs, normals, materials and thicknesses are preserved. Only existing end
lips/rear legs move rigidly; every added surface has its own visible mesh and
real collision. This is a candidate construction, never a native certificate.
"""
from __future__ import annotations

import copy
import json

from .catalog import CONFIG_ROOT


def sample_families(spec, rng):
    catalog = json.loads((CONFIG_ROOT / "sorting_fixture_modules.json").read_text())
    families = {}
    for identity, config in catalog["fixtures"].items():
        family = rng.choice(sorted(config["extension_ranges_m"]))
        length = rng.uniform(*config["extension_ranges_m"][family])
        dimensions = list(config["base_functional_dimensions_m"])
        dimensions[config["axis"]] += length
        families[identity] = {"family_id": family, "extension_m": length,
                              "module_count": 1 if family == "single_module" else 2,
                              "axis": config["axis"], "rise_per_m": config["rise_per_m"],
                              "functional_dimensions_m": dimensions,
                              "base_functional_dimensions_m": config["base_functional_dimensions_m"],
                              "native_qualified": False}
        spec["task_binding"]["station_transforms"][identity].update(
            functional_geometry_family=family, functional_dimensions_m=dimensions)
    spec["task_binding"]["functional_fixture_families"] = families
    native = spec["task_binding"]["native_manifest"]
    native["functional_fixture_families"] = copy.deepcopy(families)
    belt = native["logistics_cycle"]["conveyor"]
    belt["bounds"][1][1] += families["belt_platform"]["extension_m"]
    belt["exit_coordinate"] += families["belt_platform"]["extension_m"]
    reject = native["logistics_cycle"]["reject_area"]
    reject["bounds"][1][0] += families["reject_tray"]["extension_m"]
    reject["position"][0] += families["reject_tray"]["extension_m"] / 2
    return families


def extension_points(points, *, axis, length, slope=0., normal=None, offset=0.):
    """Sweep a measured convex quadrilateral end face without changing it."""
    import numpy as np

    points = np.asarray(points, dtype=float)
    if points.shape != (8, 3) or not np.isfinite(points).all() or length <= 0 or offset < 0:
        raise ValueError("fixture extension requires a measured 8-vertex solid and positive length")
    direction = np.zeros(3)
    direction[axis] = 1.
    direction[2] = slope
    normal = np.asarray(normal if normal is not None else np.eye(3)[axis], dtype=float)
    projection = points @ normal
    face = points[np.abs(projection-projection.max()) < 2e-6]
    if face.shape != (4, 3):
        raise ValueError("fixture extension end face is not an independently measured quadrilateral")
    return np.vstack((face + direction*offset, face + direction*(offset+length)))


def _points(stage, path):
    import numpy as np
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsA(UsdGeom.Mesh):
        raise ValueError("fixture module template missing: "+path)
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return np.array([matrix.Transform(Gf.Vec3d(*p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])


def component_plan(stage, families):
    """Read original collision cross sections and enumerate expected additions."""
    import numpy as np

    plans, moves = [], []
    templates = {
        "feed_trough": [("feed_bed_Collision", "feed_bed", "EndModuleBed", True),
                        ("feed_splayed_wall__1_0_Collision", "feed_splayed_wall__1_0", "EndModuleWallLeft", False),
                        ("feed_splayed_wall_1_1_Collision", "feed_splayed_wall_1_1", "EndModuleWallRight", False)],
        "belt_platform": [("MovingSurface/Collision", "MovingSurface/Visual", "MovingSurface/EndModuleBelt", False),
                          ("belt_underframe_Collision", "belt_underframe", "EndModuleFrame", False),
                          ("belt_white_rail__1_Collision", "belt_white_rail__1", "EndModuleRailLeft", False),
                          ("belt_white_rail_1_Collision", "belt_white_rail_1", "EndModuleRailRight", False)],
        "reject_tray": [("reject_top_Collision", "reject_top", "EndModuleTray", False),
                        ("reject_lip_y__1_Collision", "reject_lip_y__1", "EndModuleLipFront", False),
                        ("reject_lip_y_1_Collision", "reject_lip_y_1", "EndModuleLipBack", False)],
    }
    for identity, family in families.items():
        root = "/World/Fixtures/"+identity
        delta = np.zeros(3)
        delta[family["axis"]] = family["extension_m"]
        delta[2] = family["extension_m"]*family["rise_per_m"]
        prefixes = ({"feed_trough": ("feed_end_lip_1",),
                     "belt_platform": ("belt_leg__1_1", "belt_leg_1_1"),
                     "reject_tray": ("reject_lip_x_1", "reject_leg_1_0", "reject_leg_1_1")})[identity]
        for prim in stage.GetPrimAtPath(root).GetChildren():
            if any(prim.GetName() == p or prim.GetName().startswith(p+"_") for p in prefixes):
                moves.append({"path": str(prim.GetPath()), "offset_source_m": delta.tolist(), "station": identity})
        count = family["module_count"]
        length = family["extension_m"]/count
        for collision, visual, name, inclined_end in templates[identity]:
            source = root+"/"+collision
            normal = [0., 1., family["rise_per_m"]] if inclined_end else None
            points = _points(stage, source)
            for index in range(count):
                added = extension_points(points, axis=family["axis"], length=length,
                                         slope=family["rise_per_m"], normal=normal, offset=length*index)
                plans.append({"path": root+"/"+name+f"{index:02d}", "template_collision": source,
                              "template_visual": root+"/"+visual, "station": identity,
                              "points_source_m": added.tolist(), "module_index": index,
                              "surface_velocity_parent": root+"/MovingSurface" if name.startswith("MovingSurface/") else None})
    return {"components": plans, "rigid_moves": moves}


def _author_mesh(stage, plan):
    import numpy as np
    from scipy.spatial import ConvexHull
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    points = np.array(plan["points_source_m"])
    parent = stage.GetPrimAtPath(plan["path"].rsplit("/", 1)[0])
    inverse = UsdGeom.XformCache().GetLocalToWorldTransform(parent).GetInverse()
    local = np.array([inverse.Transform(Gf.Vec3d(*p)) for p in points])
    hull = ConvexHull(local)
    indices, normals, uv = [], [], []
    for face in hull.simplices:
        face = list(map(int, face))
        triangle = local[face]
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        normal /= np.linalg.norm(normal)
        if np.dot(normal, triangle.mean(axis=0)-local.mean(axis=0)) < 0:
            face.reverse()
            normal = -normal
        axes = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
        indices.extend(face)
        normals.extend([normal.tolist()]*3)
        uv.extend((local[i, axes]/.25).tolist() for i in face)
    mesh = UsdGeom.Mesh.Define(stage, plan["path"])
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.array(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation("faceVarying")
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(
        Vt.Vec2fArray.FromNumpy(np.array(uv, dtype=np.float32)))
    visual = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(plan["template_visual"])).ComputeBoundMaterial()[0]
    if not visual:
        raise ValueError("fixture module template has no material")
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(visual)
    physics = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(plan["template_collision"])).ComputeBoundMaterial("physics")[0]
    if physics:
        binding.Bind(physics, materialPurpose="physics")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    copy_contact_settings(stage.GetPrimAtPath(plan["template_collision"]), mesh.GetPrim())
    mesh.GetPrim().CreateAttribute("eal:industrial_component", Sdf.ValueTypeNames.String).Set("constant_cross_section_fixture_module_v1")


def copy_contact_settings(source, target):
    """Retain the source contact shell rather than inheriting SDK defaults."""
    # CPU OpenUSD authoring has no loaded Kit PhysxSchema Python extension;
    # retain the same registered API token and typed attributes as the source.
    target.AddAppliedSchema("PhysxCollisionAPI")
    for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
        attribute = source.GetAttribute(name)
        if not attribute or attribute.Get() is None:
            raise ValueError("fixture template lacks explicit contact settings: "+str(source.GetPath()))
        target.CreateAttribute(name, attribute.GetTypeName()).Set(attribute.Get())


def compile_families(stage, spec):
    from pxr import Gf, UsdGeom

    families = spec["task_binding"].get("functional_fixture_families")
    if not families:
        return {"status": "not_requested"}
    plan = component_plan(stage, families)
    for item in plan["components"]:
        _author_mesh(stage, item)
    cache = UsdGeom.XformCache()
    for move in plan["rigid_moves"]:
        prim = stage.GetPrimAtPath(move["path"])
        world = cache.GetLocalToWorldTransform(prim)
        translation = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*move["offset_source_m"]))
        local = world*translation*cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(local)
    return {"schema": "fede.eal.sorting_fixture_modules.v1", "status": "authored",
            "families": families, **plan, "native_qualified": False,
            "source_meshes_UVs_materials_preserved": True}


def validate_families(stage, baseline, spec, *, catalog=None):
    import numpy as np
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    from .tote import transform_point

    families = spec["task_binding"].get("functional_fixture_families")
    if not families:
        return {"status": "not_requested", "errors": []}
    if not baseline:
        return {"status": "failed", "errors": ["sorting_modules_baseline_missing"]}
    errors = []
    catalog = catalog or json.loads((CONFIG_ROOT / "sorting_fixture_modules.json").read_text())
    if set(families) != set(catalog["fixtures"]):
        return {"status": "failed", "errors": ["sorting_module_fixture_set_changed"]}
    for identity, family in families.items():
        declared = catalog["fixtures"][identity]
        intervals = declared["extension_ranges_m"]
        choice = family.get("family_id")
        if choice not in intervals:
            errors.append("sorting_module_family_unregistered:"+identity)
            continue
        lower, upper = intervals[choice]
        length = family.get("extension_m", float("nan"))
        expected = list(declared["base_functional_dimensions_m"])
        expected[declared["axis"]] += length
        if (not lower <= length <= upper or family.get("axis") != declared["axis"]
                or family.get("rise_per_m") != declared["rise_per_m"]
                or family.get("module_count") != (1 if choice == "single_module" else 2)
                or family.get("base_functional_dimensions_m") != declared["base_functional_dimensions_m"]
                or family.get("functional_dimensions_m") != expected):
            errors.append("sorting_module_dimensions_outside_frozen_design:"+identity)
    if errors:
        return {"status": "failed", "errors": errors}
    plan = component_plan(baseline, families)
    for item in plan["components"]:
        prim = stage.GetPrimAtPath(item["path"])
        if not prim or not prim.IsA(UsdGeom.Mesh):
            errors.append("sorting_module_missing:"+item["path"])
            continue
        expected = np.array([transform_point(p, spec["task_binding"]["station_transforms"][item["station"]])
                             for p in item["points_source_m"]])
        actual = _points(stage, item["path"])
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0., atol=2e-6):
            errors.append("sorting_module_geometry_changed:"+item["path"])
        if (UsdGeom.Imageable(prim).ComputeVisibility() == "invisible" or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
            errors.append("sorting_module_visibility_or_collision_missing:"+item["path"])
        for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            original = baseline.GetPrimAtPath(item["template_collision"]).GetAttribute(name).Get()
            current = prim.GetAttribute(name).Get()
            if original is None or current != original:
                errors.append("sorting_module_contact_parameters_changed:"+item["path"])
        for purpose in ("", "physics"):
            original = UsdShade.MaterialBindingAPI(baseline.GetPrimAtPath(
                item["template_collision"] if purpose else item["template_visual"])).ComputeBoundMaterial(purpose)[0]
            current = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)[0]
            if original and (not current or current.GetPath() != original.GetPath()):
                errors.append("sorting_module_material_changed:"+item["path"])
    for move in plan["rigid_moves"]:
        original = _points(baseline, move["path"])
        station = spec["task_binding"]["station_transforms"][move["station"]]
        expected = np.array([transform_point(p+np.asarray(move["offset_source_m"]), station) for p in original])
        actual = _points(stage, move["path"])
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0., atol=2e-6):
            errors.append("sorting_module_end_component_not_moved_rigidly:"+move["path"])
    return {"status": "failed" if errors else "passed", "errors": errors,
            "families": families, "added_collision_components": len(plan["components"]),
            "rigidly_moved_source_components": len(plan["rigid_moves"]), "native_qualified": False}
