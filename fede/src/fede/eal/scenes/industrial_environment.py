"""Sealed industrial surroundings and fixed fill lights for procedural cells.

The original task floor and fixtures remain byte-for-byte geometry baselines.
New construction uses dimensioned panels with metre-scaled UVs and the frozen
SimReady concrete, paint and steel materials. It is part of the scene closure,
never a review-camera-only backdrop or a lighting edit made by the renderer.
"""

from __future__ import annotations

def panel(stage, path, bounds, material, *, collision=True):
    """Author a closed six-face construction panel with independent face UVs."""
    import numpy as np
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or (bounds[1] <= bounds[0]).any():
        raise ValueError("industrial panel requires finite positive dimensions")
    lo, hi = bounds
    points = np.array([[x, y, z] for x in (lo[0], hi[0])
                       for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
             [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    indices, normals, uv = [], [], []
    for face in faces:
        normal = np.cross(points[face[1]]-points[face[0]], points[face[2]]-points[face[0]])
        normal /= np.linalg.norm(normal)
        axes = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
        indices.extend(face)
        normals.extend([normal.tolist()]*4)
        uv.extend(points[i, axes].tolist() for i in face)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([4]*6)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    ).Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if "/FloorApron" in path:
        mesh.GetPrim().CreateAttribute("eal:structural_role", Sdf.ValueTypeNames.String).Set("ground")
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh.GetPrim()


def environment_layout(floor_bounds, settings):
    """Dimension an apron outside the existing floor; never overlap its volume."""
    import numpy as np

    box = np.asarray(floor_bounds, dtype=float)
    if (box.shape != (2, 3) or not np.isfinite(box).all()
            or (box[1, :2] <= box[0, :2]).any() or box[1, 2] < box[0, 2]):
        raise ValueError("industrial environment needs a measured source floor")
    margin, thickness, wall_height = (float(settings[k]) for k in
                                    ("apron_margin_m", "panel_thickness_m", "wall_height_m"))
    if min(margin, thickness, wall_height) <= 0 or thickness >= margin:
        raise ValueError("invalid industrial environment dimensions")
    xmin, ymin, _ = box[0]
    xmax, ymax, z = box[1]
    outer = [[xmin-margin, ymin-margin], [xmax+margin, ymax+margin]]
    left, front = outer[0]
    right, back = outer[1]
    slabs = {
        "FloorApronLeft": [[left, front, z-thickness], [xmin, back, z]],
        "FloorApronRight": [[xmax, front, z-thickness], [right, back, z]],
        "FloorApronFront": [[xmin, front, z-thickness], [xmax, ymin, z]],
        "FloorApronBack": [[xmin, ymax, z-thickness], [xmax, back, z]],
        "WallLeft": [[left-thickness, front-thickness, z], [left, back+thickness, z+wall_height]],
        "WallRight": [[right, front-thickness, z], [right+thickness, back+thickness, z+wall_height]],
        "WallFront": [[left, front-thickness, z], [right, front, z+wall_height]],
        "WallBack": [[left, back, z], [right, back+thickness, z+wall_height]],
    }
    # Six area lights illuminate the cell from several azimuths. Their
    # placement is independent of review cameras, asset colours and task labels.
    center = box.mean(axis=0)
    span = box[1]-box[0]
    fixtures = []
    for side in (-1, 1):
        for longitudinal in (-.30, 0., .30):
            eye = [float(center[0]+side*.32*span[0]),
                   float(center[1]+longitudinal*span[1]), z+float(settings["fill_height_m"])]
            target = [float(center[0]), eye[1], z+1.]
            fixtures.append({"eye": eye, "target": target})
    return {"source_floor_bounds": box.tolist(), "outer_interior_xy": outer,
            "panels": slabs, "fill_lights": fixtures}


def compile_environment(stage, spec):
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

    settings = spec.get("visual", {}).get("industrial_environment")
    if not settings:
        return {"status": "not_requested"}
    paths = ("/World/Environment/Floor", "/World/Fixtures/floor")
    floor = next((stage.GetPrimAtPath(p) for p in paths if stage.GetPrimAtPath(p)), None)
    if floor is None:
        raise ValueError("industrial environment source floor is missing")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    bounds = cache.ComputeWorldBound(floor).ComputeAlignedRange()
    layout = environment_layout([list(bounds.GetMin()), list(bounds.GetMax())], settings)
    materials = {name: UsdShade.Material.Get(stage, "/World/Looks/"+name)
                 for name in ("EngineeringConcrete", "EngineeringWallPaint", "EngineeringSupportSteel")}
    if not all(materials.values()):
        raise ValueError("industrial environment frozen PBR materials are missing")
    root = "/World/IndustrialHall"
    UsdGeom.Xform.Define(stage, root)
    for name, box in layout["panels"].items():
        material = materials["EngineeringConcrete" if name.startswith("Floor") else "EngineeringWallPaint"]
        panel(stage, root+"/"+name, box, material)
    for index, fixture in enumerate(layout["fill_lights"]):
        path = root+f"/Fill{index:02d}"
        light = UsdLux.RectLight.Define(stage, path)
        light.CreateIntensityAttr(float(settings["fill_intensity"]))
        light.CreateWidthAttr(float(settings["fill_width_m"]))
        light.CreateHeightAttr(float(settings["fill_depth_m"]))
        light.CreateColorTemperatureAttr(5000.)
        light.CreateEnableColorTemperatureAttr(True)
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*fixture["eye"]),
                                       Gf.Vec3d(*fixture["target"]), Gf.Vec3d(0, 0, 1)).GetInverse()
        UsdGeom.Xformable(light).AddTransformOp().Set(matrix)
    return {"status": "authored", "schema": "fede.eal.industrial_environment.v1",
            "settings": settings, **layout,
            "scope": "authored construction panels and fixed area lighting; no task fixture geometry edits",
            "visual_approval": "requires_native_render_review"}


def validate_environment(stage, spec):
    """Recompute the sealed construction and light contract independently."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    settings = spec.get("visual", {}).get("industrial_environment")
    if not settings:
        return {"status": "not_requested", "errors": []}
    errors = []
    floor = next((stage.GetPrimAtPath(p) for p in ("/World/Environment/Floor", "/World/Fixtures/floor")
                  if stage.GetPrimAtPath(p)), None)
    if floor is None:
        return {"status": "failed", "errors": ["industrial_environment_source_floor_missing"]}
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    box = cache.ComputeWorldBound(floor).ComputeAlignedRange()
    layout = environment_layout([list(box.GetMin()), list(box.GetMax())], settings)
    root = "/World/IndustrialHall"
    for name, expected in layout["panels"].items():
        prim = stage.GetPrimAtPath(root+"/"+name)
        if (not prim or not prim.IsA(UsdGeom.Mesh)
                or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible):
            errors.append("industrial_environment_panel_missing_or_hidden:"+name)
            continue
        actual = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not np.allclose([actual.GetMin(), actual.GetMax()], expected, atol=2e-5, rtol=0.):
            errors.append("industrial_environment_panel_dimensions_changed:"+name)
        collision = UsdPhysics.CollisionAPI(prim)
        if not collision or collision.GetCollisionEnabledAttr().Get() is False:
            errors.append("industrial_environment_panel_collision_missing:"+name)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        wanted = "/World/Looks/"+("EngineeringConcrete" if name.startswith("Floor") else "EngineeringWallPaint")
        if not material or str(material.GetPath()) != wanted:
            errors.append("industrial_environment_panel_material_changed:"+name)
    multiplier = float(spec["visual"].get("lighting_multiplier", 1.))
    transforms = UsdGeom.XformCache()
    for index, fixture in enumerate(layout["fill_lights"]):
        light = UsdLux.RectLight(stage.GetPrimAtPath(root+f"/Fill{index:02d}"))
        if not light:
            errors.append("industrial_environment_fill_light_missing:"+str(index))
            continue
        expected = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*fixture["eye"]), Gf.Vec3d(*fixture["target"]),
                                         Gf.Vec3d(0, 0, 1)).GetInverse()
        if not np.allclose(np.asarray(transforms.GetLocalToWorldTransform(light.GetPrim())),
                           np.asarray(expected), atol=2e-6, rtol=0.):
            errors.append("industrial_environment_fill_light_pose_changed:"+str(index))
        for attr, wanted in ((light.GetIntensityAttr(), settings["fill_intensity"]*multiplier),
                             (light.GetWidthAttr(), settings["fill_width_m"]),
                             (light.GetHeightAttr(), settings["fill_depth_m"])):
            if attr.Get() is None or not np.isclose(attr.Get(), wanted, rtol=2e-6):
                errors.append("industrial_environment_fill_light_parameters_changed:"+str(index))
    return {"status": "failed" if errors else "passed", "errors": errors,
            "construction_panel_count": len(layout["panels"]),
            "fill_light_count": len(layout["fill_lights"]),
            "source_floor_bounds": layout["source_floor_bounds"],
            "outer_interior_xy": layout["outer_interior_xy"],
            "render_quality": "not_evaluated"}
