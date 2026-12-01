"""Physical recesses for ground-level sorting equipment; no overlapping ground plane.

Convex clipping partitions the original floor into disjoint closed slabs. The
original material graph is reused, with its affine planar UV mapping preserved.
Pit bases and lining are real collision meshes, not camera-only geometry.
"""
from __future__ import annotations

import copy
import math
import numpy as np

EPS = 1e-10


def polygon_area(polygon):
    p = np.asarray(polygon, dtype=float)
    return float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) / 2)


def _clean(points):
    result = []
    for point in points:
        if not result or np.linalg.norm(np.asarray(point) - result[-1]) > EPS:
            result.append(np.asarray(point, dtype=float))
    if len(result) > 1 and np.linalg.norm(result[0] - result[-1]) < EPS:
        result.pop()
    if len(result) < 3 or abs(polygon_area(result)) <= EPS:
        return []
    return np.asarray(result).tolist()


def convex_polygon(polygon):
    p = np.asarray(polygon, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("aperture requires finite XY polygon vertices")
    edges = np.roll(p, -1, axis=0) - p
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if polygon_area(p) <= EPS or (turns <= EPS).any():
        raise ValueError("aperture polygon must be strictly convex and counterclockwise")
    return p.tolist()


def _halfplane(polygon, start, end, *, inside):
    if not polygon:
        return []
    start, end = np.asarray(start), np.asarray(end)
    edge = end - start

    def signed(point):
        delta = np.asarray(point) - start
        value = edge[0] * delta[1] - edge[1] * delta[0]
        return value if inside else -value

    result = []
    previous, previous_d = np.asarray(polygon[-1]), signed(polygon[-1])
    for current in map(np.asarray, polygon):
        current_d = signed(current)
        previous_in, current_in = previous_d >= -EPS, current_d >= -EPS
        if previous_in != current_in:
            result.append(previous + (current - previous) * previous_d / (previous_d - current_d))
        if current_in:
            result.append(current)
        previous, previous_d = current, current_d
    return _clean(result)


def convex_intersection(left, right):
    current = left
    for start, end in zip(right, right[1:] + right[:1], strict=True):
        current = _halfplane(current, start, end, inside=True)
    return current


def subtract_convex(polygon, hole):
    """Return disjoint convex pieces of polygon minus one convex hole."""
    remaining, pieces = polygon, []
    for start, end in zip(hole, hole[1:] + hole[:1], strict=True):
        outside = _halfplane(remaining, start, end, inside=False)
        if outside:
            pieces.append(outside)
        remaining = _halfplane(remaining, start, end, inside=True)
        if not remaining:
            break
    return pieces


def partition_floor(floor_polygon, apertures):
    floor = convex_polygon(floor_polygon)
    holes = [convex_polygon(row["polygon_xy"]) for row in apertures]
    for i, hole in enumerate(holes):
        intersection = convex_intersection(floor, hole)
        if not intersection or abs(polygon_area(intersection) - polygon_area(hole)) > 1e-8:
            raise ValueError("aperture must lie completely inside the original floor")
        for other in holes[:i]:
            shared = convex_intersection(hole, other)
            if shared and polygon_area(shared) > 1e-8:
                raise ValueError("overlapping equipment recesses require a joint engineering design")
    pieces = [floor]
    for hole in holes:
        pieces = [part for piece in pieces for part in subtract_convex(piece, hole)]
    expected = polygon_area(floor) - sum(polygon_area(hole) for hole in holes)
    if abs(sum(polygon_area(piece) for piece in pieces) - expected) > 1e-7:
        raise ValueError("floor aperture partition failed area conservation")
    return pieces


def validate_closed_extrusion_prism(points, counts, indices, *, polygon_xy, bottom, top):
    """Prove an oriented closed boundary of the sealed convex floor prism.

    Matching bounds or total area alone cannot prove a triangle mesh has no
    missing, inverted or overlapping collision faces. Vertices must correspond
    bijectively to both complete polygon rings; each cap and each individual
    side must cover its expected surface once, with opposite shared edges.
    """
    from collections import Counter

    try:
        polygon = np.asarray(polygon_xy, dtype=float)
        actual = np.asarray(points, dtype=float)
        n = len(polygon)
        if (polygon.shape != (n, 2) or n < 3 or not np.isfinite(polygon).all()
                or not np.isfinite([bottom, top]).all() or top <= bottom
                or polygon_area(polygon) <= EPS):
            return ["expected_prism_invalid"]
        turns = []
        for a, b, c in zip(polygon, np.roll(polygon, -1, axis=0), np.roll(polygon, -2, axis=0), strict=True):
            left,right = b-a,c-b
            turns.append(float(left[0]*right[1]-left[1]*right[0]))
        if min(turns) < -EPS:
            return ["expected_prism_not_convex"]
        expected = np.asarray([[x, y, z] for z in (bottom, top) for x, y in polygon], dtype=np.float32).astype(float)
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            return ["prism_vertex_count_or_coordinates_changed"]
        matches = np.all(np.abs(actual[:, None, :] - expected[None, :, :]) <= 2e-6, axis=2)
        if not np.all(matches.sum(axis=0) == 1) or not np.all(matches.sum(axis=1) == 1):
            return ["prism_vertices_do_not_match_sealed_geometry"]
        mapped = np.argmax(matches, axis=1).tolist()
        counts, indices = list(counts), list(indices)
        integer = lambda value: isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
        if (not counts or any(not integer(c) or c < 3 for c in counts)
                or sum(counts) != len(indices) or any(not integer(i) or not 0 <= i < 2*n for i in indices)):
            return ["prism_face_indices_invalid"]
    except (ValueError, TypeError, IndexError):
        return ["prism_geometry_invalid"]
    errors, directed, used = [], Counter(), set()
    caps, sides = [[], []], [[] for _ in range(n)]
    # Use the actual float32 construction coordinates for all area predicates.
    polygon = expected[:n, :2]

    def cyclic_order(values, period):
        return len(set(values)) == len(values) and sum((b-a) % period for a,b in zip(values, values[1:]+values[:1], strict=True)) == period

    offset = 0
    for count in counts:
        face = [mapped[i] for i in indices[offset:offset+count]]
        offset += count
        if len(set(face)) != len(face):
            errors.append("prism_face_has_repeated_vertex")
            continue
        used.update(face)
        directed.update(zip(face, face[1:]+face[:1], strict=True))
        levels = {i // n for i in face}
        if len(levels) == 1:
            level = next(iter(levels))
            ring = [i % n for i in face]
            if level == 0:
                ring.reverse()
            if not cyclic_order(ring, n):
                errors.append("prism_cap_winding_or_topology_changed")
                continue
            polygon_face = polygon[ring].tolist()
            if polygon_area(polygon_face) <= EPS:
                errors.append("prism_cap_degenerate")
            else:
                caps[level].append(polygon_face)
        else:
            ring_ids = {i % n for i in face}
            edge = next((i for i in range(n) if ring_ids == {i, (i+1) % n}), None)
            if edge is None or count not in (3, 4):
                errors.append("prism_side_connects_wrong_polygon_edge")
                continue
            following = (edge+1) % n
            expected_face = [edge, following, following+n, edge+n]
            coordinates = [expected_face.index(i) for i in face]
            if not cyclic_order(coordinates, 4):
                errors.append("prism_side_winding_changed")
                continue
            unit_square = np.asarray([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
            sides[edge].append(unit_square[coordinates].tolist())
    if used != set(range(2*n)):
        errors.append("prism_has_unused_vertices")
    if any(count != 1 or directed.get((b,a)) != 1 for (a,b), count in directed.items()):
        errors.append("prism_directed_boundary_not_closed")

    def complete_once(faces, area, label):
        tolerance = max(1e-9, abs(area)*1e-10)
        if abs(math.fsum(polygon_area(face) for face in faces)-area) > tolerance:
            errors.append(label+"_incomplete_or_duplicate")
        for index,left in enumerate(faces):
            for right in faces[:index]:
                overlap = convex_intersection(left,right)
                if overlap and polygon_area(overlap) > tolerance:
                    errors.append(label+"_faces_overlap")
    for level in (0,1):
        complete_once(caps[level],polygon_area(polygon),"prism_cap"+str(level))
    for edge,faces in enumerate(sides):
        complete_once(faces,1.,"prism_side"+str(edge))
    return sorted(set(errors))


def _sealed_floor_prisms(report):
    bounds = np.asarray(report["source_floor_bounds_m"],dtype=float)
    if bounds.shape != (2,3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("sealed source floor bounds are invalid")
    lo,hi = bounds
    floor = [[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]]
    pieces = partition_floor(floor,report["apertures"])
    declared = report["ground_polygons_xy"]
    if len(declared) != len(pieces) or any(np.asarray(a).shape != np.asarray(b).shape or not np.array_equal(
            np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)) for a,b in zip(declared,pieces,strict=True)):
        raise ValueError("sealed ground polygons differ from original floor minus apertures")
    root = report["source_floor_path"]+"/CutFloor"
    result = {root+f"/Slab{i:03d}":(piece,lo[2],hi[2]) for i,piece in enumerate(pieces)}
    thickness = float(hi[2]-lo[2])
    for index,hole in enumerate(report["apertures"]):
        polygon,bottom = hole["polygon_xy"],hole["bottom_z_m"]
        result[root+f"/Pit{index:02d}Base"] = (polygon,bottom-thickness,bottom)
        for edge,(a,b) in enumerate(zip(polygon,polygon[1:]+polygon[:1],strict=True)):
            a,b = np.asarray(a),np.asarray(b)
            delta=b-a
            outward=np.asarray([delta[1],-delta[0]])/np.linalg.norm(delta)*thickness
            result[root+f"/Pit{index:02d}Wall{edge:02d}"] = ([a,a+outward,b+outward,b],bottom,lo[2])
    if set(report["mesh_paths"]) != set(result):
        raise ValueError("sealed floor mesh paths differ from complete prism construction")
    return result


def _prism(stage, path, polygon, bottom, top, material, physics_material, uv_mapping, contact_attributes):
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    if top <= bottom:
        raise ValueError("floor construction requires positive thickness")
    n = len(polygon)
    points = np.array([[x, y, z] for z in (bottom, top) for x, y in polygon], dtype=np.float32)
    faces = [[0, i + 1, i] for i in range(1, n - 1)]
    faces += [[n, n + i, n + i + 1] for i in range(1, n - 1)]
    faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    normals, uv = [], []
    for face in faces:
        normal = np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])
        normal /= np.linalg.norm(normal)
        normals.extend([normal.tolist()] * len(face))
        if abs(normal[2]) > .9:
            uv.extend((np.column_stack([points[face, :2], np.ones(len(face))]) @ uv_mapping).tolist())
        else:
            direction = points[face[1], :2] - points[face[0], :2]
            direction /= np.linalg.norm(direction)
            uv.extend([[float(point[:2] @ direction), float(point[2])] for point in points[face]])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                         UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(physics_material, materialPurpose="physics")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    for name, value, value_type in contact_attributes:
        mesh.GetPrim().CreateAttribute(name, value_type).Set(value)
    return str(mesh.GetPath())


def apply_floor_apertures(stage, apertures):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    if not apertures:
        return {"status": "not_requested", "apertures": []}
    # USD Mesh points are Vec3f. Quantize the construction contract before
    # clipping, so adjacent slab and pit boundaries refer to the same actual
    # coordinates, rather than validating rounded meshes against unrounded voids.
    apertures = copy.deepcopy(apertures)
    for row in apertures:
        requested = convex_polygon(row["polygon_xy"])
        row["requested_polygon_xy"] = requested
        row["polygon_xy"] = np.asarray(requested, dtype=np.float32).astype(float).tolist()
        convex_polygon(row["polygon_xy"])
    path = "/World/Fixtures/floor"
    floor = stage.GetPrimAtPath(path)
    visual = UsdGeom.Mesh(stage.GetPrimAtPath(path + "/FloorVisual"))
    collider = stage.GetPrimAtPath(path + "/FloorCollision")
    if not floor or not visual or not collider or floor.GetTypeName() != "Xform":
        raise ValueError("floor apertures require the canonical sorting floor assembly")
    if stage.GetPrimAtPath(path + "/CutFloor"):
        raise ValueError("floor apertures were already authored")
    if not np.allclose(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(floor)), np.eye(4),
                       atol=1e-10, rtol=0):
        raise ValueError("floor apertures require canonical world-aligned floor coordinates")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "guide"])
    box = cache.ComputeWorldBound(collider).ComputeAlignedRange()
    lo, hi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
    thickness = float(hi[2] - lo[2])
    if thickness <= 0:
        raise ValueError("source floor collider must have measured thickness")
    floor_polygon = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]
    pieces = partition_floor(floor_polygon, apertures)
    for row in apertures:
        bottom = float(row["bottom_z_m"])
        if not np.isfinite(bottom) or bottom >= lo[2]:
            raise ValueError("recess bottom must lie below the source floor slab")
    material = UsdShade.MaterialBindingAPI(visual.GetPrim()).ComputeBoundMaterial()[0]
    if not material:
        raise ValueError("source floor material is required")
    physics_material = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")[0]
    if not physics_material or not physics_material.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
        raise ValueError("source floor physics material is required")
    physics_values = {a.GetName(): a.Get() for a in physics_material.GetPrim().GetAttributes()
                      if a.GetName().startswith(("physics:", "physxMaterial:")) and a.HasAuthoredValueOpinion()}
    points = np.asarray(visual.GetPointsAttr().Get(), dtype=float)
    uv = np.asarray(UsdGeom.PrimvarsAPI(visual).GetPrimvar("st").ComputeFlattened(), dtype=float)
    if uv.shape != (len(points), 2):
        raise ValueError("canonical floor must provide planar vertex UVs")
    basis = np.column_stack([points[:, :2], np.ones(len(points))])
    uv_mapping = np.linalg.lstsq(basis, uv, rcond=None)[0]
    if not np.allclose(basis @ uv_mapping, uv, atol=1e-6, rtol=0):
        raise ValueError("source floor UVs are not affine; refusing texture distortion")
    contacts = [(a.GetName(), a.Get(), a.GetTypeName()) for a in collider.GetAttributes()
                if a.GetName() in {"physxCollision:contactOffset", "physxCollision:restOffset"}
                and a.HasAuthoredValueOpinion()]
    UsdPhysics.CollisionAPI(collider).CreateCollisionEnabledAttr(False)
    visual.GetPrim().SetActive(False)
    collider.SetActive(False)
    root = path + "/CutFloor"
    UsdGeom.Xform.Define(stage, root)
    meshes = []
    for i, piece in enumerate(pieces):
        meshes.append(_prism(stage, root + f"/Slab{i:03d}", piece, lo[2], hi[2], material, physics_material, uv_mapping, contacts))
    for i, row in enumerate(apertures):
        hole, bottom = row["polygon_xy"], float(row["bottom_z_m"])
        meshes.append(_prism(stage, root + f"/Pit{i:02d}Base", hole, bottom - thickness, bottom,
                             material, physics_material, uv_mapping, contacts))
        for j, (a, b) in enumerate(zip(hole, hole[1:] + hole[:1], strict=True)):
            a, b = np.asarray(a), np.asarray(b)
            edge = b - a
            outward = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge) * thickness
            lining = [a.tolist(), (a + outward).tolist(), (b + outward).tolist(), b.tolist()]
            meshes.append(_prism(stage, root + f"/Pit{i:02d}Wall{j:02d}", lining, bottom, lo[2],
                                 material, physics_material, uv_mapping, contacts))
    return {"status": "authored", "schema": "fede.eal.floor_apertures.v1", "apertures": apertures,
            "source_floor_path": path, "source_floor_bounds_m": [lo.tolist(), hi.tolist()],
            "material_path": str(material.GetPath()), "original_floor_area_m2": polygon_area(floor_polygon),
            "physics_material_path": str(physics_material.GetPath()), "physics_material_properties": physics_values,
            "remaining_ground_area_m2": sum(polygon_area(piece) for piece in pieces),
            "ground_polygons_xy": pieces, "mesh_paths": meshes,
            "boundary_coordinate_storage": "float32 USD Mesh points; requested and actual boundary both recorded",
            "source_visual_and_collider_active": False,
            "collision_contact_parameters": {name: value for name, value, _ in contacts},
            "floor_uv_mapping": uv_mapping.tolist(), "native_qualification": False}


def validate_floor_apertures(stage, report):
    """Inspect composed collision faces and voids, independent of authored counts."""
    from collections import Counter
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    if report.get("status") == "not_requested":
        return {"status": "not_requested", "errors": []}
    errors = []
    root = report["source_floor_path"]
    bounds = np.asarray(report["source_floor_bounds_m"])
    floor_top = float(bounds[1, 2])
    holes = report["apertures"]
    expected_paths = set(report["mesh_paths"])
    for name in ("FloorVisual", "FloorCollision"):
        original = stage.GetPrimAtPath(root + "/" + name)
        if not original or original.IsActive():
            errors.append("original_floor_not_preserved_inactive:" + name)
    ground_areas, ground_faces = [], []
    transforms = UsdGeom.XformCache()
    prism_contracts = None
    for path in sorted(expected_paths):
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Mesh) or not prim.IsActive():
            errors.append("floor_construction_mesh_missing:" + path)
            continue
        if UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            errors.append("floor_construction_mesh_hidden:" + path)
        if (not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
            errors.append("floor_construction_collision_missing:" + path)
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if approximation not in {"convexHull", "none"}:
            errors.append("floor_construction_collision_shape_changed:" + path)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material or str(material.GetPath()) != report["material_path"]:
            errors.append("floor_construction_material_changed:" + path)
        physical = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
        if (not physical or str(physical.GetPath()) != report.get("physics_material_path")
                or not physical.GetPrim().HasAPI(UsdPhysics.MaterialAPI)):
            errors.append("floor_physics_material_changed:" + path)
        elif any(physical.GetPrim().GetAttribute(name).Get() != value
                 for name, value in report.get("physics_material_properties", {}).items()):
            errors.append("floor_physics_material_properties_changed:" + path)
        for name, expected in report["collision_contact_parameters"].items():
            value = prim.GetAttribute(name).Get()
            if value is None or abs(float(value) - float(expected)) > 1e-8:
                errors.append("floor_contact_parameter_changed:" + path + ":" + name)
        mesh = UsdGeom.Mesh(prim)
        matrix = transforms.GetLocalToWorldTransform(prim)
        from pxr import Gf
        if mesh.GetPointsAttr().Get() is None:
            errors.append("floor_construction_mesh_points_missing:"+path)
            continue
        points = np.array([matrix.Transform(Gf.Vec3d(*map(float, point)))
                           for point in mesh.GetPointsAttr().Get()])
        if not np.isfinite(points).all():
            errors.append("floor_construction_nonfinite:" + path)
            continue
        counts, indices = mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        if approximation == "none":
            static_errors = []
            ancestor = prim
            while ancestor and not ancestor.IsPseudoRoot():
                if (ancestor.HasAPI(UsdPhysics.RigidBodyAPI)
                        and UsdPhysics.RigidBodyAPI(ancestor).GetRigidBodyEnabledAttr().Get() is not False):
                    static_errors.append("rigid_body_ancestor")
                if any(attr.GetNumTimeSamples() for attr in ancestor.GetAttributes()
                       if attr.GetName().startswith("xformOp:") or attr.GetName() in {
                           "points", "faceVertexCounts", "faceVertexIndices", "holeIndices",
                           "physics:collisionEnabled", "physics:rigidBodyEnabled"}):
                    static_errors.append("time_varying_floor_geometry")
                ancestor = ancestor.GetParent()
            if mesh.GetOrientationAttr().Get() != UsdGeom.Tokens.rightHanded:
                static_errors.append("orientation_changed")
            if mesh.GetSubdivisionSchemeAttr().Get() != UsdGeom.Tokens.none:
                static_errors.append("subdivision_changed")
            if mesh.GetHoleIndicesAttr().Get():
                static_errors.append("hole_faces_authored")
            try:
                if prism_contracts is None:
                    prism_contracts = _sealed_floor_prisms(report)
                polygon,bottom,top = prism_contracts[path]
                geometry_errors = validate_closed_extrusion_prism(points,counts,indices,
                    polygon_xy=polygon,bottom=bottom,top=top)
            except (KeyError,ValueError,TypeError,IndexError):
                geometry_errors = ["sealed_prism_contract_invalid"]
            errors.extend("floor_triangle_mesh_"+reason+":"+path for reason in static_errors+geometry_errors)
            if geometry_errors:
                continue  # Invalid indices must not be reinterpreted as floor support.
        boundary_edges = Counter()
        start = 0
        for count in counts:
            face_indices = list(indices[start:start + count]); start += count
            for a, b in zip(face_indices, face_indices[1:] + face_indices[:1], strict=True):
                boundary_edges[tuple(sorted((a, b)))] += 1
        if any(count != 2 for count in boundary_edges.values()):
            errors.append("floor_construction_mesh_not_closed:" + path)
        thickness = float(bounds[1, 2] - bounds[0, 2])
        for i, hole in enumerate(holes):
            polygon = hole["polygon_xy"]
            for j, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1], strict=True)):
                if not path.endswith(f"/Pit{i:02d}Wall{j:02d}"):
                    continue
                a, b = np.asarray(a), np.asarray(b)
                edge = b - a
                outward = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge) * thickness
                ring = [a, a + outward, b + outward, b]
                expected = np.asarray([[x, y, z] for z in (hole["bottom_z_m"], bounds[0, 2])
                                       for x, y in ring], dtype=np.float32)
                if points.shape != expected.shape or not np.allclose(points, expected, atol=2e-6, rtol=0):
                    errors.append("pit_lining_geometry_changed:" + hole["station"] + f":wall{j}")
        offset = 0
        base_top_area = 0.
        for count in counts:
            face = points[list(indices[offset:offset + count])]
            offset += count
            if np.ptp(face[:, 2]) > 2e-6:
                continue
            xy = face[:, :2].tolist()
            signed_area = polygon_area(xy)
            if signed_area <= EPS:  # Downward-facing floor/pit bottoms are not the work surface.
                continue
            if abs(face[0, 2] - floor_top) < 2e-6:
                ground_areas.append(signed_area)
                ground_faces.append(xy)
                for hole in holes:
                    overlap = convex_intersection(xy, hole["polygon_xy"])
                    if overlap and polygon_area(overlap) > 1e-7:
                        errors.append("ground_collision_closes_aperture:" + hole["station"])
            for i, hole in enumerate(holes):
                if path.endswith(f"/Pit{i:02d}Base") and abs(face[0, 2] - hole["bottom_z_m"]) < 2e-6:
                    overlap = convex_intersection(xy, hole["polygon_xy"])
                    base_top_area += polygon_area(overlap) if overlap else 0.
        for i, hole in enumerate(holes):
            if path.endswith(f"/Pit{i:02d}Base") and abs(base_top_area - polygon_area(hole["polygon_xy"])) > 2e-6:
                errors.append("pit_base_does_not_support_full_aperture:" + hole["station"])
    floor = stage.GetPrimAtPath(root)
    if floor:
        for prim in Usd.PrimRange(floor):
            if (prim.HasAPI(UsdPhysics.CollisionAPI)
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
                    and str(prim.GetPath()) not in expected_paths):
                errors.append("unreported_floor_collision:" + str(prim.GetPath()))
    # Set iteration varies with PYTHONHASHSEED. Sum the actual face areas once
    # with stable, correctly rounded arithmetic, preserving historical raw
    # diagnostic precision instead of changing it with decimal rounding.
    area = math.fsum(ground_areas)
    wanted_area = np.prod(bounds[1, :2] - bounds[0, :2]) - sum(polygon_area(h["polygon_xy"]) for h in holes)
    if abs(area - wanted_area) > 2e-5:
        errors.append("remaining_ground_collision_area_changed")
    for i, left in enumerate(ground_faces):
        for right in ground_faces[:i]:
            intersection = convex_intersection(left, right)
            if intersection and polygon_area(intersection) > 1e-7:
                errors.append("ground_collision_faces_overlap")
    return {"status": "failed" if errors else "passed", "errors": sorted(set(errors)),
            "measured_ground_area_m2": float(area),
            "expected_ground_area_m2": float(wanted_area),
            "aperture_count": len(holes), "native_qualification": False}
