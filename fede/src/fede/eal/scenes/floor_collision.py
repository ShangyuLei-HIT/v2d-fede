"""Preserve static floor geometry with native triangle contact surfaces.

PhysX Box/convex contact generation can miss a touching cylindrical wheel until
deep penetration. This changes only the static floor collision representation;
the surface, thickness, holes, transforms, materials and source predicates stay
the same. Native task qualification remains required.
"""
from __future__ import annotations

import numpy as np

from ..schema import sha256


def normalize_static_floor_colliders(stage):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath("/World/Fixtures/floor")
    if not root:
        return {"schema": "fede.eal.floor_collision_representation.v1", "status": "not_applicable", "colliders": []}
    rows = []
    for prim in Usd.PrimRange(root):
        if (not prim.IsActive() or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
            continue
        ancestor = prim
        while ancestor and not ancestor.IsPseudoRoot():
            if (ancestor.HasAPI(UsdPhysics.RigidBodyAPI)
                    and UsdPhysics.RigidBodyAPI(ancestor).GetRigidBodyEnabledAttr().Get() is not False):
                raise ValueError("Triangle floor normalization requires static collision actors: " + str(prim.GetPath()))
            ancestor = ancestor.GetParent()
        before_type = prim.GetTypeName()
        if prim.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            if not np.isfinite(half) or half <= 0:
                raise ValueError("Floor cube requires positive finite dimensions")
            points = [[-half, -half, -half], [half, -half, -half], [half, half, -half], [-half, half, -half],
                      [-half, -half, half], [half, -half, half], [half, half, half], [-half, half, half]]
            faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4],
                     [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
            mesh = UsdGeom.Mesh.Define(stage, prim.GetPath())
            mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
            mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
            mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
            mesh.CreateExtentAttr([Gf.Vec3f(-half), Gf.Vec3f(half)])
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        elif prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
        else:
            raise ValueError("Unsupported static floor collision geometry: " + before_type)
        geometry = {"points": np.asarray(mesh.GetPointsAttr().Get()).tolist(),
                    "face_counts": list(mesh.GetFaceVertexCountsAttr().Get()),
                    "face_indices": list(mesh.GetFaceVertexIndicesAttr().Get())}
        before_approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
        rows.append({"path": str(prim.GetPath()), "source_type": before_type,
            "source_approximation": str(before_approximation) if before_approximation is not None else None,
            "native_approximation": "none", "local_geometry_sha256": sha256(geometry),
            "point_count": len(geometry["points"]), "face_count": len(geometry["face_counts"]),
            "surface_and_thickness_unchanged": True, "native_qualification": False})
    return {"schema": "fede.eal.floor_collision_representation.v1", "status": "normalized",
            "scope": "static_sorting_floor_only_same_geometry_both_embodiments", "colliders": rows}
