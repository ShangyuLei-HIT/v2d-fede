"""Measured convex-collision packing before native initialization.

Only initial rigid parcel poses change. Shapes, masses, joints and selected
inventory stay intact; unsupported arrangements are rejected, never repaired
during simulation. These geometric checks do not certify native stability.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .catalog import CONFIG_ROOT, file_hash


class Solid:
    def __init__(self, path, points):
        self.path = path
        self.points = np.asarray(points, dtype=float)
        hull = ConvexHull(self.points)
        self.equations = hull.equations
        self.minimum, self.maximum = self.points.min(axis=0), self.points.max(axis=0)
        self.footprint = self.points[ConvexHull(self.points[:, :2]).vertices, :2]
        self.top_plane = self.equations[np.argmax(self.equations[:, 2])]
        top = self.points[np.abs(self.points @ self.top_plane[:3] + self.top_plane[3]) < 1e-6]
        self.top = top[ConvexHull(top[:, :2]).vertices, :2]
        directions = []
        for face in hull.simplices:
            for i in range(3):
                edge = self.points[face[i]] - self.points[face[(i + 1) % 3]]
                norm = np.linalg.norm(edge)
                if norm > 1e-10:
                    directions.append(edge / norm)
        self.edges = np.unique(np.round(directions, 9), axis=0)

    def translated(self, offset):
        return Solid(self.path, self.points + np.asarray(offset))

    def height(self, xy):
        a, b, c, d = self.top_plane
        if c < 0.8:
            raise ValueError("sorting packing rejected: support has no usable upper face")
        return -(a * xy[0] + b * xy[1] + d) / c


def inside(polygon, points, margin=0.0):
    planes = ConvexHull(np.asarray(polygon)).equations
    distances = np.asarray(points) @ planes[:, :2].T + planes[:, 2]
    return bool(np.all(distances <= -margin + 1e-8))


def intersection(subject, boundary):
    result = [np.asarray(point) for point in subject]
    for a, b, c in ConvexHull(np.asarray(boundary)).equations:
        before, result = result, []
        if not before:
            break
        previous = before[-1]
        dp = a * previous[0] + b * previous[1] + c
        for current in before:
            dc = a * current[0] + b * current[1] + c
            if (dp <= 1e-9) != (dc <= 1e-9):
                result.append(previous + (current - previous) * dp / (dp - dc))
            if dc <= 1e-9:
                result.append(current)
            previous, dp = current, dc
    return result


def overlaps(left, right, tolerance=1e-5):
    """Strict convex volume intersection; touching is not penetration."""
    if np.any(left.maximum <= right.minimum + tolerance) or np.any(
        right.maximum <= left.minimum + tolerance
    ):
        return False
    axes = [*left.equations[:, :3], *right.equations[:, :3]]
    crossed = np.cross(left.edges[:, None, :], right.edges[None, :, :]).reshape(-1, 3)
    lengths = np.linalg.norm(crossed, axis=1)
    axes.extend(crossed[lengths > 1e-8] / lengths[lengths > 1e-8, None])
    axes = np.asarray(axes)
    a, b = left.points @ axes.T, right.points @ axes.T
    return not bool(
        np.any(a.max(axis=0) <= b.min(axis=0) + tolerance)
        or np.any(b.max(axis=0) <= a.min(axis=0) + tolerance)
    )


def support_height(solids, support):
    values = []
    for solid in solids:
        clipped = intersection(solid.footprint, support.top)
        values.extend(support.height(point) for point in clipped)
    if not values:
        raise ValueError("sorting packing rejected: parcel has no footprint over its support")
    return float(max(values))


@lru_cache(maxsize=4)
def _geometry(path, digest):
    data = json.loads(Path(path).read_text())
    fixtures = [Solid(row["prim_path"], row["points"]) for row in data["fixture_colliders"]]
    parcels = {
        identity: [Solid(row["prim_path"], row["points"]) for row in item["colliders"]]
        for identity, item in data["parcels"].items()
    }
    return data, fixtures, parcels


def load_geometry(source):
    path = CONFIG_ROOT / "sorting_support_geometry.json"
    data, fixtures, parcels = _geometry(str(path), file_hash(path))
    if (
        data["source_stage_sha256"] != source["stage_sha256"]
        or data["source_dependency_catalog_sha256"] != source["dependency_catalog_sha256"]
    ):
        raise ValueError("sorting packing rejected: measured source collision catalog is stale")
    return data, fixtures, parcels


def pack_parcels(selected, source):
    data, fixtures, original = load_geometry(source)
    bed = next(solid for solid in fixtures if solid.path == data["bed_prim_path"])
    clearance, margin = data["placement_clearance_m"], data["support_anchor_margin_m"]
    placed, plan, lower, upper = {}, {}, [], []
    for identity in selected:
        shapes = original[identity]
        gap = min(shape.minimum[2] for shape in shapes) - support_height(shapes, bed)
        (lower if gap < 0.03 else upper).append(identity)

    def collision(shapes):
        obstacles = fixtures + [shape for group in placed.values() for shape in group]
        return next(
            (
                (shape.path, other.path)
                for shape in shapes
                for other in obstacles
                if overlaps(shape, other)
            ),
            None,
        )

    def commit(identity, xy, support_id, support, require_full_footprint):
        anchor = np.asarray(data["parcels"][identity]["source_position"])
        delta = np.asarray([xy[0] - anchor[0], xy[1] - anchor[1], 0.0])
        moved = [shape.translated(delta) for shape in original[identity]]
        if require_full_footprint:
            if not all(inside(support.top, shape.footprint) for shape in moved):
                return None
        elif not inside(support.top, [xy], margin):
            return None
        top = support_height(moved, support)
        delta[2] = top + clearance - min(shape.minimum[2] for shape in moved)
        moved = [shape.translated(delta) for shape in original[identity]]
        if collision(moved):
            return None
        placed[identity] = moved
        plan[identity] = {
            "source_position": anchor.tolist(),
            "packed_source_position": (anchor + delta).tolist(),
            "translation_source_m": delta.tolist(),
            "support_entity_id": support_id,
            "support_collision_prim": support.path,
            "support_top_z_source_m": top,
            "clearance_m": clearance,
            "support_anchor_margin_m": margin,
            "full_footprint_on_support": require_full_footprint,
            "pose_correction_after_initialization": False,
        }
        return True

    for identity in lower:
        if not commit(
            identity, data["parcels"][identity]["source_position"][:2], "feed_bed", bed, True
        ):
            raise ValueError(
                "sorting packing rejected: bottom parcel lacks collision-free bed support: "
                + identity
            )
    occupied = set()
    offsets = [
        (0.0, 0.0),
        (0.25, 0.0),
        (-0.25, 0.0),
        (0.0, 0.25),
        (0.0, -0.25),
        (0.25, 0.25),
        (0.25, -0.25),
        (-0.25, 0.25),
        (-0.25, -0.25),
    ]
    for identity in upper:
        anchor = np.asarray(data["parcels"][identity]["source_position"])
        choices = []
        for owner in lower:
            if owner in occupied or data["parcels"][owner]["kind"] != "box":
                continue
            for support in placed[owner]:
                center = np.asarray(plan[owner]["packed_source_position"][:2])
                size = support.top.max(axis=0) - support.top.min(axis=0)
                for dx, dy in offsets:
                    xy = center + size * [dx, dy]
                    distance = float(np.linalg.norm(xy - anchor[:2]))
                    if distance <= data["maximum_support_center_translation_m"]:
                        choices.append((-support.height(xy), distance, owner, tuple(xy), support))
        # Prefer the nearest legal source-row support. Prioritizing absolute
        # height can steal a later row's support on the sloped trough, creating
        # an avoidable dead end for the remaining unchanged inventory.
        choices.sort(key=lambda row: (row[1], row[0], row[2], row[3]))
        for _, _, owner, xy, support in choices:
            if commit(identity, xy, owner, support, False):
                occupied.add(owner)
                break
        else:
            raise ValueError(
                "sorting packing rejected: no collision-free stable upper support for " + identity
            )
    return {
        "schema": "fede.eal.sorting_packing.v1",
        "geometry_catalog_sha256": file_hash(CONFIG_ROOT / "sorting_support_geometry.json"),
        "policy": "measured_convex_collision_support_no_inventory_deletion",
        "parcels": plan,
        "native_stability_verified": False,
    }


def validate_usd_packing(stage, spec):
    """Read actual composed collider points; do not trust generated sidecars."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from .tote import transform_point

    packing = spec["task_binding"].get("packing")
    if not packing:
        return {"status": "unknown", "errors": ["measured packing contract absent"]}
    data, source_fixtures, originals = load_geometry(spec["task_binding"]["source"])
    station = spec["task_binding"]["station_transforms"]["feed_trough"]
    cache, errors, actual = UsdGeom.XformCache(), [], {}
    selected = set(spec["inventory"]["target_entity_ids"])
    if set(packing["parcels"]) != selected:
        errors.append("packing inventory differs from selected physical parcels")
    if packing.get("geometry_catalog_sha256") != file_hash(
        CONFIG_ROOT / "sorting_support_geometry.json"
    ):
        errors.append("packing source geometry catalog identity differs")
    for identity, record in packing["parcels"].items():
        if identity not in originals:
            errors.append("unknown packed physical parcel: " + identity)
            continue
        actual[identity] = []
        offset = np.asarray(record["translation_source_m"])
        for original in originals[identity]:
            prim = stage.GetPrimAtPath(original.path)
            if (
                not prim
                or not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False
            ):
                errors.append("missing packed collider: " + original.path)
                continue
            matrix = cache.GetLocalToWorldTransform(prim)
            points = np.asarray(
                [
                    matrix.Transform(Gf.Vec3d(*point))
                    for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()
                ]
            )
            expected = np.asarray(
                [transform_point(point + offset, station) for point in original.points]
            )
            if points.shape != expected.shape or not np.allclose(
                points, expected, atol=2e-6, rtol=0
            ):
                errors.append(
                    "packed collider differs from source rigid transform: " + original.path
                )
            actual[identity].append(Solid(original.path, points))
    fixtures = {}
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    parcel_shapes = [shape for group in actual.values() for shape in group]
    minimum = (
        np.min([shape.minimum for shape in parcel_shapes], axis=0) if parcel_shapes else np.zeros(3)
    )
    maximum = (
        np.max([shape.maximum for shape in parcel_shapes], axis=0) if parcel_shapes else np.zeros(3)
    )
    support_paths = {record["support_collision_prim"] for record in packing["parcels"].values()}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (
            not prim.HasAPI(UsdPhysics.CollisionAPI)
            or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False
        ):
            continue
        ancestor, dynamic = prim, False
        while ancestor and not ancestor.IsPseudoRoot():
            if ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
                dynamic = True
                break
            ancestor = ancestor.GetParent()
        if dynamic:
            continue
        bounds = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        if path not in support_paths and (
            np.any(np.asarray(bounds.GetMax()) < minimum)
            or np.any(np.asarray(bounds.GetMin()) > maximum)
        ):
            continue
        matrix = cache.GetLocalToWorldTransform(prim)
        if prim.IsA(UsdGeom.Mesh):
            local = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        elif prim.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2.0
            local = [(x, y, z) for x in (-half, half) for y in (-half, half) for z in (-half, half)]
        else:
            errors.append("unsupported static collider near packed parcels: " + path)
            continue
        points = [matrix.Transform(Gf.Vec3d(*point)) for point in local]
        fixtures[path] = Solid(path, points)
    collisions, support_measurements = [], {}
    identities = list(actual)
    for index, identity in enumerate(identities):
        group = actual[identity]
        obstacles = list(fixtures.values()) + [
            shape for other in identities[:index] for shape in actual[other]
        ]
        collisions.extend(
            [shape.path, other.path]
            for shape in group
            for other in obstacles
            if overlaps(shape, other)
        )
        record = packing["parcels"][identity]
        if (
            record["clearance_m"] != data["placement_clearance_m"]
            or record["support_anchor_margin_m"] != data["support_anchor_margin_m"]
            or record.get("pose_correction_after_initialization") is not False
        ):
            errors.append("packing support policy changed: " + identity)
        support = fixtures.get(record["support_collision_prim"])
        if support is None:
            support = next(
                (
                    shape
                    for shape in actual.get(record["support_entity_id"], [])
                    if shape.path == record["support_collision_prim"]
                ),
                None,
            )
        if support is None or not group:
            errors.append("packed support absent: " + identity)
            continue
        anchor = transform_point(record["packed_source_position"], station)
        if record["full_footprint_on_support"]:
            supported = all(inside(support.top, shape.footprint) for shape in group)
        else:
            supported = inside(support.top, [anchor[:2]], record["support_anchor_margin_m"])
        if not supported:
            errors.append("packed support footprint insufficient: " + identity)
        # The source recipe defines a vertical placement clearance. Its world-Z
        # extrema are not invariant when the whole fixture is rigidly levelled:
        # compare the actual support-plane separation to the independently
        # reconstructed source separation, while retaining the original source
        # placement contract and actual world footprint/penetration checks.
        source_group = [shape.translated(record["translation_source_m"]) for shape in originals[identity]]
        source_support = next((shape for shape in source_fixtures if shape.path == record["support_collision_prim"]), None)
        if source_support is None:
            owner = record["support_entity_id"]
            source_support = next((shape.translated(packing["parcels"][owner]["translation_source_m"])
                                   for shape in originals[owner] if shape.path == record["support_collision_prim"]), None)
        if source_support is None:
            errors.append("packed source support absent: " + identity)
            continue
        source_gap = min(shape.minimum[2] for shape in source_group)-support_height(source_group, source_support)
        source_separation = min(float((shape.points @ source_support.top_plane[:3]+source_support.top_plane[3]).min())
                                for shape in source_group)
        actual_separation = min(float((shape.points @ support.top_plane[:3]+support.top_plane[3]).min())
                                for shape in group)
        if abs(source_gap-record["clearance_m"]) > 2e-5 or abs(actual_separation-source_separation) > 2e-5:
            errors.append("packed support top/clearance mismatch: " + identity)
        support_measurements[identity] = {
            "source_vertical_clearance_m": source_gap,
            "source_support_plane_separation_m": source_separation,
            "actual_support_plane_separation_m": actual_separation,
            "actual_world_vertical_extrema_gap_m": min(shape.minimum[2] for shape in group)-support_height(group, support),
            "comparison": "rigid_invariant_support_plane_normal_separation",
        }
    if collisions:
        errors.append("initial convex collider penetrations: " + repr(collisions[:8]))
    return {
        "status": "passed" if not errors else "failed",
        "errors": errors,
        "parcel_count": len(actual),
        "collider_count": sum(map(len, actual.values())),
        "static_colliders_checked": len(fixtures),
        "support_measurements": support_measurements,
        "penetrations": collisions,
        "scope": "authored_initial_convex_collision_geometry_only",
        "native_stability_verified": False,
    }
