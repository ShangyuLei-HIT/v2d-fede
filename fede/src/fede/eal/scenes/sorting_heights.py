"""Independent measured-band work-surface heights with physical reassembly.

The feed deck is levelled by a rigid rotation, never a mesh warp. Original fixed
legs are replaced by dimensioned posts which connect the retained upper assembly
to the floor (or the bottom of a real flush-cassette recess). Height sampling is
independent of task success; reachability and actual vision remain separate gates.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random


SURFACE_PATHS = {
    "feed_trough": "/World/Fixtures/feed_trough/feed_bed_Collision",
    "belt_platform": "/World/Fixtures/belt_platform/MovingSurface/Collision",
}
BELT_SOURCE_HEIGHT_M = 0.7099999785423279


def _removed_prefixes(identity):
    return (("feed_leg", "feed_caster", "feed_brace", "feed_controller", "feed_button")
            if identity == "feed_trough" else ("belt_leg",))


def _support_parts(leg, base_z):
    x, y, top = leg["top"]
    height = top-base_z
    if height <= .001:
        raise ValueError("height support has no positive connection to its foundation")
    plate = min(.006, height*.15)
    width, depth = max(.04, leg["width"]), max(.04, leg["depth"])
    return [("FootPlate", [width+.035, depth+.035, plate], [x, y, base_z+plate/2]),
            ("OuterColumn", [width+.014, depth+.014, height*.6-plate], [x, y, base_z+(height*.6+plate)/2]),
            ("InnerColumn", [width, depth, height*.55], [x, y, base_z+height*.725])]


def sample_heights(spec, streams, parameters):
    from .sorting_packing import load_geometry

    measurement = copy.deepcopy(spec["constraints"]["capability"]["robot_height_measurement"])
    band = copy.deepcopy(spec["constraints"]["capability"]["working_height_band_measurement"])
    measured_domain = [band["lower_bound_m"], band["upper_bound_m"]]
    domain = list(parameters["sorting_working_surface_height_range_m"])
    if (domain[0] < measured_domain[0] or domain[1] > measured_domain[1]
            or not 0. < domain[0] < domain[1] <= measurement["height_m"]
            or measurement["stage_sha256"] != spec["task_binding"]["source"]["stage_sha256"]
            or band["stage_sha256"] != measurement["stage_sha256"]):
        raise ValueError("sorting height range must stay inside the frozen measured calf-to-shoulder band")
    data, fixtures, _ = load_geometry(spec["task_binding"]["source"])
    bed = next(s for s in fixtures if s.path == data["bed_prim_path"])
    a, b, c, _ = bed.top_plane
    if abs(a) > 1e-6 or c <= 0:
        raise ValueError("source feed deck requires a new measured levelling design")
    record = {"robot_height_measurement": measurement, "working_height_band_measurement": band,
              "sampling": {"mode": "independent_per_station", "range_m": domain,
                           "measured_range_m": measured_domain,
                           "range_basis": "measured_calf_upper_to_settled_shoulder_band",
                           "operational_range_policy": "reachability_margin_within_measured_band",
                           "endpoint_policy": "10_percent_lower_10_percent_upper_80_percent_uniform",
                           "controller_reachability_clamping": False}, "stations": {}}
    for identity in SURFACE_PATHS:
        station = spec["task_binding"]["station_transforms"][identity]
        material = f"fede.eal.full_height.v1:{streams.receipt['fixture_geometry']['seed']}:{identity}".encode()
        subseed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        rng = random.Random(subseed)
        branch = rng.random()
        height = domain[0] if branch < .1 else domain[1] if branch >= .9 else rng.uniform(*domain)
        source_height = float(bed.height(station["pivot"][:2])) if identity == "feed_trough" else BELT_SOURCE_HEIGHT_M
        pitch = math.atan2(b, c) if identity == "feed_trough" else 0.
        station["pivot"][2] = source_height
        station.update(height_delta=height-source_height, pitch_rad=pitch,
                       working_surface_height_m=height, working_surface_z_m=height,
                       source_surface_height_m=source_height, height_cap_m=domain[1],
                       minimum_working_surface_height_m=domain[0],
                       support_design="full_range_height_reassembly",
                       geometry_family="flush_cassette" if height < .09 else "telescopic_support",
                       geometry_policy="rigid_levelled_upper_assembly_with_reassembled_grounded_posts")
        record["stations"][identity] = {
            "working_surface_height_m": height, "working_surface_z_m": height,
            "source_surface_height_m": source_height, "station_subseed": subseed,
            "surface_prim_path": SURFACE_PATHS[identity], "level_pitch_rad": pitch,
            "sample_branch": "lower_endpoint" if branch < .1 else "upper_endpoint" if branch >= .9 else "continuous",
            "native_qualified": False,
        }
    spec["task_binding"]["functional_heights"] = record
    spec["task_binding"]["native_manifest"]["functional_heights"] = copy.deepcopy(record)
    return record


def reassemble_height(stage, prim, station):
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    from .compiler import _beveled_support_mesh, _set_world_pose
    from .sorting_fixtures import _points, copy_contact_settings
    from .tote import station_quat, transform_point

    identity = prim.GetName()
    if identity not in SURFACE_PATHS or not station.get("minimum_working_surface_height_m", 0.) <= station["working_surface_height_m"] <= station["height_cap_m"]:
        raise ValueError("unsupported full-height fixture or height outside measured body domain")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True)
    prefixes = _removed_prefixes(identity)
    leg_prefix = "feed_leg" if identity == "feed_trough" else "belt_leg"
    legs, removed = [], []
    for child in list(prim.GetChildren()):
        name = child.GetName()
        if name.startswith(leg_prefix) and name.endswith("_Collision"):
            box = cache.ComputeWorldBound(child).ComputeAlignedRange()
            lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
            top = transform_point([*(.5*(lo[:2]+hi[:2])), hi[2]], station)
            legs.append({"template": str(child.GetPath()), "top": top,
                         "width": float(hi[0]-lo[0]), "depth": float(hi[1]-lo[1])})
        if name.startswith(prefixes):
            child.SetActive(False)
            removed.append(str(child.GetPath()))
    if not legs:
        raise ValueError("full-height fixture lacks measured source leg attachments")
    before = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    q = station_quat(station)
    rotation = Gf.Quatd(q[3], Gf.Vec3d(*q[:3])) * before.ExtractRotationQuat()
    _set_world_pose(stage, prim, transform_point(before.ExtractTranslation(), station),
                    [*rotation.GetImaginary(), rotation.GetReal()])
    # Authored extents can be conservative. Foundation and cutout dimensions
    # use the real transformed vertices of the retained upper assembly.
    upper_points = np.vstack([_points(stage, str(p.GetPath())) for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)])
    lower, upper = upper_points.min(axis=0), upper_points.max(axis=0)
    base_z = min(0., float(lower[2])-.08) if lower[2] < -2e-6 else 0.
    material = UsdShade.Material.Get(stage, "/World/Looks/EngineeringSupportSteel")
    if not material:
        raise ValueError("full-height support steel material missing")
    frame_path = str(prim.GetPath())+"/HeightSupports"
    frame = UsdGeom.Xform.Define(stage, frame_path)
    _set_world_pose(stage, frame.GetPrim(), [0., 0., 0.], [0., 0., 0., 1.])
    supports = []
    for index, leg in enumerate(legs):
        for name, dimensions, center in _support_parts(leg, base_z):
            path = frame_path+f"/Leg{index:02d}"+name
            mesh = _beveled_support_mesh(stage, path, dimensions, center, material)
            copy_contact_settings(stage.GetPrimAtPath(leg["template"]), mesh.GetPrim())
            physics = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(leg["template"])).ComputeBoundMaterial("physics")[0]
            if physics:
                UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(physics, materialPurpose="physics")
            supports.append({"path": path, "dimensions_m": dimensions, "center_world_m": center,
                             "contact_template": leg["template"]})
    aperture = None
    if base_z < 0:
        margin = .015
        aperture = {"station": identity, "polygon_xy": [
            [float(lower[0]-margin), float(lower[1]-margin)],
            [float(upper[0]+margin), float(lower[1]-margin)],
            [float(upper[0]+margin), float(upper[1]+margin)],
            [float(lower[0]-margin), float(upper[1]+margin)]], "bottom_z_m": base_z,
            "reason": "flush_retained_thickness_requires_a_real_recess"}
    prim.CreateAttribute("eal:working_surface_height_m", Sdf.ValueTypeNames.Double).Set(station["working_surface_height_m"])
    return {"station": identity, "removed_source_support_components": removed,
            "supports": supports, "foundation_z_m": base_z, "floor_aperture": aperture,
            "scope": "fixed_dimensioned_supports_no_live_actuation_or_mesh_scaling"}


def validate_heights(stage, baseline, spec, assembly_report=None):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    from .sorting_fixtures import _points, component_plan
    from .tote import transform_point

    declared = spec["task_binding"].get("functional_heights")
    if not declared:
        return {"status": "not_requested", "errors": []}
    errors, stations = [], {}
    measurement = declared["robot_height_measurement"]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    robot = cache.ComputeWorldBound(baseline.GetPrimAtPath(measurement["prim_path"])).ComputeAlignedRange()
    measured = np.array([robot.GetMin(), robot.GetMax()])
    if (not np.allclose(measured, measurement["bounds_m"], rtol=0., atol=2e-6)
            or abs(float(measured[1, 2]-measured[0, 2])-measurement["height_m"]) > 2e-6):
        errors.append("robot_height_measurement_changed")
    band = declared.get("working_height_band_measurement")
    if band is None:
        # Read the sealed earlier [0,H] engineering scenes without rewriting
        # their frozen audit. New samplers always require the measured band;
        # qualification coverage must not count this legacy generation as it.
        domain = [0., measurement["height_m"]]
        if (declared["sampling"].get("range_m") != domain
                or declared["sampling"].get("endpoint_policy") != "10_percent_ground_10_percent_upper_80_percent_uniform"
                or "range_basis" in declared["sampling"]
                or spec["versions"]["profile"]["version"] != "eal_scene_profiles_v4_full_sorting_height_domain"):
            errors.append("legacy_full_height_range_contract_invalid")
    else:
        measured_domain = [band["lower_bound_m"], band["upper_bound_m"]]
        domain = list(declared["sampling"].get("range_m", []))
        if (len(domain) != 2 or domain[0] < measured_domain[0] or domain[1] > measured_domain[1]
                or band.get("range_m") != measured_domain
                or declared["sampling"].get("range_basis") != "measured_calf_upper_to_settled_shoulder_band"
                or declared["sampling"].get("endpoint_policy") != "10_percent_lower_10_percent_upper_80_percent_uniform"
                or declared["sampling"].get("measured_range_m", measured_domain) != measured_domain
                or not 0. < domain[0] < domain[1] <= measurement["height_m"]
                or band["stage_sha256"] != measurement["stage_sha256"]
                or band != spec["constraints"]["capability"].get("working_height_band_measurement")):
            errors.append("working_height_band_contract_changed")
        lower = band["lower_landmark"]
        actual_lower_bounds = []
        for path in lower["prim_paths"]:
            prim = baseline.GetPrimAtPath(path)
            if not prim:
                errors.append("working_height_lower_landmark_missing:"+path)
                continue
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            actual_lower_bounds.append([list(box.GetMin()), list(box.GetMax())])
        if (np.asarray(actual_lower_bounds).shape != np.asarray(lower["body_bounds_m"]).shape
                or not np.allclose(actual_lower_bounds, lower["body_bounds_m"], atol=2e-6, rtol=0.)):
            errors.append("working_height_calf_upper_geometry_changed")
        native_shoulders = np.asarray(band["upper_landmark"]["points_world_m"], dtype=float)
        if native_shoulders.shape != (2, 3) or not np.isfinite(native_shoulders).all():
            errors.append("working_height_native_shoulder_measurement_invalid")
        else:
            upper_raw = float(native_shoulders[:, 2].min())
            lower_raw = max(row[1][2] for row in actual_lower_bounds) if actual_lower_bounds else float("nan")
            if (not math.isfinite(lower_raw) or abs(lower_raw-lower["raw_height_m"]) > 2e-6
                    or abs(upper_raw-band["upper_landmark"]["raw_height_m"]) > 2e-6
                    or band["rounding"] != {"step_m": .01, "lower": "ceil_to_centimetre", "upper": "floor_to_centimetre"}
                    or round(math.ceil(lower_raw/.01)*.01, 2) != measured_domain[0]
                    or round(math.floor(upper_raw/.01)*.01, 2) != measured_domain[1]):
                errors.append("working_height_band_does_not_follow_measured_landmarks")
    subseeds = []
    moves = {r["path"]: np.asarray(r["offset_source_m"]) for r in component_plan(
        baseline, spec["task_binding"]["functional_fixture_families"])["rigid_moves"]}
    required_apertures = []
    for identity, row in declared["stations"].items():
        points = _points(stage, row["surface_prim_path"])
        upper = np.sort(points[:, 2])[-4:]
        height = float(upper.mean())
        if (np.ptp(upper) > 2e-6 or abs(height-row["working_surface_z_m"]) > 2e-6
                or not domain[0]-2e-6 <= height <= domain[1]+2e-6):
            errors.append("actual_working_surface_height_or_level_mismatch:"+identity)
        prim = stage.GetPrimAtPath(row["surface_prim_path"])
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            errors.append("working_surface_has_no_collision:"+identity)
        stations[identity] = {"working_surface_height_m": height, "working_surface_z_m": height,
                              "top_face_z_range_m": [float(upper.min()), float(upper.max())],
                              "surface_prim_path": row["surface_prim_path"], "native_qualified": False}
        subseeds.append(row["station_subseed"])
        root = "/World/Fixtures/"+identity
        station = spec["task_binding"]["station_transforms"][identity]
        prefixes = _removed_prefixes(identity)
        source_children = list(baseline.GetPrimAtPath(root).GetChildren())
        for child in source_children:
            actual = stage.GetPrimAtPath(child.GetPath())
            expected_active = not child.GetName().startswith(prefixes)
            if not actual or actual.IsActive() != expected_active:
                errors.append("height_source_component_activity_changed:"+str(child.GetPath()))
        upper_points, upper_colliders = [], []
        for child in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if not child.IsA(UsdGeom.Mesh) or "/HeightSupports/" in str(child.GetPath()):
                continue
            points = _points(stage, str(child.GetPath()))
            upper_points.extend(points)
            if child.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get() is not False:
                upper_colliders.append(ConvexHull(points).equations)
        upper_points = np.asarray(upper_points)
        lower, upper_bound = upper_points.min(axis=0), upper_points.max(axis=0)
        base_z = min(0., float(lower[2])-.08) if lower[2] < -2e-6 else 0.
        if base_z < 0:
            required_apertures.append({"station": identity, "polygon_xy": [
                [float(lower[0]-.015), float(lower[1]-.015)],
                [float(upper_bound[0]+.015), float(lower[1]-.015)],
                [float(upper_bound[0]+.015), float(upper_bound[1]+.015)],
                [float(lower[0]-.015), float(upper_bound[1]+.015)]], "bottom_z_m": base_z})
        legs = [child for child in source_children if child.GetName().startswith(
            "feed_leg" if identity == "feed_trough" else "belt_leg") and child.GetName().endswith("_Collision")]
        for index, source in enumerate(legs):
            source_points = _points(baseline, str(source.GetPath())) + moves.get(str(source.GetPath()), np.zeros(3))
            lo, hi = source_points.min(axis=0), source_points.max(axis=0)
            leg = {"top": transform_point([*(.5*(lo[:2]+hi[:2])), hi[2]], station),
                   "width": float(hi[0]-lo[0]), "depth": float(hi[1]-lo[1])}
            for name, dimensions, center in _support_parts(leg, base_z):
                path = root+f"/HeightSupports/Leg{index:02d}"+name
                part = stage.GetPrimAtPath(path)
                if not part or not part.IsActive() or not part.IsA(UsdGeom.Mesh):
                    errors.append("height_support_missing:"+path)
                    continue
                points = _points(stage, path)
                expected = np.array([np.asarray(center)-np.asarray(dimensions)/2, np.asarray(center)+np.asarray(dimensions)/2])
                if not np.allclose([points.min(axis=0), points.max(axis=0)], expected, atol=2e-6, rtol=0.):
                    errors.append("height_support_geometry_mismatch:"+path)
                if (UsdGeom.Imageable(part).ComputeVisibility() == "invisible" or not part.HasAPI(UsdPhysics.CollisionAPI)
                        or UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is False):
                    errors.append("height_support_visibility_or_collision_missing:"+path)
                for attribute in ("physxCollision:contactOffset", "physxCollision:restOffset"):
                    if part.GetAttribute(attribute).Get() != source.GetAttribute(attribute).Get():
                        errors.append("height_support_contact_parameters_changed:"+path)
                original_material = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial("physics")[0]
                actual_material = UsdShade.MaterialBindingAPI(part).ComputeBoundMaterial("physics")[0]
                if original_material and (not actual_material or original_material.GetPath() != actual_material.GetPath()):
                    errors.append("height_support_physics_material_changed:"+path)
                if name == "InnerColumn":
                    support_hull = ConvexHull(points).equations
                    joined = False
                    for collider in upper_colliders:
                        eq = np.vstack((support_hull, collider))
                        intersection = linprog(np.zeros(3), A_ub=eq[:, :3], b_ub=-eq[:, 3]+1e-8,
                                               bounds=[(None, None)]*3, method="highs")
                        if intersection.success:
                            joined = True
                            break
                    if not joined:
                        errors.append("height_support_detached_from_upper_assembly:"+path)
        stations[identity].update(foundation_z_m=base_z, support_leg_count=len(legs),
                                  support_geometry_and_connections_verified=True,
                                  reassembled_source_components=[str(c.GetPath()) for c in source_children if c.GetName().startswith(prefixes)])
    if len(subseeds) != 2 or len(set(subseeds)) != 2:
        errors.append("height_random_streams_are_not_station_independent")
    floor_audit = {"status": "not_needed", "errors": []}
    if required_apertures:
        if assembly_report is None:
            errors.append("height_reassembly_record_missing")
        else:
            from .floor_apertures import validate_floor_apertures
            floor_record = assembly_report.get("floor", {})
            recorded = {row["station"]: row for row in floor_record.get("apertures", [])}
            if set(recorded) != {row["station"] for row in required_apertures}:
                errors.append("height_floor_aperture_station_set_changed")
            for required in required_apertures:
                actual = recorded.get(required["station"], {})
                if (not np.allclose(actual.get("polygon_xy", np.zeros((4, 2))), required["polygon_xy"], atol=2e-6, rtol=0.)
                        or abs(actual.get("bottom_z_m", 999)-required["bottom_z_m"]) > 2e-6):
                    errors.append("height_floor_aperture_geometry_mismatch:"+required["station"])
            floor_audit = validate_floor_apertures(stage, floor_record)
            errors.extend(floor_audit["errors"])
    result = {"status": "failed" if errors else "passed", "errors": errors,
            "robot_height_measurement": measurement, "sampling": declared["sampling"], "stations": stations,
            "floor_apertures": floor_audit, "native_qualified": False}
    if band is not None:
        result["working_height_band_measurement"] = band
    return result
