"""Independent byte, USD and sidecar checks. Geometry is not a native witness."""

from __future__ import annotations

import json
from pathlib import Path

from .contracts import (
    initialization_spec_hash,
    scene_spec_hash,
    validate_scene_manifest,
    validate_scene_spec,
    verify_manifest_files,
)


def _level(status, checks, errors=()):
    return {
        "status": status,
        "checks": checks,
        "measurements": {},
        "evidence_refs": [],
        **({"reason": "; ".join(errors)} if errors else {}),
    }


def _validate_declared_initial_joint_state(stage, spec, receipt):
    """Independently compare startup USD state with the frozen source q."""
    import math
    import struct
    from pxr import UsdPhysics
    from .catalog import digest

    robot = spec["task_binding"]["native_manifest"]["robot"]
    initial = robot["initial_joint_positions"]
    source = ("assets/real2sim/logistics_sorting_benchmark/src/"
              "logistics_benchmark/runtime/backends/isaac_initial_state.py")
    if (receipt.get("status") != "authored" or receipt.get("phase") != "before_first_physics_step"
            or receipt.get("state_setters_during_execution") is not False
            or receipt.get("source_robot_manifest_sha256") != digest(robot)
            or receipt.get("initializer_sha256") != spec["task_binding"]["source_files"][source]
            or set(receipt.get("joints", {})) != set(initial) or not initial):
        raise ValueError("native initial joint state receipt differs from frozen source")
    for name, value in initial.items():
        record = receipt["joints"][name]
        path = robot["joint_paths"][name]
        prim = stage.GetPrimAtPath(path)
        degrees = math.degrees(value)
        expected = struct.unpack("f", struct.pack("f", degrees))[0]
        schemas = prim.GetMetadata("apiSchemas") if prim else None
        if (not prim or not prim.IsA(UsdPhysics.RevoluteJoint) or schemas is None
                or "PhysicsJointStateAPI:angular" not in schemas.GetAddedOrExplicitItems()
                or prim.GetAttribute("state:angular:physics:position").Get() != expected
                or prim.GetAttribute("state:angular:physics:velocity").Get() != 0.
                or record.get("prim_path") != path or record.get("position_rad") != value
                or record.get("position_degrees") != degrees
                or record.get("authored_position_degrees") != expected
                or record.get("authored_velocity_degrees_s") != 0.
                or record.get("velocity_degrees_s") != 0. or record.get("native_dtype") != "float32"):
            raise ValueError("native initial joint state USD differs from frozen source: " + name)


def _validate_inventory_mass_readback(stage, spec, receipt):
    """Reopen every real body and independently reproduce the final ledger."""
    import math
    import struct
    from pxr import UsdPhysics
    from .catalog import digest
    from .tote_mass import prepare_mass_provenance

    native = spec["task_binding"]["native_manifest"]
    declared = native["mass_provenance"]
    if declared != prepare_mass_provenance(spec)["task_binding"]["native_manifest"]["mass_provenance"]:
        raise ValueError("frozen mass provenance does not describe its final inventory")
    if (receipt.get("schema") != "fede.eal.tote_authored_mass_readback.v1"
            or receipt.get("source") != "independent_USD_MassAPI_authored_attribute_readback"
            or receipt.get("mass_unit") != "kg" or receipt.get("measured_real") is not False
            or receipt.get("native_tensor_readback") is not False
            or receipt.get("cargo_semantics") != declared["cargo_semantics"]
            or receipt.get("declared_ledger_sha256") != digest(declared)
            or UsdPhysics.GetStageKilogramsPerUnit(stage) != 1.):
        raise ValueError("inventory mass readback provenance differs from frozen source")
    expected_bodies = {}
    for collection in ("bins", "products", "inventory_products"):
        for item in native.get(collection, []):
            path = item["prim_path"]
            prim = stage.GetPrimAtPath(path)
            if (not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                    or UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False):
                raise ValueError("inventory mass rigid body is unavailable: " + item["id"])
            attribute = UsdPhysics.MassAPI(prim).GetMassAttr()
            actual = attribute.Get()
            try:
                expected = struct.unpack("f", struct.pack("f", item["mass_kg"]))[0]
            except (OverflowError, struct.error) as exc:
                raise ValueError("Inventory mass cannot be represented by the native float32 attribute") from exc
            if (not attribute.HasAuthoredValueOpinion() or str(attribute.GetTypeName()) != "float"
                    or actual is None or not math.isfinite(actual) or actual <= 0 or actual != expected):
                raise ValueError("inventory USD body mass differs from frozen source: " + item["id"])
            expected_bodies[item["id"]] = {"prim_path": path, "native_collection": collection,
                "declared_mass_kg": item["mass_kg"], "authored_mass_kg": actual,
                "attribute_type": "float", "native_dtype": "float32"}
    if receipt.get("body_masses") != expected_bodies:
        raise ValueError("inventory mass body readback does not match the reopened USD")
    bins = {}
    for identity, item in declared["bin_mass_ledger"].items():
        cargo = math.fsum(expected_bodies[p]["authored_mass_kg"] for p in item["product_ids"])
        empty = expected_bodies[identity]["authored_mass_kg"]
        bins[identity] = {"empty_mass_kg": empty, "cargo_mass_kg": cargo,
            "gross_mass_kg": math.fsum([empty, cargo]), "product_ids": item["product_ids"][:],
            "initially_spilled_product_ids": item["initially_spilled_product_ids"][:]}
    empty_total = math.fsum(item["empty_mass_kg"] for item in bins.values())
    cargo_total = math.fsum(expected_bodies[p]["authored_mass_kg"] for p in declared["product_mass_ledger"])
    totals = {"bin_count": len(bins), "product_count": len(declared["product_mass_ledger"]),
        "empty_bin_mass_kg": empty_total, "cargo_mass_kg": cargo_total,
        "gross_mass_kg": math.fsum([empty_total, cargo_total])}
    if receipt.get("bin_mass_ledger") != bins or receipt.get("inventory_totals") != totals:
        raise ValueError("inventory mass totals/ownership differ from actual source bodies")
    return totals


def _map_world_to_pixel(transform, geometry):
    """Check the runtime pixel-to-world convention before projecting world bounds."""
    import numpy as np

    matrix = np.asarray(transform, dtype=float)
    resolution = float(geometry["resolution_m"])
    origin = np.asarray(geometry["origin_xy"], dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[2], [0., 0., 1.], rtol=0., atol=1e-10)
            or not np.isfinite(resolution) or resolution <= 0
            or origin.shape != (2,) or not np.isfinite(origin).all()):
        raise ValueError("map requires a finite pixel-to-world affine and metric resolution/origin")
    if not np.allclose(matrix[:2, :2].T @ matrix[:2, :2],
                       np.eye(2) * resolution ** 2, rtol=1e-8, atol=1e-12):
        raise ValueError("map pixel-to-world affine scale differs from resolution_m")
    if not np.allclose(matrix[:2, 2], origin, rtol=0., atol=1e-8):
        raise ValueError("map pixel-to-world affine origin differs from origin_xy")
    return np.linalg.inv(matrix)


def _expected_static_map_geometry(stage, bounds):
    """Independently identify walkable ground and recessed-floor hazards from USD."""
    from pxr import UsdPhysics

    expected_static, ground_bounds = set(), []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if (not prim.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False
                or path.startswith("/World/Robot")):
            continue
        cursor, dynamic_body, ground = prim, False, False
        while cursor and not cursor.IsPseudoRoot():
            ground |= (cursor.GetName().lower() in {"floor", "ground", "groundplane"}
                       or cursor.GetAttribute("eal:structural_role").Get() == "ground")
            if cursor.HasAPI(UsdPhysics.RigidBodyAPI):
                body = UsdPhysics.RigidBodyAPI(cursor)
                dynamic_body |= (body.GetRigidBodyEnabledAttr().Get() is not False
                                 and body.GetKinematicEnabledAttr().Get() is not True)
            cursor = cursor.GetParent()
        if dynamic_body:
            continue
        measured = bounds(prim)
        if ground:
            ground_bounds.append(measured)
            # The pit base is real ground below a cassette, but its full XY
            # opening is a navigation hazard even at/below the zero-height plane.
            if prim.GetName().startswith("Pit") and prim.GetName().endswith("Base"):
                expected_static.add(path)
        elif measured[1][2] > 0:
            expected_static.add(path)
    return expected_static, ground_bounds


def validate_scene(path, root=None):
    """Reopen the composed stage and compare against independently read files."""
    errors = []
    checks = []
    fidelity = {"status": "unknown", "scope": "industrial_visual_structure"}
    fixture_family = {"status": "not_applicable", "errors": []}
    try:
        if isinstance(path, dict):
            manifest = validate_scene_manifest(path)
            if root is None:
                raise ValueError("root required with an in-memory manifest")
            root = Path(root)
        else:
            path = Path(path)
            if path.is_dir():
                path = path / "scene_manifest.json"
            root = Path(root) if root is not None else path.parent
            manifest = validate_scene_manifest(json.loads(path.read_text()))
        if manifest.get("metadata", {}).get("scene_mode") == "static":
            from .static import validate_static_scene

            return validate_static_scene(root / "scene_manifest.json")
        verify_manifest_files(manifest, root)
        spec = validate_scene_spec(json.loads((root / manifest["scene_spec_path"]).read_text()))
        if scene_spec_hash(spec) != manifest["scene_spec_hash"]:
            errors.append("SceneSpec hash mismatch")
        if initialization_spec_hash(spec["initialization"]) != manifest["initialization_spec_hash"]:
            errors.append("initialization identity mismatch")
        if spec["role_bindings"] != manifest["bindings"]:
            errors.append("role bindings differ from SceneSpec")
        checks.extend(
            [
                "content_closure_hashes",
                "scene_spec_identity",
                "initialization_identity",
                "role_bindings",
            ]
        )
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(str(root / manifest["root_usd"]))
        if not stage:
            raise ValueError("root USD cannot compose")
        if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
            errors.append("USD units differ from contract")
        if "native_initial_joint_state" in manifest["sidecars"]:
            _validate_declared_initial_joint_state(stage, spec, json.loads(
                (root / manifest["sidecars"]["native_initial_joint_state"]).read_text()))
            checks.append("frozen_source_initial_joint_state_native_float32_readback")
        if "inventory_mass_readback" in manifest["sidecars"]:
            _validate_inventory_mass_readback(stage, spec, json.loads(
                (root / manifest["sidecars"]["inventory_mass_readback"]).read_text()))
            checks.append("sampled_inventory_mass_native_float32_USD_readback")
        cache = UsdGeom.XformCache()
        bbox = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            ["default", "render", "proxy", "guide"],
            useExtentsHint=False,
            ignoreVisibility=True,
        )

        def close(a, b, tolerance=2e-5):
            if len(a) != len(b):
                return False
            return all(
                close(x, y, tolerance)
                if isinstance(x, (list, tuple))
                else abs(float(x) - float(y)) <= tolerance
                for x, y in zip(a, b)
            )

        def bounds(prim):
            box = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            return [list(box.GetMin()), list(box.GetMax())]

        records = {e["entity_id"]: e for e in manifest["entities"]}
        for e in spec["entities"]:
            identity = e["entity_id"]
            record = records.get(identity)
            if not record:
                errors.append(f"missing measured entity {identity}")
                continue
            prim = stage.GetPrimAtPath(e["prim_path"])
            if not prim or not prim.IsActive():
                errors.append(f"inactive/missing entity {identity}")
                continue
            matrix = cache.GetLocalToWorldTransform(prim)
            q = matrix.ExtractRotationQuat()
            orientation = [*q.GetImaginary(), q.GetReal()]
            if not close(record["position"], list(matrix.ExtractTranslation())):
                errors.append(f"USD position mismatch {identity}")
            if not (
                close(record["orientation"], orientation)
                or close(record["orientation"], [-v for v in orientation])
            ):
                errors.append(f"USD orientation mismatch {identity}")
            if not close(record["bounds"], bounds(prim)):
                errors.append(f"USD bounds mismatch {identity}")
            actual = {
                str(p.GetPath())
                for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                if p.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
            }
            declared = {p["prim_path"] for p in record["collision"]}
            if actual != declared:
                errors.append(f"collision registry mismatch {identity}")
            if e["physics"]["dynamic"] and not actual:
                errors.append(f"dynamic entity has no collider {identity}")
            for collider in record["collision"]:
                if not close(
                    collider["bounds"], bounds(stage.GetPrimAtPath(collider["prim_path"]))
                ):
                    errors.append(f"collider bounds mismatch {collider['prim_path']}")
            if e["physics"]["dynamic"] and not close(e["position"], record["position"]):
                errors.append(f"sampled dynamic pose mismatch {identity}")
        for path in spec["task_binding"]["disabled_prims"]:
            prim = stage.GetPrimAtPath(path)
            if prim and prim.IsActive():
                errors.append(f"disabled object remains active {path}")
        checks.extend(
            [
                "active_entities",
                "measured_SE3",
                "actual_collision_geometry",
                "disabled_entities_absent",
            ]
        )
        native = json.loads((root / manifest["sidecars"]["native_manifest"]).read_text())
        if manifest["task"]["id"] == "tote_exchange":
            from fede.eal.tasks.tote_exchange import validate_scene_binding

            result = validate_scene_binding(native)
            if not result["valid"]:
                errors.extend("task binding: " + e for e in result["errors"])
            for item in native["bins"] + native["products"] + native.get("inventory_products", []):
                r = records[item["id"]]
                if not close(item["position_xyz"], r["position"]):
                    errors.append(f"native pose mismatch {item['id']}")
            targets = native["task_spec"]["goal"].get("targets", [])
            slot_regions = ([native["regions"][target["slot_id"]] for target in targets]
                            if targets else [native["regions"]["target_slot"]])
            slot_ids = {region["id"] for region in slot_regions}
            for item in native["bins"] + slot_regions:
                label = stage.GetPrimAtPath(
                    item["prim_path"]
                    + ("/LocationLabel" if item["id"] in slot_ids else "/ToteCode")
                )
                if not label or label.GetAttribute("eal:barcode").Get() != item["code"]:
                    errors.append(f"barcode mismatch {item['id']}")
            if targets:
                alias = stage.GetPrimAtPath(native["regions"]["target_slot"]["prim_path"] + "/LocationLabel")
                if alias:
                    if UsdGeom.Imageable(alias).ComputeVisibility() != UsdGeom.Tokens.invisible:
                        errors.append("full-shelf legacy slot label remains visible")
                    if any(child.HasAPI(UsdPhysics.CollisionAPI)
                           and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get()
                           for child in Usd.PrimRange(alias)):
                        errors.append("full-shelf legacy slot label remains collidable")
        else:
            from .sorting_packing import validate_usd_packing

            packing = validate_usd_packing(stage, spec)
            if packing["status"] != "passed":
                errors.extend("packing: " + e for e in packing["errors"])
                if not packing["errors"]:
                    errors.append("packing: support evidence is not passed")
            else:
                checks.append("measured_collision_packing_and_support")
            task = json.loads((root / "task_scene.json").read_text())
            if task["logistics_cycle"] != native["logistics_cycle"]:
                errors.append("task/native device binding mismatch")
            if set(native["objects"]) != set(spec["role_bindings"]["task_parcels"]):
                errors.append("parcel registry mismatch")
            for identity, obj in native["objects"].items():
                if not close(obj["initial_position"], records[identity]["position"]):
                    errors.append(f"native parcel pose mismatch {identity}")
            conveyor = native["logistics_cycle"]["conveyor"]
            if not conveyor.get("frame") or not conveyor.get("local_bounds"):
                errors.append("missing local conveyor frame")
            scan = native["logistics_cycle"]["camera"]
            cam = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(scan["prim_path"]))
            if not close(scan["position"], list(cam.ExtractTranslation())):
                errors.append("scanner camera binding mismatch")
        camera_manifest = json.loads((root / "camera_calibration.json").read_text())
        for path, calibration in camera_manifest.items():
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.Camera):
                errors.append(f"camera missing {path}")
                continue
            camera = UsdGeom.Camera(prim)
            if not close(
                calibration["position"],
                list(cache.GetLocalToWorldTransform(prim).ExtractTranslation()),
            ):
                errors.append(f"camera extrinsic mismatch {path}")
            for name, actual in (
                ("focal_length_mm", camera.GetFocalLengthAttr().Get()),
                ("horizontal_aperture_mm", camera.GetHorizontalApertureAttr().Get()),
                ("vertical_aperture_mm", camera.GetVerticalApertureAttr().Get()),
            ):
                if abs(calibration[name] - actual) > 1e-6:
                    errors.append(f"camera intrinsic mismatch {path}/{name}")
        import numpy as np

        map_geometry = json.loads((root / "map_geometry.json").read_text())
        # Independently enumerate every live non-ground static collider. Merely
        # checking listed map rows would miss an omitted pallet or background rack.
        expected_static, ground_bounds = _expected_static_map_geometry(stage, bounds)
        if ground_bounds:
            measured_ground = np.asarray(ground_bounds)
            expected_bounds = [measured_ground[:, 0, :2].min(axis=0).tolist(),
                               measured_ground[:, 1, :2].max(axis=0).tolist()]
            if not close(map_geometry["bounds_xy"], expected_bounds):
                errors.append("map navigable bounds differ from actual ground geometry")
        declared_static = {item["prim_path"] for item in map_geometry["collision"]}
        if expected_static != declared_static:
            errors.append(
                "static collision map omits/adds actual USD colliders: "
                + str(sorted(expected_static ^ declared_static))
            )
        if spec["task"]["id"] == "tote_exchange":
            navigation = json.loads((root / "navigation.json").read_text())
            nav_paths = [
                path
                for item in navigation.get("obstacles", [])
                for path in item.get("collision_prim_paths", [])
            ]
            if set(nav_paths) != expected_static or len(nav_paths) != len(set(nav_paths)):
                errors.append(
                    "navigation obstacles do not cover each actual static collider exactly once"
                )
            if navigation.get("permission") != "validator_private" or not close(
                navigation.get("bounds_xy", []), map_geometry["bounds_xy"]
            ):
                errors.append("navigation permission/bounds differ from measured map")
            for obstacle in navigation.get("obstacles", []):
                center, size = (
                    np.asarray(obstacle["center_xyz"]),
                    np.asarray(obstacle["dimensions_xyz"]),
                )
                if obstacle.get("yaw_degrees") != 0.0 or np.any(size <= 0):
                    errors.append("navigation envelope has invalid dimensions/orientation")
                for path in obstacle.get("collision_prim_paths", []):
                    actual = np.asarray(bounds(stage.GetPrimAtPath(path)))
                    if np.any(actual[0] < center - size / 2 - 1e-6) or np.any(
                        actual[1] > center + size / 2 + 1e-6
                    ):
                        errors.append("navigation obstacle underestimates collider " + path)
            if navigation.get("loaded_swept_footprint", {}).get("status") != "unknown":
                errors.append("static navigation must not claim measured loaded sweep")
        with np.load(root / "map.npz") as data:
            occupancy = data["occupancy"]
            transform = data["T_map_px"]
            if list(occupancy.shape) != map_geometry["shape"] or not np.allclose(
                transform, map_geometry["T_map_px"]
            ):
                errors.append("map affine or shape mismatch")
            world_to_pixel = _map_world_to_pixel(transform, map_geometry)
            for collider in map_geometry["collision"]:
                prim = stage.GetPrimAtPath(collider["prim_path"])
                if not prim or not prim.IsActive():
                    errors.append("map contains inactive collider " + collider["prim_path"])
                    continue
                if not close(collider["bounds"], bounds(prim)):
                    errors.append("map collider mismatch " + collider["prim_path"])
                box = collider["bounds"]
                points = np.array([[x, y, 1.0]
                                   for x in (box[0][0], box[1][0])
                                   for y in (box[0][1], box[1][1])]) @ world_to_pixel.T
                lo = np.floor(points[:, :2].min(axis=0)).astype(int)
                hi = np.ceil(points[:, :2].max(axis=0)).astype(int)
                if min(lo) < 0 or hi[0] >= occupancy.shape[1] or hi[1] >= occupancy.shape[0]:
                    errors.append("map excludes static collider " + collider["prim_path"])
                elif not occupancy[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1].all():
                    errors.append("map occupancy omits collider " + collider["prim_path"])
        checks.extend(
            ["native_task_bindings", "barcode_identity", "camera_calibration", "collision_map"]
        )
        from .fixture_skus import validate_dispatch_geometry

        fixture_family = validate_dispatch_geometry(stage, spec, manifest, root)
        errors.extend("fixture family: " + reason for reason in fixture_family["errors"])
        if fixture_family["status"] == "passed":
            checks.append("natural_fixture_family_support_label_camera_and_closure")
        from .fidelity import audit_scene, sealed_fidelity_report

        fidelity = audit_scene(root / "scene_manifest.json")
        sealed = manifest.get("sidecars", {}).get("fidelity")
        if not sealed or json.loads((root / sealed).read_text()) != sealed_fidelity_report(
            fidelity
        ):
            errors.append("frozen fidelity audit differs from independent USD audit")
        if fidelity["status"] != "passed":
            errors.extend(
                "fidelity: " + reason
                for reason in fidelity.get("errors", []) + fidelity.get("unknowns", [])
            )
        checks.append("industrial_visual_structure_and_frozen_audit")
    except Exception as exc:  # noqa: BLE001 -- corrupted evidence produces a failed validation receipt
        errors.append(f"{type(exc).__name__}: {exc}")
    valid = not errors
    return {
        "schema": "fede.eal.scene_static_validation.v1",
        "valid": valid,
        "fidelity": fidelity,
        "fixture_family": fixture_family,
        "errors": errors,
        "scope": "V0_and_static_geometry_consistency_only",
        "levels": {
            "V0": _level("passed" if valid else "failed", checks, errors),
            "V1": _level(
                "unknown" if valid else "failed",
                ["static_USD_consistency"],
                [
                    "loaded route, reachability and observation positions require task-specific native qualification"
                ]
                if valid
                else errors,
            ),
        },
    }
