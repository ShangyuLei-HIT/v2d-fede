"""Optical projection and first-hit ray evidence from the live PhysX stage."""
import numpy as np


def native_label_read(backend, operation, sample):
    import omni.physx
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation

    if set(operation) != {"transaction_id", "entity_id"}:
        raise ValueError("read_label accepts transaction_id and entity_id only")
    if backend.camera is None:
        raise ValueError("Native geometric scanner requires the robot ego camera")
    identity = operation["entity_id"]
    entities = {x["id"]: x for x in backend.manifest["bins"]}
    entities.update(backend.manifest["regions"])
    if identity not in entities:
        raise ValueError("Unknown task label identity")
    entity = entities[identity]
    expected_code = entity.get("code")
    if not isinstance(expected_code, str) or not expected_code:
        raise ValueError("Task entity has no registered barcode identity")
    root = backend.stage.GetPrimAtPath(entity["prim_path"])
    from pxr import Usd
    labels = [p for p in Usd.PrimRange(root) if p.GetAttribute("eal:barcode")]
    if len(labels) != 1:
        raise ValueError("Entity must have exactly one authored barcode surface")
    label = labels[0]
    barcode_value = label.GetAttribute("eal:barcode").Get()
    if barcode_value != expected_code:
        raise ValueError("Authored barcode identity does not match the registered task entity")
    cache = UsdGeom.XformCache()
    matrix = np.asarray(cache.GetLocalToWorldTransform(label)).T
    if identity in backend.bodies:
        original = np.asarray(cache.GetLocalToWorldTransform(root)).T
        pos, quat = backend.bodies[identity].get_world_pose()
        actual = np.eye(4)
        actual[:3, :3] = Rotation.from_quat([*quat[1:], quat[0]]).as_matrix()
        actual[:3, 3] = pos
        matrix = actual @ np.linalg.inv(original) @ matrix
    points = np.asarray(UsdGeom.Mesh(label).GetPointsAttr().Get(), dtype=float)
    if points.shape != (4, 3):
        raise ValueError("Scanner expects a four-corner label mesh")
    corners = (matrix @ np.c_[points, np.ones(4)].T).T[:, :3]
    normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
    normal /= np.linalg.norm(normal)
    pos, quat = backend.camera_mount.get_world_pose()
    head = np.eye(4)
    head[:3, :3] = Rotation.from_quat([*quat[1:], quat[0]]).as_matrix()
    head[:3, 3] = pos
    camera_world = head @ backend.camera_local
    optical = camera_world[:3, :3] @ np.diag([1., -1., -1.])
    eye = camera_world[:3, 3]
    focal_px = 640 * 18. / 20.955
    camera = {"position": eye.tolist(), "quaternion_xyzw": Rotation.from_matrix(optical).as_quat().tolist(),
        "width": 640, "height": 480, "fx": focal_px, "fy": focal_px, "cx": 320., "cy": 240.}
    queries = omni.physx.get_physx_scene_query_interface()
    hits = []
    for point in [corners.mean(axis=0), *corners]:
        delta = point - eye
        distance = float(np.linalg.norm(delta))
        hit = queries.raycast_closest(tuple(eye), tuple(delta / distance), distance + .02)
        hits.append({"prim_path": str(hit.get("collision", "")) if hit.get("hit") else "",
                     "distance_m": float(hit.get("distance", 0.))})
    result = backend.terminal.read_label(**operation, camera=camera,
        label={"entity_id": identity, "corners_world": corners.tolist(),
               "normal_world": normal.tolist(), "surface_prim_path": str(label.GetPath()),
               "barcode_value": barcode_value},
        first_hits=hits, sim_time=sample["sim_time"],
        observation_ref="observations.jsonl#" + sample["sample_id"])
    # This is an authored-code geometric model; the terminal evidence retains
    # the inspected code and visibility measurements, not a claimed pixel decode.
    return {**result, "barcode_value": barcode_value if result["accepted"] else None}
