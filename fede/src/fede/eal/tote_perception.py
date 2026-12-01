"""Actor-only RGB-D localization of floor-supported parcel candidates.

This is a disclosed color/depth reference detector, not semantic ground truth.
It consumes head RGB-D pixels, joint encoders, base odometry and fixed camera
calibration. It never reads simulator cargo poses, identities or world facts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .adapters.base import canonical_hash


@dataclass(frozen=True)
class GroundParcelConfig:
    floor_z_m: float = 0.
    # Ideal calibrated RGB-D can separate a 12mm envelope from the floor.
    # This is an actor-side segmentation setting, not an evaluator tolerance.
    min_surface_height_m: float = .004
    max_surface_height_m: float = .25
    max_distance_from_base_m: float = 2.
    xy_cell_m: float = .012
    min_points: int = 35
    min_horizontal_extent_m: float = .035
    max_horizontal_extent_m: float = .55


def actor_camera_pose(actor, kinematics):
    """Compute optical pose from source head FK and disclosed base odometry."""
    calibration = actor["camera_calibration"]
    if (calibration.get("schema") != "fede.eal.head_rgbd_calibration.v1"
            or calibration.get("depth_model") != "distance_to_image_plane"
            or calibration.get("optical_axes") != "+X_right,+Y_down,+Z_forward"):
        raise ValueError("Unsupported head RGB-D calibration")
    names, positions = actor["joint_names"], actor["joint_positions"]
    if len(names) != len(positions) or len(names) != len(set(names)):
        raise ValueError("Joint encoder dimensions or identities are invalid")
    base = np.eye(4)
    odometry = actor["odometry"]
    base[:3, :3] = Rotation.from_quat(odometry["quaternion_xyzw"]).as_matrix()
    base[:3, 3] = odometry["position_xyz"]
    mount = np.asarray(calibration["head_to_optical_matrix"], dtype=float)
    if mount.shape != (4, 4) or not np.isfinite(mount).all() or not np.allclose(mount[3], [0, 0, 0, 1]):
        raise ValueError("Invalid fixed head-to-optical extrinsic")
    head = kinematics.frames(dict(zip(names, positions)), base=base)[calibration["head_link_name"]]
    optical = np.asarray(head) @ mount
    if not np.isfinite(optical).all():
        raise ValueError("Camera FK/odometry is non-finite")
    return optical, base[:3, 3]


def _packaging_color(rgb):
    value = rgb.astype(float)
    red, green, blue = value[..., 0], value[..., 1], value[..., 2]
    brown = (red > 70) & (green > 35) & (red > 1.10 * green) & (green > 1.08 * blue) & ((red - blue) > 30)
    light = (value.min(axis=-1) > 125) & ((value.max(axis=-1) - value.min(axis=-1)) < 45)
    return brown | light


def detect_ground_parcels(actor, kinematics, *, config=None):
    """Return measured candidates with pixel/point evidence, never entity IDs.

    Dimensions/yaw describe visible support; upright height and centre-Z assume
    the package rests on the known floor plane. Occluded surfaces are not
    invented. A missing or unusable modality is distinguished from no detection.
    """
    config = config or GroundParcelConfig()
    result = {"schema": "fede.eal.ground_parcel_perception.v1", "status": "sensor_unavailable",
        "method": "packaging_rgb_mask_native_depth_xy_voxel_components",
        "pose_source": "source_head_fk_and_actor_odometry", "detections": [],
        "ground_plane_z_m": config.floor_z_m,
        "candidate_surface_height_interval_m": [config.min_surface_height_m, config.max_surface_height_m],
        "limitation": "Color heuristic; visible extents can underestimate occluded parcels; upright floor support is an inference."}
    required = {"ego_rgb", "ego_depth_m", "camera_calibration", "joint_names", "joint_positions", "odometry"}
    missing = sorted(key for key in required if actor.get(key) is None)
    if missing:
        return {**result, "reason": "missing_actor_modalities", "missing": missing}
    rgb, depth = np.asarray(actor["ego_rgb"]), np.asarray(actor["ego_depth_m"], dtype=float)
    calibration = actor["camera_calibration"]
    shape = (calibration["height"], calibration["width"])
    if rgb.shape != (*shape, 3) or depth.shape != shape or rgb.dtype != np.uint8:
        raise ValueError("RGB-D arrays must match calibrated H/W and RGB uint8")
    intrinsics = calibration["intrinsics"]
    fx, fy, cx, cy = [float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")]
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("Invalid pinhole intrinsics")
    optical, base_position = actor_camera_pose(actor, kinematics)
    valid_depth = np.isfinite(depth) & (depth > .05) & (depth < 8.)
    result["valid_depth_pixels"] = int(valid_depth.sum())
    result["source_image_ref"] = actor.get("ego_image", {}).get("ref")
    result["source_depth_ref"] = actor.get("ego_depth", {}).get("ref")
    result["calibration_sha256"] = canonical_hash(calibration)
    if not valid_depth.any():
        return {**result, "reason": "no_valid_depth_pixels"}
    mask = valid_depth & _packaging_color(rgb)
    vertical, horizontal = np.nonzero(mask)
    distance = depth[vertical, horizontal]
    camera_points = np.column_stack(((horizontal + .5 - cx) * distance / fx,
        (vertical + .5 - cy) * distance / fy, distance))
    points = camera_points @ optical[:3, :3].T + optical[:3, 3]
    height = points[:, 2] - config.floor_z_m
    keep = ((height >= config.min_surface_height_m) & (height < config.max_surface_height_m)
        & (np.linalg.norm(points[:, :2] - base_position[:2], axis=1) < config.max_distance_from_base_m))
    points, vertical, horizontal, distance = points[keep], vertical[keep], horizontal[keep], distance[keep]
    result.update(status="ok", projected_candidate_points=len(points))
    if len(points) < config.min_points:
        return result
    cell = config.xy_cell_m
    origin = np.floor(points[:, :2].min(axis=0) / cell) * cell
    grid = np.floor((points[:, :2] - origin) / cell).astype(int) + 2
    occupancy = np.zeros(tuple(grid.max(axis=0) + 3), dtype=bool)
    occupancy[grid[:, 0], grid[:, 1]] = True
    connected = ndimage.binary_dilation(occupancy, structure=np.ones((3, 3)))
    labels, _ = ndimage.label(connected, structure=np.ones((3, 3)))
    point_labels = labels[grid[:, 0], grid[:, 1]]
    detections = []
    for label in sorted(set(point_labels)):
        chosen = point_labels == label
        cloud = points[chosen]
        if len(cloud) < config.min_points:
            continue
        xy = cloud[:, :2]
        eigenvalues, vectors = np.linalg.eigh(np.cov(xy.T))
        axis = vectors[:, -1]
        if axis[0] < 0:
            axis = -axis
        across = np.array([-axis[1], axis[0]])
        basis = np.column_stack((axis, across))
        projected = xy @ basis
        minimum, maximum = np.quantile(projected, [.01, .99], axis=0)
        spans = maximum - minimum + cell
        if min(spans) < config.min_horizontal_extent_m or max(spans) > config.max_horizontal_extent_m:
            continue
        centre_xy = ((minimum + maximum) / 2) @ basis.T
        top = float(np.quantile(cloud[:, 2], .98))
        package_height = top - config.floor_z_m
        indices = np.flatnonzero(chosen)
        evidence_indices = indices[np.linspace(0, len(indices) - 1, min(24, len(indices)), dtype=int)]
        detections.append({"candidate_id": f"ground_parcel_candidate_{len(detections):03d}",
            "center_xyz": [*map(float, centre_xy), config.floor_z_m + package_height / 2],
            "extents_xyz": [*map(float, spans), package_height],
            "yaw_rad": float(np.arctan2(axis[1], axis[0])),
            "yaw_anisotropy": float((eigenvalues[-1] - eigenvalues[0]) / max(eigenvalues[-1], 1e-12)),
            "point_count": len(cloud), "pixel_count": len(indices),
            "pixel_bbox_uvxy": [int(horizontal[chosen].min()), int(vertical[chosen].min()),
                int(horizontal[chosen].max()) + 1, int(vertical[chosen].max()) + 1],
            "evidence_uv_depth": [[int(horizontal[i]), int(vertical[i]), float(distance[i])] for i in evidence_indices],
            "geometry_model": "visible_xy_span_and_inferred_upright_floor_supported_height",
            "source_image_ref": result["source_image_ref"], "source_depth_ref": result["source_depth_ref"]})
    result["detections"] = sorted(detections, key=lambda row: tuple(row["center_xyz"]))
    return result
