"""Public-geometry shared scan stations, with exact source head-camera FK.

This is a nominal planning aid. Only native scanner rays can establish a read.
No simulator body, cargo contact, private observation or diagnostic file is used.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .tiago_camera import tiago_head_camera_mount
from .tiago_exchange_policy import normalize_navigation, obstacle_contains


def search_shared_station(profile, kin, navigation, source_xyz, destination_xyz,
        fold_targets, aim_callback):
    """Return a robust nominal three-label station or ``None``.

    ``aim_callback(profile, fold, {dock_xy, yaw}, label_xyz)`` must return the
    two bounded head joint targets. ``fold_targets`` is copied. The 0.62m
    source fold envelope plus 0.015m half grid is retained throughout search.
    Range <=1.97m, facing >=.54 and 0.03rad head-limit margins leave room for
    native pose/aim errors; scanner acceptance thresholds remain unchanged.
    """
    source, destination = np.asarray(source_xyz, dtype=float), np.asarray(destination_xyz, dtype=float)
    if source.shape != (3,) or destination.shape != (3,) or not np.isfinite([source, destination]).all():
        raise ValueError("Scan planning requires finite public source/destination XYZ")
    labels = {"replacement": source + [0., -.202217266, .02],
        "slot": source + [0., -.24, -.2690382386],
        "old_tote": destination + [0., -.202217266, .02]}
    points = np.asarray(list(labels.values()))
    nav = normalize_navigation(navigation)
    bounds = np.asarray(nav["bounds_xy"], dtype=float)
    radius, range_limit, facing_limit = .635, 1.97, .54
    # The optical centre is displaced by both the source head chain and its
    # 13.5cm added mount. A mount-only .135m coarse allowance incorrectly
    # excludes valid stations before exact head FK can evaluate them.
    coarse_range = range_limit + .30
    xmin, xmax = points[:, 0].max() - coarse_range, points[:, 0].min() + coarse_range
    if xmax < xmin:
        return None
    ymin, ymax = points[:, 1].min() - coarse_range, points[:, 1].min() - .4
    candidates = []
    for x in np.arange(xmin, xmax + .03, .06):
        for y in np.arange(ymin, ymax + .03, .06):
            xy = np.array([x, y])
            if np.any(xy < bounds[0] + radius) or np.any(xy > bounds[1] - radius):
                continue
            if any(obstacle_contains(xy, obstacle, radius) for obstacle in nav.get("obstacles", [])):
                continue
            distance = np.linalg.norm(points[:, :2] - xy, axis=1)
            facing = (points[:, 1] - y) / np.maximum(distance, 1e-9)
            if distance.max() > coarse_range or facing.min() < .45:
                continue
            angles = np.arctan2(points[:, 1] - y, points[:, 0] - x)
            span = float(angles.max() - angles.min())
            if span > 2.42:
                continue
            yaw = float((angles.max() + angles.min()) / 2)
            score = min(coarse_range - distance.max(), 2 * (facing.min() - .45), (2.42 - span) / 2)
            candidates.append((float(score), xy, yaw))
    candidates.sort(key=lambda row: row[0], reverse=True)
    mount = tiago_head_camera_mount() @ np.diag([1., -1., -1., 1.])
    best, best_score = None, None
    # Camera translation depends on the individual pan angle. A base-centre
    # ranking can favour stations whose old-label incidence becomes marginal
    # after head FK, so retain the full (small) public-geometry candidate set.
    for _, xy, yaw in candidates:
        for torso in (profile["joints"]["torso_lift_joint"]["control_limits"][0], .2):
            fold = {**copy.deepcopy(fold_targets), "torso_lift_joint": torso}
            base = np.eye(4)
            base[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
            base[:2, 3] = xy
            measurements, margins = {}, []
            for name, point in labels.items():
                aim = aim_callback(profile, fold, {"dock_xy": xy.tolist(), "yaw": yaw}, point)
                if set(aim) != {"head_1_joint", "head_2_joint"}:
                    raise ValueError("Head aim callback must return both head joint targets only")
                head_margin = min(min(float(aim[n]) - profile["joints"][n]["control_limits"][0],
                    profile["joints"][n]["control_limits"][1] - float(aim[n])) for n in aim)
                optical = kin.frames({**fold, **aim}, base)["head_2_link"] @ mount
                delta = point - optical[:3, 3]
                distance = float(np.linalg.norm(delta))
                ray = optical[:3, :3].T @ delta
                angular_error = float(math.atan2(np.linalg.norm(ray[:2]), ray[2]))
                facing = float(delta[1] / distance)
                valid = (distance <= range_limit and distance >= .15 and facing >= facing_limit
                    and angular_error < .01 and head_margin >= .03)
                measurements[name] = {"label_center_xyz": point.tolist(), "head_joints": dict(aim),
                    "eye_xyz": optical[:3, 3].tolist(), "range_m": distance, "facing_cosine": facing,
                    "aim_error_rad": angular_error, "head_limit_margin_rad": head_margin,
                    "nominal_geometric_pass": bool(valid)}
                margins.append(min((range_limit - distance) / .10, (facing - facing_limit) / .10,
                    (head_margin - .03) / .20, (.01 - angular_error) / .01))
            if not all(row["nominal_geometric_pass"] for row in measurements.values()):
                continue
            score = (min(margins), -max(row["range_m"] for row in measurements.values()))
            if best_score is None or score > best_score:
                best_score = score
                best = {"base_xy": xy.tolist(), "base_yaw_rad": yaw, "torso": torso,
                    "footprint_radius_with_half_grid_m": radius, "fold_radius_m": .62,
                    "planning_range_limit_m": range_limit, "planning_facing_minimum": facing_limit,
                    "minimum_normalized_margin": min(margins), "measurements": measurements,
                    "native_first_hit_verified": False,
                    "provenance": "authored_public_geometry_and_source_head_FK_only"}
    return best
