"""CPU source-mesh convex-hull checks for TIAGo fingers and tote apertures.

This is a geometric diagnostic. It never changes assets or certifies native
contact stability. Collision shapes match the imported convexHull policy.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def transform(element):
    pose = np.eye(4)
    quaternion = np.fromstring(element.get("quat", "1 0 0 0"), sep=" ")
    pose[:3, :3] = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
    pose[:3, 3] = np.fromstring(element.get("pos", "0 0 0"), sep=" ")
    return pose


class SourceHandGeometry:
    def __init__(self, source):
        self.source = Path(source)
        root = ET.parse(self.source).getroot()
        meshdir = self.source.parent / root.find("compiler").get("meshdir", "")
        meshes = {}
        for entry in root.findall("asset/mesh"):
            name = entry.get("name", Path(entry.get("file")).stem)
            mesh = trimesh.load(meshdir / entry.get("file"), force="mesh")
            scale = np.fromstring(entry.get("scale", "1 1 1"), sep=" ")
            meshes[name] = np.asarray(mesh.vertices) * scale
        self.parts = {}
        for side in ("left", "right"):
            wrist = root.find(f".//body[@name='arm_{side}_7_link']")
            parts = []

            def visit(body, inherited, joint=None, *, wrist=wrist, parts=parts):
                local = np.eye(4) if body is wrist else transform(body)
                frame = inherited @ local
                entry = body.find("joint")
                if body is not wrist and entry is not None:
                    axis = np.fromstring(entry.get("axis", "0 0 1"), sep=" ")
                    joint = (entry.get("name"), frame[:3, :3] @ axis)
                for geom in body.findall("geom"):
                    if geom.get("mesh") not in meshes:
                        continue
                    # The source wrist also contains arm visual meshes. The
                    # palm/fingers below are the imported contact meshes.
                    if "gripper" not in geom.get("mesh"):
                        continue
                    matrix = frame @ transform(geom)
                    points = meshes[geom.get("mesh")] @ matrix[:3, :3].T + matrix[:3, 3]
                    hull = ConvexHull(points)
                    parts.append({"name": body.get("name"), "points": points[hull.vertices],
                        "joint": joint, "mesh": geom.get("mesh")})
                for child in body.findall("body"):
                    visit(child, frame, joint)

            visit(wrist, np.eye(4))
            self.parts[side] = parts

    def points(self, side, opening, wrist_position, wrist_rotation):
        result = {}
        for part in self.parts[side]:
            points = part["points"].copy()
            if part["joint"] is not None:
                name, axis = part["joint"]
                displacement = opening.get(name, 0.) if isinstance(opening, dict) else opening
                points += axis * displacement
            result[part["name"]] = points @ np.asarray(wrist_rotation).T + wrist_position
        return result


def tote_boxes(half_extents):
    """Exact compound-box dimensions from build_tote_exchange_scenes.Builder."""
    w, d, h = np.asarray(half_extents) * 2
    wall = .018
    pieces = [("base", [w - .016, d - .016, .018], [0, 0, -h / 2 + .009])]
    for side in (-1, 1):
        pieces.extend([
            (f"long_{side}", [w - .018, wall, h - .025], [0, side * (d / 2 - wall / 2), .002]),
            (f"end_lower_{side}", [wall, d - .025, h - .103], [side * (w / 2 - wall / 2), 0, -.040]),
            (f"end_top_{side}", [wall, d - .025, .025], [side * (w / 2 - wall / 2), 0, h / 2 - .018]),
        ])
        for edge in (-1, 1):
            pieces.append((f"end_post_{side}_{edge}", [wall, .105, .078],
                [side * (w / 2 - wall / 2), edge * .1325, h / 2 - .069]))
    return [{"name": name, "index": index, "min": np.asarray(center) - np.asarray(size) / 2,
             "max": np.asarray(center) + np.asarray(size) / 2}
            for index, (name, size, center) in enumerate(pieces)]


def convex_box_gap(points, minimum, maximum):
    """Signed separating-axis gap: positive means geometrically disjoint.

    Mesh facet normals, box normals and all edge cross-products are tested.
    A negative result is penetration along the shallowest sampled SAT axis.
    """
    points = np.asarray(points)
    hull = ConvexHull(points)
    triangles = points[hull.simplices]
    edges = np.concatenate((triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 1],
                            triangles[:, 0] - triangles[:, 2]))
    axes = [np.eye(3), hull.equations[:, :3]]
    axes.extend(np.cross(edges, basis) for basis in np.eye(3))
    axes = np.concatenate(axes)
    norms = np.linalg.norm(axes, axis=1)
    axes = axes[norms > 1e-9] / norms[norms > 1e-9, None]
    axes = np.unique(np.round(axes, 9), axis=0)
    center, half = (np.asarray(minimum) + maximum) / 2, (np.asarray(maximum) - minimum) / 2
    projected = points @ axes.T
    box_center, box_half = axes @ center, np.abs(axes) @ half
    gaps = np.maximum(box_center - box_half - projected.max(axis=0),
                      projected.min(axis=0) - box_center - box_half)
    return float(gaps.max())


def check_hand(hand_points, boxes, *, tolerance=1e-5):
    collisions = []
    for part, points in hand_points.items():
        for box in boxes:
            # AABB broad phase avoids building a hull for distant components.
            if np.any(points.max(axis=0) < box["min"]) or np.any(points.min(axis=0) > box["max"]):
                continue
            gap = convex_box_gap(points, box["min"], box["max"])
            if gap < -tolerance:
                collisions.append({"hand_part": part, "box_part": box["name"],
                    "box_index": box["index"], "penetration_sat_m": -gap})
    return collisions
