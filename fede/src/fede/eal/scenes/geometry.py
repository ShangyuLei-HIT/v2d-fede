"""Small dependency-free SE(3) helpers, using metres and xyzw quaternions.

Transforms map column-vector points from a local frame into its parent frame.
USD adapters must explicitly transpose when using USD's row-vector matrices.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence


def _vector(value: Sequence[float], size: int, name: str) -> tuple[float, ...]:
    if len(value) != size:
        raise ValueError(f"{name} requires {size} components")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must be finite")
    return result


def quaternion_xyzw(value: Sequence[float]) -> tuple[float, float, float, float]:
    q = _vector(value, 4, "quaternion")
    norm = math.sqrt(sum(component * component for component in q))
    if abs(norm - 1.0) > 1e-6:
        raise ValueError("quaternion must have unit norm (xyzw)")
    return q  # type: ignore[return-value]


def xyzw_to_wxyz(value: Sequence[float]) -> list[float]:
    x, y, z, w = quaternion_xyzw(value)
    return [w, x, y, z]


def wxyz_to_xyzw(value: Sequence[float]) -> list[float]:
    w, x, y, z = _vector(value, 4, "quaternion wxyz")
    return list(quaternion_xyzw([x, y, z, w]))


def yaw_quaternion(yaw: float) -> list[float]:
    if not math.isfinite(yaw):
        raise ValueError("yaw must be finite")
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def quaternion_multiply(left: Sequence[float], right: Sequence[float]) -> list[float]:
    x1, y1, z1, w1 = quaternion_xyzw(left)
    x2, y2, z2, w2 = quaternion_xyzw(right)
    return [w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2]


def rotate_vector(orientation: Sequence[float], point: Sequence[float]) -> list[float]:
    x, y, z, w = quaternion_xyzw(orientation)
    px, py, pz = _vector(point, 3, "point")
    tx, ty, tz = 2*(y*pz-z*py), 2*(z*px-x*pz), 2*(x*py-y*px)
    return [px+w*tx+y*tz-z*ty, py+w*ty+z*tx-x*tz, pz+w*tz+x*ty-y*tx]


def transform_point(position: Sequence[float], orientation: Sequence[float],
                    point: Sequence[float]) -> list[float]:
    origin = _vector(position, 3, "position")
    return [a+b for a, b in zip(origin, rotate_vector(orientation, point), strict=True)]


def inverse_transform_point(position: Sequence[float], orientation: Sequence[float],
                            point: Sequence[float]) -> list[float]:
    origin, target = _vector(position, 3, "position"), _vector(point, 3, "point")
    x, y, z, w = quaternion_xyzw(orientation)
    return rotate_vector([-x, -y, -z, w], [b-a for a, b in zip(origin, target, strict=True)])


def compose_transform(parent: Mapping, local: Mapping) -> dict[str, list[float]]:
    return {
        "position": transform_point(parent["position"], parent["orientation"], local["position"]),
        "orientation": quaternion_multiply(parent["orientation"], local["orientation"]),
    }


def invert_transform(transform: Mapping) -> dict[str, list[float]]:
    x, y, z, w = quaternion_xyzw(transform["orientation"])
    inverse = [-x, -y, -z, w]
    return {"orientation": inverse,
            "position": rotate_vector(inverse, [-v for v in transform["position"]])}


def box_corners(position: Sequence[float], orientation: Sequence[float],
                size: Sequence[float]) -> list[list[float]]:
    dimensions = _vector(size, 3, "box size")
    if any(component <= 0 for component in dimensions):
        raise ValueError("box dimensions must be positive")
    return [transform_point(position, orientation,
                            [sign*dim/2 for sign, dim in zip(signs, dimensions, strict=True)])
            for signs in itertools.product((-1, 1), repeat=3)]


def contains_points(position: Sequence[float], orientation: Sequence[float],
                    size: Sequence[float], points: Sequence[Sequence[float]],
                    *, tolerance: float = 0.0) -> bool:
    dimensions = _vector(size, 3, "box size")
    if any(dimension <= 0 for dimension in dimensions) or tolerance < 0:
        raise ValueError("box dimensions must be positive and tolerance nonnegative")
    if not points:
        return False
    return all(all(abs(component) <= dimension/2 + tolerance
                   for component, dimension in zip(
                       inverse_transform_point(position, orientation, point), dimensions, strict=True))
               for point in points)


def entirely_beyond_plane(points: Sequence[Sequence[float]], origin: Sequence[float],
                          normal: Sequence[float], *, margin: float = 0.0) -> bool:
    """Use every parcel corner; centre-only crossing is not a complete exit."""
    n, o = _vector(normal, 3, "plane normal"), _vector(origin, 3, "plane origin")
    if abs(sum(v*v for v in n) - 1.0) > 1e-6 or not math.isfinite(margin):
        raise ValueError("plane normal must be unit length and margin finite")
    return bool(points) and all(
        sum((v-base)*axis for v, base, axis in zip(_vector(p, 3, "point"), o, n, strict=True))
        >= margin for p in points)


def resolve_frame(frames: Mapping[str, Mapping], frame_id: str) -> dict[str, list[float]]:
    """Resolve a declared frame tree, rejecting unknown parents and cycles."""
    identity = {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}
    chain, seen = [], set()
    while frame_id != "world":
        if frame_id in seen:
            raise ValueError(f"cyclic frame reference: {frame_id}")
        if frame_id not in frames:
            raise ValueError(f"unknown frame: {frame_id}")
        seen.add(frame_id)
        frame = frames[frame_id]
        chain.append(frame)
        frame_id = frame["parent_frame"]
    result = identity
    for frame in reversed(chain):
        result = compose_transform(result, frame)
    return result
