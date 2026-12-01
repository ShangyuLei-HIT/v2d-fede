import math
from types import SimpleNamespace

import numpy as np
import pytest

from logistics_benchmark.judgement.geometry import region_contains_xy, region_footprint_fraction
from logistics_benchmark.runtime.backends.isaac_logistics import IsaacLogisticsCycle, WorkcellFrame
from logistics_benchmark.scripted import _scan_approach, _scan_local_xy, _scan_world_xy


def config(yaw=0., origin=(0., 0., 0.)):
    frame = {"position": list(origin), "quaternion_xyzw": [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]}
    local = WorkcellFrame(frame)
    return {"camera": {"position": (local.vector([0., .2, 1.5]) + origin).tolist(),
            "quaternion_xyzw": frame["quaternion_xyzw"], "scan_frame": frame,
            "local_scan_bounds": [[-.2, 0., .7], [.2, .4, 1.1]]},
        "conveyor": {"frame": frame, "local_bounds": [[-.3, -.1, .67], [.3, 1.1, 1.2]],
            "local_direction": [0., 1., 0.], "local_exit_coordinate": 1.1,
            "support": "belt_platform", "speed_m_s": .18, "max_acceleration_m_s2": .8}}


OBJECTS = {"parcel": {"barcode": {"value": "test", "center_local": [0., 0., .051],
    "normal_local": [0., 0., 1.], "tangent_local": [1., 0., 0.], "size_m": [.06, .04]}}}


def cycle(cfg):
    return IsaacLogisticsCycle(cfg, OBJECTS,
        raycast=lambda o, d, length: {"hit": True, "distance": length - .012, "parcel_id": "parcel"},
        set_surface_velocity=lambda velocity: True, retire_parcel=lambda identity: True)


def parcel(cfg, x=0., y=.2):
    frame = WorkcellFrame(cfg["conveyor"]["frame"])
    position = np.array([x, y, .76])
    corners = np.array([position + [dx, dy, dz] for dx in (-.05, .05)
        for dy in (-.1, .1) for dz in (-.05, .05)])
    quaternion = cfg["conveyor"]["frame"]["quaternion_xyzw"]
    return {"position": (frame.vector(position) + frame.position).tolist(),
        "corners": (corners @ frame.rotation.T + frame.position).tolist(),
        "quaternion_wxyz": [quaternion[3], *quaternion[:3]],
        "linear_velocity": [0., 0., 0.], "angular_velocity": [0., 0., 0.],
        "contacts_valid": True, "hand_contacts": [], "robot_contacts": [],
        "support_contacts": ["belt_platform"]}


def test_rotation_translation_preserve_non_square_belt_and_scan_predicates():
    base = config()
    rotated = config(.73, (4., -2., .1))
    for x, y in [(0., .2), (.28, .2), (0., 1.05), (.45, -.1)]:
        plain, transformed = cycle(base), cycle(rotated)
        a, b = parcel(base, x, y), parcel(rotated, x, y)
        assert plain.placement_ready("parcel", a) == pytest.approx(
            transformed.placement_ready("parcel", b))
        assert plain._in_scan_window(a, np.array(a["position"])) == transformed._in_scan_window(
            b, np.array(b["position"]))


def test_exit_requires_entire_collision_hull_not_center():
    cfg = config(.65, (2., 1., .1))
    native = cycle(cfg)
    item = {"last_support_time": 0., "transport_discontinuous": False, "conveyed_distance_m": .3}
    for y, expected in [(1.15, False), (1.21, True)]:
        obj = parcel(cfg, y=y)
        assert native._legitimate_exit(item, obj["position"], False, .05, obj=obj) is expected
    wide = parcel(cfg, x=.29, y=1.21)
    assert not native._legitimate_exit(item, wide["position"], False, .05, obj=wide)


def test_missing_geometry_and_nonunit_frame_rejected():
    cfg = config()
    del cfg["conveyor"]["local_direction"]
    with pytest.raises(ValueError, match="Local conveyor frame"):
        cycle(cfg)
    with pytest.raises(ValueError, match="unit xyzw"):
        WorkcellFrame({"position": [0., 0., 0.], "quaternion_xyzw": [0., 0., 0., 2.]})


def test_local_frustum_is_rotated_with_camera():
    cfg = config(.9, (4., 2., .1))
    cfg["camera"]["intrinsics"] = {"model": "pinhole", "look": "-z",
        "focal_length_mm": 12., "horizontal_aperture_mm": 21., "vertical_aperture_mm": 12.}
    native = cycle(cfg)
    native.configure_profile({"scanner": {"model": "frustum_v1", "fov_margin_m": .01}})
    frame = WorkcellFrame(cfg["conveyor"]["frame"])
    near = frame.vector([0., .2, .8]) + frame.position
    far = frame.vector([.9, .2, .8]) + frame.position
    assert native._in_frustum([near])
    assert not native._in_frustum([far])


def test_grader_local_footprint_and_reference_stance_transform_together():
    cfg = config(.7, (3., -1., .2))
    frame = WorkcellFrame(cfg["conveyor"]["frame"])
    region = {"frame": cfg["conveyor"]["frame"], "local_bounds": cfg["conveyor"]["local_bounds"]}
    plain = {"bounds": cfg["conveyor"]["local_bounds"]}
    obj = parcel(cfg, x=.28)
    local = parcel(config(), x=.28)
    assert region_contains_xy(obj["position"], region)
    assert region_footprint_fraction(obj["corners"], region) == pytest.approx(
        region_footprint_fraction(local["corners"], plain))
    cell = SimpleNamespace(local_scan_frame=frame,
        scan_bounds=np.array(cfg["camera"]["local_scan_bounds"]),
        settings=SimpleNamespace(motion=SimpleNamespace(stance_reach=.46)))
    stance, yaw = _scan_approach(cell)
    assert yaw == pytest.approx(.7 + math.pi / 2)
    np.testing.assert_allclose(_scan_local_xy(cell, stance), [0., -.46], atol=1e-12)
    np.testing.assert_allclose(_scan_world_xy(cell, _scan_local_xy(cell, obj["position"][:2])),
                               obj["position"][:2])
