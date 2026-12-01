"""Shared native elevation station, preserving the original shelf heights."""
from __future__ import annotations

import copy
import math
import random

from .catalog import entity
from .clutter import _footprint, sample_clutter
from .tote import transform_point


def resample_reserved_clutter(spec, *, phase):
    """Replay the recorded distractor seed against added physical reservations."""
    spec["entities"] = [e for e in spec["entities"] if not e["geometry"].get("simready_clutter")]
    spec["role_bindings"]["distractors"] = [e["entity_id"] for e in spec["entities"]
                                               if e["task_role"] == "distractor"]
    class Streams:
        def __init__(self):
            self.value = random.Random(spec["streams"]["distractors"]["seed"])
        def rng(self, name):
            if name != "distractors":
                raise ValueError("reserved clutter owns only the recorded distractor stream")
            return self.value
    sample_clutter(spec, Streams())
    spec["task_binding"]["clutter"]["reservation_phase"] = phase


def prepare_elevation_spec(spec):
    """Add a joint-driven 1 m lift in front of the unchanged eight-slot rack."""
    spec = copy.deepcopy(spec)
    if spec["task"]["id"] != "tote_exchange":
        raise ValueError("shelf elevation station requires a tote scene")
    binding = spec["task_binding"]
    if binding.get("elevation_station"):
        return spec
    station = binding["station_transforms"]["shelf"]
    center = transform_point([-1., .48, .02], station)
    center[2] = .02  # The lift is floor mounted; shelf shims do not elevate its base.
    config = {"station_id": "shelf_lift", "root_prim_path": "/World/Task/Elevation/shelf_lift",
        "deck_prim_path": "/World/Task/Elevation/shelf_lift/deck",
        "joint_prim_path": "/World/Task/Elevation/shelf_lift/lift_joint",
        "center_xyz": center, "dimensions_xyz": [4., 1.8, .04], "yaw_rad": station["yaw"],
        "lower_m": 0., "upper_m": 1.0, "max_speed_m_s": .04, "mass_kg": 300.,
        "max_force_n": 50000., "dock_margin_m": .45,
        "native_actuator_evidence_required": True,
        "elastic_surface": {"stiffness_n_m": 200000., "damping_n_s_m": 4000.,
                            "modeled_thickness_m": .02, "native_qualified": False},
        "wheel_guides": {"enabled": True, "open_x_abs_m": 1.94, "dock_y_local_m": .34,
                         "dock_corridor_y_m": [0., .41], "dock_yaw_tolerance_rad": .05,
                         "longitudinal_offsets_m": [-.39, .11], "pad_dimensions_xyz": [.05, .48, .16],
                         "closed_center_offset_m": .24, "mass_kg": 8., "max_force_n": 200.,
                         "max_target_rate_m_s": .03, "stiffness_n_m": 20000., "damping_n_s_m": 1000.,
                         "static_friction": .05, "dynamic_friction": .05,
                         "friction_combine": "min", "native_qualified": False},
        "native_manipulation_verified": False}
    binding["elevation_station"] = copy.deepcopy(config)
    native = binding["native_manifest"]
    # The installed reserve pallet can overlap the rotated platform's front
    # corner. Move that complete station rigidly before either short or long
    # inventory is frozen; keep all shelf, robot and cargo heights unchanged.
    reserve_shift = [0., -.95, 0.]
    reserve_station = binding["station_transforms"]["reserve"]
    for axis in range(2):
        reserve_station["translation"][axis] += reserve_shift[axis]
    for fixture in native["fixtures"]:
        if fixture["id"] == "ReservePallet":
            fixture["position_xyz"] = [a + b for a, b in zip(fixture["position_xyz"], reserve_shift)]
    reserve_ids = set(native["task_spec"]["goal"]["spare_bin_ids"])
    moved_entities = {"ReservePallet", *reserve_ids}
    for tote in native["bins"]:
        if tote["id"] in reserve_ids:
            tote["position_xyz"] = [a + b for a, b in zip(tote["position_xyz"], reserve_shift)]
    for record in spec["entities"]:
        if record["entity_id"] in moved_entities:
            record["position"] = [a + b for a, b in zip(record["position"], reserve_shift)]
    region = native["regions"]["spare_stack"]
    for key in ("center_xyz", "physical_support_center_xyz"):
        if key in region:
            region[key] = [a + b for a, b in zip(region[key], reserve_shift)]
    native["task_spec"]["regions"] = copy.deepcopy(native["regions"])
    binding["elevation_station"]["reserve_station_rigid_translation_xyz"] = reserve_shift
    # Natural packing SKUs can also extend into the deck's right edge. Move
    # the complete dispatch station, preserving its own rigid geometry/height.
    dispatch_shift = [.65, 0., 0.]
    binding["station_transforms"]["destination"]["translation"][0] += dispatch_shift[0]
    for fixture in native["fixtures"]:
        if fixture["id"] == "DispatchTable":
            fixture["position_xyz"] = [a + b for a, b in zip(fixture["position_xyz"], dispatch_shift)]
    for record in spec["entities"]:
        if record["entity_id"] in {"DispatchTable", "old_tote_destination"}:
            record["position"] = [a + b for a, b in zip(record["position"], dispatch_shift)]
    destination = native["regions"]["old_tote_destination"]
    for key in ("center_xyz", "physical_support_center_xyz", "label_surface_world_xy_m", "label_surface_world_xyz"):
        if key in destination:
            destination[key] = [a + dispatch_shift[i] for i, a in enumerate(destination[key])]
    native["task_spec"]["regions"] = copy.deepcopy(native["regions"])
    binding["elevation_station"]["dispatch_station_rigid_translation_xyz"] = dispatch_shift
    native["elevation_stations"] = {"shelf_lift": copy.deepcopy(config)}
    native["task_spec"]["required_elevation_home"] = True
    native["task_spec"]["required_elevation_guides_open"] = True
    spec["entities"].append(entity("shelf_lift_deck", "fixture", config["deck_prim_path"], center,
        [0., 0., math.sin(config["yaw_rad"] / 2), math.cos(config["yaw_rad"] / 2)],
        binding["source"]["stage_sha256"], dynamic=True, mass=config["mass_kg"],
        geometry={"half_extents": [2., .9, .02], "mechanical_elevation_station": True}))
    # Include both platform sweep and low approach ramp, with navigation room.
    binding.setdefault("additional_clutter_reservations", []).append(
        _footprint([center[0], center[1], center[2]], [4.7, 2.9, .1], config["yaw_rad"]))
    resample_reserved_clutter(spec, phase="shelf_elevation_native_v1")
    report = elevation_sweep_report(spec)
    if not report["valid"]:
        raise ValueError("physical elevation sweep intersects fixtures: " + str(report["collisions"]))
    binding["elevation_station_sweep"] = report
    return spec


def _rectangle(position, dimensions, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(position[0] + c * x - s * y, position[1] + s * x + c * y)
            for x, y in ((-dimensions[0]/2, -dimensions[1]/2), (dimensions[0]/2, -dimensions[1]/2),
                         (dimensions[0]/2, dimensions[1]/2), (-dimensions[0]/2, dimensions[1]/2))]


def _overlap_rectangles(first, second, clearance=.015):
    for polygon in (first, second):
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            axis = (-dy / length, dx / length)
            one = [p[0] * axis[0] + p[1] * axis[1] for p in first]
            two = [p[0] * axis[0] + p[1] * axis[1] for p in second]
            if min(two) >= max(one) + clearance or min(one) >= max(two) + clearance:
                return False
    return True


def elevation_sweep_report(spec):
    """Conservative OBB sweep against every physical fixture, not only clutter.

    Ground is intentionally excluded: the deck and ramp meet the floor. Native
    qualification still checks actual collision pairs and a loaded round trip.
    """
    config = spec["task_binding"]["elevation_station"]
    center, size, yaw = config["center_xyz"], config["dimensions_xyz"], config["yaw_rad"]
    deck = _rectangle(center, size, yaw)
    length = config.get("ramp_length_m", .4)
    distance = size[1] / 2 + length / 2 + config.get("ramp_gap_m", .02)
    ramp_center = [center[0] + math.sin(yaw) * distance, center[1] - math.cos(yaw) * distance, 0.]
    ramp = _rectangle(ramp_center, [size[0], length, .04], yaw)
    volumes = [("deck_sweep", deck, center[2] - size[2]/2, center[2] + size[2]/2 + config["upper_m"]),
               ("entry_ramp", ramp, 0., center[2] + size[2]/2)]
    if config.get("wheel_guides", {}).get("enabled") is True:
        from ..elevation_guides import guide_config, guide_layout
        guides = guide_config(config)
        for row in guide_layout(config):
            local = row["open_local_xyz"]
            position = [center[0] - math.sin(yaw) * local[1], center[1] + math.cos(yaw) * local[1], center[2] + local[2]]
            footprint = _rectangle(position, [size[0], guides["pad_dimensions_xyz"][1], 0.], yaw)
            half_z = guides["pad_dimensions_xyz"][2] / 2
            volumes.append(("guide_sweep_" + row["name"], footprint,
                            position[2] - half_z, position[2] + half_z + config["upper_m"]))
    collisions = []
    fixtures = list(spec["task_binding"]["native_manifest"]["fixtures"])
    clutter = [e for e in spec["entities"] if e["geometry"].get("simready_clutter")]
    fixtures.extend({"id": e["entity_id"], "position_xyz": [*e["position"][:2], e["geometry"]["dimensions_m"][2]/2],
                     "dimensions_xyz": e["geometry"]["dimensions_m"],
                     "yaw_degrees": math.degrees(e["geometry"]["yaw_rad"])} for e in clutter)
    for fixture in fixtures:
        if "dimensions_xyz" not in fixture:
            continue
        position, dims = fixture["position_xyz"], fixture["dimensions_xyz"]
        box = _rectangle(position, dims, math.radians(fixture.get("yaw_degrees", 0.)))
        low, high = position[2] - dims[2]/2, position[2] + dims[2]/2
        for name, polygon, zmin, zmax in volumes:
            if high > zmin + .002 and low < zmax - .002 and _overlap_rectangles(polygon, box):
                collisions.append({"fixture_id": fixture["id"], "mechanism_volume": name})
    return {"schema": "fede.eal.elevation_sweep.v1", "valid": not collisions,
            "scope": "authored_oriented_fixture_envelopes_and_full_mechanism_sweep",
            "checked_fixture_count": len(fixtures), "clearance_m": .015,
            "checked_clutter_count": len(clutter),
            "collisions": collisions, "native_loaded_motion_verified": False}


def compile_elevation_station(stage, spec):
    config = spec["task_binding"].get("elevation_station")
    if config:
        from ..elevation_station import author_station
        author_station(stage, config)
