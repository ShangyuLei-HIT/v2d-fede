"""Passive force windows derived from already copied native contact reports.

The raw journal remains authoritative. These values are offline world facts;
they do not change a motor, contact material, task predicate, or actor input.
"""
from __future__ import annotations

import math


def _vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError("contact vector must contain three finite native values")
    return value


def _norm(value):
    return math.sqrt(sum(x * x for x in _vector(value)))


def _tiago_stage_hand_mapping(profile, manifest, stage):
    """Read source gripper joint bodies and their actual composed colliders.

    The profile's joint paths identify the joints, not guessed finger paths.
    Their USD body1 relationships and nearest rigid ancestors establish which
    enabled collision shapes belong to each hand. No USD opinion is authored.
    """
    if stage is None:
        raise ValueError("composed_robot_stage_unavailable")
    from pxr import Usd, UsdPhysics
    source_root = profile["root_prim"]
    robot_root = manifest["robot"]["prim_path"]
    if (not isinstance(source_root, str) or not source_root.startswith("/")
            or not isinstance(robot_root, str) or not robot_root.startswith("/")):
        raise ValueError("source_robot_root_unavailable")

    def composed_path(path):
        if not isinstance(path, str) or not path.startswith(source_root + "/"):
            raise ValueError("gripper_joint_outside_source_robot")
        return robot_root + path[len(source_root):]

    links, sides, colliders = {}, {}, {}
    for side in ("left", "right"):
        names = profile["end_effectors"][side]["gripper_joints"]
        group = profile["joint_groups"][side + "_gripper"]
        if (not isinstance(names, list) or not names or len(set(names)) != len(names)
                or set(names) != set(group)):
            raise ValueError("source_gripper_joint_group_unavailable_or_ambiguous")
        for name in names:
            joint_prim = stage.GetPrimAtPath(composed_path(profile["joints"][name]["path"]))
            if not joint_prim or not joint_prim.IsA(UsdPhysics.Joint):
                raise ValueError("source_gripper_joint_unavailable")
            targets = UsdPhysics.Joint(joint_prim).GetBody1Rel().GetTargets()
            if len(targets) != 1 or not str(targets[0]).startswith(robot_root + "/"):
                raise ValueError("source_gripper_body_unavailable_or_ambiguous")
            body = stage.GetPrimAtPath(targets[0])
            if (not body or not body.HasAPI(UsdPhysics.RigidBodyAPI)
                    or UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get() is False):
                raise ValueError("source_gripper_rigid_body_unavailable")
            path, link = str(body.GetPath()), body.GetName()
            if link in links or path in links.values():
                raise ValueError("source_gripper_body_mapping_ambiguous")
            shapes = []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if (not prim.IsActive() or not prim.HasAPI(UsdPhysics.CollisionAPI)
                        or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
                    continue
                owner = prim
                while owner and not owner.IsPseudoRoot() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                    owner = owner.GetParent()
                if owner and owner.GetPath() == body.GetPath():
                    shapes.append(str(prim.GetPath()))
            if not shapes:
                raise ValueError("source_gripper_collision_mapping_unavailable")
            for shape in shapes:
                if shape in colliders:
                    raise ValueError("source_gripper_collision_mapping_ambiguous")
                colliders[shape] = link
            links[link], sides[link] = path, side
    return links, sides, colliders


class NativeHandContactWindow:
    def __init__(self, profile, manifest, *, stage=None):
        native = profile.get("native_robot_manifest") or manifest.get("robot", {})
        self.links, self.sides = {}, {}
        self.colliders, self.mapping_invalid = {}, set()
        self.mapping_source = "source_native_robot_manifest"
        if profile.get("id") == "pal_tiago_dual":
            self.mapping_source = "source_profile_gripper_joints_and_composed_USD_body1_collision_ownership"
            try:
                self.links, self.sides, self.colliders = _tiago_stage_hand_mapping(profile, manifest, stage)
            except (KeyError, TypeError, ValueError) as error:
                self.mapping_invalid.add("TIAGO_hand_mapping_unavailable:" + str(error))
        else:
            for name, path in native.get("link_paths", {}).items():
                side = next((s for s in ("left", "right") if name.startswith(s + "_hand_")
                             or path.rsplit("/", 1)[-1].startswith("gripper_" + s + "_")), None)
                if side is not None and native.get("collision_prims", {}).get(name):
                    link = path.rsplit("/", 1)[-1]
                    self.links[link], self.sides[link] = path, side
        self.actors = {path: link for link, path in self.links.items()}
        self.objects = {item["id"]: item["prim_path"] for field in
                        ("bins", "products", "inventory_products") for item in manifest.get(field, [])}
        self.begin(None)

    def begin(self, physics_tick):
        self.start, self.end = physics_tick, physics_tick
        self.steps, self.seconds, self.unknown_steps = 0, 0., 0
        self.dt_min, self.dt_max = None, None
        self.pairs, self.invalid = {}, set(self.mapping_invalid)

    def observe(self, physics_tick, dt, reports, callback_count):
        if (type(physics_tick) is not int or self.end is None or physics_tick != self.end + 1
                or type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0):
            self.invalid.add("noncontiguous_native_step_or_invalid_dt")
            return
        self.end, self.steps, self.seconds = physics_tick, self.steps + 1, self.seconds + dt
        self.dt_min = dt if self.dt_min is None else min(self.dt_min, dt)
        self.dt_max = dt if self.dt_max is None else max(self.dt_max, dt)
        if type(callback_count) is not int or callback_count <= 0:
            self.unknown_steps += 1
        if not isinstance(reports, list):
            self.invalid.add("copied_contact_reports_unavailable")
            return
        tick_pairs = {}
        for report in reports:
            link, target = None, None
            for index in (0, 1):
                actor, collider = report.get("actor" + str(index)), report.get("collider" + str(index), "")
                matched = self.colliders.get(collider) if self.colliders else self.actors.get(actor)
                if (self.colliders and actor in self.actors
                        and matched != self.actors[actor]):
                    self.invalid.add("native_contact_hand_actor_collider_mapping_mismatch")
                    continue
                if matched is None and not self.colliders and collider.startswith("/World/Robot/"):
                    matched = next((name for name, path in self.links.items()
                                    if collider == path or collider.startswith(path + "/")), None)
                if matched is not None:
                    link = matched
                    other = report.get("collider" + str(1 - index), "")
                    target = next((name for name, path in self.objects.items()
                                   if other == path or other.startswith(path + "/")), None)
                    break
            if link is None or target is None:
                continue
            kind = str(report.get("type", "")).rsplit(".", 1)[-1]
            if kind == "CONTACT_LOST":
                continue  # PhysX may retain stale point buffers on lost events.
            if kind not in {"CONTACT_FOUND", "CONTACT_PERSIST"}:
                self.invalid.add("unknown_native_contact_event")
                continue
            try:
                normal = 0.
                for point in report.get("points", []):
                    impulse, axis = _vector(point["impulse_Ns"]), _vector(point["normal"])
                    length = _norm(axis)
                    if length <= 1e-12:
                        raise ValueError("zero native contact normal")
                    normal += abs(sum(x * y for x, y in zip(impulse, axis))) / length
                friction = sum(_norm(anchor["impulse_Ns"]) for anchor in report.get("friction_anchors", []))
            except (KeyError, TypeError, ValueError):
                self.invalid.add("nonfinite_or_missing_native_contact_vector")
                continue
            values = tick_pairs.setdefault((link, target), [0., 0.])
            values[0], values[1] = values[0] + normal, values[1] + friction
        for key, (normal, friction) in tick_pairs.items():
            values = self.pairs.setdefault(key, [0., 0., 0., 0., 0])
            values[0] += normal
            values[1] += friction
            values[2], values[3] = max(values[2], normal / dt), max(values[3], friction / dt)
            values[4] += 1

    def report(self):
        available = bool(self.links and self.steps and not self.invalid and not self.unknown_steps)
        pairs = []
        for (link, target), (normal, friction, peak_n, peak_f, count) in sorted(self.pairs.items()):
            pairs.append({"robot_link": link, "side": self.sides[link], "object_id": target,
                "normal_impulse_sum_Ns": normal, "friction_impulse_magnitude_sum_Ns": friction,
                "normal_mean_n": normal / self.seconds if available else None,
                "friction_mean_n": friction / self.seconds if available else None,
                "normal_peak_step_n": peak_n, "friction_peak_step_n": peak_f, "contact_steps": count})
        return {"schema": "fede.eal.native_hand_contact_window.v1", "available": available,
            "source": "already_copied_PhysX_contact_report_journal_rows", "channel": "world_fact_only",
            "physics_tick_start": self.start, "physics_tick_end": self.end,
            "native_steps": self.steps, "duration_s": self.seconds,
            "actual_step_dt_s": self.dt_min if self.dt_min == self.dt_max else None,
            "step_dt_min_s": self.dt_min, "step_dt_max_s": self.dt_max,
            "unknown_callback_steps": self.unknown_steps, "invalid_reasons": sorted(self.invalid),
            "tracked_robot_links": dict(self.links), "tracked_objects": dict(self.objects),
            "robot_hand_mapping_source": self.mapping_source,
            "tracked_robot_colliders": dict(self.colliders),
            "missing_pair_semantics": "observed_zero_only_when_available_and_both_actors_tracked",
            "normal_basis": "sum_absolute_point_impulse_projection_on_native_normal",
            "friction_basis": "sum_magnitudes_of_native_friction_anchor_impulses; no_point_duplication",
            "mean_basis": "impulse_sum_over_all_observed_window_seconds_including_contact_free_steps",
            "peak_basis": "maximum_per_step_link_object_impulse_sum_over_actual_step_dt",
            "pairs": pairs}


def contact_force(summary, robot_link, object_id, field="normal_mean_n"):
    """Return measured zero separately from unavailable or untracked data."""
    if (summary.get("available") is not True or robot_link not in summary.get("tracked_robot_links", {})
            or object_id not in summary.get("tracked_objects", {})):
        return None
    return next((row[field] for row in summary["pairs"]
                 if row["robot_link"] == robot_link and row["object_id"] == object_id), 0.)
