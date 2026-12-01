"""Physical side guides for the shared shelf lift.

The pads have real rigid bodies and prismatic drives. Their contact law is an
explicit low-friction surface model; this module does not claim roller hardware
or native qualification. The enclosing machine owns docking/home interlocks.
"""
from __future__ import annotations

import math

import numpy as np


class GuideCommandRejected(ValueError):
    """The selected guide motion is outside the authored mechanism."""


def guide_config(station):
    raw = station.get("wheel_guides")
    if not isinstance(raw, dict) or raw.get("enabled") is not True:
        raise ValueError("wheel guides require an explicit enabled physical configuration")
    dimensions = station["dimensions_xyz"]
    config = {
        "root_prim_path": raw.get("root_prim_path", station["deck_prim_path"].rsplit("/", 1)[0] + "/WheelGuides"),
        "open_x_abs_m": raw.get("open_x_abs_m", dimensions[0] / 2 - .06),
        "dock_y_local_m": raw.get("dock_y_local_m", .34),
        "longitudinal_offsets_m": raw.get("longitudinal_offsets_m", [-.39, .11]),
        "pad_dimensions_xyz": raw.get("pad_dimensions_xyz", [.05, .48, .16]),
        "closed_center_offset_m": raw.get("closed_center_offset_m", .24),
        "mass_kg": raw.get("mass_kg", 8.),
        "max_force_n": raw.get("max_force_n", 200.),
        "max_target_rate_m_s": raw.get("max_target_rate_m_s", .03),
        "stiffness_n_m": raw.get("stiffness_n_m", 20000.),
        "damping_n_s_m": raw.get("damping_n_s_m", 1000.),
        "static_friction": raw.get("static_friction", .005),
        "dynamic_friction": raw.get("dynamic_friction", .005),
        "friction_combine": raw.get("friction_combine", "min"),
        "dock_corridor_y_m": raw.get("dock_corridor_y_m", [raw.get("dock_y_local_m", .34) - .08,
                                                           raw.get("dock_y_local_m", .34) + .08]),
        "dock_yaw_tolerance_rad": raw.get("dock_yaw_tolerance_rad", .05),
    }
    for name in ("open_x_abs_m", "closed_center_offset_m", "mass_kg", "max_force_n",
                 "max_target_rate_m_s", "stiffness_n_m", "damping_n_s_m"):
        value = config[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("guide physical parameter must be finite and positive: " + name)
    pad = np.asarray(config["pad_dimensions_xyz"], dtype=float)
    offsets = np.asarray(config["longitudinal_offsets_m"], dtype=float)
    if pad.shape != (3,) or not np.isfinite(pad).all() or (pad <= 0).any():
        raise ValueError("guide pad requires three positive dimensions")
    if offsets.shape != (2,) or not np.isfinite(offsets).all() or offsets[0] >= offsets[1]:
        raise ValueError("guide mechanism requires ordered rear/front offsets")
    if not math.isfinite(config["dock_y_local_m"]):
        raise ValueError("guide docking coordinate must be finite")
    corridor = config["dock_corridor_y_m"]
    if (not isinstance(corridor, list) or len(corridor) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in corridor)
            or not -dimensions[1]/2 + station.get("dock_margin_m", .45) <= corridor[0] < corridor[1]
                      <= dimensions[1]/2 - station.get("dock_margin_m", .45)
            or type(config["dock_yaw_tolerance_rad"]) not in (int, float)
            or not math.isfinite(config["dock_yaw_tolerance_rad"])
            or not 0 < config["dock_yaw_tolerance_rad"] < math.pi/2):
        raise ValueError("guide docking corridor or heading tolerance exceeds the physical station")
    if config["open_x_abs_m"] + pad[0] / 2 > dimensions[0] / 2 - .005:
        raise ValueError("open guide bodies exceed the physical deck width")
    if np.any(np.abs(config["dock_y_local_m"] + offsets) + pad[1] / 2 > dimensions[1] / 2 - .01):
        raise ValueError("guide bodies exceed the physical deck depth")
    if config["closed_center_offset_m"] >= config["open_x_abs_m"] - pad[0]:
        raise ValueError("guide closing offset leaves no native travel")
    for name in ("static_friction", "dynamic_friction"):
        if type(config[name]) not in (int, float) or not math.isfinite(config[name]) or not 0 <= config[name] <= 1:
            raise ValueError("guide contact coefficient must be finite and bounded")
    if config["friction_combine"] not in {"min", "multiply", "average", "max"}:
        raise ValueError("unknown native guide contact combine mode")
    return config


def guide_layout(station):
    """Authored initial positions and full mechanical travel, in deck coordinates."""
    config = guide_config(station)
    rows = []
    for sign in (-1, 1):
        for label, offset in zip(("rear", "front"), config["longitudinal_offsets_m"]):
            name = ("negative" if sign < 0 else "positive") + "_" + label
            rows.append({
                "name": name, "sign": sign, "joint_name": "guide_" + name,
                "body_path": config["root_prim_path"] + "/" + name,
                "joint_path": config["root_prim_path"] + "/guide_" + name,
                "open_local_xyz": [sign * config["open_x_abs_m"], config["dock_y_local_m"] + offset,
                                   station["dimensions_xyz"][2] / 2 + config["pad_dimensions_xyz"][2] / 2],
                "lower_m": 0. if sign < 0 else -2 * config["open_x_abs_m"],
                "upper_m": 2 * config["open_x_abs_m"] if sign < 0 else 0.,
            })
    return rows


def author_guides(stage, station):
    """Author four native collision pads attached only to the deck articulation."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    config, rows = guide_config(station), guide_layout(station)
    material = UsdShade.Material.Define(stage, config["root_prim_path"] + "/ContactModel")
    shader = UsdShade.Shader.Define(stage, config["root_prim_path"] + "/ContactModel/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((.27, .31, .34))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.75)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr().Set(config["static_friction"])
    contact.CreateDynamicFrictionAttr().Set(config["dynamic_friction"])
    contact.CreateRestitutionAttr().Set(0.)
    material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    material.GetPrim().CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(config["friction_combine"])
    yaw = station.get("yaw_rad", 0.)
    c, s = math.cos(yaw), math.sin(yaw)
    origin = station["center_xyz"]
    for row in rows:
        x, y, z = row["open_local_xyz"]
        cube = UsdGeom.Cube.Define(stage, row["body_path"])
        cube.CreateSizeAttr().Set(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(origin[0] + c * x - s * y, origin[1] + s * x + c * y, origin[2] + z))
        cube.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), Gf.Vec3f(0., 0., math.sin(yaw / 2))))
        cube.AddScaleOp().Set(Gf.Vec3d(*config["pad_dimensions_xyz"]))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()).CreateKinematicEnabledAttr().Set(False)
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr().Set(config["mass_kg"])
        cube.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        cube.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.002)
        cube.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        cube.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
        cube.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
        cube.GetPrim().CreateAttribute("eal:structural_role", Sdf.ValueTypeNames.String).Set("machine_guide")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, materialPurpose="physics")
        joint = UsdPhysics.PrismaticJoint.Define(stage, row["joint_path"])
        joint.CreateBody0Rel().SetTargets([station["deck_prim_path"]])
        joint.CreateBody1Rel().SetTargets([row["body_path"]])
        joint.CreateAxisAttr().Set("X")
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(x, y, z))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.))
        joint.CreateLowerLimitAttr().Set(row["lower_m"])
        joint.CreateUpperLimitAttr().Set(row["upper_m"])
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr().Set("force")
        drive.CreateStiffnessAttr().Set(config["stiffness_n_m"])
        drive.CreateDampingAttr().Set(config["damping_n_s_m"])
        drive.CreateMaxForceAttr().Set(config["max_force_n"])
        drive.CreateTargetPositionAttr().Set(0.)
        drive.CreateTargetVelocityAttr().Set(0.)
    return {"schema": "fede.eal.wheel_guide_mechanism.v1", "config": config, "guides": rows,
            "contact_model": "low_friction_surface_not_physical_rollers", "native_qualified": False}


def wheel_collider_bindings(stage, profile):
    """Bind only the four actual source wheel joints' enabled colliders."""
    if profile.get("id") != "pal_tiago_dual":
        return {}
    from pxr import Usd, UsdPhysics
    wheels = profile["joint_groups"]["wheels"]
    if len(wheels) != 4 or len(set(wheels)) != 4:
        raise ValueError("wheel guides require the four source wheel joints")
    sides = {"negative": set(), "positive": set()}
    for name in wheels:
        side = "negative" if "left" in name else "positive" if "right" in name else None
        path = profile["joints"][name]["path"].replace(profile["root_prim"], "/World/Robot", 1)
        joint = UsdPhysics.Joint(stage.GetPrimAtPath(path))
        targets = joint.GetBody1Rel().GetTargets() if joint else []
        if side is None or len(targets) != 1:
            raise ValueError("source wheel joint or body binding is missing: " + name)
        body = stage.GetPrimAtPath(targets[0])
        paths = {str(prim.GetPath()) for prim in Usd.PrimRange(body)
                 if prim.HasAPI(UsdPhysics.CollisionAPI)
                 and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False}
        if not paths:
            raise ValueError("source wheel has no enabled native collision shape: " + name)
        sides[side].update(paths)
    if not all(sides.values()) or sides["negative"].intersection(sides["positive"]):
        raise ValueError("source wheel sides are incomplete or overlap")
    return {side + "_" + end: sorted(paths) for side, paths in sides.items() for end in ("rear", "front")}


class NativeWheelGuides:
    """Native target control; the enclosing station supplies safety interlocks."""

    def __init__(self, stage, station, actuation):
        from pxr import UsdPhysics

        self.station, self.config, self.rows = station, guide_config(station), guide_layout(station)
        self.actuation, self.mode, self.bay_x = actuation, "open", None
        self.references = {row["joint_name"]: 0. for row in self.rows}
        self.targets = dict(self.references)
        for row in self.rows:
            prim = stage.GetPrimAtPath(row["joint_path"])
            if not prim or not prim.IsA(UsdPhysics.PrismaticJoint):
                raise ValueError("guide lacks its authored native prismatic joint")
            row["dof_index"] = actuation.get_dof_index(row["joint_name"])

    def joint_configs(self):
        return {row["joint_name"]: {"source_joint_path": row["joint_path"],
                "max_target_rate_m_s": self.config["max_target_rate_m_s"]} for row in self.rows}

    def reference_targets(self):
        """Python scalar references actually submitted; this is not native readback."""
        return dict(self.references)

    def request_close(self, measured_base_xyz):
        position = np.asarray(measured_base_xyz, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise GuideCommandRejected("guide selection requires a finite measured base pose")
        yaw = self.station.get("yaw_rad", 0.)
        delta = position[:2] - np.asarray(self.station["center_xyz"][:2])
        bay = float(math.cos(yaw) * delta[0] + math.sin(yaw) * delta[1])
        if abs(bay) + self.config["closed_center_offset_m"] >= self.config["open_x_abs_m"] - self.config["pad_dimensions_xyz"][0]:
            raise GuideCommandRejected("selected bay exceeds the real guide closing travel")
        if self.mode == "open":
            positions, velocities = self.actuation.get_joint_positions(), self.actuation.get_joint_velocities()
            if any(abs(float(positions[row["dof_index"]])) > .005 or abs(float(velocities[row["dof_index"]])) > .01 for row in self.rows):
                raise GuideCommandRejected("guide selection requires physically open and stopped pads")
        if self.mode != "open" and (self.bay_x is None or abs(self.bay_x - bay) > 1e-4):
            raise GuideCommandRejected("guides must be physically open before selecting another bay")
        self.bay_x, self.mode = bay, "closing"
        for row in self.rows:
            self.targets[row["joint_name"]] = bay + row["sign"] * self.config["closed_center_offset_m"] - row["open_local_xyz"][0]

    def request_open(self):
        """Caller must first verify actual station home, stop and cargo clearance."""
        self.targets = dict.fromkeys(self.references, 0.)
        self.mode = "opening"

    def step(self, dt):
        from isaacsim.core.utils.types import ArticulationAction

        if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError("guide reference update requires the actual bounded physics interval")
        limit = self.config["max_target_rate_m_s"] * dt
        following = {name: value + max(-limit, min(limit, self.targets[name] - value))
                     for name, value in self.references.items()}
        self.actuation.apply_action(ArticulationAction(
            joint_indices=np.asarray([row["dof_index"] for row in self.rows]),
            joint_positions=np.asarray([following[row["joint_name"]] for row in self.rows], dtype=np.float32)))
        self.references = following

    def state(self, contact_pairs=(), expected_wheel_colliders=()):
        positions = self.actuation.get_joint_positions()
        velocities = self.actuation.get_joint_velocities()
        reactions = self.actuation.get_measured_joint_efforts()
        values, all_closed = [], True
        for row in self.rows:
            others = set()
            for pair in contact_pairs:
                for index, path in enumerate(pair):
                    if path == row["body_path"] or path.startswith(row["body_path"] + "/"):
                        others.add(pair[1 - index])
            robot_contacts = sorted(path for path in others if path.startswith("/World/Robot/"))
            allowed = set(expected_wheel_colliders.get(row["name"], ())) if isinstance(expected_wheel_colliders, dict) else set(expected_wheel_colliders)
            valid_contacts = sorted(allowed.intersection(robot_contacts))
            forbidden_contacts = sorted(set(robot_contacts) - allowed)
            all_closed &= bool(valid_contacts) and not forbidden_contacts
            index = row["dof_index"]
            values.append({"joint_name": row["joint_name"], "source_joint_path": row["joint_path"],
                           "position_m": float(positions[index]), "velocity_m_s": float(velocities[index]),
                           "reference_target_m": self.references[row["joint_name"]],
                           "requested_target_m": self.targets[row["joint_name"]],
                           "projected_solver_reaction_n": float(reactions[index]),
                           "wheel_contact_colliders": valid_contacts,
                           "forbidden_robot_contact_colliders": forbidden_contacts})
        actual_open = all(abs(row["position_m"]) <= .005 and abs(row["velocity_m_s"]) <= .01 for row in values)
        if self.mode == "opening" and actual_open:
            self.mode, self.bay_x = "open", None
        elif self.mode == "closing" and all_closed:
            self.mode = "closed"
        return {"mode": self.mode, "actual_open": actual_open, "measured_wheel_contacts_all_four": bool(all_closed),
                "selected_bay_x_m": self.bay_x, "guides": values,
                "force_measurement": "projected_solver_reaction_not_direct_implicit_drive_force"}
