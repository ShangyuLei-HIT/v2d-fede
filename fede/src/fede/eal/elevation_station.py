"""Physical shelf access lift: constrained rigid deck and bounded motor drive.

Only USD construction sets initial transforms. Runtime reads PhysX rigid state
and changes a prismatic drive target; neither robot nor cargo poses are set.
"""
from __future__ import annotations

import copy
import math
from collections import deque


class ElevationInterlockRejected(ValueError):
    """A valid machine rejected an unsupported physical action request."""


class ElevationNativeStateInvalid(RuntimeError):
    """Native machine readback is missing or physically inconsistent."""


class NativePoseVelocity:
    """Encoder velocity from native poses and the frozen physical tick clock.

    Constraint solvers can report a pre-projection velocity while their final
    pose stays still. Keep both channels; this encoder measures actual motion.
    """
    def __init__(self, window_s=.2):
        self.window_s, self.history = window_s, deque()

    def update(self, time_s, position):
        position = tuple(float(v) for v in position)
        if not math.isfinite(time_s) or any(not math.isfinite(v) for v in position):
            raise ValueError("encoder requires finite native pose and physical time")
        if self.history and time_s < self.history[-1][0]:
            raise ValueError("encoder physical clock moved backwards")
        if not self.history or time_s > self.history[-1][0]:
            self.history.append((time_s, position))
        elif position != self.history[-1][1]:
            raise ValueError("native pose changed without a physical tick")
        while len(self.history) > 2 and self.history[1][0] <= time_s - self.window_s:
            self.history.popleft()
        first_t, first = self.history[0]
        span = time_s - first_t
        if span <= 0:
            return {"ready": False, "velocity_xyz": [0.] * len(position), "window_seconds": 0.}
        return {"ready": span >= self.window_s - 1e-9,
                "velocity_xyz": [(p - q) / span for p, q in zip(position, first)],
                "window_seconds": span, "source": "native_pose_difference_at_frozen_physics_ticks"}


def validate_elevation_command(value, config):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("elevation_target_m must be a finite height in metres")
    upper = config.get("upper_m", 1.)
    if value < config.get("lower_m", 0.) or value > upper:
        raise ValueError("elevation target exceeds the physical joint travel")
    return float(value)


def inside_deck(position, config, *, margin=None):
    center, dimensions = config["center_xyz"], config["dimensions_xyz"]
    yaw = config.get("yaw_rad", 0.)
    dx, dy = position[0] - center[0], position[1] - center[1]
    x, y = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
    margin = config.get("dock_margin_m", .45) if margin is None else margin
    return abs(x) <= dimensions[0] / 2 - margin and abs(y) <= dimensions[1] / 2 - margin


def author_station(stage, config):
    """Author a real dynamic deck, floor ramp and vertical prismatic drive."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    deck_path, joint_path = config["deck_prim_path"], config["joint_prim_path"]
    root = deck_path.rsplit("/", 1)[0]
    root_prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(root_prim)
    material = UsdShade.Material.Define(stage, root + "/DeckMaterial")
    shader = UsdShade.Shader.Define(stage, root + "/DeckMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    from pxr import Sdf
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((.22, .28, .31))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.75)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr().Set(1.)
    contact.CreateDynamicFrictionAttr().Set(.9)
    contact.CreateRestitutionAttr().Set(0.)
    elastic = config.get("elastic_surface")
    if elastic is not None:
        if (not isinstance(elastic, dict) or any(type(elastic.get(key)) not in (int, float)
                or not math.isfinite(elastic[key]) or elastic[key] <= 0 for key in
                ("stiffness_n_m", "damping_n_s_m", "modeled_thickness_m"))
                or elastic["modeled_thickness_m"] > config["dimensions_xyz"][2]):
            raise ValueError("elevation elastic surface requires bounded physical parameters")
        material.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
        material.GetPrim().CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float).Set(elastic["stiffness_n_m"])
        material.GetPrim().CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float).Set(elastic["damping_n_s_m"])
        material.GetPrim().CreateAttribute("physxMaterial:compliantContactAccelerationSpring", Sdf.ValueTypeNames.Bool).Set(False)
    yaw = config.get("yaw_rad", 0.)
    quat = Gf.Quatd(math.cos(yaw / 2), Gf.Vec3d(0., 0., math.sin(yaw / 2)))
    half = [v / 2 for v in config["dimensions_xyz"]]
    points = [(-half[0], -half[1], -half[2]), (half[0], -half[1], -half[2]),
              (half[0], half[1], -half[2]), (-half[0], half[1], -half[2]),
              (-half[0], -half[1], half[2]), (half[0], -half[1], half[2]),
              (half[0], half[1], half[2]), (-half[0], half[1], half[2])]

    def mesh(path, vertices, position):
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreatePointsAttr([Gf.Vec3f(*p) for p in vertices])
        shape.CreateFaceVertexCountsAttr([4] * 6)
        shape.CreateFaceVertexIndicesAttr([0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4,
                                          1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7])
        shape.CreateSubdivisionSchemeAttr("none")
        shape.CreateExtentAttr([Gf.Vec3f(*(min(p[i] for p in vertices) for i in range(3))),
                                Gf.Vec3f(*(max(p[i] for p in vertices) for i in range(3)))])
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddOrientOp().Set(Gf.Quatf(float(quat.GetReal()), Gf.Vec3f(*quat.GetImaginary())))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr().Set("convexHull")
        shape.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        shape.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.002)
        shape.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
        UsdShade.MaterialBindingAPI(shape.GetPrim()).Bind(material, materialPurpose="physics")
        return shape

    deck = mesh(deck_path, points, config["center_xyz"])
    UsdPhysics.RigidBodyAPI.Apply(deck.GetPrim()).CreateKinematicEnabledAttr().Set(False)
    UsdPhysics.MassAPI.Apply(deck.GetPrim()).CreateMassAttr().Set(config.get("mass_kg", 300.))
    # CPU USD compilation has no loaded PhysX extension. Author the same
    # schema/typed attributes; the native app resolves them before simulation.
    prim = deck.GetPrim()
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(64)
    prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    prim.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    # Fixed anchor + one prismatic child form a separate one-DOF machine.
    # Native tensor drive targets work with Fabric and headless stepping.
    anchor_path = root + "/Anchor"
    anchor = UsdGeom.Xform.Define(stage, anchor_path)
    anchor.AddTranslateOp().Set(Gf.Vec3d(*config["center_xyz"]))
    anchor.AddOrientOp().Set(Gf.Quatf(float(quat.GetReal()), Gf.Vec3f(*quat.GetImaginary())))
    UsdPhysics.RigidBodyAPI.Apply(anchor.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(anchor.GetPrim())
    mass.CreateMassAttr().Set(1.)
    mass.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(.01, .01, .01))
    fixed = UsdPhysics.FixedJoint.Define(stage, root + "/AnchorJoint")
    fixed.CreateBody1Rel().SetTargets([anchor_path])
    fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*config["center_xyz"]))
    fixed.CreateLocalPos1Attr().Set(Gf.Vec3f(0.))
    fixed.CreateLocalRot0Attr().Set(Gf.Quatf(float(quat.GetReal()), Gf.Vec3f(*quat.GetImaginary())))
    fixed.CreateLocalRot1Attr().Set(Gf.Quatf(1.))
    joint.CreateBody0Rel().SetTargets([anchor_path])
    joint.CreateBody1Rel().SetTargets([deck_path])
    joint.CreateAxisAttr().Set("Z")
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0., 0., 0.))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1., Gf.Vec3f(0.)))
    joint.CreateLowerLimitAttr().Set(config.get("lower_m", 0.))
    joint.CreateUpperLimitAttr().Set(config.get("upper_m", .65))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr().Set("force")
    drive.CreateStiffnessAttr().Set(600000.)
    drive.CreateDampingAttr().Set(60000.)
    drive.CreateMaxForceAttr().Set(config.get("max_force_n", 50000.))
    drive.CreateTargetPositionAttr().Set(0.)
    drive.CreateTargetVelocityAttr().Set(0.)
    # The ramp stays attached to the floor and is physically separate from
    # the moving deck. At home its upper edge meets the 4 cm deck surface.
    length, width = config.get("ramp_length_m", .4), config["dimensions_xyz"][0]
    top = config["center_xyz"][2] + half[2]
    vertices = [(-width/2, -length/2, 0.), (width/2, -length/2, 0.),
                (width/2, length/2, 0.), (-width/2, length/2, 0.),
                (-width/2, -length/2, .002), (width/2, -length/2, .002),
                (width/2, length/2, top), (-width/2, length/2, top)]
    distance = half[1] + length / 2 + config.get("ramp_gap_m", .02)
    center = config["center_xyz"]
    ramp = mesh(root + "/EntryRamp", vertices,
                [center[0] + math.sin(yaw) * distance, center[1] - math.cos(yaw) * distance, 0.])
    if elastic is not None:
        # The elastic deck coating does not turn the rigid entry ramp into a
        # spring. Keep its own original contact law and shared visual shader.
        ramp_material = UsdShade.Material.Define(stage, root + "/RampMaterial")
        ramp_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        ramp_contact = UsdPhysics.MaterialAPI.Apply(ramp_material.GetPrim())
        ramp_contact.CreateStaticFrictionAttr().Set(1.)
        ramp_contact.CreateDynamicFrictionAttr().Set(.9)
        ramp_contact.CreateRestitutionAttr().Set(0.)
        UsdShade.MaterialBindingAPI(ramp.GetPrim()).Bind(ramp_material)
        UsdShade.MaterialBindingAPI(ramp.GetPrim()).Bind(ramp_material, materialPurpose="physics")
    ramp.GetPrim().CreateAttribute("eal:structural_role", Sdf.ValueTypeNames.String).Set("ground")
    if config.get("wheel_guides", {}).get("enabled") is True:
        if config.get("native_actuator_evidence_required") is not True:
            raise ValueError("guided elevation requires per-tick native actuator evidence")
        from .elevation_guides import author_guides
        author_guides(stage, config)


class NativeElevationStation:
    def __init__(self, stage, config, *, clock=None, occupant_radius=None, max_elevated_speed=None,
                 occupant_kind=None, feedback=None, expected_wheel_colliders=None):
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import UsdPhysics
        self.config = copy.deepcopy(config)
        if occupant_radius is not None:
            if type(occupant_radius) not in (int, float) or not math.isfinite(occupant_radius) or occupant_radius <= 0:
                raise ValueError("elevation occupant radius must come from the robot footprint")
            self.config["dock_margin_m"] = occupant_radius + config.get("body_clearance_margin_m", .03)
        self.max_elevated_speed = .15 if max_elevated_speed is None else float(max_elevated_speed)
        if not math.isfinite(self.max_elevated_speed) or self.max_elevated_speed <= 0:
            raise ValueError("elevation motion requires a positive native controller speed bound")
        self.clock, self.encoder = clock, NativePoseVelocity()
        self.feedback = feedback
        self.guides, self.guides_required = None, False
        self.expected_wheel_colliders = expected_wheel_colliders or {}
        self._native_profile = None
        self._elevation_started = False
        self.deck = SingleRigidPrim(config["deck_prim_path"], name="shelf_elevation_deck",
                                    reset_xform_properties=False)
        self.deck.initialize()
        joint = stage.GetPrimAtPath(config["joint_prim_path"])
        if not joint or not joint.IsA(UsdPhysics.PrismaticJoint):
            raise ValueError("shelf elevation station lacks its physical prismatic joint")
        self.drive = UsdPhysics.DriveAPI(joint, "linear")
        self.target, self.applied = 0., float(self.drive.GetTargetPositionAttr().Get())
        root = config["deck_prim_path"].rsplit("/", 1)[0]
        self.actuation = None
        self._native_body_paths = None
        if stage.GetPrimAtPath(root).HasAPI(UsdPhysics.ArticulationRootAPI):
            from isaacsim.core.prims import SingleArticulation
            self.actuation = SingleArticulation(root, name="native_shelf_elevation_actuator", reset_xform_properties=False)
            self.actuation.initialize()
            self.drive_index = self.actuation.get_dof_index(config["joint_prim_path"].rsplit("/", 1)[-1])
            from .environment_actuators import bind_environment_body_paths
            self._native_body_paths = bind_environment_body_paths(stage, root,
                self.actuation._articulation_view.body_names)
        if config.get("wheel_guides", {}).get("enabled") is True:
            if self.actuation is None or feedback is None or occupant_kind not in {"g1_dex3", "pal_tiago_dual"}:
                raise ElevationNativeStateInvalid("guided elevation requires native actuation and declared robot feedback")
            from .elevation_guides import NativeWheelGuides
            self.guides = NativeWheelGuides(stage, self.config, self.actuation)
            self.guides_required = occupant_kind == "pal_tiago_dual"
            if self.guides_required and not self.expected_wheel_colliders:
                raise ElevationNativeStateInvalid("guided wheeled docking requires exact source wheel colliders")
        if config.get("native_actuator_evidence_required") is True:
            if self.actuation is None:
                raise ElevationNativeStateInvalid("elevation native target tensors are required")
            from .environment_actuators import environment_actuator_profile
            source = {config["joint_prim_path"].rsplit("/", 1)[-1]: {
                "source_joint_path": config["joint_prim_path"],
                "max_target_rate_m_s": config.get("max_speed_m_s", .04)}}
            if self.guides is not None:
                source.update(self.guides.joint_configs())
            self._native_profile = environment_actuator_profile(stage, config.get("station_id", "shelf_lift"),
                source, self.actuation.dof_names)

    def native_actuator_profile(self):
        if self._native_profile is None:
            raise ElevationNativeStateInvalid("this legacy machine has no required native actuator profile")
        return copy.deepcopy(self._native_profile)

    def native_actuator_readback(self):
        from .environment_actuators import read_environment_actuator_targets
        refs = {self.config["joint_prim_path"].rsplit("/", 1)[-1]: float(self.applied)}
        if self.guides is not None:
            refs.update(self.guides.reference_targets())
        try:
            return read_environment_actuator_targets(self.actuation, self._native_profile, refs)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ElevationNativeStateInvalid("elevation native drive readback: " + str(exc)) from exc

    def _guide_dock_valid(self, position, quaternion):
        yaw = self.config.get("yaw_rad", 0.)
        dx, dy = position[0] - self.config["center_xyz"][0], position[1] - self.config["center_xyz"][1]
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        x, y, z, w = quaternion
        heading = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        error = (heading - yaw - math.pi/2 + math.pi) % (2*math.pi) - math.pi
        corridor = self.guides.config["dock_corridor_y_m"]
        return corridor[0] <= local_y <= corridor[1] and abs(error) <= self.guides.config["dock_yaw_tolerance_rad"]

    def _machine_sensors(self):
        facts = self.feedback() if self.feedback is not None else None
        if facts is None:
            return {}, None
        try:
            vectors = (facts["position_xyz"], facts["velocity_xyz"], facts["quaternion_xyzw"])
            if ([len(row) for row in vectors] != [3, 3, 4]
                    or not all(math.isfinite(float(value)) for row in vectors for value in row)
                    or type(facts["velocity_ready"]) is not bool):
                raise ValueError("invalid machine odometry/contact feedback")
        except (KeyError, TypeError, ValueError) as exc:
            raise ElevationNativeStateInvalid("machine feedback is unavailable or invalid") from exc
        deck = self.config["deck_prim_path"]
        deck_contact = any(path == deck or path.startswith(deck + "/") for path in facts["support_contacts"])
        stopped = facts.get("velocity_ready") is True and math.hypot(*facts["velocity_xyz"][:2]) <= .035
        sensors = {"deck_contact": deck_contact,
                   "ready_to_elevate": bool(deck_contact and stopped and inside_deck(facts["position_xyz"], self.config)),
                   "base_stopped": bool(stopped)}
        sensors["operation_ready"] = sensors["ready_to_elevate"]
        if self.guides is not None:
            guide = self.guides.state(facts["contact_pairs"], self.expected_wheel_colliders)
            expected = set().union(*(set(paths) for paths in self.expected_wheel_colliders.values())) if self.expected_wheel_colliders else set()
            measured = {path for row in guide["guides"] for path in row["wheel_contact_colliders"]}
            forbidden = {path for row in guide["guides"] for path in row["forbidden_robot_contact_colliders"]}
            mechanism_root = self.config["deck_prim_path"].rsplit("/", 1)[0]
            for row in self.guides.rows:
                for pair in facts["contact_pairs"]:
                    for index, path in enumerate(pair):
                        if path == row["body_path"] or path.startswith(row["body_path"] + "/"):
                            other = pair[1 - index]
                            if other not in expected and not other.startswith(mechanism_root + "/"):
                                forbidden.add(other)
            guide["unexpected_contact_colliders"] = sorted(forbidden)
            guide["all_source_wheels_contacted"] = bool(expected and measured == expected)
            sensors.update(wheel_guides=guide, guides_open=guide["actual_open"],
                guide_mode=guide["mode"],
                guide_heading_rad=self.config.get("yaw_rad", 0.) + math.pi/2,
                guide_docking_corridor_y_m=self.guides.config["dock_corridor_y_m"],
                guide_max_reference_travel_m=2*self.guides.config["open_x_abs_m"],
                guide_reference_rate_m_s=self.guides.config["max_target_rate_m_s"],
                guides_ready=bool(guide["measured_wheel_contacts_all_four"] and measured == expected and not forbidden))
            if self.guides_required:
                sensors["operation_ready"] &= bool(not forbidden and guide["mode"] != "opening"
                    and (guide["mode"] != "open" or self._guide_dock_valid(facts["position_xyz"], facts["quaternion_xyzw"])))
        return sensors, facts

    def state(self):
        pos, quat = self.deck.get_world_pose()
        velocity = self.deck.get_linear_velocity()
        values = [*pos, *quat, *velocity]
        valid = all(math.isfinite(float(v)) for v in values)
        height = float(pos[2]) - self.config["center_xyz"][2]
        valid = (valid and self.config.get("lower_m", 0.) - .015 <= height <= self.config.get("upper_m", .65) + .015
                 and 1 - 2 * (float(quat[1]) ** 2 + float(quat[2]) ** 2) > .995)
        encoded = self.encoder.update(self.clock(), pos) if self.clock is not None else None
        measured_velocity = encoded["velocity_xyz"][2] if encoded and encoded["ready"] else float(velocity[2])
        result = {"position_m": height, "velocity_m_s": measured_velocity, "valid": bool(valid),
                "engine_velocity_m_s": float(velocity[2]),
                "encoder": encoded,
                "docking_margin_m": self.config.get("dock_margin_m", .45),
                "max_elevated_base_speed_m_s": self.max_elevated_speed,
                "target_m": self.target, "applied_drive_target_m": self.applied,
                "deck_position_xyz": list(map(float, pos)), "source": "native_PhysX_rigid_pose_and_velocity"}
        if getattr(self, "_native_body_paths", None) is not None:
            from .environment_actuators import read_environment_body_poses
            result["native_body_poses"] = read_environment_body_poses(self.actuation, self._native_body_paths)
        if self.config.get("native_actuator_evidence_required") is True:
            sensors, _ = self._machine_sensors()
            guide = sensors.get("wheel_guides")
            if guide is not None:
                result["valid"] &= all(math.isfinite(row[key]) for row in guide["guides"]
                    for key in ("position_m", "velocity_m_s", "projected_solver_reaction_n"))
                bounds = {row["joint_name"]: row for row in self.guides.rows}
                result["valid"] &= all(bounds[row["joint_name"]]["lower_m"] - .015 <= row["position_m"]
                    <= bounds[row["joint_name"]]["upper_m"] + .015 for row in guide["guides"])
            home = abs(height) <= .02 and abs(measured_velocity) <= .01 and self.target == 0. and abs(self.applied) <= 1e-9
            home = home and (guide is None or (guide["actual_open"] and guide["mode"] == "open"
                and all(abs(row["reference_target_m"]) <= 1e-9 and abs(row["requested_target_m"]) <= 1e-9
                        for row in guide["guides"])))
            phase = ("docking" if self.guides_required and self.target > .02
                     and not getattr(self, "_elevation_started", False) and not sensors.get("guides_ready")
                     else "releasing" if home is False and self.target == 0. and guide is not None and guide["mode"] == "opening"
                     else "lifting" if self.target - height > .02
                     else "lowering" if height - self.target > .02 else "idle")
            result.update(sensors, machine_phase=phase, machine_home=bool(home))
        return result

    def request(self, target, *, robot_position, robot_velocity, support_contacts, held_totes):
        target = validate_elevation_command(target, self.config)
        state = self.state()
        if not state["valid"]:
            raise ElevationNativeStateInvalid("elevation native state is invalid")
        if math.isclose(target, self.target, rel_tol=0., abs_tol=1e-9):
            return  # Repeating an acknowledged motor target does not restart the lift.
        moving = abs(target - state["position_m"]) > .02
        deck = self.config["deck_prim_path"]
        supported = any(p == deck or p.startswith(deck + "/") for p in support_contacts)
        if moving and (not inside_deck(robot_position, self.config) or not supported):
            raise ElevationInterlockRejected("elevation requires the robot fully docked with measured deck contact")
        if moving and math.hypot(*robot_velocity[:2]) > .035:
            raise ElevationInterlockRejected("elevation requires the robot stopped on the deck")
        if moving:
            for tote in held_totes:
                if (len(tote.get("held_by", [])) < 2 or tote.get("support_id") is not None
                        or not inside_deck(tote["position"], self.config, margin=.35)):
                    raise ElevationInterlockRejected("elevation cargo must be securely held and clear of the shelf on the deck")
        if moving and getattr(self, "guides_required", False) and target > .02 and self.guides.mode == "open":
            _, facts = self._machine_sensors()
            if not self._guide_dock_valid(robot_position, facts["quaternion_xyzw"]):
                raise ElevationInterlockRejected("wheel guide docking requires the declared longitudinal position and heading")
            try:
                self.guides.request_close(robot_position)
            except ValueError as exc:
                raise ElevationInterlockRejected(str(exc)) from exc
        if moving and getattr(self, "guides_required", False) and target > .02 and self.guides.mode == "opening":
            raise ElevationInterlockRejected("wait for guides physically open before another elevation operation")
        self.target = target
        if moving:
            self._elevation_started = False

    def step(self, dt):
        # Rate limiting acts on the motor reference. The resulting deck motion
        # is constrained and measured by PhysX, including load and gravity.
        if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError("elevation reference update requires the actual bounded physics interval")
        guides = getattr(self, "guides", None)
        current = self.state() if guides is not None else {}
        if guides is not None:
            if (self.target == 0. and abs(self.applied) <= 1e-9
                    and abs(current["position_m"]) <= .02 and abs(current["velocity_m_s"]) <= .01
                    and current.get("base_stopped") and self.guides.mode in {"closing", "closed"}):
                self.guides.request_open()
            self.guides.step(dt)
        ready = not getattr(self, "guides_required", False) or self.target == 0. or current.get("guides_ready", False)
        if getattr(self, "guides_required", False) and not getattr(self, "_elevation_started", False):
            # Closing can take over100 s. The original request's contact and
            # stopped pose cannot authorize a later start using stale facts.
            ready = ready and current.get("ready_to_elevate", False)
        difference = self.target - self.applied if ready else 0.
        if difference:
            self._elevation_started = True
        delta = self.config.get("max_speed_m_s", .04) * dt
        self.applied += max(-delta, min(delta, difference))
        self.drive.GetTargetPositionAttr().Set(self.applied)
        if getattr(self, "actuation", None) is not None:
            import numpy as np
            from isaacsim.core.utils.types import ArticulationAction
            self.actuation.apply_action(ArticulationAction(joint_indices=np.asarray([self.drive_index]),
                joint_positions=np.asarray([self.applied])))
        if self.clock is not None:
            self.state()

    def check_motion(self, robot_position, robot_velocity):
        state = self.state()
        if not state["valid"]:
            raise ElevationNativeStateInvalid("elevation physical state exceeded its constrained travel")
        if state.get("wheel_guides", {}).get("unexpected_contact_colliders"):
            raise ElevationInterlockRejected("wheel guide contacted an undeclared body")
        if state["position_m"] > .08:
            if not inside_deck(robot_position, self.config):
                raise ElevationInterlockRejected("robot crossed the elevated deck footprint")
            if math.hypot(*robot_velocity[:2]) > self.max_elevated_speed:
                raise ElevationInterlockRejected("robot base motion exceeds elevated docking speed")
