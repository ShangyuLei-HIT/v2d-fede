"""Native PhysX tote-exchange action/observation boundary.

Construct only after SimulationApp starts. Policies submit actuator commands;
world facts come from native rigid-body/contact readback, never authored poses.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from ..adapters.base import AdapterError, NativeAction, ObservationSample, action_digest
from ..schema import sha256
from ..tasks.tote_exchange import ToteExchangeEvaluator
from ..tasks.tote_terminal import ToteTerminal
from ..native_frame_spool import new_frame_store
from ..native_timing import timed_physics_step
from ..timing import timing_measure, timing_span

# Finite rollout resource guard, independent of task success and scanner TTL.
# Long physical recovery episodes opt in through max_actions; the default stays
# 4000 and each command retains the same bounded physics sampling interval.
MAX_ATTEMPT_ACTIONS = 40_000


class NativeReconstructionGateError(AdapterError):
    """The independently measured cold world failed before task controls."""

    def __init__(self, receipt):
        self.receipt = copy.deepcopy(receipt)
        super().__init__(receipt.get("reason", "Reconstructed native world did not pass its initialization gate"))


def gripper_contacts(others, profile):
    """Resolve the arm identity from its imported hierarchy, not finger names."""
    result = []
    for side, effector in profile["end_effectors"].items():
        paths = [path.replace(profile["root_prim"], "/World/Robot", 1)
                 for path in effector.get("contact_paths", [])]
        if paths and any(other == path or other.startswith(path + "/") for other in others for path in paths):
            result.append(side + "_gripper")
            continue
        wrist = effector["wrist_path"].replace(profile["root_prim"], "/World/Robot", 1)
        if any(path.startswith(wrist + "/") and "/gripper_" in path[len(wrist):]
               for path in others):
            result.append(side + "_gripper")
    return sorted(result)


def robot_balance_state(embodiment, base_position, base_quaternion, *, torso_quaternion=None,
                        support_height_m=0., limits=None):
    """Interpret actual body sensors using the selected robot's native limits."""
    quat = np.asarray(base_quaternion if torso_quaternion is None else torso_quaternion)
    upward = float(1 - 2 * (quat[1] ** 2 + quat[2] ** 2))
    relative_height = float(base_position[2]) - support_height_m
    if embodiment == "g1_dex3":
        if not limits:
            raise AdapterError("G1 balance requires its source-verified physical limits")
        fallen = (upward <= np.cos(np.deg2rad(limits["max_tilt_degrees"]))
                  or not limits["min_base_height"] <= relative_height <= limits["max_base_height"])
    else:
        fallen = upward < .7 or float(base_position[2]) < -.05
    return {"robot_fallen": bool(fallen), "upward_component": upward,
            "base_height_above_support_m": relative_height, "support_height_m": support_height_m}


def validate_command(command, profile, *, max_hold_ticks=None, physics_hz=None):
    """Validate before any physics advances and clip to source actuator limits."""
    allowed = {"joint_positions", "joint_velocities", "base_velocity", "elevation_target_m", "hold_ticks", "terminal"}
    if not isinstance(command, dict) or set(command) - allowed:
        raise ValueError("Only actuator, wait and terminal commands are supported")
    hz = physics_hz if physics_hz is not None else profile.get("base", {}).get("physics_hz", 120)
    if type(hz) not in (int, float) or not np.isfinite(hz) or hz <= 0:
        raise ValueError("native command requires its positive fixed physics clock")
    if max_hold_ticks is None:
        max_hold_ticks = max(1, int(np.floor(.1 * hz + 1e-9)))
    ticks = command.get("hold_ticks", max(1, round(.05 * hz)))
    if isinstance(ticks, bool) or not isinstance(ticks, int) or not 1 <= ticks <= max_hold_ticks:
        raise ValueError("hold_ticks must preserve the task's maximum sample gap")
    result = {"hold_ticks": ticks, "joint_positions": {}, "joint_velocities": {}}
    if "elevation_target_m" in command:
        from ..elevation_station import validate_elevation_command
        result["elevation_target_m"] = validate_elevation_command(command["elevation_target_m"], {})
    if "base_velocity" in command:
        velocity = command["base_velocity"]
        if (profile.get("id") != "g1_dex3" or not isinstance(velocity, (list, tuple))
                or len(velocity) != 3 or any(type(v) not in (int, float) or not np.isfinite(v) for v in velocity)):
            raise ValueError("base_velocity requires three finite G1 balance-controller targets")
        limits = np.asarray(profile.get("base", {}).get("velocity_limits", []), dtype=float)
        if limits.shape != (3,) or not np.isfinite(limits).all() or (limits <= 0).any():
            raise ValueError("G1 velocity command requires source-verified controller limits")
        result["base_velocity"] = np.clip(velocity, -limits, limits).tolist()
    for field, mode in (("joint_positions", "position"), ("joint_velocities", "velocity")):
        entries = command.get(field, {})
        if not isinstance(entries, dict):
            raise ValueError(f"{field} must map joint names to SI-unit targets")  # noqa: TRY004 -- command validation uses ValueError
        for name, value in entries.items():
            joint = profile["joints"].get(name)
            if joint is None or joint["control"] != mode:
                raise ValueError(f"Unsupported {mode} actuator: {name}")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise ValueError("Actuator targets must be finite numbers")
            limits = joint.get("control_limits") or joint.get("limits")
            result[field][name] = float(np.clip(value, *limits)) if limits else float(value)
    if "terminal" in command:
        op = command["terminal"]
        if not isinstance(op, dict) or op.get("operation") not in {"read_label", "scan_exchange", "confirm"}:
            raise ValueError("Unknown terminal operation")
        fields = {"read_label": {"transaction_id", "entity_id"},
                  "scan_exchange": {"transaction_id", "new_bin_id"},
                  "confirm": {"transaction_id", "new_bin_id", "scan_receipt_id"}}[op["operation"]]
        if set(op) != fields | {"operation"} or any(
                not isinstance(op[key], str) or not op[key].strip() for key in fields):
            raise ValueError("Terminal parameters must exactly match the operation contract")
        result["terminal"] = copy.deepcopy(op)
    return result


class IsaacToteBackend:
    def _begin_visual_recording_epoch(self, *, cold_stage=False):
        """Rebuild optional reader state at an explicit World/attempt boundary.

        Preserve the already frozen period and disabled setting. This touches
        no physical state; clock regressions within an epoch still fail in
        SparseNativeVisualCapture.capture instead of being silently reset.
        """
        if cold_stage:
            # Only strings are cached here, but their inventory belongs to
            # the previous USD stage. Camera objects/local transforms are
            # already recreated by start_episode's normal camera setup.
            self.__dict__.pop("_eal_visual_robot_paths", None)
        capture = getattr(self, "_eal_visual_capture", None)
        if capture is not None:
            from ..native_visual_capture import SparseNativeVisualCapture
            self._eal_visual_capture = SparseNativeVisualCapture(capture.period_s)

    def __init__(self, app, scene, profile, *, render=True, settle_steps=480, video_output=None, video_follow=False,
                 reconstruction_gate=None):
        if reconstruction_gate is not None and not callable(reconstruction_gate):
            raise ValueError("Native reconstruction gate must be a trusted callable")
        self._reconstruction_gate = reconstruction_gate
        self.app, self.scene, self.profile = app, Path(scene).resolve(), copy.deepcopy(profile)
        self.render, self.settle_steps = render, int(settle_steps)
        self.scene_package = self.scene
        self.stage_path = self.scene / "scene.usda"
        self.scene_contract = None
        if (self.scene / "scene_manifest.json").is_file():
            from ..scenes.generator import load_scene
            from ..scenes.native import source_versions
            self.scene_contract = load_scene(self.scene / "scene_manifest.json")
            self.runtime_versions = source_versions("tote_exchange", self.scene / "scene_manifest.json")
            self.stage_path = self.scene_package / self.scene_contract["root_usd"]
            self.scene = (self.scene_package / self.scene_contract["sidecars"]["native_manifest"]).parent
        self.manifest = json.loads((self.scene / "manifest.json").read_text())
        # Cache serialized authored geometry, never a mutable object that a
        # generated policy could change for a later observation.
        self._authored_json_cache = {}
        declared_embodiment = self.manifest.get("robot", {}).get("embodiment")
        selected_embodiment = self.profile.get("id")
        if (declared_embodiment is not None and selected_embodiment is not None
                and str(declared_embodiment) != str(selected_embodiment)):
            # A scene/profile mismatch can otherwise select the wrong balance
            # controller, wheel model, or hand-contact mapping. Fail before
            # opening Kit or authorizing an episode.
            raise AdapterError(
                "Tote scene robot differs from selected native profile: "
                f"{declared_embodiment!r} != {selected_embodiment!r}")
        self.spec = self.manifest["task_spec"]
        from ..native_hand_contact import NativeHandContactWindow
        self.hand_contact_window = NativeHandContactWindow(self.profile, self.manifest)
        if not self.manifest["robot"].get("asset_reference"):
            raise AdapterError("Tote scene has no native robot reference")
        robot_file = (self.scene / self.manifest["robot"]["asset_reference"]).resolve()
        if hashlib.sha256(robot_file.read_bytes()).hexdigest() != self.profile["usd_sha256"]:
            raise AdapterError("Scene robot differs from the selected source-verified profile")
        self.stage_hash = hashlib.sha256(self.stage_path.read_bytes()).hexdigest()
        self.episode = None
        self.world = None
        self.contact_subscription = None
        self.contacts = set()
        self.native_journal = None
        from ..native_step_clock import PROFILE as native_step_clock_profile
        self.native_step_clock = copy.deepcopy(native_step_clock_profile)
        self.native_initializations = 0
        self._step_contact_reports = None
        self._step_contact_callbacks = 0
        self._step_contact_error = None
        self.camera = None
        self.frames = new_frame_store("tote_rgb")
        self.depth_frames = new_frame_store("tote_depth")
        self.rgbd = None
        self.attempt_evidence = None
        self.video_output = Path(video_output).resolve() if video_output else None
        if type(video_follow) is not bool:
            raise ValueError("Native video follow must be an explicit boolean")
        self.video_follow = video_follow
        self.video = None
        if self.video_output and not render:
            raise ValueError("Native video requires rendering")

    def hello(self):
        return {"backend": "isaac_tote_exchange", "status": "available",
            "native_validation": "native_validation_pending", "replay_prefix": "pending",
            "determinism_tier": "unknown", "stage_sha256": self.stage_hash,
            "embodiment": self.profile.get("id", "pal_tiago_dual"),
            "actions": ["joint_positions", "joint_velocities", "terminal", "wait"]
                + (["base_velocity"] if self.profile.get("id") == "g1_dex3" else [])
                + (["elevation_target_m"] if getattr(self, "manifest", {}).get("elevation_stations") else []),
            "world_state_source": "PhysX rigid-body tensors and contact reports"}

    @timing_measure("native.setup.scene_and_robot", category="native_setup")
    def start_episode(self, spec):
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.stage import open_stage
        from omni.physics.core import ContactEventType, get_physics_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics

        if self.world is not None:
            self.close_episode()
        self.attempt_evidence = None
        self.frames = new_frame_store("tote_rgb")
        self.depth_frames = new_frame_store("tote_depth")
        with timing_measure("native.setup.open_stage", category="native_setup"):
            opened = open_stage(str(getattr(self, "stage_path", self.scene / "scene.usda")))
        if not opened:
            raise AdapterError("Native USD stage failed to load")
        for _ in range(5):
            self.app.update()
        self.stage = omni.usd.get_context().get_stage()
        # Bind passive TIAGO hand facts only after the composed source stage
        # exists; the native manifest does not contain its finger collider map.
        from ..native_hand_contact import NativeHandContactWindow
        self.hand_contact_window = NativeHandContactWindow(self.profile, self.manifest, stage=self.stage)
        self.dt = 1.0 / self.manifest["physics_hz"]
        self.world = World(physics_dt=self.dt, rendering_dt=1/30, stage_units_in_meters=1.)
        self.hand_contact_mapping = {"robot": self.profile.get("id"),
            "material_policy": "preserved_source_gripper_physics"}
        if self.profile.get("id") == "g1_dex3":
            from ..scenes.embodiments import BENCHMARK
            import sys
            module_root = str(BENCHMARK / "src")
            if module_root not in sys.path:
                sys.path.insert(0, module_root)
            from logistics_benchmark.runtime.backends.isaac_hand_contacts import configure_g1_hand_contacts
            from logistics_benchmark.runtime.session.settings import Settings
            from pxr import Usd
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.hand_contact_mapping = configure_g1_hand_contacts(self.stage,
                    self.profile["native_robot_manifest"]["collision_prims"],
                    Settings.load(BENCHMARK / "configs/simulation.toml").physics)
                self._declare_prephysics_joint_state()
        self.contacts.clear()
        if getattr(self, "hand_contact_window", None) is not None:
            self.hand_contact_window.begin(None)
        self._contact_path_cache = {}

        def contact_event(headers, data, *extra):
            self._record_step_contacts(headers, data, extra[0] if extra else ())
            for header in headers:
                pair = tuple(sorted((self._decode_contact_path(header.collider0, header.stage_id),
                                     self._decode_contact_path(header.collider1, header.stage_id))))
                if header.type == ContactEventType.CONTACT_LOST:
                    self.contacts.discard(pair)
                else:
                    self.contacts.add(pair)

        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
        self.contact_subscription = get_physics_simulation_interface().subscribe_physics_contact_report_events(contact_event)
        self.robot = self.world.scene.add(self._create_robot_articulation(SingleArticulation))
        base_path = self.profile["base"]["root_link"].replace(self.profile["root_prim"], "/World/Robot", 1)
        self.base = SingleRigidPrim(base_path, name="tote_base", reset_xform_properties=False)
        self.balance_torso = (SingleRigidPrim(self.profile["native_robot_manifest"]["torso_prim"],
            name="g1_balance_torso", reset_xform_properties=False) if self.profile.get("id") == "g1_dex3" else None)
        self.bodies = {item["id"]: self.world.scene.add(SingleRigidPrim(item["prim_path"],
            name=item["id"], reset_xform_properties=False)) for item in self.manifest["bins"] + self.manifest["products"]
                + self.manifest.get("inventory_products", []) + self.manifest.get("dynamic_distractors", [])}
        self.native_initializations += 1
        with timing_measure("native.setup.world_reset", category="native_setup"):
            self.world.reset()
        self._begin_visual_recording_epoch(cold_stage=True)
        if self.profile.get("id") == "g1_dex3":
            receipt = self.robot.source_initial_joint_defaults_receipt
            if receipt.get("readback_source") != "existing_Core_articulation_native_tensors_after_parent_post_reset":
                raise AdapterError("G1 SDK reset did not provide actual source-coordinate readback")
            self.native_sdk_initial_joint_defaults = copy.deepcopy(receipt)
        self.base.initialize()
        if self.balance_torso is not None:
            self.balance_torso.initialize()
        self.balance_controller = None
        self.base_velocity_target = [0., 0., 0.]
        from ..elevation_station import NativeElevationStation, NativePoseVelocity
        self.elevation_base_encoder = NativePoseVelocity()
        if self.profile.get("id") == "g1_dex3":
            from ..scenes.catalog import sorting_runtime_contract
            runtime = sorting_runtime_contract()["runtime_settings"]["effective"]
            motion, self.balance_limits = runtime["motion"], runtime["physics"]
            occupant_radius, elevated_speed = motion["robot_radius"], motion["loaded_drive_speed"]
        else:
            navigation_file = self.scene / "navigation.json"
            navigation = json.loads(navigation_file.read_text()) if navigation_file.is_file() else {}
            occupant_radius, elevated_speed = navigation.get("robot_radius_m", .42), .15
        from ..elevation_guides import wheel_collider_bindings
        wheel_bindings = (wheel_collider_bindings(self.stage, self.profile)
                          if any(config.get("wheel_guides", {}).get("enabled") is True
                                 for config in self.manifest.get("elevation_stations", {}).values()) else {})
        self.elevation_stations = {identity: NativeElevationStation(self.stage, config,
            clock=lambda: int(self.world.current_time_step_index) * self.dt,
            occupant_radius=occupant_radius, max_elevated_speed=elevated_speed,
            occupant_kind=self.profile.get("id"), feedback=self._elevation_feedback,
            expected_wheel_colliders=wheel_bindings)
            for identity, config in self.manifest.get("elevation_stations", {}).items()}
        self.joint_index = {name: i for i, name in enumerate(self.robot.dof_names)}
        missing = set(self.profile["joints"]) - set(self.joint_index)
        if missing:
            raise AdapterError(f"Imported robot is missing actuators: {sorted(missing)}")
        self.position_targets = dict(zip(self.robot.dof_names, map(float, self.robot.get_joint_positions())))
        self.velocity_targets = {name: 0. for name in self.profile["joint_groups"]["wheels"]}
        for name in self.velocity_targets:
            self.position_targets.pop(name, None)
        self._apply_targets()
        if self.profile.get("id") == "g1_dex3":
            from ..scenes.embodiments import BENCHMARK
            import sys
            for path in (BENCHMARK / "src", BENCHMARK / "vendor"):
                if str(path) not in sys.path:
                    sys.path.insert(0, str(path))
            from logistics_benchmark.runtime.backends.isaac_controller import IsaacG1Controller
            from logistics_benchmark.runtime.session.settings import Settings
            self.balance_controller = IsaacG1Controller(self.robot, self.base, BENCHMARK,
                Settings.load(BENCHMARK / "configs/simulation.toml").physics,
                joint_limits=self.profile["native_robot_manifest"]["joint_limits"])
            self._balance_tick = 0
        self._settle_native_world()
        self.terminal = ToteTerminal(self.spec)
        self.episode = dict(spec)
        self.frames = new_frame_store("tote_rgb")
        self.tool_results = []
        self.depth_frames = new_frame_store("tote_depth")
        if self.video_output:
            from ..tote_video import ToteVideo
            self.video = ToteVideo(self, self.video_output, follow=self.video_follow)
        return {"status": "available", "episode_id": spec["episode_id"],
            "stage_sha256": self.stage_hash, "settle_seconds": self.settle_steps * self.dt,
            "hand_contact_mapping": copy.deepcopy(self.hand_contact_mapping)}

    def _declare_prephysics_joint_state(self):
        """Declare the source stance before World.reset creates native bodies."""
        if self.profile.get("id") != "g1_dex3":
            return
        from logistics_benchmark.runtime.backends.isaac_initial_state import author_initial_joint_state
        self.native_initial_joint_state = author_initial_joint_state(
            self.stage, self.manifest["robot"])

    def _create_robot_articulation(self, articulation_type):
        options = {"prim_path": "/World/Robot", "name": "tote_robot", "reset_xform_properties": False}
        if self.profile.get("id") != "g1_dex3":
            return articulation_type(**options)
        from logistics_benchmark.runtime.backends.isaac_sdk_initial_state import source_initialized_articulation
        return source_initialized_articulation(articulation_type, self.manifest["robot"], **options)

    @timing_measure("native.setup.settle", category="native_setup")
    def _settle_native_world(self):
        # Constructing SingleRigidPrim on the head flushes active PhysX USD
        # changes, which can resynchronize actor poses without a physics tick.
        # Complete sensor assembly before the first settling/encoder sample.
        # The strict same-tick pose check remains active throughout execution.
        if self.render:
            self._initialize_camera()
        for i in range(self.settle_steps):
            for station in self.elevation_stations.values():
                station.step(self.dt)
            self._balance_step()
            timed_physics_step(self.world)
            if self.elevation_stations or self.profile.get("id") == "g1_dex3":
                position, _ = self.base.get_world_pose()
                self.elevation_base_encoder.update(int(self.world.current_time_step_index) * self.dt, position)
            if self.render and i % 16 == 0:
                self.render_frame()

    def _decode_contact_path(self, identity, stage_id=0):
        from pxr import PhysicsSchemaTools
        cache = getattr(self, "_contact_path_cache", None)
        if cache is None:
            cache = self._contact_path_cache = {}
        key = (int(stage_id), int(identity))
        if key not in cache:
            cache[key] = str(PhysicsSchemaTools.intToSdfPath(identity))
        return cache[key]

    @timing_measure("native.recording.contact_callback", category="native_recording")
    def _record_step_contacts(self, headers, data, friction_anchors=()):
        if self._step_contact_reports is None:
            return
        from ..tote_native_journal import copy_contact_report
        try:
            self._step_contact_reports.extend(copy_contact_report(headers, data, friction_anchors, self._decode_contact_path))
            self._step_contact_callbacks += 1
        except Exception as exc:  # noqa: BLE001 - native dispatchers may swallow callback exceptions
            self._step_contact_error = f"{type(exc).__name__}: {exc}"

    def _verify_reconstructed_world(self):
        """Only the trusted host can approve the active world's native readback."""
        gate = getattr(self, "_reconstruction_gate", None)
        if gate is None and getattr(self, "scene_contract", None) is None:
            return None  # Historical standalone scenes retain their existing replay contract.
        try:
            if not callable(gate):
                raise AdapterError("Scene-contract reconstruction requires a native initialization gate")
            receipt = gate(self)
            if not isinstance(receipt, dict) or receipt.get("status") != "passed":
                if not isinstance(receipt, dict):
                    receipt = {"status": "failed", "task_success": False, "failure_class": "feasibility_unknown",
                               "reason": "Native reconstruction gate did not return explicit measured approval"}
                raise NativeReconstructionGateError(receipt)
            return copy.deepcopy(receipt)
        except Exception:
            # A caller catching the exception cannot submit controls to this
            # unapproved world through run_attempt; close_episode still owns it.
            self.episode = None
            raise

    @timing_measure("native.perception.render_frame", category="native_perception")
    def render_frame(self):
        """Render sensors after optional spectator-camera updates, without a tick."""
        if self.video is not None:
            self.video.prepare_render()
        self.world.render()

    @timing_measure("native.control.submit_targets", category="native_control")
    def _apply_targets(self):
        if getattr(self, "balance_controller", None) is not None:
            from logistics_benchmark.runtime.backends.isaac_controller import SIDES
            for side, indices in SIDES.items():
                names = self.profile["joint_groups"][side + "_arm"]
                self.balance_controller.arm_target[indices] = [self.position_targets[n] for n in names]
                self.balance_controller.hand_target[side] = np.asarray([
                    self.position_targets[n] for n in self.profile["joint_groups"][side + "_gripper"]])
            return
        from isaacsim.core.utils.types import ArticulationAction
        for targets, field in ((self.position_targets, "joint_positions"),
                               (self.velocity_targets, "joint_velocities")):
            names = list(targets)
            if names:
                self.robot.apply_action(ArticulationAction(joint_indices=np.asarray([self.joint_index[n] for n in names]),
                    **{field: np.asarray([targets[n] for n in names], dtype=float)}))

    @timing_measure("native.control.balance", category="native_control")
    def _balance_step(self):
        controller = getattr(self, "balance_controller", None)
        if controller is not None:
            if self._balance_tick % 4 == 0:
                controller.control_tick()
            controller.apply_efforts()
            self._balance_tick += 1

    def _native_drive_targets(self, *, efforts_only=False):
        """Read PhysX actuator tensors after submission, before advancing time."""
        if getattr(self, "balance_controller", None) is not None:
            measured = np.asarray(self.robot.get_applied_joint_efforts())
            requested = np.asarray(self.balance_controller.last_requested_efforts)
            submitted = np.asarray(self.balance_controller.last_efforts)
            names = list(self.robot.dof_names)
            if (measured.dtype.name not in {"float32", "float64"} or measured.shape != (len(names),)
                    or requested.shape != measured.shape or submitted.shape != measured.shape
                    or not np.isfinite(measured).all() or not np.isfinite(requested).all()
                    or not np.isfinite(submitted).all()
                    or not np.array_equal(measured, submitted.astype(measured.dtype))):
                raise AdapterError("Native G1 effort readback differs from submitted physical motor torques")
            evidence = {"control_source": "AMO_native_joint_efforts", "native_dtype": measured.dtype.name,
                        "requested_efforts": requested.tolist(), "applied_efforts": measured.tolist()}
            if not efforts_only:
                evidence.update(joint_names=names, position_targets=copy.deepcopy(self.position_targets),
                                velocity_targets={})
            return evidence
        if efforts_only:
            raise AdapterError("Per-step effort readback requires the G1 AMO controller")
        view = self.robot._articulation_view
        if not view.is_physics_handle_valid():
            raise AdapterError("Native drive target handle is unavailable")
        native = view._physics_view
        result = {}
        for key, method in (("position_targets", "get_dof_position_targets"),
                            ("velocity_targets", "get_dof_velocity_targets")):
            values = np.asarray(getattr(native, method)()).reshape(-1).copy()
            requested = getattr(self, key)
            for name, value in requested.items():
                # Compare using the native tensor precision, not a relaxed
                # physical tolerance. The submitted float64 value is stored
                # separately from the actual float32 drive representation.
                if values[self.joint_index[name]] != np.asarray(value, dtype=values.dtype):
                    raise AdapterError("Native drive target differs from submitted value: " + name)
            result[key] = {name: float(values[index]) for name, index in self.joint_index.items()}
        return result

    def _initialize_camera(self):
        from isaacsim.core.prims import SingleRigidPrim
        from isaacsim.sensors.camera import Camera
        from pxr import Gf, UsdGeom

        from ..tiago_camera import tiago_head_camera_mount
        # Native ego camera on the robot head; image readback contains no truth state.
        head = (self.profile.get("native_robot_manifest", {}).get("torso_prim")
                if self.profile.get("id") == "g1_dex3" else None)
        head = head or next((str(p.GetPath()) for p in self.stage.Traverse()
                     if p.GetName() == "head_2_link" and str(p.GetPath()).startswith("/World/Robot/")), None)
        if head is None:
            raise AdapterError("Robot head camera mount is missing")
        path = head + "/EalEgo"
        camera_prim = UsdGeom.Camera.Define(self.stage, path)
        self.camera_mount = SingleRigidPrim(head, name="ego_mount", reset_xform_properties=False)
        self.camera_mount.initialize()
        # The previous +0.10 m optical centre lay inside the source head's
        # convex hull (front X=0.108 m), making native rays self-hit at zero
        # range. This fixed source-axis mount is physically outside the head;
        # scanner rays and depth retain the very same authored extrinsic.
        if self.profile.get("id") == "g1_dex3":
            existing = self.stage.GetPrimAtPath(self.profile["native_robot_manifest"]["camera_prim"])
            cache = UsdGeom.XformCache()
            self.camera_local = np.asarray(cache.GetLocalToWorldTransform(existing)
                * cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(head)).GetInverse()).T
            from ..g1_camera import g1_tote_camera_mount
            self.camera_local = g1_tote_camera_mount(self.camera_local)
        else:
            self.camera_local = tiago_head_camera_mount()
        camera_prim.AddTransformOp().Set(Gf.Matrix4d(self.camera_local.T.tolist()))
        camera_prim.CreateFocalLengthAttr(18.)
        camera_prim.CreateHorizontalApertureAttr(20.955)
        camera_prim.CreateVerticalApertureAttr(20.955 * 480 / 640)
        # USD Camera's fallback near plane is 1 metre, which clips a real
        # floor parcel at a .48m stand-off. Use an explicit RGB-D sensor range.
        camera_prim.CreateClippingRangeAttr(Gf.Vec2f(.02, 30.))
        self.camera = Camera(prim_path=path, resolution=(640, 480), annotator_device="cpu")
        self.camera.initialize()
        from ..tote_rgbd import NativeHeadDepth
        self.rgbd = NativeHeadDepth(self.camera, self.camera_local)
        if self.profile.get("id") == "g1_dex3":
            self.rgbd.calibration.update(head_link_name="torso_link",
                runtime_pose_source="G1_source_torso_FK_and_actor_pelvis_odometry",
                extrinsic_source="source_sensor_height_outside_native_head_hull_with_fixed_10_degree_downward_tote_view")
        for _ in range(24):
            self.render_frame()

    def _read_body(self, identity):
        body = self.bodies[identity]
        position, wxyz = body.get_world_pose()
        return {"position": position.tolist(), "quaternion_xyzw": [*map(float, wxyz[1:]), float(wxyz[0])],
            "linear_velocity": body.get_linear_velocity().tolist(),
            "angular_velocity": body.get_angular_velocity().tolist()}

    def _other_contacts(self, root):
        for a, b in self.contacts:
            if a == root or a.startswith(root + "/"):
                yield b
            elif b == root or b.startswith(root + "/"):
                yield a

    def _elevation_feedback(self):
        """Declared machine contact switch and robot odometry, from native state."""
        position, quaternion = self.base.get_world_pose()
        encoded = self.elevation_base_encoder.update(int(self.world.current_time_step_index) * self.dt, position)
        return {"position_xyz": list(map(float, position)),
                "quaternion_xyzw": [*map(float, quaternion[1:]), float(quaternion[0])],
                "velocity_xyz": encoded["velocity_xyz"], "velocity_ready": encoded["ready"],
                "support_contacts": list(self._other_contacts("/World/Robot")),
                "contact_pairs": tuple(self.contacts)}

    @timing_measure("native.state.observation", category="native_state")
    def _observation(self, attempt_id, epoch, tick):
        bins, products = {}, {}
        for item in self.manifest["bins"]:
            identity = item["id"]
            state = self._read_body(identity)
            others = set(self._other_contacts(item["prim_path"]))
            state["held_by"] = gripper_contacts(others, self.profile)
            state["support_id"] = None
            for region_id, region in self.manifest["regions"].items():
                if self.spec["goal"].get("targets") and region_id == "target_slot":
                    continue
                path = region.get("support_prim_path", region.get("prim_path"))
                if path and any(other == path or other.startswith(path + "/") for other in others):
                    if self.spec["goal"].get("targets"):
                        from ..tasks.tote_exchange import _region_contains
                        point = list(state["position"])
                        reserve_regions = {row["reserve_id"] for row in self.spec["goal"]["targets"]}
                        if region_id in reserve_regions:
                            point[2] = region["center_xyz"][2]
                        if not _region_contains(point, region):
                            continue
                    state["support_id"] = region_id
            # Stack membership is a native contact chain anchored to the reserve pallet.
            bins[identity] = state
        reserve = self.spec["goal"]["reserve_id"]
        spares = self.spec["goal"]["spare_bin_ids"]
        reserve_ids = {reserve, *(row["reserve_id"] for row in self.spec["goal"].get("targets", []))}
        for _ in spares:
            for item in self.manifest["bins"]:
                if item["id"] not in spares or bins[item["id"]]["support_id"] is not None:
                    continue
                others = set(self._other_contacts(item["prim_path"]))
                for sibling in self.manifest["bins"]:
                    if (sibling["id"] in spares and bins[sibling["id"]]["support_id"] in reserve_ids
                            and any(path.startswith(sibling["prim_path"] + "/") for path in others)):
                        bins[item["id"]]["support_id"] = bins[sibling["id"]]["support_id"]
        # None means no external support, not merely "no named task region".
        # Conservatively retain contacts with the floor, other fixtures or totes;
        # otherwise a gripper pushing a tote across the floor could count as carry.
        cargo_roots = [item["prim_path"] for item in self.manifest["products"] + self.manifest.get("inventory_products", [])]
        for item in self.manifest["bins"]:
            if bins[item["id"]]["support_id"] is not None:
                continue
            external = [path for path in self._other_contacts(item["prim_path"])
                        if not path.startswith("/World/Robot/")
                        and not any(path == root or path.startswith(root + "/") for root in cargo_roots)]
            if external:
                bins[item["id"]]["support_id"] = "external_contact:" + min(external)
        for item in self.manifest["products"]:
            state = self._read_body(item["id"])
            product_contacts = sorted(set(self._other_contacts(item["prim_path"])))
            state["held_by"] = gripper_contacts(product_contacts, self.profile)
            state["contact_prim_paths"] = product_contacts
            # Rigid cargo has no damage model; falling outside the facility is unrecoverable.
            state.update(damaged=False, recoverable=state["position"][2] > -.1
                and abs(state["position"][0]) < 6 and abs(state["position"][1]) < 5)
            products[item["id"]] = state
        pos, quat = self.base.get_world_pose()
        support_height, support_source = 0., "facility_ground"
        if self.profile.get("id") == "g1_dex3":
            from ..elevation_station import inside_deck
            for identity, station in getattr(self, "elevation_stations", {}).items():
                measured = station.state()
                if inside_deck(pos, station.config, margin=0.) and measured["valid"]:
                    support_height = measured["deck_position_xyz"][2] + station.config["dimensions_xyz"][2] / 2
                    support_source = identity + ":native_deck_pose_and_projected_footprint"
        torso = getattr(self, "balance_torso", None)
        torso_quat = torso.get_world_pose()[1] if torso is not None else None
        balance = robot_balance_state(self.profile.get("id", "pal_tiago_dual"), pos, quat,
            torso_quaternion=torso_quat, support_height_m=support_height,
            limits=getattr(self, "balance_limits", None))
        balance["support_source"] = support_source
        joint_positions = self.robot.get_joint_positions().tolist()
        joint_velocities = self.robot.get_joint_velocities().tolist()
        base_linear = self.base.get_linear_velocity().tolist()
        base_angular = self.base.get_angular_velocity().tolist()
        finite = np.isfinite(np.asarray([*pos, *quat, *joint_positions, *joint_velocities,
            *base_linear, *base_angular, *(torso_quat if torso_quat is not None else [])])).all()
        sample_id = f"{attempt_id}_s{tick:07d}"
        actor = {"joint_names": list(self.robot.dof_names), "joint_positions": joint_positions,
            "joint_velocities": joint_velocities,
            "terminal_results": copy.deepcopy(self.tool_results),
            "sim_time": float(self.world.current_time)}
        # An explicit ideal base odometry sensor, independent of cargo truth.
        # It is disclosed as noise-free, not inferred visual localization.
        actor["odometry"] = {"position_xyz": pos.tolist(),
            "quaternion_xyzw": [*map(float, quat[1:]), float(quat[0])],
            "linear_velocity": base_linear,
            "angular_velocity": base_angular,
            "sensor_model": "ideal_native_base_odometry", "noise_enabled": False}
        if getattr(self, "elevation_stations", None) or self.profile.get("id") == "g1_dex3":
            encoded = self.elevation_base_encoder.update(int(self.world.current_time_step_index) * self.dt, pos)
            actor["odometry"]["pose_window_velocity_xyz"] = encoded["velocity_xyz"]
            actor["odometry"]["pose_window_seconds"] = encoded["window_seconds"]
            actor["odometry"]["pose_window_ready"] = encoded["ready"]
        rgb = None
        if self.camera is not None:
            pixels = np.asarray(self.camera.get_rgba(device="cpu"))
            if pixels.shape == (480, 640, 4):
                image_ref = f"media/ego/{sample_id}.png"
                self.frames.append((image_ref, pixels[:, :, :3].astype(np.uint8).copy()))
                rgb = self.frames[-1][1]
                actor["ego_image"] = {"ref": image_ref, "physics_tick": int(self.world.current_time_step_index)}
                if getattr(self, "rgbd", None) is not None:
                    actor["camera_calibration"] = copy.deepcopy(self.rgbd.calibration)
                    depth = self.rgbd.capture()
                    if depth is not None:
                        depth_ref = f"media/depth/{sample_id}.npy"
                        self.depth_frames.append((depth_ref, depth))
                        actor["ego_depth"] = {"ref": depth_ref,
                            "physics_tick": int(self.world.current_time_step_index),
                            "depth_model": "distance_to_image_plane", "unit": "metre",
                            "valid_fraction": float(np.mean(np.isfinite(depth) & (depth > 0)))}
        world = {"physics_valid": bool(finite), "robot_fallen": balance["robot_fallen"],
            "robot_balance": balance,
            "tote_exchange": {"schema": "fede.eal.tote_exchange.world.v1", "bins": bins,
                "products": products, "terminal_receipts": copy.deepcopy(self.terminal.receipts)},
            "robot_base_position": pos.tolist(), "contact_pairs": [list(x) for x in sorted(self.contacts)],
            "robot_base_quaternion_xyzw": [*map(float, quat[1:]), float(quat[0])],
            "joint_names": list(self.robot.dof_names), "joint_positions": joint_positions,
            "joint_velocities": joint_velocities,
            "controller_state": {"position_targets": copy.deepcopy(self.position_targets),
                "velocity_targets": copy.deepcopy(self.velocity_targets)},
            "inventory_products": {item["id"]: self._read_body(item["id"])
                for item in self.manifest.get("inventory_products", [])},
            "damage_model": "rigid_goods_no_fracture_model"}
        if getattr(self, "hand_contact_window", None) is not None:
            world["native_hand_object_contact"] = self.hand_contact_window.report()
        if getattr(self, "elevation_stations", None):
            states = {identity: station.state() for identity, station in self.elevation_stations.items()}
            world["elevation_stations"] = states
            actor["elevation_stations"] = {identity: {
                key: row[key] for key in ("position_m", "velocity_m_s", "valid", "target_m",
                                         "docking_margin_m", "max_elevated_base_speed_m_s",
                                         "machine_phase", "machine_home", "deck_contact", "ready_to_elevate",
                                         "operation_ready", "guides_open", "guides_ready", "guide_mode",
                                         "guide_heading_rad", "guide_docking_corridor_y_m",
                                         "guide_max_reference_travel_m", "guide_reference_rate_m_s") if key in row}
                for identity, row in states.items()}
            world["physics_valid"] = world["physics_valid"] and all(row["valid"] for row in states.values())
        if getattr(self, "scene_contract", None) is not None:
            world["dynamic_distractors"] = {item["id"]: self._read_body(item["id"])
                for item in self.manifest.get("dynamic_distractors", [])}
            for state in [*bins.values(), *products.values(), *world["inventory_products"].values(),
                          *world["dynamic_distractors"].values()]:
                for key in ("position", "quaternion_xyzw", "linear_velocity", "angular_velocity"):
                    world["physics_valid"] = world["physics_valid"] and bool(np.isfinite(state[key]).all())
        physics_tick = int(self.world.current_time_step_index)
        canonical_time = physics_tick / float(self.manifest["physics_hz"])
        # Kit integrates its exposed time using a float32 timestep. Keep that
        # value for provenance while the frozen clock uses measured native
        # ticks and the declared rate, including exact sampling-gap boundaries.
        world["clock"] = {"source": "native_physics_tick_over_frozen_rate",
                          "physics_hz": self.manifest["physics_hz"],
                          "engine_time_seconds": float(self.world.current_time)}
        from ..native_visual_capture import tote_visual_pose_sample
        world.update(tote_visual_pose_sample(self, canonical_time, world))
        actor["sim_time"] = canonical_time
        sample = ObservationSample(sample_id, attempt_id, epoch, tick,
            physics_tick, canonical_time, world, actor,
            {"world_fact": True, "joint_state": True, "ego_rgb": "ego_image" in actor,
                "ego_depth": "ego_depth" in actor}).to_dict()
        if getattr(self, "video", None) is not None:
            self.video.capture(sample, rgb)
        if getattr(self, "live_evidence", None) is not None:
            self.live_evidence.observe(sample)
        return sample

    def actor_policy_observation(self, sample):
        """Copy recorded actor metadata and its actual camera pixels for control.

        This is the explicit robot-only projection for online runtime and the
        sensor side of a pinned reference integration. Offline generation uses
        data_engine_observation so both recorded channels remain accessible.
        """
        actor = copy.deepcopy(sample["robot_observable"])
        for key, frames, array_key in (("ego_image", getattr(self, "frames", []), "ego_rgb"),
                ("ego_depth", getattr(self, "depth_frames", []), "ego_depth_m")):
            if actor.get(key):
                ref = actor[key]["ref"]
                for frame_ref, pixels in reversed(frames):
                    if frame_ref == ref:
                        actor[array_key] = pixels.copy()
                        break
        return actor

    def data_engine_observation(self, sample):
        """Detached full task state with separate world and robot channels.

        Read access includes native facts and authored scene/controller
        geometry. The returned structure has no live simulator handles or
        state setters and cannot mutate retained native evidence.
        """
        from ..information_access import information_contract
        scene = {"manifest": self._scene_manifest_view(),
                 "scene_contract": self._scene_contract_view(),
                 "authored_workcell_task": self._offline_workcell_task()}
        if getattr(self, "stage_path", None) is not None:
            scene["compiled_stage"] = {"path": str(self.stage_path),
                "sha256": "sha256:" + self.stage_hash,
                "package_root": str(getattr(self, "scene_package", self.scene)),
                "access": "read_only_authored_geometry"}
        return {"agent_profile": "offline_data_engine", "information_contract": information_contract(),
            "sample_id": sample["sample_id"], "physics_tick": sample["physics_tick"],
            "sim_time": sample["sim_time"],
            "world_fact": copy.deepcopy(sample["world_fact"]),
            "robot_observable": self.actor_policy_observation(sample),
            "scene": scene,
            "task": copy.deepcopy(self.spec),
            "controller_geometry": {"robot_profile": copy.deepcopy(self.profile),
                "position_targets": copy.deepcopy(self.position_targets),
                "velocity_targets": copy.deepcopy(self.velocity_targets)}}

    def _scene_manifest_view(self):
        """Return a detached authored manifest using the cached JSON bytes."""
        return self._authored_view("manifest", lambda: getattr(self, "manifest", {}))

    def _scene_contract_view(self):
        """Return complete compiled metadata without sharing mutable evidence."""
        return self._authored_view("scene_contract", lambda: getattr(self, "scene_contract", None))

    def _authored_view(self, name, build):
        # These inputs are JSON sidecars fixed at construction. Parsing cached
        # bytes avoids Python's recursive deepcopy and repeated disk reads,
        # while preserving ordinary mutable, fully detached policy inputs.
        cache = getattr(self, "_authored_json_cache", None)
        if cache is None:
            cache = self._authored_json_cache = {}
        if name not in cache:
            cache[name] = json.dumps(build(), ensure_ascii=False, allow_nan=False)
        return json.loads(cache[name])


    def _offline_workcell_task(self):
        """Expose authored planning geometry only in the offline read channel.

        This does not enable the engineering-reference execution role or alter
        the public task supplied to an ASPIRE/online callback. Minimal backend
        fixtures can lack a compiled map; record exactly which inputs are
        absent rather than inventing geometry or silently removing access.
        """
        missing = []
        for owner, fields in (("spec", ("task_id", "goal", "regions", "bin_geometry")),
                ("manifest", ("physics_hz", "bins", "variant", "seed"))):
            value = getattr(self, owner, None)
            missing.extend(owner + "." + field for field in fields
                if not isinstance(value, dict) or field not in value)
        if not hasattr(self, "scene"):
            missing.append("scene")
        if missing:
            return {"available": False, "reason": "native_authored_workcell_inputs_missing",
                "missing_fields": missing}
        return self._authored_view("workcell_task", lambda: self._public_task(include_workcell=True))

    @timing_span("native.policy", category="native_execution")
    def run_attempt(self, request):
        if self.episode is None:
            raise AdapterError("Episode is not initialized")
        from ..native_journal_codec import validate_codec
        journal_codec = validate_codec(request.get("journal_codec", "jsonl"))
        from ..information_access import information_contract, resolve_request_profile
        from ..policy_rejection import NativePolicyRejected, elevation_motion_stop
        from ..elevation_station import ElevationInterlockRejected

        agent_profile = resolve_request_profile(request)
        if agent_profile == "aspire_reference" and request.get("reference_workcell_map", False):
            raise ValueError("ASPIRE pinned boundary cannot enable the engineering reference workcell map")
        access = information_contract(agent_profile)
        channels = access["delivered_channels"]
        attempt, epoch = request["attempt_id"], int(request.get("branch_epoch", 0))
        commands = copy.deepcopy(request.get("actions", []))
        policy = request.get("policy")
        if policy is not None and not callable(policy):
            raise AdapterError("policy must accept the selected observation profile and task")
        if policy is not None and commands:
            raise AdapterError("Choose policy or precomputed actuator commands")
        if not commands and policy is None:
            raise AdapterError("Native attempt needs explicit actuator commands")
        engineering_reference = request.get("reference_workcell_map") is True or request.get("engineering_reference") is True
        preflight_rejection = None
        try:
            clipped = [validate_command(dict(row), self.profile,
                physics_hz=getattr(self, "manifest", {}).get("physics_hz", 1. / self.dt)) for row in commands]
        except (ValueError, TypeError) as exc:
            clipped = []
            preflight_rejection = NativePolicyRejected(str(exc))
        from ..native_budget import (freeze_budget, native_action_limit, NativeBudgetGuard,
                                    NativeBudgetExceeded, activate_native_budget_guard)
        budget = freeze_budget(request, self.episode)
        guard = NativeBudgetGuard(budget) if budget else None
        if guard is not None:
            guard.agent_profile = access["agent_profile"]
        self.budget_guard = guard
        try:
            limit = native_action_limit(request, self.episode) if policy else len(commands)
        except ValueError as exc:
            raise AdapterError(str(exc)) from exc
        if not preflight_rejection and budget is not None and commands and (len(commands) > budget["native_commands"]
                or sum(row["hold_ticks"] for row in clipped) > budget["physics_ticks"]):
            preflight_rejection = NativePolicyRejected("precomputed actuator program cannot fit the frozen native budget",
                kind="budget_exhausted", stage="preflight_budget")
        if not policy and budget is None and len(commands) > MAX_ATTEMPT_ACTIONS:
            raise AdapterError(f"max_actions must be between 1 and {MAX_ATTEMPT_ACTIONS}")
        # Initialization probes and task/replay attempts are distinct recording
        # epochs. The same backend may have just opened a new cold World; do
        # not carry a previous epoch's sparse sampling clock or cached poses.
        self._begin_visual_recording_epoch()
        judge = ToteExchangeEvaluator(self.spec, attempt_id=attempt, branch_epoch=epoch)
        observations = [self._observation(attempt, epoch, 0)]
        judge.observe(observations[-1])
        from ..environment_actuator_evidence import collect_profiles,read_state,make_evidence
        stations=getattr(self,"elevation_stations",{})
        try:
            environment_profiles,_=collect_profiles(stations,getattr(self,"manifest",{}).get("elevation_stations",{}) or {})
            environment_initial=read_state(stations,environment_profiles) if environment_profiles else None
            environment_evidence=(make_evidence(environment_profiles,environment_initial,
                initial_physics_tick=observations[0]["physics_tick"]) if environment_profiles else None)
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            raise AdapterError("Native environment actuator initialization evidence failed: "+str(exc)) from exc
        previous_environment_state=environment_initial
        rejection = (preflight_rejection.record(tick=observations[-1]["physics_tick"], action_index=0,
            attributable_to_agent=not engineering_reference) if preflight_rejection else None)
        if preflight_rejection:
            limit = 0
        prefix_source = request.get("_verified_prefix_source")
        prefix_boundary = request.get("_prefix_boundary")
        if prefix_source is not None:
            from ..tote_replay import compare_native_prefix
            compare_native_prefix(prefix_source, observations, judge, self.spec, check_history=False)
        actions, tick, consumed_samples = [], 0, []
        self.attempt_evidence = {"attempt_id": attempt, "branch_epoch": epoch,
            "agent_profile": agent_profile, "condition_id": access["condition_id"],
            "information_contract": access,
            "policy_observation_channels": channels if policy is not None else [],
            "observations": observations, "actions": actions,
            "policy_observation_sample_ids": consumed_samples,
            "status": "running", "completed_physics_ticks": 0}
        journal = None
        if getattr(self, "scene_contract", None) is not None and getattr(self, "live_evidence", None) is not None:
            from ..tote_native_journal import ToteNativeJournal
            from ..native_journal_codec import validate_codec, journal_filename
            journal = ToteNativeJournal(self.live_evidence.output / attempt / f"epoch_{epoch:04d}" / journal_filename(journal_codec), codec=journal_codec)
            self.native_journal = journal
            self.attempt_evidence["native_step_journal"] = str(journal.path)
        if environment_profiles and journal is None:
            raise AdapterError("Required native environment motors need a durable per-tick journal before execution")
        budget_stop = None
        from ..policy_feedback import LivePolicyFeedback
        live_feedback = LivePolicyFeedback()
        for index in range(limit):
            if prefix_source is None and judge.result()["termination_recommended"]:
                break
            pre = observations[-1]
            if guard:
                try:
                    guard.check_wall()
                except NativeBudgetExceeded as exc:
                    budget_stop = str(exc)
                    break
            if policy is not None:
                actor = (self.data_engine_observation(pre) if agent_profile == "offline_data_engine"
                         else self.actor_policy_observation(pre))
                consumed_samples.append(pre["sample_id"])
                public_task = self._public_task(include_workcell=request.get("reference_workcell_map", False))
                try:
                    with activate_native_budget_guard(guard):
                        requested = copy.deepcopy(policy(actor, public_task))
                except NativeBudgetExceeded as exc:
                    budget_stop = str(exc)
                    break
                except (ValueError, TypeError, KeyError, IndexError, SyntaxError, NameError, AttributeError, ZeroDivisionError) as exc:
                    if any(str(exc).startswith(text) for text in ("privileged field leaked", "offline Data Engine requires separate",
                            "policy actor observation must", "public task must")):
                        raise  # A broken observation boundary is infrastructure.
                    if live_feedback.rejected(policy, exc, None, task="tote_exchange",
                            tick=pre["physics_tick"], action_index=len(actions),
                            physics_unchanged=int(self.world.current_time_step_index) == pre["physics_tick"]):
                        continue
                    kind = "invalid_policy_action" if "invalid_policy_action:" in str(exc) else "policy_program_error"
                    rejection = NativePolicyRejected(str(exc), kind=kind, stage="callback").record(
                        tick=pre["physics_tick"], action_index=len(actions), attributable_to_agent=not engineering_reference)
                    break
                if requested is None:
                    break
                try:
                    command = validate_command(requested, self.profile,
                        physics_hz=getattr(self, "manifest", {}).get("physics_hz", 1. / self.dt))
                except (ValueError, TypeError) as exc:
                    if live_feedback.rejected(policy, exc, requested, task="tote_exchange",
                            tick=pre["physics_tick"], action_index=len(actions), physics_unchanged=True):
                        continue
                    rejection = NativePolicyRejected(str(exc)).record(tick=pre["physics_tick"],
                        action_index=len(actions), attributable_to_agent=not engineering_reference)
                    break
            else:
                requested, command = commands[index], clipped[index]
            if guard:
                try:
                    guard.before_command(command["hold_ticks"])
                except NativeBudgetExceeded as exc:
                    budget_stop = str(exc)
                    break
            try:
                rejection_stage = "elevation_motion_guard"
                for station in getattr(self, "elevation_stations", {}).values():
                    position, _ = self.base.get_world_pose()
                    encoded = self.elevation_base_encoder.update(pre["physics_tick"] * self.dt, position)
                    station.check_motion(position, encoded["velocity_xyz"])
                rejection_stage = "elevation_request"
                if "elevation_target_m" in command:
                    stations = getattr(self, "elevation_stations", {})
                    if "shelf_lift" not in stations:
                        if getattr(self, "manifest", {}).get("elevation_stations", {}).get("shelf_lift"):
                            raise AdapterError("authored shelf elevation station is missing at runtime")
                        raise NativePolicyRejected("this scene has no physical shelf elevation station", stage="elevation_request")
                    import math
                    is_new_target = not math.isclose(command["elevation_target_m"], stations["shelf_lift"].target,
                                                       rel_tol=0., abs_tol=1e-9)
                    proposed_velocity = {**self.velocity_targets, **command["joint_velocities"]}
                    if is_new_target and (any(abs(value) > .001 for value in proposed_velocity.values())
                            or any(abs(value) > .001 for value in command.get("base_velocity", getattr(self, "base_velocity_target", [0., 0., 0.])))):
                        raise NativePolicyRejected("stop base motor targets before commanding elevation", stage="elevation_request")
                    actor = pre["robot_observable"]["odometry"]
                    encoded = self.elevation_base_encoder.update(pre["physics_tick"] * self.dt, actor["position_xyz"])
                    if type(encoded["ready"]) is not bool:
                        raise AdapterError("elevation docking encoder readiness is unknown")
                    if is_new_target and encoded["ready"] is False:
                        raise NativePolicyRejected("elevation docking encoder has not completed its physical observation window", stage="elevation_request")
                    from ..elevation_station import validate_elevation_command
                    try:
                        validate_elevation_command(command["elevation_target_m"], stations["shelf_lift"].config)
                    except ValueError as exc:
                        raise NativePolicyRejected(str(exc), stage="elevation_request") from exc
                    stations["shelf_lift"].request(command["elevation_target_m"],
                        robot_position=actor["position_xyz"], robot_velocity=encoded["velocity_xyz"],
                        support_contacts=list(self._other_contacts("/World/Robot")),
                        held_totes=[row for row in pre["world_fact"]["tote_exchange"]["bins"].values()
                                    if row.get("held_by")])
            except (NativePolicyRejected, ElevationInterlockRejected) as exc:
                if guard:
                    guard.cancel_unapplied_command(command["hold_ticks"])
                typed = exc if isinstance(exc, NativePolicyRejected) else NativePolicyRejected(str(exc), stage=rejection_stage)
                rejection = typed.record(tick=pre["physics_tick"], action_index=len(actions), attributable_to_agent=not engineering_reference)
                break
            if journal:
                journal.write("begin", index, pre["physics_tick"], pre_sample_id=pre["sample_id"], requested=requested, clipped=command)
            self.position_targets.update(command["joint_positions"])
            self.velocity_targets.update(command["joint_velocities"])
            if "base_velocity" in command:
                self.base_velocity_target = list(command["base_velocity"])
                self.balance_controller.velocity(*command["base_velocity"])
            self._apply_targets()
            if "terminal" in command:
                self._terminal_action(command["terminal"], pre)
            if journal:
                journal.write("applied", index, pre["physics_tick"],
                              native_drive_targets=self._native_drive_targets(),
                              environment_drive_targets={identity: station.state() for identity, station
                                  in getattr(self, "elevation_stations", {}).items()},
                              terminal_results=copy.deepcopy(self.tool_results))
            completed_hold, early_stop = 0, None
            if getattr(self, "hand_contact_window", None) is not None:
                self.hand_contact_window.begin(int(self.world.current_time_step_index))
            for _ in range(command["hold_ticks"]):
                if journal:
                    before_tick = int(self.world.current_time_step_index)
                    self._step_contact_reports, self._step_contact_callbacks = [], 0
                    self._step_contact_error = None
                for station_id, station in getattr(self, "elevation_stations", {}).items():
                    position, _ = self.base.get_world_pose()
                    encoded = self.elevation_base_encoder.update(int(self.world.current_time_step_index) * self.dt, position)
                    try:
                        station.check_motion(position, encoded["velocity_xyz"])
                    except ElevationInterlockRejected as exc:
                        if completed_hold == 0:
                            raise AdapterError("native interlock changed without a physical step after command submission") from exc
                        early_stop = elevation_motion_stop(station_id, station, position, encoded["velocity_xyz"],
                            int(self.world.current_time_step_index), exc)
                        rejection = NativePolicyRejected(str(exc), stage="elevation_motion_guard").record(
                            tick=int(self.world.current_time_step_index), action_index=len(actions),
                            attributable_to_agent=not engineering_reference)
                        rejection["native_guard"] = early_stop
                        break
                    station.step(self.dt)
                if early_stop:
                    break
                environment_actuator_state=None
                if environment_profiles:
                    try:
                        environment_actuator_state=read_state(stations,environment_profiles,
                            previous=previous_environment_state,dt=self.dt)
                    except (ValueError,TypeError,KeyError,AttributeError) as exc:
                        raise AdapterError("Native environment actuator pre-step readback failed: "+str(exc)) from exc
                self._balance_step()
                native_effort_state = (self._native_drive_targets(efforts_only=True)
                    if journal and getattr(self, "balance_controller", None) is not None else None)
                timed_physics_step(self.world)
                completed_hold += 1
                if environment_actuator_state is not None:
                    previous_environment_state=environment_actuator_state
                if journal:
                    if self._step_contact_error:
                        raise AdapterError("Native contact report copy failed: " + self._step_contact_error)
                    after_tick = int(self.world.current_time_step_index)
                    if after_tick != before_tick + 1:
                        raise AdapterError("Native step did not advance exactly one physics tick")
                    step_clock = {"sim_time": float(self.world.current_time)}
                    if getattr(self, "native_step_clock", None) is not None:
                        from ..native_step_clock import capture as capture_step_clock
                        step_clock = capture_step_clock(after_tick, self.manifest["physics_hz"], float(self.world.current_time))
                    journal.write("step", index, after_tick, **step_clock,
                                  dt=self.dt, contact_reports=self._step_contact_reports,
                                  contact_callback_count=self._step_contact_callbacks,
                                  contact_coverage="reported" if self._step_contact_callbacks else "no_callback_unknown",
                                  **({"environment_actuator_state": environment_actuator_state}
                                     if environment_actuator_state is not None else {}),
                                  **({"native_effort_state": native_effort_state} if native_effort_state is not None else {}))
                    if getattr(self, "hand_contact_window", None) is not None:
                        self.hand_contact_window.observe(after_tick, self.dt, self._step_contact_reports,
                                                         self._step_contact_callbacks)
                    self._step_contact_reports = None
            native_stop = early_stop
            if native_stop is None:
                # Also inspect the last advanced tick: an ending/terminal policy
                # must not skip the final elevated-base safety boundary.
                for station_id, station in getattr(self, "elevation_stations", {}).items():
                    position, _ = self.base.get_world_pose()
                    encoded = self.elevation_base_encoder.update(int(self.world.current_time_step_index) * self.dt, position)
                    try:
                        station.check_motion(position, encoded["velocity_xyz"])
                    except ElevationInterlockRejected as exc:
                        native_stop = elevation_motion_stop(station_id, station, position, encoded["velocity_xyz"],
                            int(self.world.current_time_step_index), exc)
                        rejection = NativePolicyRejected(str(exc), stage="elevation_motion_guard").record(
                            tick=int(self.world.current_time_step_index), action_index=len(actions),
                            attributable_to_agent=not engineering_reference)
                        rejection["native_guard"] = native_stop
                        break
            if self.render:
                self.render_frame()
            tick += completed_hold
            if guard:
                guard.after_command(completed_hold, reserved_ticks=command["hold_ticks"])
            post = self._observation(attempt, epoch, tick)
            if post["physics_tick"] - pre["physics_tick"] != completed_hold:
                raise AdapterError("Native physics advanced by a different number of ticks than requested")
            if native_stop:
                from ..policy_rejection import validate_elevation_motion_stop
                validate_elevation_motion_stop(native_stop, tick=post["physics_tick"], post=post)
            observations.append(post)
            with timing_measure("native.evaluator.observe", category="native_evaluation") as measured:
                judge.observe(post)
                measured["metrics"]["observations_evaluated"] = 1
            applied_command = {**command, "hold_ticks": completed_hold}
            actions.append(NativeAction(len(actions), attempt, epoch, pre["local_tick"], pre["physics_tick"],
                pre["sample_id"], post["sample_id"], requested, command, applied_command,
                hold_ticks=completed_hold, error_ref=(f"{journal.path.name}#early_stop:{index}" if journal else
                    "execution_result.json#/" + ("reference_rejection" if engineering_reference else "policy_failure") + "/native_guard")
                    if early_stop else None).to_dict())
            if journal:
                journal.write("commit", index, post["physics_tick"], post_sample_id=post["sample_id"],
                              action_sha256=sha256(actions[-1]),
                              **({"executed_hold_ticks": completed_hold, "early_stop": early_stop} if early_stop else {}))
            if getattr(self, "live_evidence", None) is not None:
                self.live_evidence.action(actions[-1])
            self.attempt_evidence["completed_physics_ticks"] = tick
            if prefix_source is not None and index < prefix_boundary:
                compare_native_prefix(prefix_source, observations, judge, self.spec,
                                      check_history=index + 1 == prefix_boundary,
                                      native_journal_path=journal.path if journal else None,
                                      environment_actuator_evidence=environment_evidence,
                                      native_actions=actions)
                if index + 1 == prefix_boundary and judge.result()["termination_recommended"]:
                    raise AdapterError("Cannot branch from a terminal or invalid source prefix")
            if native_stop:
                break
        finalize_program = getattr(policy, "finalize_native_program", None)
        if callable(finalize_program):
            finalize_program()
        with timing_measure("native.evaluator.final_result", category="native_evaluation"):
            judgement = judge.result()
        if (policy is not None and guard is not None and budget_stop is None and rejection is None
                and guard.used["native_commands"] == budget["native_commands"]
                and judgement["status"] != "infrastructure_incomplete"
                and not judgement["termination_recommended"] and not judgement["task_success"]):
            # The callback loop can end exactly at its frozen command ceiling.
            # Check capacity without submitting a policy call or physical work;
            # the guard records the same stop as an attempted next command.
            try:
                guard.before_command(0)
            except NativeBudgetExceeded as exc:
                budget_stop = str(exc)
        task_success = judgement["task_success"] and rejection is None
        status = "infra_error" if judgement["status"] == "infrastructure_incomplete" else "valid"
        if not actions and status != "infra_error":
            status = "invalid_vacuous"
            task_success = False
        if status == "infra_error":
            rejection = None
        generation_failure = (rejection if rejection is not None else {
            "schema": "fede.eal.policy_rejection.v1", "kind": "budget_exhausted" if budget_stop else "policy_no_action",
            "stage": "before_native_execution", "reason": budget_stop or "program emitted no native action",
            "physics_tick": observations[-1]["physics_tick"], "next_action_index": 0,
            "attributable_to_agent": True}) if not actions and status != "infra_error" and not engineering_reference else None
        self.attempt_evidence["status"] = status
        if journal:
            journal.close()
            from ..scenes.contracts import file_sha256
            from ..tote_native_journal import SCHEMA
            journal_reference = {"path": journal.path.name, "sha256": file_sha256(journal.path),
                                 "schema": SCHEMA, "committed_actions": len(actions)}
            if journal.codec != "jsonl":
                journal_reference["codec"] = journal.codec
        outcome = ("episode_recovery_success" if judgement["recovered_success"] else "first_success") if task_success else "complete_fail"
        return {"attempt_id": attempt, "status": status, "outcome": outcome, "task_success": task_success,
            "metadata": {"hand_contact_mapping": copy.deepcopy(getattr(self, "hand_contact_mapping", {})),
                **({"native_initial_joint_state": copy.deepcopy(self.native_initial_joint_state)}
                   if getattr(self, "native_initial_joint_state", None) is not None else {}),
                **({"native_sdk_initial_joint_defaults": copy.deepcopy(self.native_sdk_initial_joint_defaults)}
                   if getattr(self, "native_sdk_initial_joint_defaults", None) is not None else {})},
            "execution_role": "engineering_reference" if engineering_reference else "agent",
            "valid_for_metrics": status == "valid" and not engineering_reference,
            **({"reference_rejection" if engineering_reference else "policy_failure": rejection,
                "failure_class": "reference_controller_rejected" if engineering_reference else rejection["kind"],
                "terminal_reason": rejection["reason"],
                } if rejection else {}),
            **({"generation_failure": generation_failure} if generation_failure is not None else {}),
            **({"native_budget_enforcement": guard.report()} if guard else {}),
            **({"failure_class": "budget_exhausted", "terminal_reason": budget_stop} if budget_stop else {}),
            "agent_profile": agent_profile,
            "condition_id": access["condition_id"], "information_contract": access,
            "policy_observation_channels": channels if policy is not None else [],
            **({"native_step_journal": journal_reference, "native_step_journal_path": str(journal.path)} if journal else {}),
            **({"environment_actuator_evidence": environment_evidence} if environment_evidence is not None else {}),
            "observations": observations, "actions": actions, "events": judgement["events"],
            "policy_observation_consumed": policy is not None,
            "policy_observation_sample_ids": consumed_samples,
            "judgement": judgement, "action_digest": action_digest(actions),
            "state_digest": sha256(observations[-1]["world_fact"]),
            "final_state": copy.deepcopy(observations[-1]["world_fact"]), "capability": self.hello(),
            "native_execution": {"executed": bool(actions), "physics_seconds": tick * self.dt,
                "reference_workcell_map": bool(request.get("reference_workcell_map", False)),
                "stage_sha256": self.stage_hash, "robot_sha256": self.profile["usd_sha256"],
                "task_spec_sha256": sha256(self.spec), "settle_steps": self.settle_steps,
                "state_source": "PhysX tensors", "control_source": (
                    "AMO_native_joint_efforts" if self.profile.get("id") == "g1_dex3" else "articulation_drive_targets"),
                **({"environment_control_source": "native_prismatic_drive_targets"}
                   if getattr(self, "elevation_stations", None) else {}),
                "task_success": task_success, "determinism_verified": False}}

    def _terminal_action(self, operation, sample):
        kind = operation["operation"]
        kwargs = {k: v for k, v in operation.items() if k != "operation"}
        if kind == "read_label":
            result = self._read_label_native(kwargs, sample)
        else:
            kwargs["sim_time"] = sample["sim_time"]
            result = getattr(self.terminal, kind)(**kwargs)
        self.tool_results.append(result)

    def _public_task(self, *, include_workcell=False):
        """Disclosed workcell/job data; contains no runtime cargo readback."""
        if not include_workcell:
            return {"task_id": self.spec["task_id"], "goal": copy.deepcopy(self.spec["goal"])}
        if include_workcell is not True:
            raise ValueError("reference_workcell_map must be an explicit boolean")
        navigation_file = self.scene / "navigation.json"
        workcell = {"regions": copy.deepcopy(self.spec["regions"]), "physics_hz": self.manifest["physics_hz"],
            "elevation_stations": copy.deepcopy(self.manifest.get("elevation_stations", {})),
            "nominal_totes": [{k: copy.deepcopy(item[k]) for k in
                ("id", "position_xyz", "rotation_xyzw", "half_extents_xyz", "grasp_sites", "code", "label_local_pose") if k in item}
                for item in self.manifest["bins"]],
            "bin_geometry": copy.deepcopy(self.spec["bin_geometry"]),
            "navigation": json.loads(navigation_file.read_text()) if navigation_file.is_file() else {},
            "provenance": "authored_workcell_and_selected_job; no live cargo state"}
        for identity, station in getattr(self, "elevation_stations", {}).items():
            workcell["elevation_stations"][identity]["dock_margin_m"] = station.config["dock_margin_m"]
            workcell["elevation_stations"][identity]["max_elevated_base_speed_m_s"] = station.max_elevated_speed
        if (getattr(self, "scene_contract", None) is not None
                and self.scene_contract.get("metadata", {}).get("scene_mode") != "static"):
            workcell["procedural"] = True
            workcell["reference_geometry"] = copy.deepcopy(self.manifest.get("reference_geometry", {}))
        return {"task_id": self.spec["task_id"], "goal": copy.deepcopy(self.spec["goal"]),
            "scene_id": self.manifest["variant"], "episode_seed": self.manifest["seed"],
            "workcell": workcell}

    def _read_label_native(self, operation, sample):
        # Populated only by native camera/raycast geometry, never caller-provided poses.
        from .tote_scanner import native_label_read
        return native_label_read(self, operation, sample)

    def replay(self, request):
        """Reconstruct a checkpoint by physically replaying a cold prefix.

        The prefix and suffix share one live PhysX world and one terminal.
        Snapshots are comparison evidence only; no pose/joint setter is used.
        Determinism is decided by the separate full-trajectory comparator.
        """
        from ..adapters.base import canonical_hash
        from ..tote_replay import native_episode_context, native_result_hash, prepare_native_replay

        if self.episode is None:
            raise AdapterError("Episode is not initialized")
        if request.get("mode", "native_prefix_suffix") not in {
                "native_prefix_suffix", "open_loop", "checkpoint_suffix"}:
            raise AdapterError("Native tote replay supports cold prefix/suffix only")
        source = request.get("source")
        if not isinstance(source, dict):
            raise AdapterError("Native tote replay requires complete source execution evidence")
        commands, boundary = prepare_native_replay(source, self.profile,
            checkpoint_action_index=request.get("checkpoint_action_index"))
        context = native_episode_context(self)
        if source.get("native_episode_context") != context:
            raise AdapterError("Native replay initialization differs from the source")
        if hashlib.sha256(getattr(self, "stage_path", self.scene / "scene.usda").read_bytes()).hexdigest() != self.stage_hash:
            raise AdapterError("Source stage changed before native replay")
        if getattr(self, "scene_contract", None) is not None:
            from ..scenes.generator import load_scene
            if load_scene(getattr(self, "scene_package", self.scene) / "scene_manifest.json") != self.scene_contract:
                raise AdapterError("Source scene closure changed before native replay")
        if self.manifest.get("source_scene") and getattr(self, "scene_contract", None) is None:
            inherited_stage = Path(self.manifest["source_scene"]) / "scene.usda"
            if hashlib.sha256(inherited_stage.read_bytes()).hexdigest() != self.manifest.get("source_scene_sha256"):
                raise AdapterError("Source scene sublayer changed before native replay")
        robot_file = (self.scene / self.manifest["robot"]["asset_reference"]).resolve()
        if hashlib.sha256(robot_file.read_bytes()).hexdigest() != self.profile["usd_sha256"]:
            raise AdapterError("Source robot asset changed before native replay")
        if request.get("expected_action_digest", source["action_digest"]) != source["action_digest"]:
            raise AdapterError("Requested native replay digest differs from the source")
        episode = copy.deepcopy(self.episode)
        source_hash = native_result_hash(source)
        restarted = self.start_episode(episode)
        if restarted.get("status") != "available":
            raise AdapterError("Cold stage replay initialization failed")
        reconstruction = self._verify_reconstructed_world()
        source_journal = source.get("native_step_journal")
        result = self.run_attempt({"attempt_id": request.get("attempt_id", source["attempt_id"] + "_replay"),
            "branch_epoch": source["observations"][0]["branch_epoch"], "actions": commands,
            "journal_codec": request.get("journal_codec", source_journal.get("codec", "jsonl") if isinstance(source_journal, dict) else "jsonl")})
        result["capability"] = self.hello()
        result["native_episode_context"] = native_episode_context(self)
        result["native_replay_receipt"] = {
            "schema": "fede.eal.native_tote_restore.v1", "restore_mode": "cold_stage_prefix_replay",
            "cold_stage_reload": True, "snapshot_state_assignment": False,
            "source_sha256": source_hash, "source_action_digest": source["action_digest"],
            "initialization_context": context, "prefix_native_actions": boundary,
            "suffix_native_actions": len(commands) - boundary,
            "checkpoint_local_tick": result["observations"][boundary]["local_tick"],
            "checkpoint_world_sha256": canonical_hash(result["observations"][boundary]["world_fact"]),
            "prefix_physics_ticks": sum(row["hold_ticks"] for row in source["actions"][:boundary]),
            "suffix_physics_ticks": sum(row["hold_ticks"] for row in source["actions"][boundary:]),
            "terminal_restore": "cold_terminal_reconstructed_by_native_prefix_commands",
            **({"native_initialization_gate": reconstruction} if reconstruction is not None else {}),
        }
        return result

    def branch(self, request):
        """Rebuild a source prefix before allowing an explicit mechanical suffix.

        One evaluator consumes the complete reconstructed history. Child identity
        changes neither simulation time nor terminal/grader latch state.
        """
        from ..tote_replay import native_episode_context, native_result_hash, prepare_native_replay
        source = request.get("source")
        if not isinstance(source, dict) or self.episode is None:
            raise AdapterError("Branch requires an initialized source scene and complete evidence")
        if request.get("attempt_id") == source.get("attempt_id") or not request.get("attempt_id"):
            raise AdapterError("Branch requires a new child attempt identity")
        commands, boundary = prepare_native_replay(source, self.profile,
            checkpoint_action_index=request.get("checkpoint_action_index"),
            allow_empty_source_suffix=True)
        suffix = copy.deepcopy(request.get("actions"))
        if not isinstance(suffix, list) or not suffix:
            raise AdapterError("Branch requires a nonempty explicit mechanical suffix")
        for command in suffix:
            validate_command(command, self.profile, physics_hz=self.manifest["physics_hz"])
        if source.get("native_episode_context") != native_episode_context(self):
            raise AdapterError("Branch initialization differs from source")
        if getattr(self, "scene_contract", None) is not None:
            from ..scenes.generator import load_scene
            if load_scene(getattr(self, "scene_package", self.scene)) != self.scene_contract:
                raise AdapterError("Branch scene dependency closure changed")
        restarted = self.start_episode(copy.deepcopy(self.episode))
        if restarted.get("status") != "available":
            raise AdapterError("Cold stage branch initialization failed")
        reconstruction = self._verify_reconstructed_world()
        source_journal = source.get("native_step_journal")
        result = self.run_attempt({"attempt_id": request["attempt_id"],
            "branch_epoch": int(source["observations"][0]["branch_epoch"]) + 1,
            "actions": commands[:boundary] + suffix,
            "journal_codec": request.get("journal_codec", source_journal.get("codec", "jsonl") if isinstance(source_journal, dict) else "jsonl"),
            "_verified_prefix_source": source, "_prefix_boundary": boundary})
        result["native_episode_context"] = native_episode_context(self)
        result["branch_lineage"] = {"parent_attempt_id": source["attempt_id"],
            "source_sha256": native_result_hash(source),
            "source_action_digest": source["action_digest"], "checkpoint_action_index": boundary,
            "prefix_verified": True, "terminal_history": "reconstructed_by_prefix",
            "prefix_actions": boundary, "suffix_actions": len(suffix), "snapshot_assignment": False,
            **({"native_initialization_gate": reconstruction} if reconstruction is not None else {})}
        return result

    def close_episode(self):
        if getattr(self, "native_journal", None) is not None:
            self.native_journal.close()
            self.native_journal = None
        if getattr(self, "rgbd", None) is not None:
            self.rgbd.close()
            self.rgbd = None
        if getattr(self, "video", None) is not None:
            self.video.close()
            self.video = None
        self.contact_subscription = None
        self._step_contact_reports, self._step_contact_callbacks, self._step_contact_error = None, 0, None
        camera = getattr(self, "camera", None)
        if camera is not None and callable(getattr(camera, "destroy", None)):
            camera.destroy()
        self.camera = None
        if self.world is not None:
            self.world.stop()
            self.world.clear_instance()
            self.world = None
        self.episode = None
        return {"status": "closed"}
