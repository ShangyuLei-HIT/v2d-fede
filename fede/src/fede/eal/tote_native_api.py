"""Full-information native API over the existing tote command callback.

The same-thread pump preserves a generated program's call stack while the
unchanged backend applies and records every command. Sensor tools use actual
RGB-D and instance pixels; no pose setters or synthetic observations exist here.
"""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from .native_program_pump import NativeProgramPump
from .offline_cap import SortingDataEngineAPI
from .trial_capabilities import PlanningCapabilities


class _ToteNativeView:
    def __init__(self, port, backend):
        self.port, self.backend = port, backend
        self.articulation, self.pelvis = backend.robot, backend.base
        names = list(backend.robot.dof_names)
        profile = backend.profile
        groups = profile["joint_groups"]
        arms = {side: groups[side + "_arm"] for side in ("left", "right")}
        hand_q = {side: np.array([names.index(name) for name in groups[side + "_gripper"]]) for side in arms}
        if profile["id"] == "g1_dex3":
            from .scenes.embodiments import BENCHMARK
            import json
            calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
            closed = {side: np.asarray(calibration["hand_closed"][side], dtype=float)
                      * calibration["hand_close_fraction"] for side in arms}
            for values in closed.values(): values[:3] *= calibration["thumb_close_fraction"]
        else:
            closed = {side: np.zeros(len(values)) for side, values in hand_q.items()}
        self.controller = SimpleNamespace(arm_names=arms, hand_q=hand_q, closed=closed, profile=profile)
        self.manifest = {"objects": {item["id"]: item for field in ("bins", "products", "inventory_products")
                                     for item in backend.manifest.get(field, [])}}
        self.label_ids = {name: index + 1 for index, name in enumerate(self.manifest["objects"])}
        self._segmentation = None
        self._navigation = None

    def _navigation_context(self):
        if self._navigation is None:
            from .logistics_navigation import tote_navigation
            self._navigation = tote_navigation(self.backend)
        return self._navigation

    @property
    def navigation(self):
        return self._navigation_context()[0]

    @property
    def settings(self):
        return self._navigation_context()[1]

    def gripper_contact_state(self, arm):
        from .backends.isaac_tote import gripper_contacts
        facts = self.port._observation["world_fact"]
        objects = {item["prim_path"]: item["id"] for field in ("bins", "products", "inventory_products")
                   for item in self.backend.manifest.get(field, [])}
        touched, environment = set(), set()
        for pair in facts.get("contact_pairs", []):
            for index in (0, 1):
                if arm + "_gripper" not in gripper_contacts([pair[index]], self.backend.profile):
                    continue
                other = pair[1 - index]
                if other.startswith("/World/Robot/"):
                    continue
                match = next((identity for path, identity in objects.items()
                              if other == path or other.startswith(path + "/")), None)
                (touched if match else environment).add(match or other)
        return {"valid": facts.get("physics_valid") is True and "contact_pairs" in facts,
                "objects": sorted(touched), "environment": sorted(environment),
                "source": "native_PhysX_contact_pairs"}

    @property
    def time(self):
        return float(self.backend.world.current_time)

    def evaluation_state(self):
        # Fresh world facts are bound only after the unchanged host applies a
        # physical command; never predict an object pose from that command.
        state = self.port._observation["world_fact"]["tote_exchange"]
        objects = copy.deepcopy({**state["bins"], **state.get("products", {}),
                                 **self.port._observation["world_fact"].get("inventory_products", {})})
        for row in objects.values():
            # Tote observations declare xyzw, sorting observations declare
            # wxyz. Convert the named representation without changing truth.
            q = row["quaternion_xyzw"]
            row["quaternion_wxyz"] = [q[3], *q[:3]]
        return {"objects": objects}

    def snapshot(self):
        actor = self.port._observation["robot_observable"]
        rgb, depth = np.asarray(actor["ego_rgb"]), np.asarray(actor["ego_depth_m"])
        calibration = actor["camera_calibration"]
        intrinsics = calibration["intrinsics"]
        if isinstance(intrinsics, dict):
            intrinsics = [[intrinsics["fx"], 0, intrinsics["cx"]], [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1]]
        if self._segmentation is None:
            import omni.replicator.core as rep
            from pxr import Usd, UsdSemantics
            # Instance segmentation returns only labelled entities. Add only
            # semantic metadata in the session layer; never edit geometry,
            # collision properties, poses, or the frozen source USD file.
            with Usd.EditContext(self.backend.stage, self.backend.stage.GetSessionLayer()):
                for identity, item in self.manifest["objects"].items():
                    prim = self.backend.stage.GetPrimAtPath(item["prim_path"])
                    if not prim.IsValid(): raise ValueError("native tote semantic prim is absent")
                    schema = UsdSemantics.LabelsAPI.Apply(prim, "class")
                    existing = list(schema.GetLabelsAttr().Get() or [])
                    if identity not in existing: schema.CreateLabelsAttr([*existing, identity])
            self._segmentation = rep.AnnotatorRegistry.get_annotator("instance_segmentation_fast", device="cpu")
            self._segmentation.attach([self.backend.camera.get_render_product_path()])
            before = self.backend.world.current_time_step_index
            self.backend.render_frame()
            if self.backend.world.current_time_step_index != before:
                raise RuntimeError("segmentation initialization advanced native physics")
        before = self.backend.world.current_time_step_index
        for attempt in range(3):
            data = self._segmentation.get_data(device="cpu")
            pixels = np.asarray(data.get("data")) if isinstance(data, dict) else np.asarray(None)
            if pixels.ndim == 3 and pixels.shape[-1] == 1: pixels = pixels[..., 0]
            if pixels.shape == depth.shape and isinstance(data.get("info", {}).get("idToLabels"), dict):
                break
            self.backend.render_frame()
            if self.backend.world.current_time_step_index != before:
                raise RuntimeError("segmentation warmup advanced native physics")
        else:
            raise ValueError("native tote instance pixels or prim mapping are unavailable after bounded render-only warmup")
        labels = np.zeros(depth.shape, dtype=np.int32)
        for key, value in data.get("info", {}).get("idToLabels", {}).items():
            path = value.get("primPath", "") if isinstance(value, dict) else str(value)
            for identity, item in self.manifest["objects"].items():
                root = item["prim_path"]
                if path == root or path.startswith(root + "/"):
                    labels[pixels == int(key)] = self.label_ids[identity]
        state = self.port.planning
        if state._model is None:
            if self.backend.profile["id"] == "g1_dex3":
                from .g1_kinematics import G1Kinematics
                state._model = G1Kinematics()
            else:
                from .tiago_kinematics import TiagoKinematics
                from .trial_capabilities import ROOT
                state._model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", self.backend.profile)
        joints = dict(zip(self.articulation.dof_names, self.articulation.get_joint_positions().tolist()))
        from scipy.spatial.transform import Rotation
        position, q = self.pelvis.get_world_pose()
        base = np.eye(4); base[:3, 3] = position; base[:3, :3] = Rotation.from_quat([*q[1:], q[0]]).as_matrix()
        frames = state._model.frames(joints, base)
        link = calibration["head_link_name"]
        head = frames["torso" if link == "torso_link" else link]
        optical = head @ np.asarray(calibration["head_to_optical_matrix"])
        return SimpleNamespace(time=self.time, labels=labels, depth=depth.copy(), rgb=rgb.copy(),
                               intrinsics=np.asarray(intrinsics), world_camera=optical, pixel_offset=.5)


class ToteDataEngineAPI(SortingDataEngineAPI):
    __slots__ = ("backend", "planning", "_observation", "_public_task", "pump", "_bound_contract", "_request")

    def __init__(self, backend, output, initial_contract, request=None):
        self.backend = backend
        self._request = copy.deepcopy(request)
        self._observation = self._public_task = None
        self._bound_contract = copy.deepcopy(initial_contract)
        self.planning = PlanningCapabilities("tote_exchange", backend.profile["id"], initial_contract)
        quantum = backend.dt
        knowledge = {"robot_profile": copy.deepcopy(backend.profile), "scene_spec": copy.deepcopy(backend.spec),
            'initial_contract':copy.deepcopy(initial_contract),
            "native_manifest": copy.deepcopy(backend.manifest), "task": copy.deepcopy(backend.spec),
            "action_contract": {"duration": {"quantum_seconds": quantum, "maximum_seconds": .1}}}
        view = _ToteNativeView(self, backend)
        shim = SimpleNamespace(native=view, scene_manifest=backend.scene_contract,
            _public_job_instruction=lambda: copy.deepcopy(self._public_task), budget_guard=backend.budget_guard,
            initial_state={"qpos": [0.] * 7 + backend.robot.get_joint_positions().tolist()})
        super().__init__(shim, SimpleNamespace(), knowledge, output)
        self.pump = None

    def bind(self, observation, public_task):
        self.planning.bind_observation(observation, public_task=public_task)
        self._observation, self._public_task = copy.deepcopy(observation), copy.deepcopy(public_task)
        if self._request is not None:
            from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD
            from .native_task_context import bind_callback_context
            from .comparison_campaign import validate_provider_contract
            guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
            if guard is None or guard is not self.backend.budget_guard:
                raise ValueError("native tote API requires its actual active physical budget")
            integration = self._request["agent_integration"]
            if integration["agent"] != "cap" or integration["agent_profile"] != "offline_data_engine":
                raise ValueError("native tote program requires its frozen offline FEDE attachment")
            guard.provider_contract = validate_provider_contract(integration["provider_contract"])
            guard.agent_revision_sha256 = integration["revision_sha256"]
            guard.agent_profile = integration["agent_profile"]
            bind_callback_context(guard, self._request, "tote_exchange", (self._observation, self._public_task), integration)

    def bind_initial_contract(self, initial_contract):
        if initial_contract != self._bound_contract:
            raise ValueError("native tote initial contract changed")

    def observe(self):
        return copy.deepcopy(self._observation)

    def mark(self, label):
        return self._record("marker", label=str(label), source="offline_cap_tote")

    def knowledge(self, name):
        if name == "initial_contract": return copy.deepcopy(self._bound_contract)
        if name in self._knowledge: return copy.deepcopy(self._knowledge[name])
        return self.planning.knowledge(name)

    def controller_step(self, observation, public_task, *, protocol="legacy"):
        if protocol == "legacy":
            return self.planning.controller_step(observation, public_task)
        if (self._request or {}).get("agent_profile") != "offline_data_engine":
            raise ValueError("versioned native tote protocols require offline_data_engine request")
        return self.planning.controller_step(observation, public_task, protocol=protocol)

    def controller_status(self):
        result = self.planning.controller_status()
        if result.get("protocol") in {"native_rest_preparation_v1", "loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"}:
            binding = (self._request or {}).get("execution_binding") or {}
            result["physical_episode_id"] = binding.get("physical_episode_id")
            result["physical_episode_id_source"] = "actual_native_request_execution_binding_or_null; native seal authoritative"
            if result.get("handoff") is not None:
                result["handoff"]["physical_episode_id"] = binding.get("physical_episode_id")
        return result

    def source_excerpt(self, name, start=1, end=None):
        return self.planning.source_excerpt(name, start, end)

    def assert_live_continuable(self):
        world = self._observation["world_fact"]
        if world.get("physics_valid") is not True or world.get("robot_fallen") is not False:
            raise RuntimeError("native tote state is not certified continuable")
        return {"state_continuable": True, "source": "fresh_native_host_observation"}

    def solve_ik(self, targets, *, max_nfev=150, seed_joints=None, arm="primary", backend=None,
                 joint_limit_reserve=None):
        return super().solve_ik(targets, max_nfev=max_nfev, seed_joints=seed_joints, arm=arm, backend=backend,
                                joint_limit_reserve=joint_limit_reserve)

    def command(self, command):
        from .backends.isaac_tote import validate_command
        value = copy.deepcopy(command)
        if "seconds" in value:
            seconds = value.pop("seconds")
            ticks = seconds / self.backend.dt
            if not np.isfinite(ticks) or abs(ticks - round(ticks)) > 1e-6:
                raise ValueError("tote command duration must align with its native physics clock")
            value["hold_ticks"] = round(ticks)
            positions = value.setdefault("joint_positions", {})
            for group, suffix in (("arm_targets", "_arm"), ("hand_targets", "_gripper")):
                for side, values in value.pop(group, {}).items():
                    names = self.backend.profile["joint_groups"][side + suffix]
                    if len(values) != len(names): raise ValueError("native tote actuator shape differs")
                    positions.update(zip(names, values))
        validate_command(value, self.backend.profile, physics_hz=1. / self.backend.dt)
        self._record("command", command=value)
        return self.pump.command(value)


class ToteNativeProgramPolicy:
    def __init__(self, backend, run_program, output, initial_contract, request=None):
        Path(output).mkdir(parents=True, exist_ok=True)
        self.backend, self.run_program, self.output = backend, run_program, output
        self.initial_contract = copy.deepcopy(initial_contract)
        self.request = copy.deepcopy(request)
        self.api = self.pump = None

    def __call__(self, observation, public_task):
        if self.api is None:
            self.api = ToteDataEngineAPI(self.backend, self.output, self.initial_contract, self.request)
            self.pump = NativeProgramPump(lambda: self.run_program(self.api, self.api._public_task), self.api.bind)
            self.api.pump = self.pump
        return self.pump(observation, public_task)

    def finalize_native_program(self):
        if self.pump is not None:
            self.pump.close()
        if self.api is not None and self.api._backend.native._segmentation is not None:
            self.api._backend.native._segmentation.detach([self.backend.camera.get_render_product_path()])
