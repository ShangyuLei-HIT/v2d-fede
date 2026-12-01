"""Read-only planning tools for a frozen FEDE native callback.

These tools reuse the existing authored controllers and source kinematics.
They return plans/commands, never advance physics or retain simulator handles.
One instance belongs to one physical root and survives TaskProgram patches.
"""
from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping
from pathlib import Path

from .cap_bridge import _finite
from .schema import sha256

ROOT = Path(__file__).resolve().parents[3]
PLANNING_API_METHODS = frozenset({"observe", "knowledge", "source_excerpt",
    "controller_step", "solve_ik", "controller_status", "read_skill", "report_skill_usage"})


def _portable(value):
    """Detach NumPy solver diagnostics into the same JSON-safe read channel."""
    if isinstance(value, Mapping):
        return {key: _portable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item) for item in value]
    if hasattr(value, "tolist"):
        return _portable(value.tolist())
    return copy.deepcopy(value)


class PlanningCapabilityProxy:
    """Expose only declared calls; generated code cannot access a raw facade."""
    __slots__ = ("__calls",)

    def __init__(self, implementation, *, trace=None):
        def wrap(method):
            def call(*args, **kwargs):
                try:
                    result = method(*args, **kwargs)
                except Exception as exc:
                    if trace is not None:
                        trace(method.__name__, args, kwargs, None, exc)
                    raise
                if trace is not None:
                    trace(method.__name__, args, kwargs, result, None)
                return result
            return call
        object.__setattr__(self, "_PlanningCapabilityProxy__calls", {
            name: wrap(getattr(implementation, name)) for name in PLANNING_API_METHODS})

    def __getattribute__(self, name):
        if name not in PLANNING_API_METHODS:
            raise AttributeError("planning capability is unavailable: " + name)
        return object.__getattribute__(self, "_PlanningCapabilityProxy__calls")[name]

    def __setattr__(self, name, value):
        raise AttributeError("planning capabilities are immutable")


class PlanningCapabilities:
    """Root-local source access, authored controller state, and source IK.

    The native caller binds the actual detached observation before entering a
    generated callback. Controller state is host-owned and intentionally stays
    in place when only the generated TaskProgram changes. It is never imported
    from another trial. An authored controller's status is not task success.
    """

    def __init__(self, task, robot, initial_contract, *, trace=None):
        if task not in {"tote_exchange", "logistics_sorting"}:
            raise ValueError("unsupported planning task")
        if robot not in {"g1_dex3", "pal_tiago_dual"}:
            raise ValueError("unsupported planning embodiment")
        if not isinstance(initial_contract, Mapping):
            raise ValueError("initial contract must be an object")
        self.task, self.robot = task, robot
        self._contract = copy.deepcopy(dict(initial_contract))
        self._agent_profile = self._contract.get("agent_profile")
        self._observation = self._public = self._controller = None
        self._controller_public = None
        self._last_time = self._command_time = None
        self._last_command = None
        self._model = self._profile = None
        self._counts = dict.fromkeys(PLANNING_API_METHODS, 0)
        self._controller_calls = 0
        self._controller_protocol = None
        self._sources = copy.deepcopy(self._contract.get("authored_sources", {}))
        for name, record in self._sources.items():
            source = record.get("source") if isinstance(record, Mapping) else None
            if not isinstance(source, str) or record.get("source_sha256") != (
                    "sha256:" + hashlib.sha256(source.encode()).hexdigest()):
                raise ValueError("authored source bytes do not match frozen hash: " + str(name))
        self.proxy = PlanningCapabilityProxy(self, trace=trace)
        self._skill_context, self._skill_usage = {}, []

    def bind_skill_context(self, seed, released):
        from .skill_seed import bind_released_skills
        self._skill_context = bind_released_skills(seed, released)

    def read_skill(self, skill_id, *, version=None, skill_hash=None, section=None, start=1, end=None):
        from .skill_seed import read_frozen_skill
        self._counts["read_skill"] += 1
        return read_frozen_skill(self._skill_context, skill_id, version=version, skill_hash=skill_hash,
                                 section=section, start=start, end=end)

    def report_skill_usage(self, skill_id, version, skill_hash, rating, evidence, *, suggested_change=None, counterexample=None):
        if rating not in {"useful", "wrong", "misleading", "not-applicable"} or not isinstance(evidence, list) or not evidence:
            raise ValueError("skill usage requires a known rating and evidence")
        self.read_skill(skill_id, version=version, skill_hash=skill_hash, start=1, end=1)
        report = dict(skill_id=skill_id, version=version, skill_hash=skill_hash, rating=rating,
                      evidence=copy.deepcopy(evidence), suggested_change=copy.deepcopy(suggested_change),
                      counterexample=copy.deepcopy(counterexample))
        self._skill_usage.append(report)
        self._counts["report_skill_usage"] += 1
        return {"ok": True, "report": report, "published": False}

    def bind_observation(self, observation, *, public_task=None):
        """Called by the native host, never exposed to generated programs."""
        if (not isinstance(observation, Mapping)
                or not isinstance(observation.get("world_fact"), Mapping)
                or not isinstance(observation.get("robot_observable"), Mapping)):
            raise ValueError("planning tools require distinct world and robot channels")
        actor = observation["robot_observable"]
        now = actor.get("sim_time", observation.get("sim_time"))
        if type(now) not in (int, float) or not math.isfinite(now):
            raise ValueError("planning tools require a finite native observation clock")
        if self._last_time is not None and now < self._last_time - 1e-9:
            raise ValueError("planning tools cannot reset or change physical root")
        if public_task is not None:
            if not isinstance(public_task, Mapping):
                raise ValueError("native public task must be an object")
            if self._public is not None and public_task != self._public:
                raise ValueError("a root-local controller cannot change its frozen public task")
        self._last_time = float(now)
        self._observation = copy.deepcopy(dict(observation))
        if public_task is not None:
            self._public = copy.deepcopy(dict(public_task))

    def _current(self):
        if self._observation is None:
            raise ValueError("native host must bind an observation before planning")
        return self._observation

    def observe(self):
        self._counts["observe"] += 1
        return copy.deepcopy(self._current())

    def knowledge(self, name):
        """Return complete frozen metadata or named source without redaction."""
        self._counts["knowledge"] += 1
        if name == "initial_contract":
            return copy.deepcopy(self._contract)
        if name in self._contract:
            return copy.deepcopy(self._contract[name])
        if name in self._sources:
            return copy.deepcopy(self._sources[name])
        observation = self._current()
        if name in observation:
            return copy.deepcopy(observation[name])
        raise KeyError(name)

    def source_excerpt(self, name, start=1, end=None):
        """Read exact source lines, numbered from one with an inclusive end."""
        self._counts["source_excerpt"] += 1
        record = self._sources[name]
        lines = record["source"].splitlines(keepends=True)
        end = len(lines) if end is None else end
        if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
            raise ValueError("source range must select existing one-based inclusive lines")
        return {"name": name, "source_sha256": record["source_sha256"],
            "start_line": start, "end_line": end, "total_lines": len(lines),
            "source": "".join(lines[start - 1:end])}

    def _robot_profile(self):
        if self._profile is None:
            profile = self._current().get("controller_geometry", {}).get("robot_profile")
            if not isinstance(profile, Mapping):
                profile = self._contract.get("robot_profile")
            if not isinstance(profile, Mapping):
                from .scenes.embodiments import native_profile
                profile = native_profile(self.robot)
            if profile.get("id") != self.robot:
                raise ValueError("observed planning profile differs from frozen embodiment")
            self._profile = copy.deepcopy(dict(profile))
        return self._profile

    def _build_controller(self, public):
        if self.robot == "g1_dex3":
            if self._controller_protocol == "loaded_tote_tools_clearance_v2":
                from .g1_clearance_rest_v2 import G1ClearanceRestController
                from .loaded_tote_tools import LoadedToteToolsController
                return LoadedToteToolsController(G1ClearanceRestController(public), self.robot,
                    public, self._robot_profile(), self._loaded_tools_initial, self._current()["task"])
            from .g1_exchange_policy import G1ExchangeController
            if self._controller_protocol in {"native_rest_preparation_v1", "loaded_tote_tools_v1"}:
                body = G1ExchangeController(public, native_rest_preparation=True,
                    loaded_pickup_only=self._controller_protocol == "loaded_tote_tools_v1")
                if self._controller_protocol == "loaded_tote_tools_v1":
                    from .loaded_tote_tools import LoadedToteToolsController
                    return LoadedToteToolsController(body, self.robot, public, self._robot_profile(),
                        self._loaded_tools_initial, self._current()["task"])
                return body
            return G1ExchangeController(public)
        from .tiago_exchange_program import build_phases
        from .tiago_exchange_policy import TiagoPhasePolicy
        profile = self._robot_profile()
        physics_hz = float(public.get("workcell", {}).get("physics_hz", 120))
        if not math.isfinite(physics_hz) or physics_hz < 20:
            raise ValueError("authored controller requires a native physics clock >=20 Hz")
        if "workcell" not in public:
            raise ValueError("authored controller requires the disclosed workcell map")
        layout = {"navigation": copy.deepcopy(public["workcell"].get("navigation", {})),
            "physics_hz": physics_hz, "hold_ticks": round(physics_hz / 20)}
        if self._controller_protocol == "loaded_tote_tools_v1":
            from .loaded_tote_tools import build_loaded_pickup_phases, LoadedToteToolsController
            body = TiagoPhasePolicy(profile, layout, build_loaded_pickup_phases(public, profile))
            return LoadedToteToolsController(body, self.robot, public, profile,
                self._loaded_tools_initial, self._current()["task"])
        if public["goal"].get("targets"):
            from .tiago_full_shelf_policy import FullShelfTiagoPolicy
            return FullShelfTiagoPolicy(profile, layout, build_phases)
        return TiagoPhasePolicy(profile, layout, build_phases(public, profile))

    def _authored_controller_public(self, public_task):
        """Merge host-only authored geometry with the unchanged native goal."""
        authored = self._current().get("scene", {}).get("authored_workcell_task")
        if (not isinstance(authored, Mapping) or authored.get("available") is False
                or not isinstance(authored.get("workcell"), Mapping)):
            raise ValueError("authored_workcell_unavailable_in_bound_native_observation")
        for field in ("task_id", "goal"):
            if field not in public_task or authored.get(field) != public_task[field]:
                raise ValueError("authored workcell task differs from the actual native public " + field)
        value = copy.deepcopy(dict(public_task))
        value.update(copy.deepcopy(dict(authored)))
        if self._controller_public is not None and value != self._controller_public:
            raise ValueError("authored workcell changed inside a frozen physical root")
        return value

    def controller_step(self, observation, public_task, *, protocol="legacy"):
        """Plan one authored controller command; the native caller applies it.

        Repeated calls at the same native clock return the same detached plan,
        so a repair cannot silently advance a cached controller without physics.
        G1 retains both offline channels; TIAGo's existing controller consumes
        its expected robot observation. Both remain accessible through reads.
        """
        self._counts["controller_step"] += 1
        if not isinstance(protocol, str) or protocol not in {"legacy", "native_rest_preparation_v1", "loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"}:
            raise ValueError("unsupported authored controller protocol")
        if protocol != "legacy" and self._agent_profile != "offline_data_engine":
            raise ValueError("versioned native tote protocols require offline_data_engine")
        if protocol in {"native_rest_preparation_v1", "loaded_tote_tools_clearance_v2"} and self.robot != "g1_dex3":
            raise ValueError("selected native rest protocol is G1-only")
        if self._controller_protocol is not None and protocol != self._controller_protocol:
            raise ValueError("authored controller protocol is locked inside this physical root")
        if self.task != "tote_exchange":
            raise ValueError("this authored controller capability is tote-specific")
        if not isinstance(public_task, Mapping):
            raise ValueError("controller public task must be an object")
        if not isinstance(observation, Mapping):
            raise ValueError("controller observation must be an object")
        # Generated code can edit its own observation mapping. Readback for a
        # trusted helper always comes from the detached native-host snapshot.
        self._current()
        if self._public is not None and public_task != self._public:
            raise ValueError("a root-local controller cannot change its frozen public task")
        controller_public = self._authored_controller_public(public_task)
        if self._controller is None:
            self._controller_protocol = protocol
            self._public = copy.deepcopy(dict(public_task))
            self._controller_public = controller_public
            if protocol in {"loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"}:
                from .tote_work_order import ordered_exchange_targets
                selected = ordered_exchange_targets(controller_public)[0]
                identity = selected["old_bin_id"]
                initial = self._current()["world_fact"]["tote_exchange"]["bins"][identity]
                if not initial.get("support_id") or initial.get("held_by"):
                    raise ValueError("short loaded pickup requires an actual supported, initially unheld tote")
                payload = {"tote_id": identity, "requested_time_s": self._last_time,
                           "job_index": 0, "scope": "host_controller_instance_root_local"}
                self._loaded_tools_initial = {
                    "schema": "fede.native_controller.loaded_tote_tools_handoff.v1",
                    "protocol": "loaded_tote_tools_v1",
                    "token": "loaded_tote_tools_v1:" + sha256(payload),
                    "token_scope": "host_controller_instance_root_local; physical root bound by native seal",
                    "tote_id": identity, "expected_product_ids": list(selected["product_ids"]),
                    "selection_source": "original_tote_work_order.ordered_exchange_targets[0]",
                    "selected_goal": copy.deepcopy(selected),
                    "information_channel": "world_fact",
                    "world_fact_provenance": "actual_PhysX_body_poses_and_native_contact_report_derived_support",
                    "initial_tote": copy.deepcopy(initial),
                    "original_support_id": initial["support_id"],
                    "task_structure_channel": "frozen_task_structure",
                    "source_sample_id": self._current().get("sample_id"),
                    "source_observation_time_s": self._last_time,
                    "completed_exchange_claimed": False, "native_task_success_claimed": False}
            self._controller = self._build_controller(copy.deepcopy(self._controller_public))
        if self._command_time == self._last_time:
            return copy.deepcopy(self._last_command)
        observed = self._current()
        delivered = (observed if self.robot == "g1_dex3" or self._controller_protocol == "loaded_tote_tools_v1"
                     else observed["robot_observable"])
        command = self._controller(copy.deepcopy(delivered), copy.deepcopy(self._controller_public))
        if command is not None and not isinstance(command, Mapping):
            raise ValueError("authored controller returned an invalid command")
        _finite(command)
        self._command_time, self._last_command = self._last_time, copy.deepcopy(command)
        self._controller_calls += 1
        return copy.deepcopy(command)

    def solve_ik(self, targets, *, max_nfev=150):
        """Return source-bounded joint targets from actual measured readback."""
        self._counts["solve_ik"] += 1
        if type(max_nfev) is not int or not 1 <= max_nfev <= 300:
            raise ValueError("IK max_nfev must be an integer in [1,300]")
        _finite(targets)
        import numpy as np
        from scipy.spatial.transform import Rotation
        actor = self._current()["robot_observable"]
        names, positions = actor["joint_names"], actor["joint_positions"]
        if len(names) != len(positions) or len(set(names)) != len(names):
            raise ValueError("measured joint names and positions do not align")
        measured = dict(zip(names, positions))
        _finite(measured)
        odometry = actor["odometry"]
        base = np.eye(4)
        base[:3, 3] = odometry["position_xyz"]
        base[:3, :3] = Rotation.from_quat(odometry["quaternion_xyzw"]).as_matrix()
        if not np.isfinite(base).all():
            raise ValueError("IK requires finite measured base odometry")
        if self._model is None:
            if self.robot == "g1_dex3":
                from .g1_kinematics import G1Kinematics
                self._model = G1Kinematics()
            else:
                from .tiago_kinematics import TiagoKinematics
                self._model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml",
                    self._robot_profile())
        answer, quality = self._model.solve(copy.deepcopy(targets), measured,
            base=base, max_nfev=max_nfev)
        result = _portable({"joint_positions": answer, "quality": quality,
            "native_state_written": False, "physics_advanced": False,
            "provenance": "source_kinematics_and_bound_measured_robot_readback"})
        _finite(result)
        return result

    def _status(self):
        controller = self._controller
        if self._controller_protocol in {"loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"} and controller is not None:
            refresh = getattr(controller, "refresh_native_final_checks", None)
            if callable(refresh):
                refresh(self._current())
        status = getattr(controller, "status", None)
        report = getattr(controller, "report", {}) if controller is not None else {}
        result = {"initialized": controller is not None,
            "status": status or report.get("status"),
            "failure_reason": getattr(controller, "failure_reason", None) or report.get("reason"),
            "phase": getattr(controller, "phase", None),
            "native_task_verdict_authoritative": True,
            "task_success": None}
        if self._controller_protocol in {"native_rest_preparation_v1", "loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"}:
            result["protocol"] = self._controller_protocol
            result["controller_scope"] = ("unscored_loaded_tote_tools_v1"
                if self._controller_protocol == "loaded_tote_tools_v1" else
                "unscored_loaded_tote_tools_clearance_v2" if self._controller_protocol == "loaded_tote_tools_clearance_v2" else "original_full_exchange_with_rest_preparation")
            result["completed_exchange_claimed"] = False
            if report.get("rest_preparation_request") is not None:
                result["request"] = copy.deepcopy(report["rest_preparation_request"])
            if self._controller_protocol in {"loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"} and report.get("loaded_tools_handoff") is not None:
                result["handoff"] = copy.deepcopy(report["loaded_tools_handoff"])
                result["source_release"] = copy.deepcopy(report["source_release"])
        return result

    def controller_status(self):
        self._counts["controller_status"] += 1
        return self._status()

    def report(self):
        """Host audit projection, not a capability that can set task outcomes."""
        return {"schema": "fede.eal.planning_capabilities.v1", "task": self.task,
            "robot": self.robot, "mode": "planning_only_no_physics_or_state_writes",
            "controller_state_scope": "one_physical_root_survives_TaskProgram_patch",
            "controller_step_executions": self._controller_calls,
            "calls": copy.deepcopy(self._counts),
            "authored_workcell_sha256": (sha256(self._controller_public["workcell"])
                if self._controller_public is not None else None),
            "controller_goal_source": "unchanged_native_public_task_plus_host_bound_authored_geometry",
            "source_hashes": {name: record["source_sha256"] for name, record in self._sources.items()},
            "controller": self._status()}
