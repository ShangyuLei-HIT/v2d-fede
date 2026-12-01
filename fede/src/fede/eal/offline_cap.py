"""Omniscient offline CaP programs over real EAL logistics motor execution.

The generator may use simulator facts, task structure, source and authored
mechanical primitives. Facts remain distinct from robot observations on disk.
The facade exposes reads and native commands; it has no state/pose setters.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import math
import re
import textwrap
import time
from dataclasses import asdict
from functools import wraps
from pathlib import Path

from .cap_bridge import _finite
from .scenes.generator import write_new_json
from .timing import timing_measure
from .logistics_skills import SHARED_TOOLS

ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = ROOT / "assets/real2sim/logistics_sorting_benchmark"
API_METHODS = frozenset({"observe", "knowledge", "mark", "command", "sort_all", "sort_parcel", "primitive", "solve_ik", "plan_navigation", "plan_pick_stances", "capabilities", "controller_step", "controller_status", "source_excerpt"}) | SHARED_TOOLS
READ_METHODS = frozenset({"get", "keys", "values", "items", "copy", "append", "extend", "pop", "sort", "reverse", "index", "count", "startswith", "endswith", "lower", "upper", "split", "join"})
MATH_NAMES = frozenset(name for name in dir(math) if not name.startswith("_"))
PRIMITIVES = frozenset({"single_hand_sort", "single_hand_pick", "two_hand_sort", "two_hand_pick", "grasp_from_stance", "carry_pose",
                        "two_hand_place_on_belt", "wait_for_sort", "turn_label_up"})
CODEX_GENERATION_COMMAND = ("codex", "--disable", "shell_tool", "--disable", "apps",
    "--disable", "multi_agent", "--enable", "skip_host_skill_discovery", "exec")
CONTRACT = """You are FEDE's offline trajectory-generation CaP agent. You have permission to read ALL simulator world facts and robot knowledge. This is an omniscient offline Data Engine, including world poses, contacts, private barcode geometry, scene structure, controller/source geometry, task stages, and success predicates. These are separate channels, not prohibited inputs.
Return only Python defining run(api). No imports or external I/O; math is available.
Reads:
- api.observe(): fresh detached world_fact + robot_observable + scene/task/controller geometry. Native parcel predicates are under observation['world_fact']['physics']['logistics_cycle']['parcels']; inspect that mapping using the selected parcel ID.
- api.knowledge(name): full scene_spec, scene_manifest, native_manifest, task, settings, calibration, robot_urdf, authored_controller_source, action_contract, navigation, kinematics_source. navigation contains the actual native occupancy grid, world transform and frozen robot radius; it is read-only planning geometry, not a live contact certificate. No redaction of available world facts.
- api.plan_navigation(goal_xy): read-only native-map preflight from the measured current base. Returns nearest reachable goal, snap_distance_m, within_stance_tolerance and route_waypoints_xy without moving anything. The authored stance tolerance stays 0.15 m. Preflight both staging and final stance before selecting a pickup standoff; increasing standoff can move the robot toward another fixture. A rejected preflight is evidence to change the plan, not a reason to retry the same coordinates.
- api.plan_pick_stances(parcel_id, standoffs=None): read-only G1 candidate preflight for four measured box directions ('x', '-x', 'y', '-y'). Returns a mapping with parcel_id, candidates (a list), legal_candidate_count and provenance fields; iterate result['candidates']. Each candidate contains approach_axis, standoff_m, yaw, staging/final map diagnostics and navigation_legal. It establishes no grasp or collision-free arm path. For a rigid box, select a legal candidate and call api.primitive('two_hand_pick', parcel_id, approach_axis=candidate['approach_axis'], standoff=candidate['standoff_m']); retain the same approach_axis for a grasp_from_stance live suffix. Alternate axes do not apply to articulated mailer Core rules. Empty legal candidates require a different physical plan, never a relaxed map or contact guard.
- api.solve_ik(targets, max_nfev=150): read-only G1 palm IK from the actual native pelvis, waist and arm encoder measurements. targets maps left/right to position[3] and optional rotation[3][3] in world coordinates. Returns joint_positions plus arm_targets already ordered for api.command({'seconds': ..., 'arm_targets': answer['arm_targets']}). Check quality.converged, track targets with smooth bounded motor steps and verify physical contacts. A source IK solution alone establishes neither reachability through obstacles nor a grasp.
Actions (all physically executed and recorded at native apply edges; no state setters):
- api.sort_all(parcel_ids): execute an ordered list using authored guarded sorting primitives. It does not reset between parcels. This is allowed controller reuse; explicitly select and explain the queue in code comments.
- api.sort_parcel(parcel_id): same guarded sorting primitive for one parcel.
- api.primitive(name, parcel_id, **kwargs): single_hand_pick, single_hand_sort, two_hand_sort, two_hand_pick, grasp_from_stance, carry_pose, two_hand_place_on_belt, wait_for_sort, turn_label_up. single_hand_pick uses the original guarded pick skill through verified compact carry and returns before sorting or retiring the parcel. Full implementations are available in authored_controller_source. A primitive failure propagates and remains a failed trajectory.
- api.command({seconds, base_velocity?, arm_targets?, hand_targets?, joint_efforts?}): direct native motor command. Read action_contract from initial context or api.knowledge("action_contract"). Its available duration fields give the exact positive quantum/minimum, maximum and integer-controller-period requirement from current settings/native Limits. For 250 Hz, quantum is 0.004 s: 0.05 s is invalid (12.5 periods), 0.1 s is valid (25 periods). Use the actual published contract rather than assuming these example settings. seconds is required; only published allowed_fields may be supplied. joint_efforts is exclusive with base_velocity/arm_targets/hand_targets. Unavailable contract fields are explicitly marked available=false; do not invent their values.
- api.mark(label): record a planning marker.
Choose a useful physical plan for the full existing inventory. Prefer existing parameterized mechanical primitives when appropriate. Retain native predicate checks and contact/physics guards. A successful print or mark is not task success. Do not catch or suppress a primitive failure to claim completion. Do not call simulator handles, mutate poses, change a predicate, reset, or synthesize actions.
"""

TIAGO_CONTRACT = """You are FEDE's offline trajectory-generation CaP agent operating the actual TIAGo dual-arm robot. Both world_fact and robot_observable and all authored source/geometry are authorized inputs, recorded separately.
Return only Python defining run(api). No imports, external I/O, state setters, resets, grader changes or synthesized actions; math is available.
Use api.observe(), api.knowledge(name), api.mark(label), api.command(command). Knowledge includes the actual TIAGo MJCF robot_description, robot_description_format, robot_profile, calibration, authored_controller_source, and action_contract; it does not contain a G1 URDF.
api.solve_ik(targets, max_nfev=150) returns bounded TIAGo joint_positions and solver quality using the current measured base/joints. targets maps left/right to position[3] and optional rotation[3][3] in world coordinates. Optional joint_limit_reserve maps active source joint names to [lower_margin, upper_margin] in radians (each 0..0.20), tightening the existing source IK limits to leave motor tracking authority. It is planning only: it advances no physics, writes no pose or joint state and establishes no grasp. Track all targets through actual native commands and confirm actual contacts/task predicates.
api.knowledge('navigation') exposes the actual native occupancy grid and metric transform; api.plan_navigation(goal_xy) returns a read-only route preflight using the frozen radius and 0.15 m stance tolerance. A route is a static-map plan, not a live collision or grasp certificate.
api.command must use the exact fields, positive duration quantum and limits in action_contract. This body uses native implicit position/velocity drives; raw joint_efforts is unavailable. joint_velocities accepts all four source wheel names and bounded rad/s targets from robot_profile, using the same native velocity watchdog. Do not mix it with base_velocity. Keep lateral base velocity zero: the four physical wheels are not mecanum wheels.
G1 scripted primitives api.sort_all/sort_parcel/primitive are unavailable for this body. api.plan_pick_stances is unavailable for TIAGo; use api.plan_navigation for base goals and actual TIAGo source IK/motors. Plan the real pick, barcode scan and conveyor placement using actual TIAGo kinematics/motors; observe task feedback and all frozen predicates. A marker, IK solution or print is not task success.
"""


_ADDITIONAL_SKILLS = """
ASPIRE-style logistics tools are additionally available as api.<name>.
Call api.capabilities() for exact signatures, implemented backends and validation status.
Tools return JSON mappings (read result['ok']); measured state and frames are explicit.
Use api.localize_object/segment_text/segment_points and depth point-cloud geometry;
these use authorized native semantic world facts, not an implicitly configured SAM3 service.
Use api.generate_grasps(...,backend='native_geometry',arm='left'/'right') for source-calibrated geometric candidates.
Each candidate['pose'] is the selected native palm/grasp TCP used directly by plan_motion/move_to_pose;
candidate['pregrasp_pose'] is its approach target. The fields 'jaw_pose' and 'tcp_to_jaw' retain the
separate physical closing/approach frame. Do not apply another jaw or wrist offset to candidate['pose'].
select_grasp(top_down) tests the physical jaw approach, which differs from TCP Z for G1 and TIAGo left.
Calibration is source geometry only; candidate scores establish no IK reach, collision clearance or grasp.
Empty candidates mean no fit among the sampled geometries, not global physical impossibility.
native_geometry also accepts approach_tilt_deg (default 0, finite -90<angle<90) to rotate the
approach about the physical closing axis at the same jaw contact point. This is a new unverified
geometric hypothesis; nonzero tilt is unavailable for learned-provider poses. A 70-degree pinch
must use highest_score selection because its approach is outside the original top_down threshold.
Use api.plan_motion/plan_synchronized_motion, execute_trajectory, move_to_joints,
move_to_pose, move_synchronized, set_gripper(s), open_gripper, close_gripper and go_home.
Use strategy={'trajectory_planner':'curobo'} for source-model world/self collision planning,
including held geometry and joint dual-arm paths. The default interpolation strategy is
explicitly not collision-aware. Collision planning failure never falls back to interpolation.
Native guards still enforce execution.
Joint plans use measured encoder coordinates. execute_trajectory and movement
helpers account for observed native motor-reference offsets; do not add that
compensation to a planned path yourself. api.command/step remain direct native
motor references. Completion always comes from actual readback and native guards.
Requested unavailable provider backends return explicit failures; do not assume cuRobo,
Contact-GraspNet or SAM3 ran. A returned command is never a grasp or task-success certificate.
"""
CONTRACT += _ADDITIONAL_SKILLS
TIAGO_CONTRACT += _ADDITIONAL_SKILLS


class _NativeSortingCell:
    """Marker provenance for bodies without the G1 mechanical skill library."""
    def __init__(self, backend, emit):
        self.backend, self._emit = backend, emit
        self.objects, self.log = backend.manifest["objects"], []

    def note(self, kind, **fields):
        entry = {"kind": kind, "time": self.backend.time, **fields}
        self.log.append(copy.deepcopy(entry))
        self._emit(entry)


def _hash(text):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _json(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def sorting_action_contract(native):
    """Describe the existing validators without changing or probing robot controls."""
    from .backends.isaac_sorting import IsaacSortingBackend

    command_method = IsaacSortingBackend._command
    command_source = textwrap.dedent(inspect.getsource(command_method))
    command_tree = ast.parse(command_source)
    field_nodes = [node.value for node in ast.walk(command_tree)
                   if isinstance(node, ast.Assign) and any(
                       isinstance(target, ast.Name) and target.id == "allowed" for target in node.targets)]
    allowed_fields = sorted(ast.literal_eval(field_nodes[0])) if len(field_nodes) == 1 else None
    exclusive_rule = 'if "joint_efforts" in command and set(command) - {"joint_efforts", "seconds"}:'
    fields_available = bool(allowed_fields and exclusive_rule in command_source)
    result = {"schema": "fede.eal.sorting_action_contract.v1",
        "fields": {"available": fields_available,
            **({"required_fields": ["seconds"], "allowed_fields": allowed_fields,
                "exclusive_field": "joint_efforts", "exclusive_allowed_fields": ["joint_efforts", "seconds"]}
               if fields_available else {"reason": "native command field rules could not be identified"}),
            "source": "fede.eal.backends.isaac_sorting.IsaacSortingBackend._command",
            "source_sha256": _hash(command_source)},
        "duration": {"available": False, "reason": "native duration validator or control clock unavailable"},
        "physics_timestep": {"available": False, "reason": "native physics clock unavailable"}}
    mode = getattr(getattr(native, "controller", None), "control_mode", "articulation_joint_efforts")
    result["native_control_mode"] = mode
    if mode == "articulation_joint_position_velocity" and fields_available:
        result["fields"]["allowed_fields"] = [name for name in allowed_fields if name != "joint_efforts"]
        result["fields"].pop("exclusive_field", None)
        result["fields"].pop("exclusive_allowed_fields", None)
        result["fields"]["unavailable_fields"] = {"joint_efforts": {
            "available": False, "reason": "this native TIAGo controller uses source implicit position/velocity drives",
            "source": "native.controller.control_mode"}}
    elif fields_available:
        result['fields']['allowed_fields'] = [name for name in allowed_fields
                                              if name not in {'joint_positions', 'joint_velocities'}]
        result['fields']['unavailable_fields'] = {
            'joint_positions': {
                'available': False, 'type': 'unsupported_embodiment',
                'reason': 'named position targets require the TIAGo source actuator profile; G1 arm targets use arm_targets',
                'source': 'logistics_benchmark.runtime.backends.isaac.IsaacBackend.joint_position_targets'},
            'joint_velocities': {
                'available': False, 'type': 'unsupported_embodiment',
                'reason': 'named wheel velocities require the TIAGO source wheel drives',
                'source': 'native.controller.control_mode'}}
        result['fields']['field_semantics'] = {'joint_efforts': {
            'activation_condition': 'after the first accepted joint_efforts command',
            'control_scope': 'full_articulation_in_native_dof_order',
            'persistent_mode_latch': True,
            'amo_balance_controller_active': False,
            'return_to_amo_requires_reset': True,
            'reset_available_in_same_physical_root': False,
            'unavailable_while_latched': ['base_velocity', 'arm_targets', 'hand_targets'],
            'watchdog_timeout_effect': 'efforts become zero; the external-effort mode remains latched',
            'reason': 'direct efforts replace the whole AMO motor law; they are not a temporary waist-only override',
            'source': 'logistics_benchmark.runtime.backends.isaac.IsaacBackend._tick/base_velocity/arm_target/hand_joint_target'}}
    physics = getattr(getattr(native, "settings", None), "physics", None)
    timestep = getattr(physics, "timestep", None)
    if type(timestep) in (int, float) and math.isfinite(timestep) and timestep > 0:
        result["physics_timestep"] = {"available": True, "seconds": float(timestep),
                                      "source": "settings.physics.timestep"}
    control_hz = getattr(physics, "control_hz", None)
    duration = getattr(getattr(native, "limits", None), "duration", None)
    function = getattr(duration, "__func__", None)
    if (type(control_hz) not in (int, float) or not math.isfinite(control_hz) or control_hz <= 0
            or getattr(function, "__module__", None) != "logistics_benchmark.runtime.primitives.actions"
            or getattr(function, "__qualname__", None) != "ActionLimits.duration"):
        return result
    source = textwrap.dedent(inspect.getsource(function))
    tree = ast.parse(source)
    bounds = [node for node in ast.walk(tree) if isinstance(node, ast.Compare)
        and len(node.ops) == 2 and isinstance(node.ops[0], ast.Lt) and isinstance(node.ops[1], ast.LtE)
        and isinstance(node.left, ast.Constant) and node.left.value == 0
        and isinstance(node.comparators[0], ast.Name) and node.comparators[0].id == "result"
        and isinstance(node.comparators[1], ast.Constant)]
    alignment = "steps = result * self.settings.physics.control_hz" in source and "round(steps)" in source
    if len(bounds) == 1 and alignment:
        maximum = bounds[0].comparators[1].value
        if type(maximum) in (int, float) and math.isfinite(maximum) and maximum > 0:
            result["duration"] = {"available": True, "minimum_seconds": 1. / control_hz,
                "quantum_seconds": 1. / control_hz, "maximum_seconds": float(maximum),
                "zero_allowed": False, "integer_controller_periods_required": True,
                "control_hz": control_hz, "control_clock_source": "settings.physics.control_hz",
                "source": function.__module__ + "." + function.__qualname__,
                "source_sha256": _hash(source)}
    return result


def parse_source(reply: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.DOTALL)
    source = (blocks[-1] if blocks else reply).strip()
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].name != "run" or len(functions[0].args.args) != 1 or functions[0].args.args[0].arg != "api":
        raise ValueError("offline CaP must define exactly one run(api) function")
    if any(not isinstance(node, (ast.FunctionDef, ast.Expr)) for node in tree.body):
        raise ValueError("offline CaP top level permits only run(api) and a docstring")
    for node in tree.body:
        if isinstance(node, ast.Expr) and not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            raise TypeError("offline CaP top level cannot execute code")
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                 ast.AsyncFunctionDef, ast.With, ast.AsyncWith, ast.Try, ast.Delete)
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            raise TypeError("unsupported offline CaP operation: " + type(node).__name__)
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in API_METHODS | READ_METHODS | MATH_NAMES:
                raise ValueError("private/system attributes are not part of the offline CaP API")
            if isinstance(node.value, ast.Name) and node.value.id == "api" and node.attr not in API_METHODS:
                raise ValueError("unknown offline CaP API: " + node.attr)
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in {"eval", "exec", "compile", "open", "getattr", "setattr", "globals", "locals", "vars", "input", "breakpoint", "type", "super"}):
            raise ValueError("system operations are outside the native action API")
    return source + "\n"


class CapabilityProxy:
    """Runtime object handed to generated code; exposes only declared capabilities."""

    __slots__ = ("__capabilities",)

    def __init__(self, implementation, *, trace=None):
        capabilities = {}
        for name in API_METHODS:
            method = getattr(implementation, name, None)
            if callable(method):
                # A closure avoids handing the program a bound raw facade.
                def bind(name, method):
                    def invoke(*args, **kwargs):
                        before = trace("begin", name, args, kwargs, None, None, None) if trace else None
                        try:
                            result = method(*args, **kwargs)
                        except BaseException as error:
                            if trace: trace("end", name, args, kwargs, None, error, before)
                            raise
                        if trace: trace("end", name, args, kwargs, result, None, before)
                        return result
                    return invoke
                capabilities[name] = bind(name, method)
        object.__setattr__(self, "_CapabilityProxy__capabilities", capabilities)

    def __getattribute__(self, name):
        if name not in API_METHODS:
            raise AttributeError("offline CaP capability is unavailable: " + name)
        capabilities = object.__getattribute__(self, "_CapabilityProxy__capabilities")
        if name not in capabilities:
            raise AttributeError("offline CaP capability is unavailable: " + name)
        return capabilities[name]

    def __setattr__(self, name, value):
        raise AttributeError("offline CaP capabilities are immutable")


def callable_api_methods(implementation):
    """Use the proxy's discovery rule without invoking any native capability."""
    return sorted(name for name in API_METHODS if callable(getattr(implementation, name, None)))


def executor_identity(implementation=None):
    """Attempt executor/provenance identity, separate from scene and grader identity."""
    names = ("src/fede/eal/offline_cap.py", "src/fede/eal/cap_bridge.py",
             "src/fede/eal/logistics_skills.py", "src/fede/eal/logistics_providers.py",
             "src/fede/eal/logistics_contracts.py", "src/fede/eal/tote_native_api.py",
             "src/fede/eal/native_program_pump.py",
             "src/fede_runtime/permissions.py", "src/fede/providers/base.py",
             "src/fede/providers/codex_cli.py", "src/fede/providers/reliable.py")
    files = {name: "sha256:" + hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    # Default certification concerns SortingDataEngineAPI. Its attribute
    # discovery needs no constructor, simulator handle or physical-state read.
    if implementation is None:
        implementation = SortingDataEngineAPI.__new__(SortingDataEngineAPI)
    body = {"schema": "fede.eal.cap_executor_identity.v1", "files": files,
            "syntax_allowlist": sorted(API_METHODS),
            "capabilities": callable_api_methods(implementation),
            "capability_scope": "callable_methods_on_api_implementation",
            "api_implementation": type(implementation).__module__ + "." + type(implementation).__name__,
            "generation_command": list(CODEX_GENERATION_COMMAND),
            "execution_tooling": False, "no_external_io": True}
    return {**body, "sha256": _hash(json.dumps(body, sort_keys=True, separators=(",", ":")))}


def _execute(source, api):
    allowed = {name: value for name, value in {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "enumerate": enumerate, "float": float, "int": int, "len": len, "list": list,
        "max": max, "min": min, "print": print, "range": range, "reversed": reversed,
        "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
        "tuple": tuple, "zip": zip}.items()}
    allowed.update(ValueError=ValueError, RuntimeError=RuntimeError, Exception=Exception)
    namespace = {"__builtins__": allowed, "math": math}
    from .logistics_contracts import CONSTRUCTORS
    namespace.update(CONSTRUCTORS)
    proxy = CapabilityProxy(api)
    namespace.update({name: getattr(proxy, name) for name in API_METHODS if callable(getattr(api, name, None))})
    # AST validation, restricted builtins and the capability proxy bound generated execution.
    exec(compile(parse_source(source), "offline_cap_program.py", "exec"), namespace, namespace)  # noqa: S102
    return namespace["run"](proxy)


def _timed_capability(stage, category, *, includes_native_action_wait=False):
    """Aggregate capability costs without recording privileged call arguments."""
    def decorate(function):
        @wraps(function)
        def invoke(self, *args, **kwargs):
            with timing_measure(stage, category=category, agent="cap",
                    includes_native_action_wait=includes_native_action_wait):
                return function(self, *args, **kwargs)
        return invoke
    return decorate


class SortingDataEngineAPI:
    """Full read access plus existing native physical controls and primitives."""
    __slots__ = ("_backend", "_cell", "_knowledge", "_output", "access", "calls", "_skills")

    def __init__(self, backend, cell, knowledge, output):
        self._backend, self._cell = backend, cell
        self._knowledge, self._output = knowledge, Path(output)
        self.access, self.calls = [], []
        self._skills = None

    def __getattr__(self, name):
        if name not in SHARED_TOOLS:
            raise AttributeError(name)
        def invoke(*args, **kwargs):
            if self._skills is None:
                from .logistics_skills import LogisticsSkills
                self._skills = LogisticsSkills(self)
            function = getattr(self._skills, name)
            with timing_measure("capability." + name, category="logistics_skill"):
                result = function(*args, **kwargs)
            # Keep large sensor/point-cloud data out of the synchronous API log.
            self._record(name, outcome_ok=result.get("ok") if isinstance(result, dict) else result is not None,
                         evidence_source="native_full_information_logistics_skill")
            return result
        return invoke

    def capabilities(self):
        import inspect
        from .logistics_skills import LogisticsSkills
        return {"schema": "fede.logistics.capabilities.v1", "information": "offline_full_information",
            "tools": {name: str(inspect.signature(getattr(LogisticsSkills, name))) for name in sorted(SHARED_TOOLS)},
            "ik_backend": "source_lsq", "ik_backends": ["source_lsq", "curobo"], "grasp_backend": "native_geometry",
            "grasp_pose_contract": {"pose": "selected_arm_native_TCP_in_world",
                "arm_default": "primary=left", "jaw_transform": "world_jaw=world_TCP@tcp_to_jaw",
                "pregrasp_pose": "native_TCP_approach_target", "jaw_axes": {"closing": "+X", "approach": "+Z"},
                "calibration": "frozen_source_geometry_only", "native_reachability_verified": False,
                "native_geometry_approach_tilt_deg": "default0; finite absolute angle<90; about physical closing axis",
                "native_geometry_source": {"default": "mask_pointcloud",
                    "explicit_offline_option": "world_fact_box_corners", "object_id_required_for": "world_fact_box_corners",
                    "authorization": "host_budget_guard.agent_profile=offline_data_engine; online_runtime and aspire_reference forbidden before world reads",
                    "scope": "actual visible native semantic identity plus measured authored rigid-box corners; no composite-body approximation",
                    "provenance": "robot sensor cloud keeps its original hash/time/count; world geometry separately records object_id/corners/hash/native time",
                    "candidates": "source geometry only; strict source IK, collision clearance and physical contact remain unverified"},
                "collision_verified": False, "grasp_verified": False},
            "motion_backend": "source_joint_interpolation", "collision_aware_motion": False,
            "motion_strategies": {"interpolation": {"collision_aware": False},
                                  "curobo": {"collision_aware": True, "models": ["g1_dex3", "pal_tiago_dual"],
                                             "availability": "checked by actual planning request"}},
            "optional_provider_clients": ["groundingdino_sam2_1", "sam3", "contact-graspnet"],
            "provider_availability": "checked on explicit request; unavailable or identity mismatch returns typed failure",
            "sam3_contact_graspnet_curobo_equivalence_claimed": False,
            "all_tools_native_validated": False}

    def bind_skill_context(self, seed, released):
        from .skill_seed import bind_released_skills
        self._knowledge["frozen_skill_context"] = bind_released_skills(seed, released)

    def bind_initial_contract(self, initial_contract):
        """Host-only freeze binding; generated programs cannot call this."""
        if not isinstance(initial_contract,dict):
            raise ValueError('native initial contract must be an object')
        previous=self._knowledge.get('initial_contract')
        if previous is not None and previous != initial_contract:
            raise ValueError('native initial contract changed inside a physical root')
        self._knowledge['initial_contract']=copy.deepcopy(initial_contract)

    def _record(self, kind, **fields):
        guard = getattr(self._backend, "budget_guard", None)
        if guard is not None:
            guard.check_wall()
        row = {"index": len(self.calls), "kind": kind, "sim_time": self._backend.native.time, **fields}
        self.calls.append(row)
        with (self._output / "api_calls.jsonl").open("a") as stream:
            stream.write(json.dumps(row, default=_json, allow_nan=False) + "\n")
        return row

    @_timed_capability("capability.observe", "observation")
    def observe(self):
        trace = self._backend.native._native_edge_sink
        robot = self._backend._capture_media(trace, delivered=True)
        value = self._backend.data_engine_observation(robot)
        value["scene"]["scene_spec"] = copy.deepcopy(self._knowledge["scene_spec"])
        value["task"]["contract"] = copy.deepcopy(self._knowledge["task"])
        value["controller_geometry"]["calibration"] = copy.deepcopy(self._knowledge["calibration"])
        value["action_contract"] = copy.deepcopy(self._knowledge.get("action_contract", {
            "available": False, "reason": "action contract was not supplied by this fixture"}))
        index = len(self.access)
        # RGB-D remains native image/depth files referenced by sample_id. All
        # scalar/structured world facts and robot state are copied verbatim.
        saved = copy.deepcopy(value)
        saved["robot_observable"].pop("rgb", None)
        saved["robot_observable"].pop("depth", None)
        write_new_json(self._output / f"observation_{index:04d}.json", saved)
        self.access.append({"kind": "observe", "ref": f"observation_{index:04d}.json",
                            "channels": ["world_fact", "robot_observable", "scene", "task", "controller_geometry"]})
        self._record("observe", sample_id=robot["sample_id"], channels=self.access[-1]["channels"])
        return value

    @_timed_capability("capability.knowledge_read", "planning")
    def knowledge(self, name):
        if name == "navigation":
            import numpy as np
            native = self._backend.native
            nav = getattr(native, "navigation", None)
            if nav is None:
                raise ValueError("actual native navigation map is unavailable")
            value = {"schema": "fede.eal.native_navigation_read.v1",
                "occupied": np.asarray(nav.occupied, dtype=bool).tolist(),
                "T_map_px": np.asarray(nav.T_map_px, dtype=float).tolist(),
                "resolution_m": float(nav.resolution),
                "robot_radius_m": float(native.settings.motion.robot_radius),
                "stance_tolerance_m": .15,
                "provenance": "actual native navigation; frozen authored robot radius",
                "native_state_written": False, "physics_advanced": False}
            ref = f"navigation_{len(self.access):04d}.json"
            write_new_json(self._output / ref, value)
            self.access.append({"kind": "knowledge", "name": name, "ref": ref,
                                "channels": ["world_fact", "controller_geometry"]})
            self._record("knowledge", name=name, ref=ref)
            return value
        if name not in self._knowledge:
            raise KeyError(name)
        self.access.append({"kind": "knowledge", "name": name})
        self._record("knowledge", name=name)
        return copy.deepcopy(self._knowledge[name])

    def mark(self, label):
        self._record("mark", label=str(label))
        return self._cell.note("cap_marker", label=str(label), source="offline_cap")

    @_timed_capability("capability.native_command", "action", includes_native_action_wait=True)
    def command(self, command):
        _finite(command)
        self._record("command", command=copy.deepcopy(command))
        self._backend._command(copy.deepcopy(command))

    @_timed_capability("capability.sort_all", "action", includes_native_action_wait=True)
    def sort_all(self, parcel_ids):
        self._require_g1_primitives()
        from logistics_benchmark.scripted import reference_sort_all
        parcels = list(parcel_ids)
        if len(set(parcels)) != len(parcels) or any(name not in self._cell.objects for name in parcels):
            raise ValueError("CaP queue must contain unique existing parcel ids")
        self._record("sort_all", parcels=parcels, implementation="authored guarded mechanical primitives")
        return reference_sort_all(self._cell, parcels)

    def sort_parcel(self, parcel_id):
        return self.sort_all([parcel_id])

    @_timed_capability("capability.native_primitive", "action", includes_native_action_wait=True)
    def primitive(self, name, parcel_id, **kwargs):
        self._require_g1_primitives()
        if name not in PRIMITIVES or parcel_id not in self._cell.objects:
            raise ValueError("unknown primitive or parcel")
        from logistics_benchmark import scripted
        self._record("primitive", primitive=name, parcel_id=parcel_id, kwargs=kwargs)
        return getattr(scripted, name)(self._cell, parcel_id, **copy.deepcopy(kwargs))

    def _require_g1_primitives(self):
        if self._knowledge.get("robot_profile", {}).get("id") == "pal_tiago_dual":
            raise ValueError("G1 mechanical primitives are unavailable for TIAGo; use its native motors and source kinematics")

    @_timed_capability("planning.navigation_preflight", "planning")
    def plan_navigation(self, goal_xy):
        """Inspect an authored map route, without commands or a virtual reset.

        Snapping mirrors the existing stance helper's connected component and
        tolerance; the real route helper also checks diagonal corner passage.
        Returning a distant nearest cell never authorizes a relaxed stance.
        """
        import numpy as np
        from scipy.ndimage import label
        from logistics_benchmark.runtime.helpers.navigation import free_space, pixel, route
        wanted = np.asarray(goal_xy, dtype=float)
        if wanted.shape != (2,) or not np.isfinite(wanted).all():
            raise ValueError("navigation goal must contain exactly two finite world coordinates")
        native = self._backend.native
        nav = getattr(native, "navigation", None)
        if nav is None:
            raise ValueError("actual native navigation map is unavailable")
        # The base read is physical, never supplied by the generated program.
        position, _ = native.pelvis.get_world_pose()
        current_xy = np.asarray(position, dtype=float)[:2]
        if current_xy.shape != (2,) or not np.isfinite(current_xy).all():
            raise ValueError("native base readback is invalid")
        radius = float(native.settings.motion.robot_radius)
        radius_evidence = None
        if hasattr(self,'pump'):
            from .logistics_navigation import refresh_tote_radius
            if self._skills is None:
                from .logistics_skills import LogisticsSkills
                self._skills = LogisticsSkills(self)
            radius_evidence = refresh_tote_radius(self._skills)
            radius = radius_evidence['radius_m']
        margin = float(native.settings.motion.route_clearance_margin)
        free = free_space(nav, radius)
        cells = np.argwhere(free)
        if not len(cells):
            raise ValueError("native navigation map has no free cell at the frozen robot radius")
        regions, _ = label(free, structure=np.ones((3, 3)))
        current = pixel(nav, current_xy)
        current_free = (0 <= current[0] < free.shape[0]
                        and 0 <= current[1] < free.shape[1] and bool(free[current]))
        component_origin = current
        if not current_free:
            component_origin = tuple(cells[np.linalg.norm(cells - np.asarray(current), axis=1).argmin()])
        reachable = np.argwhere(regions == regions[component_origin])
        homogeneous = np.column_stack((reachable[:, 1], reachable[:, 0], np.ones(len(reachable)))) @ nav.T_map_px.T
        xy = homogeneous[:, :2] / homogeneous[:, 2, None]
        desired = pixel(nav, wanted)
        desired_free = (0 <= desired[0] < free.shape[0] and 0 <= desired[1] < free.shape[1]
                        and bool(free[desired]) and regions[desired] == regions[component_origin])
        nearest = wanted if desired_free else xy[np.linalg.norm(xy - wanted, axis=1).argmin()]
        distance = float(np.linalg.norm(nearest - wanted))
        waypoints = route(nav, current_xy, nearest, radius, margin) if current_free else None
        result = {"schema": "fede.eal.native_navigation_plan.v1", "requested_goal_xy": wanted.tolist(),
            "measured_base_xy": current_xy.tolist(), "start_cell_free": bool(current_free),
            "nearest_reachable_goal_xy": nearest.tolist(), "snap_distance_m": distance,
            "stance_tolerance_m": .15, "within_stance_tolerance": distance <= .15,
            "route_waypoints_xy": None if waypoints is None else [np.asarray(p).tolist() for p in waypoints],
            "route_exists": waypoints is not None, "robot_radius_m": radius,
            "radius_evidence": radius_evidence,
            "native_state_written": False, "physics_advanced": False,
            "scope": "static occupancy planning; native collision/contact guards still decide execution"}
        self.access.append({"kind": "plan_navigation", "channels": ["world_fact", "controller_geometry"]})
        self._record("plan_navigation", **result)
        return result

    @_timed_capability("planning.pick_stance_preflight", "planning")
    def plan_pick_stances(self, parcel_id, *, standoffs=None):
        """Compare real box-side approaches without changing robot/object state."""
        self._require_g1_primitives()
        if parcel_id not in self._cell.objects:
            raise ValueError("pickup preflight requires an existing parcel")
        import numpy as np
        from logistics_benchmark.scripted import grasp_frame
        if standoffs is None:
            reach = float(self._backend.native.settings.motion.stance_reach)
            standoffs = [reach + offset for offset in (-.14, -.07, 0., .07)]
        distances = list(standoffs)
        if (not 1 <= len(distances) <= 8 or any(type(value) not in (int, float)
                or not math.isfinite(value) or not 0 < value <= 1. for value in distances)):
            raise ValueError("pickup preflight accepts one to eight positive finite standoffs up to one metre")
        candidates = []
        for axis in ("x", "-x", "y", "-y"):
            center, ahead, _, half_width, half_depth, _ = grasp_frame(self._cell, parcel_id,
                                                                       approach_axis=axis)
            for distance in distances:
                staging = self.plan_navigation((center[:2] - (distance + .27) * ahead[:2]).tolist())
                final = self.plan_navigation((center[:2] - (distance + .02) * ahead[:2]).tolist())
                def compact(plan):
                    keys = ("requested_goal_xy", "nearest_reachable_goal_xy", "snap_distance_m",
                            "within_stance_tolerance", "start_cell_free", "route_exists")
                    return {key: plan[key] for key in keys}
                waypoints = staging["route_waypoints_xy"]
                route_length = (None if waypoints is None else float(sum(np.linalg.norm(np.subtract(b, a))
                    for a, b in zip(waypoints, waypoints[1:]))))
                candidates.append({"approach_axis": axis, "standoff_m": float(distance),
                    "yaw": float(math.atan2(ahead[1], ahead[0])), "half_width_m": float(half_width),
                    "half_depth_m": float(half_depth), "staging": compact(staging), "final": compact(final),
                    "staging_route_length_m": route_length,
                    "navigation_legal": bool(all(plan["within_stance_tolerance"] and plan["route_exists"]
                                                 for plan in (staging, final)))})
        candidates.sort(key=lambda row: (not row["navigation_legal"],
            row["staging"]["snap_distance_m"] + row["final"]["snap_distance_m"],
            row["staging_route_length_m"] if row["staging_route_length_m"] is not None else math.inf))
        result = {"parcel_id": parcel_id, "candidates": candidates,
            "legal_candidate_count": sum(row["navigation_legal"] for row in candidates),
            "native_state_written": False, "physics_advanced": False,
            "native_reachability_verified": False,
            "scope": "static map preflight for measured box axes; arm collision, contact and lift guards remain authoritative"}
        self._record("plan_pick_stances", **result)
        return result

    @_timed_capability("planning.inverse_kinematics", "planning")
    def solve_ik(self, targets, *, max_nfev=150, seed_joints=None, arm="primary", backend=None,
                 joint_limit_reserve=None):
        """Read actual native configuration; return source-bounded targets only."""
        _finite(targets)
        if joint_limit_reserve is not None:
            if (self._knowledge.get('robot_profile', {}).get('id') != 'pal_tiago_dual'
                    or backend not in {None, 'source_lsq'}):
                raise ValueError('joint_limit_reserve requires TIAGO source IK')
            if not isinstance(joint_limit_reserve, dict):
                raise ValueError('joint_limit_reserve must map active source joint names to margins')
            _finite(joint_limit_reserve)
        if backend == "curobo":
            if not isinstance(targets, dict) or "position" not in targets:
                raise ValueError("collision IK requires one explicit Pose and arm")
            from .logistics_skills import LogisticsSkills, side
            if self._skills is None: self._skills = LogisticsSkills(self)
            selected = side(arm)
            result = self._skills.plan_motion(targets, arm=selected,
                strategy={"trajectory_planner": "curobo", "pose_planner": "integrated"})
            if not result.get("ok"): return result
            return {"ok": True, "arm": selected, "joint_positions": result["trajectory"]["joint_positions"][-1],
                    "backend": "curobo", "quality": {"converged": True, "collision_aware": True},
                    "native_state_written": False, "physics_advanced": False,
                    "planning_context": result["trajectory"]["planning_context"]}
        if backend not in {None, "source_lsq"}:
            return {"ok": False, "error": {"type": "unsupported_backend", "message": "requested IK backend is not configured"}}
        if isinstance(targets, dict) and "position" in targets:
            from .logistics_skills import LogisticsSkills, side
            if self._skills is None:
                self._skills = LogisticsSkills(self)
            selected = side(arm)
            seed = None if seed_joints is None else dict(zip(self._skills._names(selected),
                self._skills._validate_joints(selected, seed_joints).tolist()))
            result = self.solve_ik({selected: self._skills._pose(targets)}, max_nfev=max_nfev,
                                   seed_joints=seed if seed is not None else {},
                                   joint_limit_reserve=joint_limit_reserve)
            return {**result, "ok": result.get("quality", {}).get("converged") is True,
                    "arm": selected, "joint_positions": [result["joint_positions"][name] for name in self._skills._names(selected)],
                    "backend": "source_lsq"}
        if type(max_nfev) is not int or not 1 <= max_nfev <= 300:
            raise ValueError("IK max_nfev must be an integer between 1 and 300")
        profile = self._knowledge.get("robot_profile", {})
        if profile.get("id", "g1_dex3") not in {"g1_dex3", "pal_tiago_dual"}:
            raise ValueError("IK requires a supported native embodiment")
        import numpy as np
        from scipy.spatial.transform import Rotation
        native = self._backend.native
        positions = np.asarray(native.articulation.get_joint_positions())
        names = list(native.articulation.dof_names)
        if len(names) != len(positions) or not np.isfinite(positions).all():
            raise ValueError("native TIAGo joint readback is invalid")
        position, quaternion = native.pelvis.get_world_pose()
        base = np.eye(4)
        base[:3, 3] = position
        base[:3, :3] = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
        if profile.get("id") == "pal_tiago_dual":
            source = "TIAGo_source_MJCF"
        else:
            source = "G1_native_MJCF_torso_URDF_arms"
        from .logistics_skills import LogisticsSkills
        if self._skills is None: self._skills = LogisticsSkills(self)
        # The immutable source model is root-local; all positions/base values
        # above are still read afresh for every solve. Do not parse XML again
        # for each candidate pose or cache a previous measured robot state.
        model = self._skills._model()
        self._record("solve_ik", targets=copy.deepcopy(targets), max_nfev=max_nfev,
                     joint_limit_reserve=copy.deepcopy(joint_limit_reserve),
                     provenance="current_native_base_and_joint_readback; " + source + "; planning_only")
        measured = dict(zip(names, map(float, positions)))
        initial = dict(measured)
        if seed_joints is not None:
            if not isinstance(seed_joints, dict):
                raise ValueError("multi-arm IK seed must map native joint names to bounded values")
            from .logistics_skills import LogisticsSkills
            if self._skills is None: self._skills = LogisticsSkills(self)
            allowed = {n for selected in targets for n in self._skills._names(selected)}
            if set(seed_joints) - allowed:
                raise ValueError("IK seed contains inactive joints")
            for selected in targets:
                active = self._skills._names(selected)
                self._skills._validate_joints(selected, [seed_joints.get(n, measured[n]) for n in active])
            initial.update(seed_joints)
        # A single-arm Pose contract cannot silently request a torso move that
        # its returned seven-joint trajectory would discard. The legacy named
        # multi-joint IK path retains its full-body planning behavior.
        options = {"torso": measured["torso_lift_joint"], "torso_fixed_from_measurement": True} if profile.get("id") == "pal_tiago_dual" and (seed_joints is not None or joint_limit_reserve is not None) else {}
        if joint_limit_reserve is not None:
            if set(joint_limit_reserve) - {n for selected in targets for n in self._skills._names(selected)}:
                raise ValueError('IK joint reserve names an inactive arm joint')
            options['joint_limit_reserve'] = copy.deepcopy(joint_limit_reserve)
        answer, quality = model.solve(copy.deepcopy(targets), initial, base=base, max_nfev=max_nfev, **options)
        result = {"joint_positions": answer, "quality": json.loads(json.dumps(quality, default=_json)),
                  "native_state_written": False, "physics_advanced": False}
        if profile.get("id") != "pal_tiago_dual":
            # G1 accepts side-indexed seven-joint targets, not the TIAGo named
            # joint_positions command. Preserve the source arm's exact order.
            result["arm_targets"] = {side: [answer[name] for name in model.arms[side].names]
                                     for side in targets}
        return result


class SortingCaPExecutor:
    def __init__(self, request, backend, spec, task, output):
        from .native_budget import freeze_budget
        self.request, self.backend = dict(request), backend
        self.effective_budget = freeze_budget(request, getattr(backend, "episode", None))
        self.output = Path(output) / "cap_generation"
        self.output.mkdir(exist_ok=False)
        robot = backend.native.manifest.get("robot", {}).get("embodiment", "g1_dex3")
        tiago = robot == "pal_tiago_dual"
        controller = (BENCHMARK / "src/logistics_benchmark/runtime/backends/isaac_tiago_controller.py"
                      if tiago else BENCHMARK / "src/logistics_benchmark/scripted.py")
        if tiago:
            from .scenes.embodiments import native_profile
            profile = native_profile(robot)
            robot_knowledge = {"robot_profile": profile, "calibration": copy.deepcopy(profile),
                "robot_description": (ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml").read_text(),
                "robot_description_format": "mjcf", "mechanical_primitives_available": False,
                "kinematics_source": (ROOT / "src/fede/eal/tiago_kinematics.py").read_text()}
        else:
            robot_knowledge = {"calibration": json.loads((BENCHMARK / "assets/robot/calibration.json").read_text()),
                "robot_urdf": (BENCHMARK / "assets/robot/g1_29dof_with_hand.urdf").read_text(),
                "robot_profile": {"id": "g1_dex3"},
                "kinematics_source": (ROOT / "src/fede/eal/g1_kinematics.py").read_text(),
                "mechanical_primitives_available": True}
        self.contract = TIAGO_CONTRACT if tiago else CONTRACT
        knowledge = {"scene_spec": copy.deepcopy(spec), "scene_manifest": copy.deepcopy(backend.scene_manifest),
                     "native_manifest": copy.deepcopy(backend.native.manifest), "task": copy.deepcopy(task),
                     "settings": asdict(backend.native.settings),
                     **robot_knowledge,
                     "authored_controller_source": controller.read_text(),
                     "action_contract": sorting_action_contract(backend.native)}
        self.knowledge = knowledge
        write_new_json(self.output / "knowledge.json", knowledge)
        self.metadata = {"schema": "fede.eal.offline_cap.v1", "agent_profile": "offline_data_engine",
            "permissions": ["world_fact", "robot_observable", "scene_structure", "task_stages", "controller_geometry", "authored_controller_source"],
            "controller_reuse": ("native TIAGo drives and source MJCF IK; G1 skills unavailable" if tiago
                                 else "authored mechanical primitives; generator chooses program/order/parameters"),
            "controller_source_sha256": _hash(knowledge["authored_controller_source"]),
            "model": request.get("cap_model", "gpt-6.1-sol") if request.get("cap_generate") else None,
            "generator_version": "fede.eal.offline_cap.v1", "native_execution_started": False,
            "generated": bool(request.get("cap_generate")), "success_predicate_modified": False,
            "executor_identity": executor_identity(), "no_external_io": True, "execution_tooling": False,
            "generation_command": list(CODEX_GENERATION_COMMAND),
            "usage_source": "estimated_whitespace_units", "usage_is_billable_tokens": False}
        self.api = None

    def __call__(self, backend):
        self.metadata["phase"] = "context_setup"
        try:
            self._run(backend)
            self.metadata["program_execution_complete"] = True
        except Exception as exc:
            phase = self.metadata["phase"]
            self.metadata["program_execution_complete"] = False
            if phase in {"validation", "execution"}:
                self.metadata["program_error"] = {"kind": "code_contract" if phase == "validation" else "program_execution",
                    "phase": phase, "type": type(exc).__name__, "message": str(exc)}
            else:
                self.metadata["infrastructure_error"] = {"phase": phase, "type": type(exc).__name__, "message": str(exc)}
            raise

    def _run(self, backend):
        emit = backend.native._native_edge_sink.observe_script_event
        if self.knowledge.get("robot_profile", {}).get("id") == "pal_tiago_dual":
            cell = _NativeSortingCell(backend.native, emit)
        else:
            from logistics_benchmark.scripted import Cell
            cell = Cell(backend.native, BENCHMARK, backend.native.settings, emit=emit)
        cell._episode_evaluator = backend.native._native_edge_sink.evaluator
        cell._policy_source = "offline_cap"
        self.api = SortingDataEngineAPI(backend, cell, self.knowledge, self.output)
        initial = self.api.observe()
        initial["robot_observable"].pop("rgb", None)
        initial["robot_observable"].pop("depth", None)
        # Generation sees the same full facts and source knowledge that its
        # executable program may query; no online-observer redaction applies.
        initial["knowledge"] = copy.deepcopy(self.knowledge)
        initial["source_access"] = {key: {"available": True, "sha256": _hash(self.knowledge[key]),
            "access": f"api.knowledge('{key}')", "ref": "knowledge.json"}
            for key in ("authored_controller_source", "robot_description" if "robot_description" in self.knowledge else "robot_urdf")}
        if "kinematics_source" in self.knowledge:
            initial["source_access"]["kinematics_source"] = {"available": True,
                "sha256": _hash(self.knowledge["kinematics_source"]),
                "access": "api.knowledge('kinematics_source')", "ref": "knowledge.json"}
        write_new_json(self.output / "input_context.json", initial)
        if self.request.get("cap_generate"):
            self.metadata["phase"] = "generation"
            from fede.providers.base import GenerationRequest
            from fede.providers.codex_cli import CodexCLIProvider
            from fede.providers.reliable import ReliableProvider
            provider = CodexCLIProvider(command=CODEX_GENERATION_COMMAND, model_id=self.metadata["model"],
                                       timeout_s=float(self.effective_budget["provider_timeout_seconds"]
                                           if self.effective_budget else self.request.get("cap_generation_timeout_s", 600.)))
            provider = ReliableProvider(provider, self.output / "provider_requests")
            request = GenerationRequest(messages=({"role": "system", "content": self.contract},
                {"role": "user", "content": json.dumps(initial, ensure_ascii=False, default=_json)}),
                model=self.metadata["model"], max_output_tokens=self.effective_budget["max_output_tokens_per_call"]
                    if self.effective_budget else 8192,
                metadata={"reasoning_effort": self.request.get("cap_effort", "medium"),
                          "no_external_io": True, "execution_tooling": False})
            write_new_json(self.output / "request.json", request.as_dict())
            guard = getattr(backend, "budget_guard", None)
            started = time.monotonic()
            from .native_budget import activate_native_budget_guard
            with activate_native_budget_guard(guard):
                response = provider.generate(request)
            self.metadata.update(generation_wall_seconds=time.monotonic()-started,
                                 prompt_sha256=_hash(request.canonical()), usage=dict(response.usage))
            exact = response.raw.get("usage_is_exact") is True
            self.metadata.update(provider_usage_exact=exact,
                usage_source=response.raw.get("usage_source", "unknown"),
                usage_is_billable_tokens=exact)
            if guard is not None:
                self.metadata["native_budget_enforcement"] = guard.report()
            write_new_json(self.output / "response.json", response.as_dict())
            self.metadata["phase"] = "validation"
            source = parse_source(response.text)
        else:
            self.metadata["phase"] = "validation"
            path = Path(self.request["cap_program"])
            source = parse_source(path.read_text())
            self.metadata.update(source_program=str(path), source_program_sha256=_hash(path.read_text()))
        (self.output / "program.py").write_text(source)
        self.metadata.update(program_sha256=_hash(source), native_execution_started=True, phase="execution")
        self.metadata["attempt_execution_identity"] = {
            "executor_sha256": self.metadata["executor_identity"]["sha256"],
            "program_sha256": self.metadata["program_sha256"], "scene_identity_modified": False}
        write_new_json(self.output / "program_manifest.json", self.metadata)
        backend.native._reference_deadline = backend.native.time + (self.effective_budget["sim_seconds"]
            if self.effective_budget else float(self.knowledge["task"]["default_budgets"]["simulation_seconds"]) * len(cell.objects))
        backend.native._eal_reference_bridge = backend
        backend.native._next_eal_image = backend.native.time
        try:
            _execute(source, self.api)
        finally:
            backend.native._eal_reference_bridge = None
            backend.native._reference_deadline = None
            write_new_json(self.output / "primitive_events.json", {"events": cell.log})

    def finalize(self):
        self.metadata["input_access"] = copy.deepcopy(self.api.access if self.api else [])
        self.metadata["api_call_count"] = len(self.api.calls) if self.api else 0
        write_new_json(self.output / "execution_manifest.json", self.metadata)


def make_sorting_executor(request, backend, spec, task, output):
    if request.get("agent_profile") != "offline_data_engine":
        raise ValueError("omniscient native CaP requires offline_data_engine")
    executor = SortingCaPExecutor(request, backend, spec, task, output)
    return executor, executor.metadata
