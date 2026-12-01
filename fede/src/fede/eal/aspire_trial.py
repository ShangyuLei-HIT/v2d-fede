"""ASPIRE code execution and observation-feedback loop over native EAL callbacks.

This is an explicitly versioned port, not an execution of a paper task. The
paper checkout supplies its real multi-turn prompt builder/parser. The separate
ASPIRE CAP checkout supplies its real restricted ProgramExecutor and registry;
the paper checkout does not contain ProgramExecutor. Neither checkout is edited.

Generated ``policy(observation, memory, public_task)`` functions retain Python
control logic across fresh sensor callbacks. Only their returned command reaches
the existing native backend. The adapter cannot reset, teleport, restore, inspect
the simulator, evaluate success, or call a hidden authored physical controller.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from ..providers.base import GenerationRequest, ProviderError
from .cap_bridge import _finite, binding
from .information_access import ASPIRE_REFERENCE
from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD, NativeBudgetExceeded
from .native_task_context import observation_summary, task_bound_request
from .schema import sha256
from .scenes.contracts import file_sha256
from .scenes.generator import write_new_json
from .execution_engine import RobotExecutionEngine
from .timing import timing_measure, timing_span
from .skill_seed import prompt_context

ROOT = Path(__file__).resolve().parents[3]
PAPER_ROOT = ROOT / "renference/code/ASPIRE-paper"
EXECUTOR_ROOT = ROOT / "renference/code/ASPIRE"
PAPER_COMMIT = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
EXECUTOR_COMMIT = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
PAPER_SOURCES = (
    "aspire/sim/cap/utils/launch_utils.py",
    "aspire/sim/cap/llm/client.py",
    "aspire/sim/cap/envs/tasks/base.py",
)
EXECUTOR_SOURCES = tuple("src/cap_harness/" + name + ".py" for name in
                         ("__init__", "runtime", "registry", "contracts", "errors"))
HOST_SOURCES = (
    "src/fede/eal/aspire_trial.py", "src/fede/eal/cap_bridge.py",
    "src/fede/eal/information_access.py", "src/fede/eal/native_task_context.py",
    "src/fede/eal/native_budget.py", "src/fede/eal/backends/isaac_sorting.py",
    "src/fede/eal/backends/isaac_tote.py",
)
ROBOT_FIELDS = frozenset({
    "sample_id", "physics_tick", "sim_time", "job_instruction", "joint_names",
    "joint_positions", "joint_velocities", "rgb", "depth", "ego_rgb", "ego_depth_m",
    "ego_image", "ego_depth", "camera_calibration", "odometry", "terminal_results",
    "elevation_stations", "proprioception", "robot_state", "observation_provenance",
})
FORBIDDEN_FIELDS = frozenset({
    "world_fact", "private_grader", "contact_matrix", "native_task_predicates",
    "ground_truth", "groundtruth", "native_env", "raw_state", "sim_state",
    "scene", "scene_metadata", "controller_geometry", "authored_controllers",
    "object_pose", "object_poses", "contact_pairs", "task_success", "native_success",
    "reward", "grader", "evaluation", "inventory_products", "bin_geometry", "workcell",
})
TOOLS = ("get_observation", "get_task_context", "get_memory", "run_policy", "replan")
PORT_DELTA = [
    "EAL logistics_sorting/tote_exchange and G1/TIAGo replace upstream paper tasks and robots",
    "robot sensor allowlist and public job replace paper task-specific observation adapters",
    "native EAL motor command return replaces upstream task-specific motion tools",
    "ASPIRE CAP ProgramExecutor/ToolRegistry are from a separately pinned ASPIRE checkout",
    "only pure paper prompt/parser helpers are compiled; paper network/retry/service startup is not imported",
    "one configured model is used; no original multi-model ensemble identity is claimed",
    "persistent memory and fresh callback policy execution replace synchronous multi-action RPC blocks",
    "FINISH stops the policy and never overrides the native evaluator",
]


def _identity(path, expected, sources=()):
    commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            check=True, text=True, capture_output=True).stdout.strip()
    if commit != expected:
        raise ValueError("ASPIRE checkout revision differs from fixed port pin: " + str(path))
    if sources and subprocess.run(["git", "-C", str(path), "diff", "--quiet", expected,
                                  "--", *sources], check=False).returncode:
        raise ValueError("pinned ASPIRE implementation files have local modifications: " + str(path))
    return {"repository": str(Path(path).resolve()), "revision": commit}


def _source_hash(source):
    return "sha256:" + hashlib.sha256(source.encode("utf-8")).hexdigest()


def _source_files(paper_root=PAPER_ROOT, executor_root=EXECUTOR_ROOT):
    return {str((root / relative).resolve()): file_sha256(root / relative)
            for root, relatives in ((Path(paper_root), PAPER_SOURCES),
                                    (Path(executor_root), EXECUTOR_SOURCES),
                                    (ROOT, HOST_SOURCES)) for relative in relatives}


def information_contract():
    """The actual allowlist is part of the integration pin, not a prose claim."""
    return {"schema": "fede.eal.aspire_trial_information.v1", "agent_profile": ASPIRE_REFERENCE,
            "channels": ["robot_observable", "public_task"],
            "robot_fields": sorted(ROBOT_FIELDS), "forbidden_fields": sorted(FORBIDDEN_FIELDS),
            "unknown_robot_fields": "reject", "world_fact_read": False,
            "initial_contract": "public API and embodiment actuator metadata only",
            "memory": "trial-local detached state; frozen initial memory only",
            "native_success_read": False}


def native_action_contract(task, robot, *, public_robot=None):
    """Public command signatures/units, without scene geometry or controller code."""
    if robot not in {"g1_dex3", "pal_tiago_dual"}:
        raise ValueError("unsupported ASPIRE EAL robot")
    fields = list(binding(task, agent_profile=ASPIRE_REFERENCE).action_fields)
    result = {"schema": "fede.eal.aspire_trial_actions.v1", "task": task, "robot": robot,
              "callback_arity": 1 if task == "logistics_sorting" else 2,
              "generated_entrypoint": "policy(observation, memory, public_task)",
              "return": "one command mapping or None; no implicit physics step",
              "allowed_fields": fields, "native_grader_unchanged": True,
              "reset_teleport_restore_allowed": False,
              "joint_position_units": "SI: rad for revolute, metre for prismatic",
              "joint_velocity_units": "SI per second", "joint_effort_units": "N*m in native DOF order",
              "feedback": "next callback actual sensor observation; command acceptance is not completion"}
    if task == "logistics_sorting":
        result.update(required=["seconds"], duration_unit="second",
            duration_maximum_seconds=1.0,
            duration_constraint="0 < seconds <= 1.0, aligned to whole native controller periods",
            base_velocity="[forward_m_s,lateral_m_s,yaw_rad_s] via existing native controller",
            joint_positions="joint-name to position target mapping",
            arm_targets="left/right to ordered arm joint positions",
            hand_targets="left/right to ordered hand joint positions",
            joint_efforts="native DOF ordered effort vector; cannot mix with other control fields",
            effort_mode="switch to direct efforts is irreversible until host starts a new physical root")
    else:
        result.update(hold_ticks="positive integer, maximum floor(0.1*physics_hz), default round(0.05*physics_hz)",
            joint_positions="position-controlled joint-name to target mapping",
            joint_velocities="velocity-controlled joint-name to rad/s mapping",
            base_velocity="G1 only: [forward_m_s,lateral_m_s,yaw_rad_s]; TIAGo uses native wheel joints",
            elevation_target_m="native docking/stop guard applies; never a robot pose setter",
            terminal={"read_label": ["transaction_id", "entity_id"],
                      "scan_exchange": ["transaction_id", "new_bin_id"],
                      "confirm": ["transaction_id", "new_bin_id", "scan_receipt_id"]})
    if public_robot is not None:
        _check_forbidden(public_robot)
        result["actuators"] = copy.deepcopy(public_robot)
    return result


def public_robot_contract(robot):
    """Read only source actuator names, units and limits; omit controller geometry."""
    from .scenes.embodiments import native_profile
    profile = native_profile(robot)
    return {"robot": robot, "joints": {name: {key: copy.deepcopy(value)
        for key, value in spec.items() if key in {"control", "limits", "control_limits",
                                                "position_unit", "max_force_or_torque"}}
        for name, spec in profile["joints"].items()},
        "joint_groups": copy.deepcopy(profile.get("joint_groups", {})),
        "physics_hz": profile.get("base", {}).get("physics_hz"),
        "base_velocity_limits": copy.deepcopy(profile.get("base", {}).get("velocity_limits"))}


def build_boundary_pin(*, paper_root=PAPER_ROOT, executor_root=EXECUTOR_ROOT,
                       public_robots=None):
    """Return attachment-ready pins and the complete source dependency manifest."""
    paper = _identity(paper_root, PAPER_COMMIT, PAPER_SOURCES)
    executor = _identity(executor_root, EXECUTOR_COMMIT, EXECUTOR_SOURCES)
    contracts = [native_action_contract(task, robot,
        public_robot=(public_robots or {}).get(robot))
        for task in ("logistics_sorting", "tote_exchange")
        for robot in ("g1_dex3", "pal_tiago_dual")]
    return {"schema": "fede.eal.aspire_trial_boundary.v1", **paper,
            "executor": executor, "source_files": _source_files(paper_root, executor_root),
            "information_contract": information_contract(), "action_contracts": contracts,
            "information_contract_sha256": sha256(information_contract()),
            "action_contract_sha256": sha256(contracts), "port_delta": list(PORT_DELTA),
            "claim": "ASPIRE code-and-feedback port on EAL under a restricted information condition",
            "same_upstream_paper_benchmark": False}


def verify_boundary_pin(pin):
    if pin.get("schema") != "fede.eal.aspire_trial_boundary.v1":
        raise ValueError("ASPIRE EAL trial requires its explicit boundary pin")
    if pin.get("revision") != PAPER_COMMIT or pin.get("executor", {}).get("revision") != EXECUTOR_COMMIT:
        raise ValueError("ASPIRE provenance revision differs from the selected checkout")
    _identity(Path(pin["repository"]), PAPER_COMMIT, PAPER_SOURCES)
    _identity(Path(pin["executor"]["repository"]), EXECUTOR_COMMIT, EXECUTOR_SOURCES)
    expected_files = _source_files(Path(pin["repository"]), Path(pin["executor"]["repository"]))
    if pin.get("source_files") != expected_files:
        raise ValueError("ASPIRE EAL port sources changed after boundary freeze")
    contracts = pin.get("action_contracts")
    expected_contracts = [native_action_contract(task, robot,
        public_robot=next((row.get("actuators") for row in contracts
            if row.get("task") == task and row.get("robot") == robot), None))
        for task in ("logistics_sorting", "tote_exchange")
        for robot in ("g1_dex3", "pal_tiago_dual")] if isinstance(contracts, list) else None
    if (contracts != expected_contracts or pin.get("information_contract") != information_contract()
            or pin.get("information_contract_sha256") != sha256(information_contract())
            or pin.get("action_contract_sha256") != sha256(pin.get("action_contracts"))):
        raise ValueError("ASPIRE information/action pin is inconsistent")
    return pin


def _compile_helpers(path, names, namespace):
    tree = ast.parse(Path(path).read_bytes(), filename=str(path))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError("pinned ASPIRE pure helper is missing")
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), *selected], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


def _upstream(pin):
    paper = Path(pin["repository"])
    namespace = {"copy": copy}
    _compile_helpers(paper / PAPER_SOURCES[1], {"collapse_text_image_inputs"}, namespace)
    _compile_helpers(paper / PAPER_SOURCES[0],
        {"_build_multi_turn_decision_prompt", "_parse_multi_turn_decision"}, namespace)
    source = ast.parse((paper / PAPER_SOURCES[2]).read_bytes())
    systems = [node.value.value for node in ast.walk(source)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str) and any(isinstance(target, ast.Attribute)
            and target.attr == "_system_prompt" for target in node.targets)]
    if len(systems) != 1:
        raise ValueError("upstream ASPIRE system prompt is ambiguous")
    executor_root = Path(pin["executor"]["repository"]) / "src"
    sys.path.insert(0, str(executor_root))
    from cap_harness.registry import ToolRegistry
    from cap_harness.runtime import ProgramExecutor
    for module in ("cap_harness", "cap_harness.runtime", "cap_harness.registry",
                   "cap_harness.contracts", "cap_harness.errors"):
        path = Path(sys.modules[module].__file__).resolve()
        if str(path) not in pin["source_files"] or file_sha256(path) != pin["source_files"][str(path)]:
            raise ValueError("loaded ProgramExecutor module differs from the pinned ASPIRE source")
    return ToolRegistry, ProgramExecutor, namespace, systems[0]


def _check_forbidden(value):
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in FORBIDDEN_FIELDS or (key == "basis" and item == "world_fact"):
                raise ValueError("privileged field leaked into ASPIRE port: " + str(key))
            _check_forbidden(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_forbidden(item)


def _robot_observation(observation):
    if not isinstance(observation, Mapping):
        raise TypeError("ASPIRE policy requires a robot observation mapping")
    _check_forbidden(observation)
    if "robot_observable" in observation:
        if set(observation) - {"robot_observable", "agent_profile", "sample_id", "physics_tick", "sim_time"}:
            raise ValueError("ASPIRE observation envelope contains unapproved channels")
        observation = observation["robot_observable"]
    if not isinstance(observation, Mapping) or set(observation) - ROBOT_FIELDS:
        raise ValueError("ASPIRE robot observation contains fields outside its pinned allowlist")
    _sensor_values(observation)
    return copy.deepcopy(dict(observation))


def _sensor_values(value):
    """A field name never authorizes a live simulator or arbitrary Python handle."""
    import numpy as np
    if value is None or isinstance(value, (str, bool, int, float, np.generic)):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("ASPIRE sensor arrays cannot carry Python objects")
        return
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("ASPIRE sensor mappings require string keys")
        for item in value.values():
            _sensor_values(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _sensor_values(item)
        return
    raise TypeError("ASPIRE robot sensors cannot contain live or arbitrary Python handles")


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _model_observation(value):
    """Send small numeric sensor arrays as values and actual RGB as image bytes."""
    import numpy as np
    from PIL import Image
    images = []

    def visit(item, path):
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise ValueError("ASPIRE sensor array cannot contain Python objects")
            if item.dtype == np.uint8 and item.ndim == 3 and item.shape[2] in (3, 4):
                stream = io.BytesIO()
                Image.fromarray(item).save(stream, format="PNG")
                images.append({"type": "image_url", "image_url": {"url":
                    "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()}})
                return {"image_content_attached": True, "sensor_field": path,
                        **observation_summary(item)}
            if item.size <= 256:
                return visit(item.tolist(), path)
            return {"available_to_generated_python": True, **observation_summary(item)}
        if isinstance(item, np.generic):
            return visit(item.item(), path)
        if isinstance(item, Mapping):
            return {key: visit(child, path + "." + str(key)) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [visit(child, path + "[]") for child in item]
        if isinstance(item, float) and not math.isfinite(item):
            return {"sensor_value": "nonfinite", "valid": False}
        return copy.deepcopy(item)
    return visit(value, "robot_observable"), images


def _code(content):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
    if len(blocks) != 1:
        raise ValueError("ASPIRE must return exactly one fenced Python program")
    source = blocks[0].rstrip() + "\n"
    tree = ast.parse(source)
    if not any(isinstance(node, ast.FunctionDef) and node.name == "policy" for node in tree.body):
        raise ValueError("ASPIRE program must define policy(observation, memory, public_task)")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Import)):
            raise ValueError("ASPIRE continuation top level permits functions and import math only")
        if isinstance(node, ast.FunctionDef) and node.name in TOOLS:
            raise ValueError("ASPIRE program may not redefine a registered tool")
    return source


class AspireTrialAdapter:
    """One physical root's persistent, code-generating ASPIRE policy state."""
    agent_profile = ASPIRE_REFERENCE

    def __init__(self, config, provider, output, *, initial_memory=None):
        self.config = copy.deepcopy(config)
        self.task, self.robot = config["task"], config["robot"]
        from .skill_seed import load_skill_context
        self.official_skill_seed = copy.deepcopy(config.get("official_skill_seed"))
        if not isinstance(self.official_skill_seed, Mapping):
            self.official_skill_seed = load_skill_context(task=self.task, robot=self.robot, agent_profile="aspire_reference")
        self.pin = verify_boundary_pin(config["boundary_pin"])
        matches = [row for row in self.pin["action_contracts"]
                   if row.get("task") == self.task and row.get("robot") == self.robot]
        if len(matches) != 1:
            raise ValueError("ASPIRE task/robot lacks an exact frozen action contract")
        self.action_contract = copy.deepcopy(matches[0])
        self.model = str(config["model"])
        self.request_metadata = copy.deepcopy(config.get("request_metadata", {}))
        if not isinstance(self.request_metadata, dict):
            raise ValueError("ASPIRE request_metadata must be an object")
        for key in ("reasoning_effort", "thinking_type"):
            if key not in self.request_metadata and config.get(key) is not None:
                self.request_metadata[key] = config[key]
            if self.request_metadata.get(key) is None:
                self.request_metadata.pop(key, None)
        if ("thinking_type" in self.request_metadata
                and (not isinstance(self.request_metadata["thinking_type"], str)
                     or self.request_metadata["thinking_type"] not in {"enabled", "disabled"})):
            raise ValueError("ASPIRE thinking_type must be enabled or disabled")
        effort = self.request_metadata.get("reasoning_effort")
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise ValueError("ASPIRE reasoning_effort must be a nonempty string")
        self.allowed_response_models = copy.deepcopy(config.get("allowed_response_models", [self.model]))
        if (not isinstance(self.allowed_response_models, list) or not self.allowed_response_models
                or any(not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+@-]*", model)
                       for model in self.allowed_response_models)
                or len(set(self.allowed_response_models)) != len(self.allowed_response_models)):
            raise ValueError("ASPIRE allowed_response_models requires distinct exact model identifiers")
        self.max_output_tokens = config["max_output_tokens"]
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("ASPIRE needs a positive provider output ceiling")
        self.debug_rounds = int(config.get("max_debug_rounds_per_callback", 3))
        self.review_interval = int(config.get("review_every_commands", 256))
        if self.debug_rounds < 1 or self.review_interval < 1:
            raise ValueError("ASPIRE debug and review bounds must be positive")
        self.memory = copy.deepcopy(initial_memory if initial_memory is not None else config.get("initial_memory", {}))
        _check_forbidden(self.memory)
        _finite(self.memory)
        self.initial_contract = copy.deepcopy(config.get("initial_contract", {}))
        _check_forbidden(self.initial_contract)
        self.provider, self.output = provider, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.execution_engine = RobotExecutionEngine(
            lambda _primitive, _inputs: None,
            output_dir=self.output / "execution_engine",
            trace_id_prefix=f"{self.robot}-{self.task}")
        self.source, self.revisions, self.events = None, [], []
        self.observation, self.public_task, self.last_feedback = {}, {}, None
        self.callback_count = self.command_count = self.last_review = 0
        self.recovery_attempted, self.preaction_repairs = False, 0
        self.finished, self.repair_requested = False, False
        self.replan_reason = None
        self.executing = False
        self._pending_command_memory = None
        Registry, Executor, self.helpers, self.system_prompt = _upstream(self.pin)
        runtime = sys.modules[Executor.__module__]
        self.runtime_contract = {
            "safe_builtins": sorted(name for name in runtime._SAFE_BUILTINS if not name.startswith("_")),
            "allowed_imports": sorted(runtime.ALLOWED_IMPORTS),
            "private_identifiers_allowed": False,
            "registered_tools": list(TOOLS),
        }
        registry = Registry(shared_public_names=TOOLS, public_extension_allowlist=())
        for name, function in (("get_observation", lambda: copy.deepcopy(self.observation)),
                               ("get_task_context", lambda: copy.deepcopy(self.public_task)),
                               ("get_memory", lambda: copy.deepcopy(self.memory)),
                               ("run_policy", self._run_policy), ("replan", self._replan)):
            registry.register(function, name=name, public=True, layer="EAL ASPIRE port",
                              capability="robot sensors and one native command per callback")
        self.executor = Executor(registry)
        self.tool_documentation = registry.documentation()
        write_new_json(self.output / "trial_manifest.json", {
            "schema": "fede.eal.aspire_trial.v1", "task": self.task, "robot": self.robot,
            "model": self.model, "agent_profile": self.agent_profile,
            "request_metadata": self.request_metadata, "allowed_response_models": self.allowed_response_models,
            "boundary_pin": self.pin, "initial_memory_sha256": sha256(self.memory),
            "initial_contract_sha256": sha256(self.initial_contract),
            "official_skill_seed_sha256": sha256(self.official_skill_seed),
            "review_every_commands": self.review_interval,
            "max_debug_rounds_per_callback": self.debug_rounds,
            "max_output_tokens": self.max_output_tokens, "native_evaluation_is_external": True})

    def _event(self, value):
        row = {"index": len(self.events), "callback": self.callback_count,
               "command_count": self.command_count, **value}
        self.events.append(row)
        with (self.output / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        kind = str(value.get("kind", "event"))
        status = "error" if any(key in value for key in ("error", "error_type")) else "ok"
        try:
            calls = value.get("tool_calls")
            if isinstance(calls, list) and calls:
                for index, call in enumerate(calls):
                    call = call if isinstance(call, Mapping) else {"value": call}
                    tool = re.sub(r"[^A-Za-z0-9_.:/-]", "_", str(call.get("tool", f"call_{index}")))
                    call_status = "ok" if call.get("ok", True) else "error"
                    self.execution_engine.record(
                        f"aspire.tool.{tool}",
                        inputs={"callback": self.callback_count, "command_count": self.command_count,
                                "call_index": index, "inputs": observation_summary(call.get("inputs", {}))},
                        outputs=observation_summary(call), status=call_status,
                        diagnostics={"source_sha256": value.get("source_sha256")},
                        visual_evidence={"generation_ref": value.get("generation_ref")} if value.get("generation_ref") else {},
                        error=call.get("error_message"),
                        failure_signature=call.get("error_type"),
                    )
            else:
                self.execution_engine.record(
                    f"aspire.{kind}",
                    inputs={"callback": self.callback_count, "command_count": self.command_count},
                    outputs=observation_summary(value), status=status,
                    diagnostics={"source_sha256": value.get("source_sha256")},
                    visual_evidence={key: value[key] for key in ("observation_ref", "generation_ref") if value.get(key)},
                    error=value.get("error"),
                    failure_signature=value.get("error_type") or value.get("kind"),
                )
        except (TypeError, ValueError):
            pass

    def _replan(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("replan requires an observed reason")
        self.replan_reason = reason
        raise ValueError("ASPIRE continuation requested model review: " + reason)

    def _run_policy(self, policy):
        with timing_measure("trial.policy_execution", category="policy", agent="aspire",
                includes_native_action_wait=False):
            return self._run_policy_impl(policy)

    def _run_policy_impl(self, policy):
        if self.executing:
            raise ValueError("run_policy cannot be called recursively")
        self.executing = True
        staged_memory = copy.deepcopy(self.memory)
        try:
            command = policy(copy.deepcopy(self.observation), staged_memory, copy.deepcopy(self.public_task))
            _check_forbidden(staged_memory)
            _finite(staged_memory)
            if command is not None:
                if not isinstance(command, Mapping) or set(command) - set(self.action_contract["allowed_fields"]):
                    raise ValueError("invalid_policy_action: unsupported native command fields")
                _finite(command)
            self.memory = staged_memory
            return copy.deepcopy(command)
        finally:
            self.executing = False

    def _messages(self, reason):
        with timing_span("trial.prompt_assembly", category="generation_local", agent="aspire"):
            return self._messages_impl(reason)

    def _messages_impl(self, reason):
        measured, images = _model_observation(self.observation)
        content = [{"type": "text", "text": (
            "ASPIRE EAL native-action port. Generate a persistent Python callback named "
            "policy(observation, memory, public_task). Return exactly one native command mapping "
            "or None. Mutable memory is trial-local and persists. Each invocation receives fresh "
            "actual robot sensors. Use replan(reason) when current evidence requires code repair. "
            "Re-observe through the next callback; command acceptance is not physical success. "
            "Never reset, teleport, restore, import simulator/file/network APIs, change predicates, "
            "or replay already completed stages. Import math is permitted. Only functions and "
            "import math are permitted at program top level. Do not call run_policy yourself. "
            "Keep helpers in the same source. Return one complete fenced Python program.\n"
            "Helper/variable/attribute names beginning with '_' are forbidden. Use only the listed "
            "safe builtins; isinstance, hasattr and getattr are unavailable in this pinned executor. "
            "Localize the requested target using the supplied RGB and depth before manipulating it. "
            "If it is not visible, use a bounded observation motion and request review with fresh sensors. "
            "A stage counter or completed command sequence is not evidence of grasp, placement or completion. "
            "Only registered tools exist; skill-library examples naming other robot APIs need adaptation.\n"
            + json.dumps({"action_contract": self.action_contract, "public_task": self.public_task,
                "runtime_contract": self.runtime_contract,
                "initial_contract": self.initial_contract, "robot_observable": measured,
                "memory": self.memory, "repair_reason": reason}, ensure_ascii=False, sort_keys=True)
            + "\nRegistered ASPIRE ProgramExecutor tools:\n" + self.tool_documentation
            + "\nReleased skill guidance:\n" + json.dumps(self.config.get("skill_context", []),
                ensure_ascii=False, sort_keys=True)
            + "\nOfficial ASPIRE working skill library seed (editable, not yet FEDE-native verified):\n"
            + json.dumps(prompt_context(self.official_skill_seed), ensure_ascii=False, sort_keys=True)
            + "\nFocused primitive traces:\n" + json.dumps(
                self.execution_engine.prompt_view(limit=12), ensure_ascii=False, sort_keys=True))}, *images]
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": content}]
        if self.source is not None:
            feedback = {"parent_source_sha256": _source_hash(self.source),
                        "parent_source": self.source, "last_execution_feedback": self.last_feedback,
                        "current_command_count": self.command_count,
                        "physical_semantics": "continue current root; no reset or replay"}
            messages = self.helpers["_build_multi_turn_decision_prompt"](
                {"full_prompt": messages}, json.dumps(feedback, sort_keys=True, ensure_ascii=False))
        return tuple(messages)

    def _generate(self, reason):
        stage = "trial.repair_generation" if self.source is not None else "trial.initial_generation"
        with timing_span(stage, category="generation", agent="aspire"):
            return self._generate_impl(reason)

    def _generate_impl(self, reason):
        if self.source is not None and self.repair_requested:
            guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
            if guard is not None and guard.used["native_commands"] > 0:
                self.recovery_attempted = True
            else:
                self.preaction_repairs += 1
        request = task_bound_request(GenerationRequest(
            messages=self._messages(reason), model=self.model,
            temperature=float(self.config.get("temperature", .2)),
            max_output_tokens=self.max_output_tokens,
            sample_idx=len(self.revisions), metadata={
                **copy.deepcopy(self.request_metadata),
                "no_external_io": True, "execution_tooling": False,
                "agent": "aspire_eal_program_executor_port", "task": self.task, "robot": self.robot,
                "parent_source_sha256": _source_hash(self.source) if self.source else None,
                "information_contract_sha256": self.pin["information_contract_sha256"],
                "action_contract_sha256": self.pin["action_contract_sha256"]}))
        index = len([event for event in self.events if event["kind"] == "generation_submitted"])
        attempt = self.output / "generation" / f"{index:06d}"
        attempt.mkdir(parents=True, exist_ok=False)
        write_new_json(attempt / "request.json", request.as_dict())
        self._event({"kind": "generation_submitted", "request_sha256": request.cache_key(),
                     "generation_ref": str(attempt.relative_to(self.output)), "reason": reason})
        try:
            response = self.provider.generate(request)
            write_new_json(attempt / "response.json", response.as_dict())
            (attempt / "response.txt").write_text(response.text, encoding="utf-8")
            if response.model_id not in self.allowed_response_models:
                raise ProviderError("ASPIRE response model differs from the frozen allowed_response_models")
        except NativeBudgetExceeded:
            raise  # Admission refused new work; no transport request is replayed or classified as failed.
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise
            write_new_json(attempt / "failure.json", {"error_type": type(exc).__name__,
                "reason": str(exc), "automatic_replay": False, "outcome": "unknown",
                "response_recorded": (attempt / "response.json").is_file()})
            self._event({"kind": "provider_failed", "error_type": type(exc).__name__,
                         "generation_ref": str(attempt.relative_to(self.output)), "automatic_replay": False})
            if isinstance(exc, ProviderError):
                raise
            raise ProviderError(f"ASPIRE provider failure: {type(exc).__name__}: {exc}") from exc
        if self.source is not None:
            # Keep the actual paper parser, while refusing ambiguous/no-decision
            # replies that upstream otherwise silently treats as FINISH. Its
            # prompt permits REGENERATE immediately adjacent to the code fence;
            # a standalone-line requirement would reject that official format.
            outside_fences = re.sub(r"```.*?```", "", response.text, flags=re.DOTALL)
            decisions = re.findall(r"(?<![A-Z_])(REGENERATE|FINISH)(?![A-Z_])", outside_fences)
            if len(decisions) != 1:
                raise ValueError("ASPIRE review requires explicit REGENERATE or FINISH")
            with timing_span("trial.response_parse", category="generation_local", agent="aspire"):
                decision, content = self.helpers["_parse_multi_turn_decision"](response.text)
            if decision != {"REGENERATE": "regenerate", "FINISH": "finish"}[decisions[0]]:
                raise ValueError("ASPIRE review has conflicting decision content")
            if decision == "finish":
                self.finished = True
                self._event({"kind": "model_finish", "native_success_claimed": False})
                return
        else:
            content = response.text
        with timing_span("trial.program_compile_validation", category="generation_local", agent="aspire"):
            source = _code(content)
        parent = _source_hash(self.source) if self.source is not None else None
        source_hash = _source_hash(source)
        revision = {"revision": len(self.revisions), "source_sha256": source_hash,
                    "parent_source_sha256": parent, "reason": reason,
                    "generation_ref": str(attempt.relative_to(self.output)),
                    "first_callback": self.callback_count, "first_command_count": self.command_count}
        (attempt / "program.py").write_bytes(source.encode())
        write_new_json(attempt / "program_revision.json", revision)
        self.source = source
        self.revisions.append(revision)
        self.last_review = self.command_count
        self.repair_requested = False
        self._event({"kind": "program_revision", **revision})

    def __call__(self, observation, public_task=None):
        if self.finished:
            return None
        self.observation = _robot_observation(observation)
        self.public_task = copy.deepcopy(public_task if public_task is not None else
                                         self.observation.get("job_instruction", {}))
        _check_forbidden(self.public_task)
        self.callback_count += 1
        if not self.public_task or not isinstance(self.public_task, Mapping):
            raise ValueError("ASPIRE native callback needs its actual public task")
        for _ in range(self.debug_rounds):
            try:
                if self.source is None or self.repair_requested or self.command_count - self.last_review >= self.review_interval:
                    self._generate("bootstrap" if self.source is None else
                                   self.replan_reason or "bounded observation feedback review")
                if self.finished:
                    return None
                self.replan_reason = None
                memory_before = copy.deepcopy(self.memory)
                with timing_measure("trial.executor", category="program_execution", agent="aspire",
                        includes_policy_execution=True):
                    execution = self.executor.execute_program(self.source + "\nresult = run_policy(policy)\n")
                feedback = {"program_ok": execution.ok, "stdout": execution.stdout,
                    "error": str(execution.error) if execution.error else None,
                    "tool_calls": [{"tool": call.tool, "ok": call.ok,
                                    "error_type": call.error_type, "error_message": call.error_message}
                                   for call in execution.calls],
                    "source_sha256": _source_hash(self.source),
                    "observed_sample_id": self.observation.get("sample_id")}
                self.last_feedback = feedback
                self._event({"kind": "program_execution", **feedback})
                if not execution.ok or self.replan_reason:
                    self.repair_requested = True
                    continue
                command = _plain(execution.result)
                if command is None:
                    self.repair_requested = True
                    self.replan_reason = "program returned None; review actual current sensors before FINISH"
                    continue
                self.command_count += 1
                self._pending_command_memory = memory_before
                self._event({"kind": "native_command_returned", "command": command,
                             "physical_execution": "pending_native_backend",
                             "memory_sha256": sha256(self.memory)})
                return command
            except (ValueError, TypeError, SyntaxError, KeyError) as exc:
                self.last_feedback = {"program_ok": False, "error": f"{type(exc).__name__}: {exc}"}
                self.repair_requested = True
                self._event({"kind": "generation_or_program_rejected", **self.last_feedback})
        raise ValueError("ASPIRE callback exhausted its bounded debug rounds; physical root preserved")

    def record_native_feedback(self, feedback, *, repair=True):
        _check_forbidden(feedback)
        _finite(feedback)
        if (self._pending_command_memory is not None and feedback.get("command_applied") is False
                and feedback.get("physics_advanced") is False):
            # The native owner has certified no physical execution of this
            # command. Do not retain policy stage advances for an unapplied
            # action. Partial or uncertain execution preserves current memory.
            rejected_memory_hash = sha256(self.memory)
            self.memory = self._pending_command_memory
            self._event({"kind": "unapplied_command_memory_rolled_back",
                "rejected_memory_sha256": rejected_memory_hash,
                "restored_memory_sha256": sha256(self.memory), "physical_state_changed": False})
        self._pending_command_memory = None
        self.last_feedback = copy.deepcopy(dict(feedback))
        self.repair_requested = bool(repair)
        self._event({"kind": "native_feedback", "feedback": self.last_feedback, "repair": bool(repair)})

    def report(self):
        return {"schema": "fede.eal.aspire_trial_report.v1", "task": self.task, "robot": self.robot,
            "agent_profile": self.agent_profile, "model": self.model,
            "callback_count": self.callback_count, "returned_native_commands": self.command_count,
            "program_revisions": copy.deepcopy(self.revisions), "model_finished": self.finished,
            "recovery_attempted": self.recovery_attempted, "preaction_repairs": self.preaction_repairs,
            "recovery_evidence": "repair requested after active native budget recorded physical commands",
            "memory": copy.deepcopy(self.memory), "native_success": None,
            "native_success_source": "external frozen native evaluator only",
            "official_skill_seed": copy.deepcopy(self.official_skill_seed),
            "execution_engine": self.execution_engine.prompt_view(limit=1000),
            "information_contract_sha256": self.pin["information_contract_sha256"],
            "action_contract_sha256": self.pin["action_contract_sha256"],
            "port_delta": list(PORT_DELTA)}


def make_aspire_trial_callback(config, provider, output, *, initial_memory=None):
    """Construct fresh state per native worker/root; never share mutable trials."""
    return AspireTrialAdapter(config, provider, output, initial_memory=initial_memory)
