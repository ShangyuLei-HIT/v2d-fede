"""Frozen Agent policy, mutable TaskPrograms and continuous native trial recovery.

The callback returns one motor command. Only its caller may advance physics;
there are deliberately no simulator handles, reset hooks or grader setters in
this module. A program repair is a code revision, and a live recovery segment
is a physical attempt in the *same* episode. Neither revises the frozen Agent.

``make_trial_callback(config, output)`` is the native-worker entry point. Model
calls use the existing Provider/native-budget accounting, without creating a
ProgramSession or selecting a development champion. ASPIRE's pinned upstream
executor has a separate adapter; this executor is for FEDE offline generation.
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import io
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .cap_bridge import _finite, binding
from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD, NativeBudgetExceeded
from .native_task_context import observation_summary, task_bound_request
from .program_monitor import program_line_budget
from .scenes.generator import write_new_json
from .schema import sha256
from ..providers.base import GenerationRequest, Provider, ProviderError
from .execution_engine import RobotExecutionEngine
from .timing import timing_measure, timing_span

POLICY_SCHEMA = "fede.eal.frozen_trial_policy.v1"
DEFAULT_STRATEGY = {
    "allow_detection": True, "allow_replan": True, "allow_program_patch": True,
    "allow_live_continue": True, "max_repairs": 8, "max_program_decisions": "native_command_budget",
    "max_program_python_lines": 100000, "max_edits": 12, "max_replaced_fraction": .8,
    "max_prompt_trace_events": 32, "max_source_prompt_bytes": 24000,
}
_METHODS = frozenset({"get", "keys", "values", "items", "copy", "append", "extend",
    "pop", "sort", "reverse", "index", "count", "startswith", "endswith", "lower",
    "upper", "split", "splitlines", "join", "find", "rfind", "strip", "lstrip", "rstrip",
    "replace", "setdefault", "update"})
_API_METHODS = frozenset({"observe", "knowledge", "mark", "command", "sort_all", "sort_parcel",
    "primitive", "solve_ik", "plan_navigation", "plan_pick_stances", "source_excerpt",
    "controller_step", "controller_status"})
from .logistics_skills import SHARED_TOOLS
_API_METHODS = _API_METHODS | SHARED_TOOLS | {"capabilities"}
_MATH_NAMES = frozenset(name for name in dir(math) if not name.startswith("_"))
_NUMPY_NAMES = frozenset({"array", "asarray", "zeros", "ones", "eye", "clip", "linalg",
    "norm", "solve", "lstsq", "pinv", "inv", "cross", "dot", "matmul", "stack",
    "vstack", "hstack", "concatenate", "diag", "reshape", "transpose", "astype", "tolist",
    "arange", "linspace", "where", "sign", "shape", "size", "T", "ndim", "real", "imag",
    "sin", "cos", "tan", "arctan", "arctan2", "arccos", "arcsin", "minimum", "maximum", "isfinite",
    "float32", "float64", "int32", "int64", "bool_", "ndarray", "deg2rad", "rad2deg",
    "repeat", "tile", "expand_dims", "squeeze", "allclose", "nonzero", "argmin", "argmax",
    "min", "max", "sum", "mean", "std", "any", "all", "argsort", "svd", "eig", "cholesky"})
_BUILTINS = {name: value for name, value in {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len, "list": list,
    "max": max, "min": min, "range": range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "isinstance": isinstance, "issubclass": issubclass,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "KeyError": KeyError, "IndexError": IndexError, "RuntimeError": RuntimeError,
    "ArithmeticError": ArithmeticError, "AssertionError": AssertionError}.items()}


def source_sha256(source):
    return "sha256:" + hashlib.sha256(source.encode("utf-8")).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def _identifier(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value):
        raise ValueError(name + " must be a safe nonempty identifier")
    return value


def _validate_authored_sources(value):
    if isinstance(value, Mapping):
        for name, entry in value.items():
            if name == "authored_sources":
                if not isinstance(entry, Mapping):
                    raise ValueError("authored_sources must map names to immutable source records")
                for source_name, record in entry.items():
                    if (not isinstance(record, Mapping) or not isinstance(record.get("source"), str)
                            or source_sha256(record["source"]) != record.get("source_sha256")):
                        raise ValueError("authored source hash differs from complete UTF-8 bytes: " + str(source_name))
            else:
                _validate_authored_sources(entry)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_authored_sources(item)


@dataclass(frozen=True)
class FrozenTrialPolicy:
    """The JSON string is immutable; every exported nested object is detached.

    Trial/episode IDs are excluded from the policy hash. They identify evidence,
    not Agent changes, and must not allow one trial's memory to seed another.
    """
    canonical_json: str

    @classmethod
    def from_config(cls, config):
        value = copy.deepcopy(dict(config))
        if value.get("schema") != POLICY_SCHEMA:
            raise ValueError("expected " + POLICY_SCHEMA)
        if value.get("agent_profile", "offline_data_engine") != "offline_data_engine":
            raise ValueError("FEDE trial executor requires offline_data_engine; use the pinned ASPIRE adapter")
        value["agent_profile"] = "offline_data_engine"
        if value.get("execution_mode", "motor_callback") not in {"motor_callback", "native_api_program"}:
            raise ValueError("unknown frozen native execution mode")
        binding(value["task"], agent_profile=value["agent_profile"])
        for name in ("agent_revision_id", "harness_sha256"):
            if not isinstance(value.get(name), str) or not value[name]:
                raise ValueError("frozen policy requires " + name)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", value["harness_sha256"]):
            raise ValueError("harness_sha256 must bind the frozen harness bytes")
        for name in ("initial_memory", "skill_manifest", "initial_contract", "generation_config"):
            if not isinstance(value.get(name), dict):
                raise ValueError("frozen policy requires an object: " + name)
        _validate_authored_sources(value["initial_contract"])
        generation = value["generation_config"]
        if "max_output_tokens_per_call" in generation and (type(generation["max_output_tokens_per_call"]) is not int
                or generation["max_output_tokens_per_call"] < 1):
            raise ValueError("max_output_tokens_per_call must be a positive integer")
        if "generation_timeout_seconds" in generation:
            timeout = generation["generation_timeout_seconds"]
            if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("generation_timeout_seconds must be finite and positive")
        from tools.fede.run_cap_continuous import generation_provider_config
        # This resolver validates only explicit transport configuration. It does
        # not read credentials, instantiate a provider, or select session assets.
        value["generation_route"] = generation_provider_config(value["generation_config"])
        supplied = value.get("strategy", {})
        if not isinstance(supplied, dict) or set(supplied) - set(DEFAULT_STRATEGY):
            raise ValueError("unknown frozen trial strategy field")
        strategy = {**DEFAULT_STRATEGY, **supplied}
        for name in ("allow_detection", "allow_replan", "allow_program_patch", "allow_live_continue"):
            if type(strategy[name]) is not bool:
                raise ValueError(name + " must be boolean")
        for name in ("max_repairs", "max_program_python_lines", "max_edits",
                     "max_prompt_trace_events", "max_source_prompt_bytes"):
            if type(strategy[name]) is not int or strategy[name] < (0 if name == "max_repairs" else 1):
                raise ValueError(name + " must be a bounded nonnegative/positive integer")
        motor_limit = strategy["max_program_decisions"]
        if motor_limit != "native_command_budget" and (type(motor_limit) is not int or motor_limit < 1):
            raise ValueError("max_program_decisions must use native_command_budget or a positive integer")
        fraction = strategy["max_replaced_fraction"]
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("max_replaced_fraction must be in (0, 1]")
        value["strategy"] = strategy
        initial = value.get("initial_program")
        if initial is not None:
            if (not isinstance(initial, dict) or not isinstance(initial.get("source"), str)
                    or source_sha256(initial["source"]) != initial.get("source_sha256")
                    or not initial["source"].endswith("\n")):
                raise ValueError("initial_program must bind complete UTF-8 source bytes ending in LF")
            _identifier(initial.get("revision_id"), "initial program revision")
        value.pop("trial_id", None)
        value.pop("physical_episode_id", None)
        return cls(_json(value))

    def as_dict(self):
        return json.loads(self.canonical_json)

    @property
    def policy_sha256(self):
        return sha256(self.as_dict())


class TrialProgramError(ValueError):
    """A bounded program failure, not a manufactured native task verdict."""


class ReplanRequested(TrialProgramError):
    pass


class LiveContinueError(RuntimeError):
    """Native owner certifies the current state remains observable/continuable.

    Unknown execution, lost native state or physics invalidity must use a
    different exception. This marker permits re-observation and a new decision,
    never replay of the failed command or a reset of the physical scene.
    """


def _replan(reason):
    from .primitive_summary import bounded_diagnostic_text
    raise ReplanRequested(bounded_diagnostic_text(reason))


def compile_trial_program(source, filename, *, execution_mode="motor_callback", api=None):
    """Compile Python against the declared host-owned native/planning facade."""
    tree = ast.parse(source, filename=filename)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    main = [node for node in functions if node.name == "policy"]
    first = "api" if execution_mode == "native_api_program" else "observation"
    if len(main) != 1 or [a.arg for a in main[0].args.args] != [first, "memory", "public_task"]:
        raise TrialProgramError("define policy(" + first + ", memory, public_task)")
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) and not (
                isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            raise TrialProgramError("top level permits functions and docstrings only")
    forbidden = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
        ast.AsyncFunctionDef, ast.With, ast.AsyncWith, ast.Delete,
        ast.Yield, ast.YieldFrom, ast.Await)
    for node in ast.walk(tree):
        if isinstance(node, forbidden):
            raise TrialProgramError("unsupported program operation: " + type(node).__name__)
        if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.returns
                or node.args.defaults or node.args.kw_defaults or node.args.vararg
                or node.args.kwarg or node.args.posonlyargs or node.args.kwonlyargs
                or any(arg.annotation for arg in node.args.args)):
            raise TrialProgramError("function definitions cannot evaluate decorators, annotations or defaults")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_")
                or node.attr not in _METHODS | _MATH_NAMES | _NUMPY_NAMES | _API_METHODS):
            raise TrialProgramError("attribute is outside the planning API: " + node.attr)
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in {
                "eval", "exec", "compile", "open", "getattr", "setattr", "globals",
                "locals", "vars", "input", "breakpoint", "type", "super"}):
            raise TrialProgramError("system operation is outside the planning API")
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(part, ast.Attribute) for target in targets for part in ast.walk(target)):
                raise TrialProgramError("attribute mutation is outside the planning API")
    import numpy as np
    namespace = {"__builtins__": dict(_BUILTINS), "math": math, "np": np, "replan": _replan,
                 "api": api}
    from .logistics_contracts import CONSTRUCTORS
    namespace.update(CONSTRUCTORS)
    # Adapted official skills may use either api.tool(...) or injected tools.
    # The same host-owned facade and validators enforce both call paths.
    if api is not None:
        namespace.update({name: getattr(api, name) for name in _API_METHODS if callable(getattr(api, name, None))})
    exec(compile(tree, filename, "exec"), namespace)
    return namespace["policy"]


def _array_prompt(value):
    """Deterministic bounded numeric packet; runtime still receives every pixel."""
    import numpy as np
    numeric = value.dtype.kind in "biuf"
    finite = np.isfinite(value) if numeric else np.ones(value.shape, dtype=bool)
    if value.ndim in (2, 3) and (value.ndim == 2 or value.shape[-1] == 1):
        rows = np.linspace(0, value.shape[0] - 1, min(24, value.shape[0]), dtype=int)
        columns = np.linspace(0, value.shape[1] - 1, min(32, value.shape[1]), dtype=int)
        grid = value[np.ix_(rows, columns)]
        samples = grid.astype(object)
        if numeric:
            samples[~np.isfinite(grid)] = None
        else:
            samples = grid.astype(str)
        packet = {"sampling": "evenly_spaced_row_column_indices", "row_indices": rows.tolist(),
                  "column_indices": columns.tolist(), "sample_grid": samples.tolist()}
    else:
        indices = np.linspace(0, value.size - 1, min(768, value.size), dtype=int)
        grid = value.reshape(-1)[indices]
        samples = grid.astype(object)
        if numeric:
            samples[~np.isfinite(grid)] = None
        else:
            samples = grid.astype(str)
        packet = {"sampling": "evenly_spaced_flat_indices", "sample_indices": indices.tolist(),
                  "sample_values": samples.tolist()}
    if numeric:
        actual = value[finite]
        packet["statistics"] = {"finite_count": int(finite.sum()),
            "nonfinite_count": int(value.size - finite.sum()),
            "finite_min": float(actual.min()) if actual.size else None,
            "finite_max": float(actual.max()) if actual.size else None,
            "finite_mean": float(actual.mean()) if actual.size else None}
    return {**observation_summary(value), **packet,
        "prompt_encoding": "deterministic_grid_and_statistics",
        "runtime_access": "policy receives the full original array; this compact prompt encoding is not an information-access restriction"}


def _pack_sources(sources, source_budget, related_source):
    """A source retrieval view, never a change to authorized runtime reads."""
    result = {}
    related_names = set(re.findall(r"\b[A-Za-z_]\w*\b", related_source or ""))
    for name, entry in sources.items():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("source"), str):
            result[name] = copy.deepcopy(entry)
            continue
        source = entry["source"]
        actual_hash = source_sha256(source)
        if entry.get("source_sha256") != actual_hash:
            raise TrialProgramError("authored source hash differs from immutable source bytes: " + str(name))
        record = {"source_sha256": actual_hash, "source_bytes": len(source.encode("utf-8")),
            "runtime_access": "complete source is readable in observation['initial_contract']['authored_sources'] "
                "and any authored_sources channel supplied by the native owner; this index is prompt encoding only"}
        if len(source.encode("utf-8")) <= source_budget[0]:
            record["source"] = source
            source_budget[0] -= len(source.encode("utf-8"))
        else:
            try:
                tree = ast.parse(source)
            except SyntaxError:
                definitions = []
            else:
                definitions = [node for node in ast.walk(tree)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            # Keep the complete compact name/line index; attach larger signatures
            # and exact function snippets only within the frozen byte allowance.
            record["definition_index"] = [{"name": node.name, "line": node.lineno,
                "end_line": node.end_lineno} for node in definitions]
            record["snippets"] = []
            relevant = sorted(definitions, key=lambda node: (
                node.name not in related_names,
                not any(word in node.name.lower() for word in ("kinematic", "inverse", "forward", "solve", "command", "grasp")),
                node.lineno))
            for node in relevant:
                snippet = ast.get_source_segment(source, node) or ""
                size = len(snippet.encode("utf-8"))
                if 0 < size <= source_budget[0]:
                    record["snippets"].append({"name": node.name, "source": snippet,
                        "start_line": node.lineno, "end_line": node.end_lineno})
                    source_budget[0] -= size
            record["encoding"] = "complete_definition_index_and_selected_exact_snippets"
        result[name] = record
    return result


def _wire_observation(value, images, path="observation", *, arrays=None, source_budget=None, related_source=None):
    """Pack large prompt arrays; optionally retain exact .npy evidence on disk."""
    import numpy as np
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TrialProgramError("observation cannot contain Python object arrays")
        stored = None
        if arrays is not None:
            stored = {"array_ref": f"array_{len(arrays):04d}.npy", **observation_summary(value)}
            arrays.append((path, value))
        if value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] in (3, 4):
            from PIL import Image
            stream = io.BytesIO()
            Image.fromarray(value).save(stream, format="PNG")
            image_ref = f"image_{len(images):04d}.png"
            images.append((path, stream.getvalue()))
            return {"attached_image": path, "image_ref": image_ref, **(stored or observation_summary(value))}
        if stored is not None:
            return stored
        if value.size > 4096 or value.dtype.kind in "f" and not np.isfinite(value).all():
            return _array_prompt(value)
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        if arrays is None and path.endswith(".authored_sources") and source_budget is not None:
            return _pack_sources(value, source_budget, related_source)
        return {str(key): _wire_observation(item, images, path + "." + str(key), arrays=arrays,
                    source_budget=source_budget, related_source=related_source) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_wire_observation(item, images, path + "." + str(i), arrays=arrays,
            source_budget=source_budget, related_source=related_source) for i, item in enumerate(value)]
    return copy.deepcopy(value)


def _prompt_observation(observation, images, *, source_budget, related_source):
    """Index bulky static metadata while retaining complete runtime read access.

    Dynamic world facts and robot observations are always encoded normally.
    Static bytes remain in the immutable observation artifact and at the native
    API; this avoids paying for the same mesh/source manifest at every repair.
    """
    view = _wire_observation(observation, images, source_budget=source_budget, related_source=related_source)
    for channel in ("scene", "controller_geometry"):
        value = view.get(channel)
        if not isinstance(value, Mapping):
            continue
        encoded = _json(observation_summary(value))
        if len(encoded.encode("utf-8")) <= 16000:
            continue
        entries = {}
        for key, item in value.items():
            packet = _json(item)
            if len(packet.encode("utf-8")) <= 12000 or key == "authored_sources":
                entries[key] = item
            else:
                entries[key] = {"prompt_encoding": "read-only static metadata index",
                    "complete_sha256": source_sha256(packet), "complete_utf8_bytes": len(packet.encode("utf-8")),
                    "keys": list(item) if isinstance(item, Mapping) else None,
                    "items": len(item) if isinstance(item, (Mapping, list, tuple, str)) else None,
                    "runtime_access": "observation[" + repr(channel) + "][" + repr(key) + "] (complete); "
                        "native api.knowledge('scene_spec'/'scene_manifest'/'calibration') or planning api.knowledge("
                        + repr(channel) + "); use a targeted excerpt with replan(reason) if required"}
        view[channel] = entries
    return view


class InteractiveTrialDriver:
    """One instance per physical root. A callback never advances native state.

    Native callbacks normally use ``sorting_policy`` or ``tote_policy``. The
    native owner can deliver command failures through ``record_native_feedback``
    before the next fresh callback. Its authoritative native verdict remains
    separate from this driver's command/emission and code-repair records.
    """
    def __init__(self, config, output, provider=None, *, native_api=None):
        self.policy = FrozenTrialPolicy.from_config(config)
        self.config = self.policy.as_dict()
        self._frozen_config = copy.deepcopy(self.config)
        self.policy_sha256 = self.policy.policy_sha256
        self.strategy = self.config["strategy"]
        from .skill_seed import load_skill_context
        robot = self.config["initial_contract"].get("robot")
        self.official_skill_seed = copy.deepcopy(config.get("official_skill_seed"))
        if not isinstance(self.official_skill_seed, Mapping):
            self.official_skill_seed = load_skill_context(task=self.config["task"], robot=robot)
        from .skill_seed import bind_released_skills
        self.frozen_skill_context = bind_released_skills(self.official_skill_seed, self.config.get("skill_context", []))
        self.skill_content_reads = []
        self.execution_mode = self.config.get("execution_mode", "motor_callback")
        self.native_api = native_api
        self.trial_id = _identifier(config.get("trial_id", "trial"), "trial_id")
        self.physical_episode_id = _identifier(config.get("physical_episode_id", self.trial_id), "physical_episode_id")
        if (self.execution_mode == "native_api_program") != (native_api is not None):
            raise ValueError("native API program mode requires exactly its host-owned native facade")
        if native_api is not None:
            bind_contract = getattr(native_api, "bind_initial_contract", None)
            if callable(bind_contract):
                bind_contract(self.config["initial_contract"])
            bind_skills = getattr(native_api, "bind_skill_context", None)
            if callable(bind_skills):
                bind_skills(self.official_skill_seed, self.config.get("skill_context", []))
        self.output = Path(output)
        # Construct the trace sink before exposing PlanningCapabilities so
        # every generated perception/planning call is captured individually.
        self.execution_engine = RobotExecutionEngine(
            lambda _primitive, _inputs: None,
            output_dir=self.output / "execution_engine",
            trace_id_prefix=f"{self.config['task']}-{self.physical_episode_id}")
        from .offline_cap import CapabilityProxy
        self._native_proxy = (CapabilityProxy(native_api, trace=self._record_native_api_trace)
                              if native_api is not None else None)
        self.planning_capabilities = None
        if self.execution_mode == "motor_callback" and robot:
            from .trial_capabilities import PlanningCapabilities
            self.planning_capabilities = PlanningCapabilities(self.config["task"], robot,
                                                             self.config["initial_contract"],
                                                             trace=self._record_planning_trace)
            self.planning_capabilities.bind_skill_context(self.official_skill_seed, self.config.get("skill_context", []))
        if provider is not None and not isinstance(provider, Provider):
            raise TypeError("provider must use Provider's native budget accounting")
        self.provider = provider
        # Refuse accidental trial reuse/overwrite. Restarting Python is not a
        # certified continuation of live physics; do not reconstruct a new root.
        self.output.mkdir(parents=True, exist_ok=False)
        self.memory = copy.deepcopy(self.config["initial_memory"])
        self.programs, self.attempts, self.events = [], [], []
        self.decisions = self.repairs = self.requests = self.commands_emitted = 0
        self.recovery_attempted = False
        self.pre_action_repairs = self.physical_repairs = 0
        self._program = self._source = self._revision = self._pending_repair = None
        self._last_executed_revision = None
        self._halted = None
        self._observation_index = 0
        self._last_observation_ref = None
        write_new_json(self.output / "frozen_policy.json", self.config)
        write_new_json(self.output / "trial_identity.json", {
            "schema": "fede.eal.interactive_trial_identity.v1", "trial_id": self.trial_id,
            "physical_episode_id": self.physical_episode_id, "policy_sha256": self.policy_sha256,
            "agent_revision_id": self.config["agent_revision_id"],
            "parent_agent_revision_id": self.config.get("parent_agent_revision_id"),
            "initial_memory_sha256": sha256(self.config["initial_memory"]),
            "outer_agent_update_permitted": False})
        self._new_attempt("initial", None)
        if self.config.get("initial_program"):
            initial = self.config["initial_program"]
            self._register_program(initial["source"], parent=initial.get("program_parent_revision"),
                                   proposal={"origin": "frozen_initial_resource"},
                                   revision_id=initial["revision_id"])

    def _record_planning_trace(self, primitive, args, kwargs, result, error):
        """Capture a single generated perception/planning primitive call."""
        try:
            self.execution_engine.record(
                f"cap.plan.{primitive}",
                # Keep full sensor arrays in the native observation artifact;
                # actor-facing traces carry deterministic hashes/shapes and
                # selected evidence references rather than raw video/depth.
                inputs={"args": observation_summary(args), "kwargs": observation_summary(kwargs)},
                outputs={} if error is not None else {"result": observation_summary(result)},
                status="error" if error is not None else "ok",
                diagnostics={"task": self.config["task"], "robot": self.config["initial_contract"].get("robot")},
                error=error,
                failure_signature=type(error).__name__ if error is not None else None,
            )
        except (TypeError, ValueError):
            # Trace capture is diagnostic and must not alter native policy
            # semantics if a provider returns an unsupported visual object.
            pass

    def _event(self, kind, **fields):
        from .primitive_summary import bounded_diagnostic_text
        fields = {key: bounded_diagnostic_text(value) if isinstance(value, str) else value
                  for key, value in fields.items()}
        event = {"index": len(self.events), "kind": kind, "trial_id": self.trial_id,
            "physical_episode_id": self.physical_episode_id, "attempt_id": self.attempts[-1]["attempt_id"],
            "agent_revision_id": self.config["agent_revision_id"], "program_revision_id": self._revision,
            **fields}
        write_new_json(self.output / "events" / f"{len(self.events):06d}.json", event)
        self.events.append(event)
        try:
            self.execution_engine.record(
                f"cap.{kind}",
                inputs={"task": self.config["task"], "attempt_id": event["attempt_id"]},
                outputs=observation_summary(event),
                status="error" if "error" in fields or "error_type" in fields else "ok",
                diagnostics={"program_revision_id": self._revision},
                visual_evidence={"observation_ref": fields.get("observation_ref")} if fields.get("observation_ref") else {},
                error=fields.get("error"),
                failure_signature=fields.get("error_type") or kind,
            )
        except (TypeError, ValueError):
            pass
        return event

    def _native_trace_boundary(self):
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        value = {"native_commands": guard.used.get("native_commands") if guard else None}
        observed = getattr(self.native_api, "_observation", None)
        if not isinstance(observed, dict):
            backend = getattr(self.native_api, "_backend", None)
            native = getattr(backend, "native", None)
            native_trace = getattr(native, "_native_edge_sink", None)
            samples = getattr(native_trace, "observations", None)
            observed = samples[-1] if samples is not None and len(samples) else {}
        value.update(physics_tick=observed.get("physics_tick"), sample_id=observed.get("sample_id"),
                     attempt_id=observed.get("attempt_id"))
        # Reuse the camera readback already delivered by the native host.
        # Recording a boundary must not render or advance physics. Keep the
        # original media metadata so a trace resolves to real bundle pixels,
        # with the sample identity and hashes supplied by the camera recorder.
        actor = observed.get("robot_observable", {})
        if isinstance(actor, Mapping):
            evidence = {key: copy.deepcopy(actor[key]) for key in
                        ("ego_image", "ego_depth", "camera_calibration")
                        if isinstance(actor.get(key), Mapping)}
            if evidence:
                value["native_camera"] = evidence
        return value

    def _record_native_api_trace(self, phase, primitive, args, kwargs, result, error, before):
        from .primitive_summary import primitive_summary
        if phase == "begin":
            return {"inputs": {"args": primitive_summary(args), "kwargs": primitive_summary(kwargs)},
                    "boundary": self._native_trace_boundary(), "start_ns": time.monotonic_ns(),
                    "api_call_start": len(getattr(self.native_api, "calls", []))}
        after = self._native_trace_boundary()
        failed = error is not None or isinstance(result, dict) and result.get("ok") is False
        calls = getattr(self.native_api, "calls", [])
        api_output = getattr(self.native_api, "_output", None)
        refs = {"ref_base": "native_root", "sample_id_before": before["boundary"].get("sample_id"),
                "sample_id_after": after.get("sample_id")}
        for label, boundary in (("before", before["boundary"]), ("after", after)):
            camera = boundary.get("native_camera", {})
            for field, suffix in (("ego_image", "rgb"), ("ego_depth", "depth")):
                if isinstance(camera.get(field), Mapping) and camera[field].get("ref"):
                    refs[label + "_" + suffix] = {
                        "ref_base": "native_attempt_bundle", **copy.deepcopy(camera[field]),
                        "sample_id": boundary.get("sample_id"), "attempt_id": boundary.get("attempt_id")}
        try:
            if api_output is not None:
                refs.update(api_calls_ref=str(Path(api_output).relative_to(self.output.parent) / "api_calls.jsonl"),
                            api_call_range=[before["api_call_start"], len(calls)])
            self.execution_engine.record("cap.api." + primitive, stage="native_api",
                inputs=before["inputs"], outputs={"result": primitive_summary(result)},
                status="aborted" if error is not None and not isinstance(error, Exception) else "error" if failed else "ok",
                tick_start=before["boundary"].get("physics_tick"), tick_end=after.get("physics_tick"),
                observation_before=before["boundary"], observation_after=after, visual_evidence=refs,
                diagnostics={"task": self.config["task"], "robot": self.config["initial_contract"].get("robot"),
                    "call_wall_seconds": (time.monotonic_ns()-before["start_ns"])/1e9,
                    "includes_native_action_wait": True, "large_values": "hashes_and_native_evidence_refs"},
                error=error, failure_signature=type(error).__name__ if error is not None else "tool_returned_failure" if failed else None)
        except (TypeError, ValueError):
            pass  # Unsupported diagnostics cannot alter control; quota errors still propagate.

    def _new_attempt(self, mode, reason):
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        attempt = {"attempt_id": self.trial_id + f"_attempt_{len(self.attempts):04d}",
            "parent_attempt_id": self.attempts[-1]["attempt_id"] if self.attempts else None,
            "physical_episode_id": self.physical_episode_id, "continuation_mode": mode,
            "reason": reason, "command_emission_start": self.commands_emitted,
            "native_command_start": guard.used["native_commands"] if guard is not None else 0,
            "agent_revision_id": self.config["agent_revision_id"], "reset_performed": False}
        self.attempts.append(attempt)
        write_new_json(self.output / "attempts" / (attempt["attempt_id"] + ".json"), attempt)

    def _guard(self):
        # Deep equality shares immutable source string objects, avoiding a full
        # multi-megabyte contract serialization at every native callback.
        if self.config != self._frozen_config:
            raise TrialProgramError("trial policy changed after freezing")
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        if guard is None or getattr(guard, "task_context", None) is None:
            raise ProviderError("interactive trial requires the actual callback's active native budget/task context")
        if guard.task_context.get("task") != self.config["task"]:
            raise ProviderError("callback task differs from frozen trial task")
        if guard.task_context.get("agent_profile", "offline_data_engine") != "offline_data_engine":
            raise ProviderError("callback information profile differs from FEDE offline policy")
        guard.check_wall()
        return guard

    def _register_program(self, source, *, parent, proposal, revision_id=None):
        if not source.endswith("\n"):
            source += "\n"
        revision_id = revision_id or f"program_{len(self.programs):04d}_{source_sha256(source)[7:19]}"
        root = self.output / "programs" / revision_id
        root.mkdir(parents=True, exist_ok=False)
        with (root / "program.py").open("x", encoding="utf-8", newline="") as stream:
            stream.write(source)
        record = {"revision_id": revision_id, "program_parent_revision": parent,
            "source_sha256": source_sha256(source), "source_ref": str((root / "program.py").relative_to(self.output)),
            "agent_revision_id": self.config["agent_revision_id"], "proposal": copy.deepcopy(proposal),
            "policy_sha256": self.policy_sha256,
            "patch_sha256": sha256(proposal.get("edits", [])),
            "repair_evidence_ids": copy.deepcopy(proposal.get("evidence_refs", []))}
        scope = proposal.get("reuse_scope", "fresh_root" if parent is None else "trial_local")
        if scope not in {"fresh_root", "trial_local"}:
            raise TrialProgramError("reuse_scope must be fresh_root or trial_local")
        record.update(reuse_scope=scope, reuse_rationale=proposal.get("reuse_rationale"),
                      reusable_from_fresh_root=scope == "fresh_root" and (parent is None or bool(proposal.get("reuse_rationale"))))
        try:
            with timing_span("trial.program_compile_validation", category="generation_local", agent="cap"):
                program = compile_trial_program(source, str(root / "program.py"),
                    execution_mode=self.execution_mode,
                    api=self._native_proxy if self._native_proxy is not None else self.planning_capabilities.proxy if self.planning_capabilities is not None else None)
        except (ValueError, TypeError, SyntaxError) as exc:
            record["validation_status"] = "rejected_static"
            write_new_json(root / "rejection.json", {**record, "error_type": type(exc).__name__, "reason": str(exc)})
            self.programs.append(record)
            self._source, self._revision, self._program = source, revision_id, None
            self._event("program_rejected", candidate=record, error=str(exc))
            raise TrialProgramError("static program rejection: " + type(exc).__name__ + ": " + str(exc)) from exc
        record["validation_status"] = "executable"
        write_new_json(root / "revision.json", record)
        self.programs.append(record)
        self._source, self._revision, self._program = source, revision_id, program
        self._event("program_registered", revision=record)

    def _build_generation_request(self, observation, public_task, reason, guard, parent, request_id):
        from .skill_seed import prompt_context
        route = self.config["generation_route"]
        images = []
        source_budget = [self.strategy["max_source_prompt_bytes"]]
        initial_contract = _wire_observation(self.config["initial_contract"], images, "initial_contract",
            source_budget=source_budget, related_source=self._source)
        trace = copy.deepcopy(self.events[-self.strategy["max_prompt_trace_events"]:])
        for event in trace:
            if event["kind"] == "program_registered":
                event["revision"].pop("proposal", None)
            elif event["kind"] == "program_rejected":
                event["candidate"].pop("proposal", None)
            # A replan reason can contain complete controller/geometry excerpts.
            # Supply that reason once below, instead of paying for duplicate
            # copies in every historical error. The exact events stay immutable.
            if event["kind"] in {"program_error", "native_feedback"}:
                for key in ("error", "feedback"):
                    if key in event:
                        encoded = _json(event[key])
                        if len(encoded) > 2048:
                            event[key] = {"prompt_encoding": "historical evidence preview",
                                "preview": encoded[:1536], "source_characters": len(encoded),
                                "source_sha256": source_sha256(encoded),
                                "full_event_ref": f"events/{event['index']:06d}.json"}
        context = {"task": self.config["task"], "mode": "hash_bound_repair" if parent else "bootstrap",
            "initial_contract": initial_contract,
            "observation": _prompt_observation(observation, images, source_budget=source_budget,
                                               related_source=self._source), "public_task": public_task,
            "execution_mode": self.execution_mode,
            "current_memory": copy.deepcopy(self.memory), "frozen_strategy": self.strategy,
            "parent": ({"revision_id": parent, "source": self._source,
                        "base_hash": source_sha256(self._source)} if parent else None),
            "repair_contract": ({"max_edits": self.strategy["max_edits"],
                "max_replaced_fraction": self.strategy["max_replaced_fraction"],
                "max_replaced_characters": math.floor(len(self._source) * self.strategy["max_replaced_fraction"]),
                "replacement_measure": "sum of old snippet character counts / complete parent character count",
                "whole_program_replacement_permitted": self.strategy["max_replaced_fraction"] == 1,
                "invalid_patch_changes_parent": False} if parent else None),
            "reason": reason, "trace": trace, "trace_history": {"event_count": len(self.events),
                "full_trace_ref": "events/", "prompt_encoding": "recent events; full source proposals remain in immutable artifacts"},
            "primitive_trace_context": self.execution_engine.prompt_view(limit=self.strategy["max_prompt_trace_events"]),
            "released_skill_guidance": prompt_context(self.config.get("skill_context", [])),
            "official_skill_seed": prompt_context(self.official_skill_seed),
            "required_output": ({"base_hash": source_sha256(self._source),
                "edits": [{"old": "unique exact parent snippet", "new": "replacement"}],
                "hypothesis": "physical explanation", "evidence_refs": ["event index"],
                "reuse_scope": "fresh_root or trial_local",
                "reuse_rationale": "explain whether this complete repaired source starts from fresh observations and empty memory, or relies on this trial's completed physical prefix",
                "expected_effect": "prediction and counterevidence"} if parent else {
                "program": "complete Python source", "hypothesis": "physical plan",
                "reuse_scope": "fresh_root or trial_local",
                "reuse_rationale": "state whether a new physical root can execute this source from fresh observations and empty memory"})}
        context["program_reuse_contract"] = {
            "reuse_scope": "fresh_root or trial_local", "reuse_rationale": "required for reusable repairs",
            "fresh_root_requirements": "start from fresh observations and empty initial memory; no assumed physical prefix, hidden simulator state or carried trial memory",
            "skill_feedback": "use api.read_skill for frozen full sections; report each used skill through api.report_skill_usage with ID/version/hash, rating, evidence, proposed correction and counterexample"}
        context["skill_read_contract"] = {
            "allowed_output": {"read_skills": [{"skill_id": "frozen ID", "version": "frozen version", "skill_hash": "frozen hash", "section": "exact heading, or use start/end line range"}]},
            "semantics": "read-only: request up to 3 frozen sections before writing a program or patch; returned sections are supplied verbatim on the next generation call, with no native action or memory transfer",
            "response_limit_characters": 16000}
        # Runtime reads and durable evidence remain complete. Large replan
        # strings/memory must not be duplicated into a provider's bounded input.
        # In particular repr(full_navigation_geometry) can exceed 10 MB.
        from fede.eal.prompt_evidence import bounded_context
        context = bounded_context(context, self.output / "generation" / request_id,
                                  evidence_prefix=f"generation/{request_id}")
        if isinstance(reason, Mapping) and reason.get("kind") == "frozen_skill_read":
            # Deliberate, bounded section reads must not be summarized again:
            # their middle is the very evidence the model requested.
            context["requested_skill_sections"] = copy.deepcopy(reason["sections"])
        content = [{"type": "text", "text": _json(context)}]
        for name, data in images:
            content.extend(({"type": "text", "text": "Observation image: " + name},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}))
        request = task_bound_request(GenerationRequest(model=route["model"],
            max_output_tokens=min(int(self.config["generation_config"].get("max_output_tokens_per_call", 8192)),
                                  guard.budget["max_output_tokens_per_call"]),
            messages=({"role": "system", "content":
                "You are FEDE's offline Data Engine Agent inside one physical trial. All supplied world_fact, "
                "robot_observable, authored controllers and native predicates are authorized read inputs. "
                "Keep those channels distinct. Return only the required JSON. "
                + ("Define policy(api, memory, public_task). Use the published full native API in initial_contract. "
                   "It physically executes and records actions; return None on completion. For a repaired program, "
                   "start from fresh api.observe() and saved progress in memory; execute only the remaining suffix. "
                   "Update memory after completed physical subgoals. A failure can happen after partial execution: "
                   "inspect current native predicates before another action. Never blindly restart a completed prefix. "
                   "Use api.plan_navigation to preflight base goals under the task/body's published map contract; "
                   "api.knowledge('navigation') exposes the full actual map, and api.solve_ik supports the measured body. "
                   "api.generate_grasps(...,arm='left'/'right') returns source-calibrated native TCP poses; "
                   "candidate['pose'] and candidate['pregrasp_pose'] can be planned directly without another jaw or wrist offset. "
                   "candidate['jaw_pose']/['tcp_to_jaw'] and the physical approach axis are recorded separately. "
                   "Scores and source geometry do not establish IK reach, collision clearance or a physical grasp. "
                   "native_geometry supports approach_tilt_deg about the closing axis; tilted grasps may require "
                   "select_grasp(...,strategy='highest_score') because top_down retains its original approach threshold. "
                   "For G1 logistics_sorting only, preflight staging and final stance before selecting a primitive standoff; "
                   "api.plan_pick_stances returns a mapping whose 'candidates' field is the candidate list. "
                   "For TIAGo and tote_exchange, follow their own initial_contract; "
                   "do not use G1 sorting primitives or plan_pick_stances. "
                   "Native sorting task state is under api.observe()['world_fact']['physics']['logistics_cycle']; "
                   "Source reads and read-only preflights do not require another model call: collect the relevant "
                   "candidate results together before calling replan. Do not repeat the same source inspection or "
                   "stance coordinates after rejection. Attempted flags are not completed subgoals. "
                   if self.execution_mode == "native_api_program" else
                   "Define policy(observation, memory, public_task), returning exactly one native motor command mapping "
                   "or None to stop. api.controller_step(observation, public_task) reuses the frozen authored body-specific "
                   "controller as a planning helper and returns a command, without advancing physics. api.solve_ik, "
                   "api.knowledge and api.source_excerpt provide declared read/planning capabilities. ")
                + ("For tote_exchange, default legacy preserves the full original controller. G1-only "
                   "native_rest_preparation_v1 keeps full original exchange with per-pick rest recovery, no pickup shortcut. "
                   "Optional protocol='loaded_tote_tools_v1' explicitly selects unscored "
                   "loaded pickup, measured cargo tools and guarded original-support return; it is not a complete "
                   "exchange. legacy is default and mode locks at first construction. Read initial controller_protocols "
                   "and frozen fede.native.loaded_tote_tools. For those v1 protocols, G1 typed controller_status.request requires one existing "
                   "curobo measured-joint move_synchronized per token, then discard the older command and observe fresh; "
                   "the host still requires original complete source preflight. Separate G1-only "
                   "protocol='loaded_tote_tools_clearance_v2' is an unscored loaded qualification, not a complete exchange. "
                   "Its host controller physically retreats and redocks through the original native executors; "
                   "its typed root-local request requires three ordered existing curobo measured-joint "
                   "move_synchronized calls sharing 400 total steps, 16 arm simulation seconds and 60 total host "
                   "simulation seconds including native retreat/redock. Derive actual dt from the native quantum/control_hz, "
                   "subtract measured elapsed simulation time and used steps at each stage, and pass the remaining "
                   "max_sim_seconds; requested dt is not proof of physics advanced. Permit one attempt per parent token, "
                   "never replay a partial sequence, discard the older command and observe fresh after recovery. "
                   "The frozen source Skill and controller receipts do not claim a completed exchange or native task success. "
                   "TIAGO keeps v1 and reuses original loaded pickup "
                   "without preplanning unused full-exchange suffixes. Never reset/change mode or clear failure. "
                   if self.config["task"] == "tote_exchange" else "")
                + "None is not success. "
                "memory is mutable and local to this trial. math, np (pure NumPy planning operations) and common "
                "Python builtins including isinstance and ordinary try/except are available. Strings support "
                "splitlines, split, find, strip and replace; imports, "
                "external I/O and simulator handles are unavailable. Call replan(reason) to request a bounded repair. "
                "Large numeric arrays use a compact deterministic prompt grid; policy receives full arrays. "
                "observation['initial_contract'] exposes the complete frozen static contract and authored sources "
                "at runtime (native mode also api.knowledge); selected source snippets/indexes in this prompt do not limit read permission. "
                "You may inspect a specific source excerpt in policy and pass it to replan(reason) when needed. "
                "Use fresh observation to detect problems and plan. Never reset, teleport or change native graders. "
                "Repair using the complete supplied parent and exact base_hash-bound localized edits. The next "
                "command executes in the actual current state, never from the original reset state."},
                {"role": "user", "content": content}),
            metadata={"request_id": request_id, "generation_provider": route,
                **{key: copy.deepcopy(self.config["generation_config"][key]) for key in
                   ("codex_capacity_retry", "codex_response_wait_policy")
                   if key in self.config["generation_config"]},
                **{key: route[key] for key in ("reasoning_effort", "thinking_type") if key in route},
                "trial_id": self.trial_id, "physical_episode_id": self.physical_episode_id,
                "program_parent_revision": parent, "agent_revision_id": self.config["agent_revision_id"],
                "policy_sha256": self.policy_sha256, "no_external_io": True, "execution_tooling": False}))
        return request, context

    def _generate(self, observation, public_task, reason):
        stage = "trial.repair_generation" if self._revision is not None else "trial.initial_generation"
        with timing_span(stage, category="generation", agent="cap") as span:
            before = self.requests
            try:
                return self._generate_impl(observation, public_task, reason)
            finally:
                span["metrics"]["requests_within_generation"] = self.requests - before

    def _generate_impl(self, observation, public_task, reason):
        guard = self._guard()
        route = self.config["generation_route"]
        parent = self._revision
        repair_state = (self.repairs, self.recovery_attempted, self.physical_repairs, self.pre_action_repairs)
        if parent is not None:
            if not self.strategy["allow_program_patch"] or self.repairs >= self.strategy["max_repairs"]:
                raise TrialProgramError("frozen trial program repair policy exhausted/disabled")
            self.repairs += 1
            if guard.used["native_commands"] > 0:
                self.recovery_attempted = True
                self.physical_repairs += 1
            else:
                self.pre_action_repairs += 1
        self.requests += 1
        request_id = self.trial_id + f"_request_{self.requests:04d}"
        with timing_span("trial.prompt_assembly", category="generation_local", agent="cap"):
            request, context = self._build_generation_request(observation, public_task, reason, guard, parent, request_id)
        directory = self.output / "generation" / request_id
        write_new_json(directory / "request.json", request.as_dict())
        self._event("provider_registered", request_id=request_id, request_sha256=request.cache_key(),
                    observation_ref=self._last_observation_ref)
        calls_before_dispatch = guard.used["provider_calls"]
        try:
            if self.provider is None:
                from tools.fede.run_cap_continuous import _generation_backend
                timeout = min(float(self.config["generation_config"].get("generation_timeout_seconds", 600)),
                              guard.provider_timeout())
                self.provider = _generation_backend(route, timeout)
            response = self.provider.generate(request)
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise
            write_new_json(directory / "failure.json", {"error_type": type(exc).__name__, "reason": str(exc),
                "automatic_replay": False,
                "outcome": "not_dispatched" if guard.used["provider_calls"] == calls_before_dispatch else "unknown"})
            self._event("provider_failed", request_id=request_id, error_type=type(exc).__name__, automatic_replay=False)
            raise
        write_new_json(directory / "response.json", response.as_dict())
        self._event("provider_returned", request_id=request_id, response_sha256=sha256(response.as_dict()))
        if response.model_id not in route.get("allowed_response_models", [route["model"]]):
            raise ProviderError("generation response model differs from frozen route")
        from tools.fede.run_cap_continuous import parse_json_response
        with timing_span("trial.response_parse", category="generation_local", agent="cap"):
            proposal = parse_json_response(response.text)
        write_new_json(directory / "proposal.json", proposal)
        if "read_skills" in proposal:
            from .skill_seed import read_frozen_skill
            queries = proposal["read_skills"]
            if ("program" in proposal or "edits" in proposal or not isinstance(queries, list)
                    or not 1 <= len(queries) <= 3 or any(not isinstance(q, dict) for q in queries)):
                raise TrialProgramError("skill reads must be 1..3 queries without a simultaneous program/patch")
            sections = [read_frozen_skill(self.frozen_skill_context, **query) for query in queries]
            if sum(len(row["content"]) for row in sections) > 16000:
                raise TrialProgramError("requested skill content exceeds 16000 characters; select smaller sections or line ranges")
            self.repairs, self.recovery_attempted, self.physical_repairs, self.pre_action_repairs = repair_state
            self.skill_content_reads.extend({k: row[k] for k in ("skill_id", "version", "skill_hash", "start", "end")} for row in sections)
            write_new_json(directory / "skill_sections.json", {"sections": sections, "physics_advanced": False})
            self._event("frozen_skill_read", request_id=request_id, sections=self.skill_content_reads[-len(sections):])
            self._generate(observation, public_task, {"kind": "frozen_skill_read", "sections": sections})
            return
        if parent is None:
            if not isinstance(proposal.get("program"), str) or not proposal["program"].strip():
                raise TrialProgramError("bootstrap requires complete executable program")
            source = proposal["program"]
        else:
            if proposal.get("base_hash") != source_sha256(self._source):
                self._event("patch_rejected", request_id=request_id, reason="parent base_hash mismatch")
                raise TrialProgramError("repair base_hash differs from complete current parent")
            from tools.fede.aspire_program_edits import apply_program_edits
            try:
                with timing_span("trial.patch_validation", category="generation_local", agent="cap"):
                    verified = apply_program_edits(self._source, source_sha256=proposal["base_hash"],
                        edits=proposal.get("edits"), max_edits=self.strategy["max_edits"],
                        max_replaced_fraction=self.strategy["max_replaced_fraction"])
            except ValueError as exc:
                # The provider returned a known proposal, but none of its edits
                # were applied. Keep the exact parent and actual physical state;
                # request a bounded correction under the same frozen limits.
                # Transport/unknown-outcome errors never enter this branch.
                rejection = {"error_type": "ProgramEditValidationError", "error": str(exc),
                    "patch_rejection": True, "parent_unchanged": True,
                    "program_parent_revision": parent, "base_hash": source_sha256(self._source),
                    "rejected_proposal_ref": str((directory / "proposal.json").relative_to(self.output)),
                    "repair_contract": context["repair_contract"]}
                write_new_json(directory / "patch_rejection.json", rejection)
                self._event("patch_rejected", request_id=request_id, **rejection)
                self._generate(observation, public_task, {**rejection, "previous_reason": reason})
                return
            write_new_json(directory / "verified_edits.json", verified)
            source = verified["program"] + "\n"
        try:
            self._register_program(source, parent=parent, proposal={**proposal, "request_id": request_id})
        except TrialProgramError as exc:
            # A completed response with unusable code is known evidence. Retain
            # its exact bytes as the next parent; bounded repair is not a replay
            # of an unknown provider call or a reset of the physical trial.
            self._generate(observation, public_task, {"error_type": type(exc).__name__, "error": str(exc),
                "static_rejection": True})

    def _execute(self, observation, public_task):
        with timing_measure("trial.policy_execution", category="policy", agent="cap",
                includes_native_action_wait=self.native_api is not None):
            return self._execute_impl(observation, public_task)

    def _execute_impl(self, observation, public_task):
        guard = self._guard()
        configured = self.strategy["max_program_decisions"]
        motor_limit = (guard.budget["native_commands"] if configured == "native_command_budget"
                       else min(configured, guard.budget["native_commands"]))
        if self.decisions >= motor_limit:
            raise TrialProgramError("frozen trial program decision limit exhausted")
        # Provider dispatch already charges high-level planning decisions.
        # A frozen motor controller may execute thousands of callback steps;
        # those are separately bounded by program/native/physics budgets.
        self.decisions += 1
        self._last_executed_revision = self._revision
        with program_line_budget(self._program, self.strategy["max_program_python_lines"],
                                 guard.check_wall, TrialProgramError):
            runtime_observation = copy.deepcopy(observation)
            runtime_observation["initial_contract"] = copy.deepcopy(self.config["initial_contract"])
            if self.native_api is not None:
                from .offline_cap import CapabilityProxy
                command = self._program(self._native_proxy, self.memory, copy.deepcopy(public_task))
                if command is not None:
                    raise TrialProgramError("native API program executes through api and must return None")
            else:
                if self.planning_capabilities is not None:
                    self.planning_capabilities.bind_observation(runtime_observation, public_task=public_task)
                command = self._program(runtime_observation, self.memory, copy.deepcopy(public_task))
        guard.check_wall()
        if command is not None:
            if not isinstance(command, Mapping) or not command or set(command) - set(binding(self.config["task"]).action_fields):
                raise TrialProgramError("program must return one supported native command mapping or None")
            _finite(command)
            command = copy.deepcopy(dict(command))
        # Memory must remain portable trial-local JSON, without live references.
        _json(self.memory)
        return command

    def record_native_feedback(self, feedback, *, repair=True):
        """The caller owns native truth. Feedback never changes an outcome."""
        if not isinstance(feedback, Mapping) or type(repair) is not bool:
            raise TypeError("native feedback requires a mapping and a boolean repair flag")
        detached = copy.deepcopy(dict(feedback))
        _json(detached)
        self._event("native_feedback", feedback=detached, repair_requested=repair)
        if not repair and detached.get("state_continuable") is False:
            self._halted = "native owner reported non-continuable state"
        if repair:
            if not self.strategy["allow_live_continue"]:
                raise TrialProgramError("frozen policy forbids live continuation")
            self._pending_repair = detached

    def _decide(self, observation, public_task):
        self._guard()
        if (not isinstance(observation, Mapping) or not isinstance(observation.get("world_fact"), Mapping)
                or not isinstance(observation.get("robot_observable"), Mapping)):
            raise TrialProgramError("FEDE offline callback needs separate world_fact and robot_observable")
        if public_task is None:
            public_task = observation["robot_observable"].get("job_instruction")
        if not isinstance(public_task, Mapping):
            raise TrialProgramError("callback must supply its actual public task")
        self._observation_index += 1
        images, arrays = [], []
        actual = _wire_observation(observation, images, arrays=arrays)
        root = self.output / "observations" / f"{self._observation_index:06d}"
        self._last_observation_ref = str((root / "observation.json").relative_to(self.output))
        write_new_json(root / "observation.json", actual)
        for index, (name, array) in enumerate(arrays):
            import numpy as np
            with (root / f"array_{index:04d}.npy").open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
        for index, (name, data) in enumerate(images):
            with (root / f"image_{index:04d}.png").open("xb") as stream:
                stream.write(data)
        self._event("fresh_observation", observation_ref=self._last_observation_ref,
                    observation_sha256=sha256(observation_summary(observation)))
        reason = self._pending_repair
        self._pending_repair = None
        if self._program is None:
            self._generate(observation, public_task, reason)
        elif reason is not None:
            self._generate(observation, public_task, reason)
            if self._guard().used["native_commands"] > self.attempts[-1]["native_command_start"]:
                self._new_attempt("live_continue", reason)
        while True:
            memory_before = copy.deepcopy(self.memory)
            try:
                command = self._execute(observation, public_task)
            except NativeBudgetExceeded:
                raise
            except Exception as exc:
                if isinstance(exc, OSError) and exc.errno == 122:
                    raise
                # Native programs may have completed physical subgoals before
                # failing. Keep their JSON progress and re-observe live state.
                # A single-command callback has not yet applied an action.
                if self.native_api is None:
                    self.memory = memory_before
                else:
                    _json(self.memory)
                    if self._guard().used["native_commands"] > self.attempts[-1]["native_command_start"]:
                        try:
                            self.native_api.assert_live_continuable()
                        except Exception as rejected:
                            self._event("live_continuation_rejected", error_type=type(rejected).__name__,
                                reason=str(rejected), original_error_type=type(exc).__name__)
                            raise exc from rejected
                    observation = self.native_api.observe()
                if isinstance(exc, ReplanRequested) and (not self.strategy["allow_detection"]
                        or not self.strategy["allow_replan"]):
                    raise TrialProgramError("frozen policy forbids generated detection/replanning") from exc
                from .primitive_summary import bounded_diagnostic_text
                error_text = bounded_diagnostic_text(exc)
                self._event("program_error", error_type=type(exc).__name__, error=error_text,
                            observation_ref=self._last_observation_ref)
                has_prefix = self._guard().used["native_commands"] > self.attempts[-1]["native_command_start"]
                if has_prefix and not self.strategy["allow_live_continue"]:
                    raise TrialProgramError("frozen policy forbids live continuation") from exc
                self._generate(observation, public_task, {"error_type": type(exc).__name__, "error": error_text})
                if has_prefix:
                    self._new_attempt("live_continue", {"error_type": type(exc).__name__, "error": error_text})
                continue
            if command is not None:
                self.commands_emitted += 1
            memory_ref = f"memory/{self.decisions:06d}.json"
            write_new_json(self.output / memory_ref, self.memory)
            self._event("command_emitted" if command is not None else "program_stopped", command=command,
                        memory_sha256=sha256(self.memory), memory_ref=memory_ref, native_execution_confirmed=False)
            return command

    def _callback(self, observation, public_task):
        if self._halted is not None:
            raise TrialProgramError("trial already stopped; automatic replay/continuation is forbidden: " + self._halted)
        try:
            return self._decide(observation, public_task)
        except Exception as exc:
            from .primitive_summary import bounded_diagnostic_text
            self._halted = type(exc).__name__ + ": " + bounded_diagnostic_text(exc)
            if not (isinstance(exc, OSError) and exc.errno == 122):
                self._event("trial_stopped", error_type=type(exc).__name__, reason=str(exc), automatic_replay=False)
            raise

    def sorting_policy(self, observation):
        if self.config["task"] != "logistics_sorting":
            raise TrialProgramError("wrong task entrypoint")
        return self._callback(observation, None)

    def tote_policy(self, observation, public_task):
        if self.config["task"] != "tote_exchange":
            raise TrialProgramError("wrong task entrypoint")
        return self._callback(observation, public_task)

    def run_native_program(self, public_task=None):
        if self.native_api is None or self.config["task"] not in {"logistics_sorting", "tote_exchange"}:
            raise TrialProgramError("native program requires its actual task-owned facade")
        return self._callback(self.native_api.observe(), public_task)

    def report(self):
        return {"schema": "fede.eal.interactive_trial_report.v1", "trial_id": self.trial_id,
            "physical_episode_id": self.physical_episode_id, "policy_sha256": self.policy_sha256,
            "agent_revision_id": self.config["agent_revision_id"],
            "parent_agent_revision_id": self.config.get("parent_agent_revision_id"),
            "agent_revision_changed": False, "task_success": None, "execution_mode": self.execution_mode,
            "planning_capabilities": self.planning_capabilities.report() if self.planning_capabilities is not None else None,
            "task_success_authority": "native grader only", "commands_emitted": self.commands_emitted,
            "provider_requests": self.requests, "program_decisions": self.decisions, "repairs": self.repairs,
            "provider_request_count_kind": "registered; actual dispatch/usage comes from native budget receipts",
            "recovery_attempted": self.recovery_attempted, "pre_action_repairs": self.pre_action_repairs,
            "physical_repairs": self.physical_repairs,
            "program_revisions": copy.deepcopy(self.programs), "physical_attempts": copy.deepcopy(self.attempts),
            "program_failure_evidence": [{**{key:event.get(key) for key in
                ('kind','error_type','error','program_revision_id','attempt_id')},
                'event_ref':f"events/{event['index']:06d}.json"}
                for event in self.events if event['kind']=='program_error'],
            "final_program": copy.deepcopy(next((p for p in reversed(self.programs)
                if p["revision_id"] == self._last_executed_revision and p.get("validation_status") == "executable"), None)),
            "skill_reads": copy.deepcopy(self.skill_content_reads) + (copy.deepcopy(getattr(self.native_api, "_knowledge", {}).get("skill_reads", [])) if self.native_api is not None else []),
            "skill_usage_reports": copy.deepcopy(getattr(self.native_api, "_knowledge", {}).get("skill_usage_reports", [])) if self.native_api is not None else (copy.deepcopy(self.planning_capabilities._skill_usage) if self.planning_capabilities else []),
            "event_count": len(self.events), "initial_memory_sha256": sha256(self.config["initial_memory"]),
            "official_skill_seed_sha256": sha256(self.official_skill_seed),
            "official_skill_seed": copy.deepcopy(self.official_skill_seed),
            "final_memory": copy.deepcopy(self.memory), "reset_count": 0,
            "outer_agent_update_permitted": False, "stopped_reason": self._halted,
            "execution_engine": self.execution_engine.prompt_view(limit=1000)}


def make_trial_callback(config, output, provider=None):
    """Create a trial-isolated callback with the exact native callback arity."""
    driver = InteractiveTrialDriver(config, output, provider=provider)
    callback = driver.sorting_policy if config["task"] == "logistics_sorting" else driver.tote_policy
    return callback


def run_interactive_trial(driver, *, observe, native_step, is_terminal, max_callbacks, public_task=None):
    """Optional live pump for owners that can certify command-error recovery.

    ``native_step`` owns native command/tick budget accounting. The driver emits
    exactly one command per call, then observes again. Only LiveContinueError
    permits recovery; all other native exceptions stop with their evidence.
    This function cannot reset a scene and does not convert None into success.
    """
    if type(max_callbacks) is not int or max_callbacks < 1:
        raise ValueError("max_callbacks must be positive")
    for _ in range(max_callbacks):
        observation = observe()
        if is_terminal(observation):
            driver._event("native_terminal_observed", observation_sha256=sha256(observation_summary(observation)))
            return driver.report()
        public = public_task if public_task is not None else observation["robot_observable"].get("job_instruction")
        command = driver._callback(observation, public)
        if command is None:
            return driver.report()
        try:
            feedback = native_step(command)
        except LiveContinueError as exc:
            driver.record_native_feedback({"error_type": type(exc).__name__, "error": str(exc),
                "command_replay_permitted": False, "state_continuable": True})
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno == 122:
                raise
            driver.record_native_feedback({"error_type": type(exc).__name__, "error": str(exc),
                "state_continuable": False}, repair=False)
            raise
        else:
            if feedback is not None:
                driver.record_native_feedback(feedback, repair=False)
    driver._event("callback_limit_exhausted", max_callbacks=max_callbacks)
    return driver.report()
