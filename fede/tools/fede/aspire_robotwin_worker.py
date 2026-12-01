"""Run the unchanged RoboTwin worker with ASPIRE's real program executor.

The FEDE block container is retained only as the benchmark's checkpoint wire
format. No FEDE BlockExecutor executes generated code. Each block is lowered to
registered public tools and executed by cap_harness.runtime.ProgramExecutor.
"""
from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import math
import os
import signal
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASPIRE_ROOT = ROOT / "renference/code/ASPIRE"
sys.path.insert(0, str(ASPIRE_ROOT / "src"))

from cap_harness.errors import ErrorCode
from cap_harness.registry import ToolRegistry
from cap_harness.runtime import ProgramExecutor
from robotwin_worker.actors import Pose
from robotwin_worker.executor import BlockTimeout, BudgetExceeded, ExecutionResult
from robotwin_worker.facade import ApiArgumentError, ArmTag, PlanningError
from robotwin_worker.math_tools import transforms_namespace

from fede_runtime.native_gate import check_native_program
from fede_runtime.permissions import OFFLINE_READ_APIS
from fede_runtime.program import parse_program
from fede_runtime.safe_numpy import safe_numpy_namespace

PUBLIC_METHODS = frozenset({
    "grasp_actor", "place_actor", "move_by_displacement", "move_to_pose",
    "open_gripper", "close_gripper", "back_to_origin", "move", "try_move",
    "delay", "get_arm_pose", "gripper_opening", "held_actor", "mark",
})
ATTEMPT_OUTPUT = None


class PublicValue:
    """Opaque envelope preserving already-audited benchmark public value types.

    ASPIRE sanitizes generic list/dict returns into immutable containers. Native
    RoboTwin poses/actions are mutable/list-typed; this explicit benchmark codec
    preserves them without exposing the facade, backend, simulator or grader.
    """
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class PublicContext:
    __slots__ = ("_facade",)

    def __init__(self, facade):
        self._facade = facade

    @property
    def mem(self):
        return self._facade.mem

    @mem.setter
    def mem(self, value):
        self._facade.mem = value

    @property
    def rng(self):
        return self._facade.rng


class PublicNumericNamespace:
    """Preserve strict numeric capabilities and ordinary type introspection."""
    __slots__ = ("_namespace",)

    def __init__(self, namespace):
        self._namespace = namespace

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._namespace, name)


def _hash(text):
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def _jsonable(value):
    if dataclasses.is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


class LowerPublicTools(ast.NodeTransformer):
    """Replace only public facade accesses; never expose the facade object."""

    def __init__(self, names, methods=PUBLIC_METHODS):
        self.names = frozenset(names)
        self.methods = frozenset(methods)

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            if node.attr in self.methods:
                return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
            if node.attr in {"mem", "rng"}:
                return ast.copy_location(ast.Attribute(
                    value=ast.Name(id="context", ctx=ast.Load()),
                    attr=node.attr, ctx=node.ctx), node)
            if node.attr not in self.names:
                raise ValueError(f"unregistered public benchmark value: {node.attr}")
            if not isinstance(node.ctx, ast.Load):
                raise ValueError("public actors and anchors are read-only")
            return ast.copy_location(ast.Attribute(value=ast.Call(
                func=ast.Name(id="get_public_value", ctx=ast.Load()),
                args=[ast.Constant(value=node.attr)], keywords=[]), attr="value", ctx=ast.Load()), node)
        return self.generic_visit(node)

    def visit_Call(self, node):
        direct = (isinstance(node.func, ast.Attribute)
                  and isinstance(node.func.value, ast.Name)
                  and node.func.value.id == "self" and node.func.attr in self.methods)
        node = self.generic_visit(node)
        return (ast.copy_location(ast.Attribute(value=node, attr="value", ctx=ast.Load()), node)
                if direct else node)


def lower_program(source, block_name, names, *, methods=PUBLIC_METHODS):
    tree = LowerPublicTools(names, methods).visit(ast.parse(source))
    prelude = ast.parse(
        "math = get_math_tools()\n"
        "np = get_numeric_tools()\n"
        "t3d = get_transform_tools()\n"
        "context = get_context()\n"
        "ArmTag = get_arm_tag_type()\n"
        "Pose = get_pose_type()\n"
        "deepcopy = get_copy_function()\n"
        "PlanningError = get_planning_error()\n"
        "ApiArgumentError = get_argument_error()\n"
        "ZeroDivisionError = get_zero_division_error()\n"
        "isinstance = check_instance\n"
    )
    tree.body = [*prelude.body, *tree.body,
                 ast.Expr(value=ast.Call(func=ast.Name(id=block_name, ctx=ast.Load()),
                                         args=[ast.Constant(value=None)], keywords=[]))]
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


class AspireBlockExecutor:
    """Benchmark-compatible checkpoints around the unmodified ASPIRE executor."""

    def __init__(self, facade, *, block_timeout_s=120, attempt_timeout_s=600,
                 max_ticks=15000, max_plan_calls=200):
        self.facade = facade
        self.block_timeout_s = float(block_timeout_s)
        self.attempt_timeout_s = float(attempt_timeout_s)
        self.max_ticks, self.max_plan_calls = int(max_ticks), int(max_plan_calls)
        # The shared worker grants readers only for offline_data_engine/P2.
        # Register those copied-data APIs without exposing its live facade.
        self.information_methods = OFFLINE_READ_APIS & getattr(facade, "_information_attrs", frozenset())
        self.methods = PUBLIC_METHODS | self.information_methods

    def _check_budget(self):
        if self.facade.tick > self.max_ticks:
            raise BudgetExceeded("tick budget exceeded")
        if len(self.facade.api_calls) > self.max_plan_calls:
            raise BudgetExceeded("public API call budget exceeded")

    def _registry(self, names):
        facade = self.facade
        context = PublicContext(facade)

        def get_public_value(name):
            if name not in names:
                raise ApiArgumentError(f"unknown public value: {name}")
            return PublicValue(getattr(facade, name))

        helpers = {
            "get_public_value": get_public_value,
            "get_context": lambda: context,
            "get_numeric_tools": lambda: PublicNumericNamespace(safe_numpy_namespace()),
            "get_math_tools": lambda: math,
            "get_transform_tools": lambda: PublicNumericNamespace(transforms_namespace()),
            "get_arm_tag_type": lambda: ArmTag,
            "get_pose_type": lambda: Pose,
            "get_copy_function": lambda: copy.deepcopy,
            "get_planning_error": lambda: PlanningError,
            "get_argument_error": lambda: ApiArgumentError,
            "get_zero_division_error": lambda: ZeroDivisionError,
            "check_instance": isinstance,
        }
        registry = ToolRegistry(shared_public_names=self.methods | set(helpers))

        def guarded(function, *, envelope=False):
            def invoke(*args, **kwargs):
                self._check_budget()
                value = function(*args, **kwargs)
                self._check_budget()
                return PublicValue(value) if envelope else value
            return invoke

        for name in sorted(self.methods):
            registry.add(name, guarded(getattr(facade, name), envelope=True), layer="benchmark",
                         capability=("offline_read_only_information" if name in self.information_methods
                                     else "original_robotwin_public_facade"), public=True)
        for name, function in helpers.items():
            # Built-in isinstance does not have an inspectable signature.
            registry.add(name, guarded(function), layer="benchmark",
                         capability="public_observation_or_numeric_helper", public=True)
        return registry

    def run(self, source, *, attempt_id="attempt"):
        facade = self.facade
        names = set(facade.registry.names()) | set(facade.registry.collection_names()) | set(facade.anchors)
        allowed = self.methods | names | {"mem", "rng"}
        try:
            parsed = parse_program(source, self_attrs=allowed)
            gate = check_native_program(parsed.source, self_attrs=allowed)
            if not gate.ok:
                raise ValueError("; ".join(error.message for error in gate.errors))
            registry = self._registry(names)
        except Exception as exc:  # noqa: BLE001 - classify invalid generated programs
            return ExecutionResult(False, error=f"code_contract: {exc}")
        started = time.monotonic()
        rows, proof = [], []
        output = Path(ATTEMPT_OUTPUT) if ATTEMPT_OUTPUT else None
        if output:
            output.mkdir(parents=True, exist_ok=True)
        try:
            for block in parsed.blocks:
                remaining = self.attempt_timeout_s - (time.monotonic() - started)
                if remaining <= 0:
                    raise BlockTimeout("attempt wall-time budget exceeded")
                self._check_budget()
                begin = facade.tick
                start_digest = getattr(facade, "_checkpoint_digest", lambda: None)()
                start_values = getattr(facade, "_checkpoint_values", lambda: None)()
                parent = (getattr(facade, "_active_block_id", None),
                          getattr(facade, "_active_block_idx", -1))
                facade._active_block_id, facade._active_block_idx = block.name, block.index
                start_call = len(facade.api_calls)
                lowered = lower_program(parsed.source, block.name, names, methods=self.methods)
                if output:
                    (output / f"aspire-{block.name}.py").write_text(lowered)
                previous = signal.getsignal(signal.SIGALRM)

                def timeout_handler(signum, frame):
                    raise BlockTimeout("block wall-time budget exceeded")

                timed = threading.current_thread() is threading.main_thread()
                if timed:
                    signal.signal(signal.SIGALRM, timeout_handler)
                    signal.setitimer(signal.ITIMER_REAL, min(self.block_timeout_s, remaining))
                try:
                    result = ProgramExecutor(registry).execute_program(lowered)
                    error = None
                    if not result.ok:
                        if result.error.code == ErrorCode.INVALID_REQUEST:
                            error = "code_contract: " + result.error.message
                        else:
                            error = result.error.message.removeprefix("program execution failed: ")
                    if error is None:
                        error = getattr(facade, "_block_postcondition", lambda: None)()
                    proof.append({"block_id": block.name, "upstream_executor":
                        "cap_harness.runtime.ProgramExecutor", "original_sha256": _hash(parsed.source),
                        "lowered_sha256": _hash(lowered), "ok": result.ok,
                        "stdout": result.stdout, "error": _jsonable(result.error),
                        "calls": _jsonable(result.calls)})
                finally:
                    if timed:
                        signal.setitimer(signal.ITIMER_REAL, 0)
                        signal.signal(signal.SIGALRM, previous)
                    for call in facade.api_calls[start_call:]:
                        call.setdefault("block_id", block.name)
                        call.setdefault("block_idx", block.index)
                    facade._active_block_id, facade._active_block_idx = parent
                rows.append({"block_id": block.name, "block_idx": block.index,
                             "start_tick": begin, "end_tick": facade.tick,
                             "start_state_digest": start_digest,
                             "start_state_values": start_values, "error": error})
                if error:
                    return ExecutionResult(False, rows, error, facade.tick)
            return ExecutionResult(True, rows, None, facade.tick)
        finally:
            if output:
                receipt = {"schema": "aspire.robotwin.executor.v1", "attempt_id": attempt_id,
                           "upstream_source": str(ASPIRE_ROOT),
                           "executor": "cap_harness.runtime.ProgramExecutor",
                           "registry": "cap_harness.registry.ToolRegistry",
                           "registered_tools": [spec.name for spec in registry.all_specs(public_only=True)],
                           "read_only_information_tools": sorted(self.information_methods),
                           "privileged_access": _jsonable(facade.privileged_access),
                           "public_value_codec": "opaque envelope preserves original audited facade result types",
                           "runtime_environment": {name: os.environ.get(name) for name in
                               ("FEDE_CUROBO_DISABLE_CUDA_GRAPH", "FEDE_CUROBO_SKIP_WARMUP",
                                "FEDE_CUROBO_CACHE_HALTON_RESET")},
                           "original_program_sha256": _hash(parsed.source), "blocks": proof}
                (output / "aspire_execution.json").write_text(json.dumps(receipt, indent=2) + "\n")


def install():
    """Install at process startup, before any simulator episode is loaded."""
    from robotwin_worker import executor, server, task_runtime

    executor.BlockExecutor = AspireBlockExecutor
    original = task_runtime.RoboTwinTaskRuntime.run_attempt

    def run_attempt(runtime, request):
        global ATTEMPT_OUTPUT
        old, ATTEMPT_OUTPUT = ATTEMPT_OUTPUT, request.get("out_dir")
        try:
            result = original(runtime, request)
            result["agent_executor"] = "cap_harness.runtime.ProgramExecutor"
            return result
        finally:
            ATTEMPT_OUTPUT = old

    task_runtime.RoboTwinTaskRuntime.run_attempt = run_attempt
    original_hello = server.WorkerState.hello

    def hello(state):
        result = original_hello(state)
        result.update(agent_executor="cap_harness.runtime.ProgramExecutor",
                      agent_registry="cap_harness.registry.ToolRegistry")
        return result

    server.WorkerState.hello = hello


def main(argv=None):
    install()
    from robotwin_worker.server import main as serve
    return serve(argv)


if __name__ == "__main__":
    raise SystemExit(main())
