"""Block program executor with wall/tick/plan budgets."""

from __future__ import annotations

import builtins
import math
import signal
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fede_runtime.program import parse_program
from fede_runtime.safe_numpy import compile_numeric_guarded, numeric_getattr, safe_numpy_namespace

from .actors import Pose
from .facade import ApiArgumentError, PlanningError
from .math_tools import transforms_namespace


class BlockTimeout(BaseException):
    pass


class BudgetExceeded(BaseException):
    pass


@dataclass
class ExecutionResult:
    ok: bool
    blocks: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    ticks: int = 0


class BlockExecutor:
    def __init__(
        self,
        facade,
        *,
        block_timeout_s=120,
        attempt_timeout_s=600,
        max_ticks=15000,
        max_plan_calls=200,
    ):
        self.facade = facade
        self.block_timeout_s = block_timeout_s
        self.attempt_timeout_s = attempt_timeout_s
        self.max_ticks = max_ticks
        self.max_plan_calls = max_plan_calls

    def run(self, source, *, attempt_id="attempt"):
        if getattr(self.facade, "rng", None) is None:
            self.facade.rng = np.random.default_rng()
        allowed = (
            {
                "mem",
                "rng",
                "grasp_actor",
                "place_actor",
                "move_by_displacement",
                "move_to_pose",
                "open_gripper",
                "close_gripper",
                "back_to_origin",
                "move",
                "try_move",
                "delay",
                "get_arm_pose",
                "gripper_opening",
                "get_grasp_pose",
                "held_actor",
                "mark",
            }
            | set(getattr(getattr(self.facade, "registry", None), "names", lambda: ())())
            | set(getattr(getattr(self.facade, "registry", None), "collection_names", lambda: ())())
            | set(getattr(self.facade, "anchors", {}))
            | set(getattr(self.facade, "_information_attrs", ()))
        )
        try:
            program = parse_program(source, self_attrs=allowed)
            if getattr(self.facade, "_native_action_contract", False):
                from fede_runtime.native_gate import check_native_program

                gate = check_native_program(program.source, self_attrs=allowed)
                if not gate.ok:
                    return ExecutionResult(
                        False,
                        error="code_contract: " + "; ".join(error.message for error in gate.errors),
                    )
        except Exception as exc:  # noqa: BLE001
            return ExecutionResult(False, error=f"code_contract: {exc}")
        ns = {
            "self": self.facade,
            "np": safe_numpy_namespace(),
            "_fede_numeric_getattr": lambda value, name: numeric_getattr(
                value, name, facade=self.facade, self_attrs=allowed),
            "math": math,
            "Pose": Pose,
            "t3d": transforms_namespace(),
            "deepcopy": deepcopy,
            "ArmTag": getattr(self.facade, "ArmTag", None)
            or __import__(__name__.rsplit(".", 1)[0] + ".facade", fromlist=["ArmTag"]).ArmTag,
            "PlanningError": PlanningError,
            "ApiArgumentError": ApiArgumentError,
            "ValueError": ValueError,
            "ZeroDivisionError": ZeroDivisionError,
            "print": print,
            "len": len,
            "range": range,
            "min": min,
            "max": max,
            "float": float,
            "int": int,
            "str": str,
            "tuple": tuple,
            "list": list,
            "dict": dict,
            "abs": abs,
            "bool": bool,
            "sum": sum,
            "enumerate": enumerate,
            "zip": zip,
        }
        try:
            runtime_ns = dict(ns)
            runtime_ns["__builtins__"] = {
                k: getattr(builtins, k)
                for k in (
                    "abs",
                    "all",
                    "any",
                    "bool",
                    "dict",
                    "enumerate",
                    "float",
                    "int",
                    "isinstance",
                    "len",
                    "list",
                    "map",
                    "max",
                    "min",
                    "print",
                    "range",
                    "reversed",
                    "round",
                    "set",
                    "sorted",
                    "str",
                    "sum",
                    "tuple",
                    "zip",
                )
            }
            exec(  # noqa: S102
                compile_numeric_guarded(program, attempt_id),
                runtime_ns,
                runtime_ns,
            )
        except Exception as exc:  # noqa: BLE001
            return ExecutionResult(False, error=f"runtime_exception: {exc}")
        started = time.monotonic()
        rows = []
        for block in program.blocks:
            if time.monotonic() - started > self.attempt_timeout_s:
                return ExecutionResult(False, rows, "timeout", self.facade.tick)
            if self.facade.tick > self.max_ticks:
                return ExecutionResult(False, rows, "native_action_budget", self.facade.tick)
            begin = self.facade.tick
            start_digest = getattr(self.facade, "_checkpoint_digest", lambda: None)()
            start_values = getattr(self.facade, "_checkpoint_values", lambda: None)()
            start_call = len(getattr(self.facade, "api_calls", ()))
            parent_block = (
                getattr(self.facade, "_active_block_id", None),
                getattr(self.facade, "_active_block_idx", -1),
            )
            self.facade._active_block_id, self.facade._active_block_idx = block.name, block.index
            error = None
            previous_handler = (
                signal.getsignal(signal.SIGALRM) if hasattr(signal, "SIGALRM") else None
            )

            def timeout_handler(signum, frame):
                raise BlockTimeout("block wall-time budget exceeded")

            if hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGALRM, timeout_handler)
                remaining = max(0.001, float(self.attempt_timeout_s) - (time.monotonic() - started))
                signal.setitimer(signal.ITIMER_REAL, min(float(self.block_timeout_s), remaining))
            try:
                runtime_ns[block.name](self.facade)
                error = getattr(self.facade, "_block_postcondition", lambda: None)()
            except (BlockTimeout, BudgetExceeded):
                raise
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            finally:
                for call in getattr(self.facade, "api_calls", ())[start_call:]:
                    call.setdefault("block_id", block.name)
                    call.setdefault("block_idx", block.index)
                self.facade._active_block_id, self.facade._active_block_idx = parent_block
                if (
                    hasattr(signal, "SIGALRM")
                    and threading.current_thread() is threading.main_thread()
                ):
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    if previous_handler is not None:
                        signal.signal(signal.SIGALRM, previous_handler)
            rows.append(
                {
                    "block_id": block.name,
                    "block_idx": block.index,
                    "start_tick": begin,
                    "start_state_digest": start_digest,
                    "start_state_values": start_values,
                    "end_tick": self.facade.tick,
                    "error": error,
                }
            )
            if error:
                return ExecutionResult(False, rows, error, self.facade.tick)
            if len(getattr(self.facade, "api_calls", ())) > self.max_plan_calls:
                return ExecutionResult(False, rows, "native_action_budget", self.facade.tick)
        return ExecutionResult(True, rows, None, self.facade.tick)
