"""Thin Isaac logistics adapter boundary.

Isaac Sim is optional in the Python test environment.  This module keeps the
canonical EaL surface importable and reports a structured unavailable receipt
until the Kit/controller hooks are actually present; it never substitutes the
Fake adapter for native evidence.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..schema import sha256
from .base import AdapterError, EaLAdapter


class IsaacLogisticsAdapter(EaLAdapter):
    def __init__(
        self,
        *,
        stage_sha256: str | None = None,
        kit_index: int = 0,
        gpu: int | str = 0,
        backend: Any | None = None,
        python_executable: str | None = None,
    ):
        self.stage_sha256 = stage_sha256
        self.kit_index = int(kit_index)
        self.gpu = gpu
        self.backend = backend
        # Isaac 6 is a pip application.  Its extension modules (``omni.*``)
        # are injected only after Kit starts, so probing ``omni.isaac.kit``
        # from the FEDE venv always produced a false unavailable result.  Keep
        # an explicit interpreter in the receipt and probe that environment
        # without starting Kit; the action hook still remains pending until a
        # backend is supplied.
        self.python_executable = python_executable or os.environ.get("FEDE_ISAAC_PYTHON") or self._discover_python()
        self.episode: dict[str, Any] | None = None
        self._probe_details = self._probe(self.python_executable)
        self._missing = list(self._probe_details["missing"])

    @staticmethod
    def _discover_python() -> str:
        candidates = (
            "/workspace/isaacsim-6.1-venv/bin/python",
            "/isaac-sim/python.sh",
            "/isaacsim/python.sh",
        )
        for candidate in candidates:
            if Path(candidate).exists() and os.access(candidate, os.X_OK):
                return candidate
        return sys.executable

    @staticmethod
    def _probe(python_executable: str | None = None) -> dict[str, Any]:
        """Probe both Isaac 5 and pip-installed Isaac 6 environments.

        This intentionally does not launch Kit.  A successful import only
        proves that a native runtime is installed; controller/action hooks and
        stage loading are reported separately as ``native_validation_pending``.
        """

        executable = python_executable or sys.executable
        details: dict[str, Any] = {"python": executable, "imports": {}, "missing": []}
        script = """
import importlib.util
import importlib.metadata
import json
result = {}
for name in ('isaacsim', 'pxr', 'omni.isaac.kit', 'logistics_benchmark'):
    try:
        result[name] = bool(importlib.util.find_spec(name))
    except (ImportError, ModuleNotFoundError, ValueError):
        result[name] = False
result['isaacsim_version'] = None
for distribution in ('isaacsim', 'isaacsim-app'):
    try:
        result['isaacsim_version'] = importlib.metadata.version(distribution)
        break
    except importlib.metadata.PackageNotFoundError:
        pass
print(json.dumps(result, sort_keys=True))
"""
        try:
            proc = subprocess.run(
                [executable, "-c", script],
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
                env={**os.environ, "PYTHONNOUSERSITE": "1"},
            )
            if proc.returncode == 0 and proc.stdout.strip():
                details["imports"] = json.loads(proc.stdout.strip().splitlines()[-1])
            else:
                details["probe_error"] = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-2000:]
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            details["probe_error"] = f"{type(exc).__name__}: {exc}"
        imports = details.get("imports", {})
        # ``isaacsim`` + ``pxr`` is the supported Isaac 6 contract.  Older
        # standalone builds expose ``omni.isaac.kit`` instead.
        if not (imports.get("isaacsim") or imports.get("omni.isaac.kit")):
            details["missing"].append("isaacsim|omni.isaac.kit")
        if not imports.get("pxr"):
            details["missing"].append("pxr")
        return details

    def _backend_capability(self) -> dict[str, Any]:
        required = ("hello", "start_episode", "run_attempt", "replay", "close_episode")
        missing = [name for name in required if not callable(getattr(self.backend, name, None))]
        if missing:
            return {"status": "pending", "missing_hooks": missing}
        declared = self.backend.hello()
        if not isinstance(declared, Mapping) or declared.get("backend") not in {
            "isaac_logistics", "isaac_tote_exchange", "isaac_sim_physx"
        }:
            return {"status": "pending", "reason": "native_backend_identity_missing"}
        return dict(declared)

    def hello(self) -> dict[str, Any]:
        runtime_available = not self._missing
        hooks = self._backend_capability()
        hooked = hooks.get("status") == "available"
        if hooked and runtime_available:
            status = "available"
        elif runtime_available:
            status = "native_validation_pending"
        else:
            status = "unavailable"
        return {
            "schema": "fede.eal.capability.receipt.v1",
            "backend": "isaac_logistics",
            "status": status,
            "native_validation": hooks.get("native_validation", "native_validation_pending") if hooked and runtime_available else (
                "native_validation_pending" if runtime_available else "unavailable"
            ),
            "missing_dependencies": list(self._missing),
            "runtime_probe": self._probe_details,
            "backend_capability": hooks,
            "python_executable": self.python_executable,
            "gpu": self.gpu,
            "kit_index": self.kit_index,
            "stage_sha256": self.stage_sha256,
            "python": sys.executable,
            "python_version": platform.python_version(),
            "capabilities": {
                "native_clone": "unavailable",
                "replay_prefix": hooks.get("replay_prefix", "pending") if hooked and runtime_available else (
                    "pending" if runtime_available else "unavailable"
                ),
                "determinism_tier": hooks.get("determinism_tier", "unknown"),
                "native_action_apply_hook": "available" if hooked else "pending",
                "world_fact": "available" if hooked else "pending",
                "robot_observable": "available" if hooked else "pending",
            },
            "provenance": {"config_sha256": sha256({"stage_sha256": self.stage_sha256, "gpu": self.gpu, "kit_index": self.kit_index, "python_executable": self.python_executable})},
        }

    def start_episode(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        # A failed restart must not leave a previous episode authorized to run.
        if self.episode is not None:
            self.close_episode()
        self.episode = None
        capability = self.hello()
        if capability["status"] != "available":
            status = capability["status"]
            return {"status": status, "failure_class": "native_dependency_unavailable" if status == "unavailable" else "native_action_hook_pending", "capability": capability}
        result = self.backend.start_episode(dict(spec))
        if not isinstance(result, Mapping):
            raise AdapterError("Isaac start_episode did not return a receipt")
        if result.get("status") == "available":
            self.episode = dict(spec)
        return dict(result)

    def run_attempt(self, request: Mapping[str, Any]) -> dict[str, Any]:
        capability = self.hello()
        if capability["status"] != "available":
            status = capability["status"]
            return {
                "status": status,
                "failure_class": "native_dependency_unavailable" if status == "unavailable" else "native_action_hook_pending",
                "native_validation": "unavailable" if status == "unavailable" else "native_validation_pending",
                "capability": capability,
            }
        if self.episode is None:
            raise AdapterError("start_episode must succeed before run_attempt")
        return self._validate_result(self.backend.run_attempt(dict(request)),
            expected_attempt_id=request.get("attempt_id"),
            expected_branch_epoch=request.get("branch_epoch"))

    @staticmethod
    def _validate_result(result, *, expected_attempt_id=None, expected_branch_epoch=None):
        from ..schema import AttemptStatus
        from ..validate import _finite, causal_gate, check_action_alignment, privacy_gate
        if not isinstance(result, Mapping):
            raise AdapterError("Isaac attempt did not return a receipt")
        result = dict(result)
        _finite(result)
        allowed = {item.value for item in AttemptStatus} | {"unavailable", "native_validation_pending"}
        if result.get("status") not in allowed:
            raise AdapterError("Isaac result uses an unsupported attempt status")
        success_claimed = result.get("task_success") is True or result.get("success") is True
        native_execution = result.get("native_execution", {})
        if isinstance(native_execution, Mapping):
            success_claimed |= native_execution.get("task_success") is True
        success_claimed |= result.get("outcome") in {"first_success", "episode_recovery_success"}
        if success_claimed and result.get("status") != "valid":
            raise AdapterError("A non-valid native attempt cannot claim task success")
        if expected_attempt_id is not None and result.get("attempt_id") not in {None, expected_attempt_id}:
            raise AdapterError("Native response attempt does not match the requested attempt")
        if result.get("status") == "valid":
            if not result.get("actions") or not result.get("observations"):
                raise AdapterError("Native valid attempt requires action and observation evidence")
            attempt = result.get("attempt_id")
            if not isinstance(attempt, str) or not attempt:
                raise AdapterError("Native attempt identity is missing")
            if expected_attempt_id is not None and attempt != expected_attempt_id:
                raise AdapterError("Native response attempt does not match the requested attempt")
            if not isinstance(result["observations"], list) or not isinstance(result["actions"], list):
                raise AdapterError("Native action and observation evidence must be lists")

            def natural(value, name):
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise AdapterError(f"Native {name} must be a nonnegative integer")
                return value

            seen = set()
            epoch = expected_branch_epoch
            previous_clock = None
            for row in result["observations"]:
                if not isinstance(row, Mapping):
                    raise AdapterError("Native observation must be an object")
                identity = row.get("sample_id")
                if not isinstance(identity, str) or not identity or identity in seen or row.get("attempt_id") != attempt:
                    raise AdapterError("Native observation identity is missing, duplicate or mismatched")
                seen.add(identity)
                if row.get("schema") != "fede.eal.observation.v1" or row.get("source_fidelity") != "full":
                    raise AdapterError("Native observation requires the full EaL observation schema")
                for field in ("world_fact", "robot_observable", "availability"):
                    if not isinstance(row.get(field), Mapping):
                        raise AdapterError(f"Native observation lacks {field}")
                if not row["world_fact"] or row["availability"].get("world_fact") is not True:
                    raise AdapterError("Native observation lacks available world-state evidence")
                physics_tick = natural(row.get("physics_tick"), "physics_tick")
                local_tick = natural(row.get("local_tick"), "local_tick")
                row_epoch = natural(row.get("branch_epoch"), "branch_epoch")
                if epoch is None:
                    epoch = row_epoch
                if row_epoch != epoch:
                    raise AdapterError("Native observation crosses a branch boundary")
                sim_time = row.get("sim_time")
                if isinstance(sim_time, bool) or not isinstance(sim_time, (int, float)) or not math.isfinite(sim_time) or sim_time < 0:
                    raise AdapterError("Native simulation time must be finite and nonnegative")
                clock = physics_tick, local_tick, sim_time
                if previous_clock is not None and any(current <= previous for current, previous in zip(clock, previous_clock)):
                    raise AdapterError("Native observation clocks must advance monotonically")
                previous_clock = clock
                # A backend-owned payload cannot override the gate's channel.
                privacy_gate([{"channel": "robot_observable", "payload": row["robot_observable"]}])
            events = result.get("events", [])
            if not isinstance(events, list):
                raise AdapterError("Native event evidence must be a list")
            event_ids = set()
            for event in events:
                if not isinstance(event, Mapping):
                    raise AdapterError("Native event must be an object")
                identity = event.get("event_id")
                if not isinstance(identity, str) or not identity or identity in event_ids:
                    raise AdapterError("Native event identity is missing or duplicated")
                event_ids.add(identity)
                if event.get("attempt_id") != attempt or event.get("branch_epoch") != epoch:
                    raise AdapterError("Native event crosses an attempt or branch boundary")
                if event.get("schema") != "fede.eal.event.v1":
                    raise AdapterError("Native event schema is missing")
                start = natural(event.get("start_tick"), "event start_tick")
                end = natural(event.get("end_tick"), "event end_tick")
                if end <= start or start > previous_clock[1] or end > previous_clock[1] + 1:
                    raise AdapterError("Native event interval is invalid or outside the observed attempt")
            for index, row in enumerate(result["actions"]):
                if not isinstance(row, Mapping):
                    raise AdapterError("Native action must be an object")
                if row.get("attempt_id") != attempt or row.get("action_status") != "applied":
                    raise AdapterError("Native action must be applied and bound to the attempt")
                if row.get("schema") != "fede.eal.action.v1" or row.get("branch_epoch") != epoch:
                    raise AdapterError("Native action schema or branch is invalid")
                if natural(row.get("native_action_index"), "action index") != index:
                    raise AdapterError("Native action indices must be contiguous")
                pre_id = row.get("pre_sample_id")
                expected_refs = {
                    "observation_ref": f"observations.jsonl#{pre_id}",
                    "world_fact_ref": f"observations.jsonl#{pre_id}/world_fact",
                    "robot_observable_ref": f"observations.jsonl#{pre_id}/robot_observable",
                }
                for field, reference in expected_refs.items():
                    if not isinstance(row.get(field), Mapping) or row[field].get("ref") != reference:
                        raise AdapterError(f"Native action {field} does not match its pre observation")
            check_action_alignment(result["actions"], observations=result["observations"],
                events=events)
            causal_gate(result["observations"])
        return result

    def replay(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if self.hello()["status"] != "available":
            return self.run_attempt(request)
        if self.episode is None:
            raise AdapterError("start_episode must succeed before replay")
        return self._validate_result(self.backend.replay(dict(request)),
            expected_attempt_id=request.get("attempt_id"),
            expected_branch_epoch=request.get("branch_epoch"))

    def close_episode(self) -> dict[str, Any]:
        try:
            return self.backend.close_episode() if self.episode is not None else {"status": "closed"}
        finally:
            self.episode = None

    def shutdown(self) -> None:
        if self.episode is not None:
            self.close_episode()
        if callable(getattr(self.backend, "shutdown", None)):
            self.backend.shutdown()


__all__ = ["IsaacLogisticsAdapter"]

