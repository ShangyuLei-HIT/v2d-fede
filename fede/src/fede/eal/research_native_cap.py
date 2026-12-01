"""Restore FEDE's native sorting capabilities inside a frozen Agent round.

Only the offline FEDE attachment can select this path. The existing sorting
backend owns the native trace, budget, state and evaluator; this adapter gives
generated TaskPrograms the same read/actuator/primitive facade used by FEDE's
continuous-program executor. It creates neither a reset nor another trial.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .native_budget import ACTIVE_NATIVE_BUDGET_GUARD, NativeBudgetExceeded
from .cap_bridge import _finite
from .offline_cap import (
    API_METHODS, BENCHMARK, ROOT, SortingCaPExecutor, SortingDataEngineAPI,
    _NativeSortingCell, _hash, callable_api_methods,
)
from .scenes.generator import write_new_json
from ..providers.base import ProviderError


class NativeLiveContinuationRejected(RuntimeError):
    """Host measurements cannot certify a safe, fully known live boundary."""


class ResearchSortingDataEngineAPI(SortingDataEngineAPI):
    __slots__ = ("_request", "_initial_contract", "_initial_contract_sha256")

    def __init__(self, backend, cell, knowledge, output, request):
        super().__init__(backend, cell, knowledge, output)
        self._request = request
        self._initial_contract = self._initial_contract_sha256 = None

    def bind_initial_contract(self, initial_contract):
        """Host-only immutable binding of the full frozen Agent read context."""
        if not isinstance(initial_contract, dict):
            raise TypeError("frozen native initial contract must be an object")
        value = copy.deepcopy(initial_contract)
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":"))
        if self._initial_contract is not None:
            if value != self._initial_contract:
                raise ValueError("native initial contract cannot change inside a physical root")
            return
        write_new_json(self._output / "initial_contract.json", value)
        self._initial_contract, self._initial_contract_sha256 = value, _hash(encoded)
        self._record("initial_contract_bound", initial_contract_sha256=self._initial_contract_sha256,
                     ref="initial_contract.json")

    def knowledge(self, name):
        if name not in {"initial_contract", "authored_sources"}:
            return super().knowledge(name)
        if self._initial_contract is None:
            raise KeyError(name)
        value = (self._initial_contract if name == "initial_contract"
                 else self._initial_contract.get("authored_sources", {}))
        self.access.append({"kind": "knowledge", "name": name, "ref": "initial_contract.json",
                            "initial_contract_sha256": self._initial_contract_sha256})
        self._record("knowledge", name=name, initial_contract_sha256=self._initial_contract_sha256)
        return copy.deepcopy(value)

    def observe(self):
        observed = super().observe()
        if self._initial_contract is not None:
            observed["initial_contract"] = copy.deepcopy(self._initial_contract)
            self.access.append({"kind": "frozen_contract_read", "ref": "initial_contract.json",
                                "initial_contract_sha256": self._initial_contract_sha256})
        from .native_task_context import bind_callback_context
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        if guard is None or guard is not getattr(self._backend, "budget_guard", None):
            raise ValueError("native FEDE observation requires its actual active budget")
        bind_callback_context(guard, self._request, "logistics_sorting", (observed,),
                              self._request["agent_integration"])
        return observed

    def assert_live_continuable(self):
        """Read-only host check; this is deliberately absent from API_METHODS.

        A complete native prefix, finite current measurements and valid contact
        readbacks are required. A fall, pending command or uncommitted edge
        ends recovery. Passing certifies an observable boundary, not that the
        task is recoverable or that another command will succeed.
        """
        native = self._backend.native
        trace = native._native_edge_sink
        state = native._native_boundary_state()
        reasons = []
        try:
            _finite(state)
        except (TypeError, ValueError):
            reasons.append("nonfinite_native_boundary")
        physical = state.get("physics", {})
        if physical.get("physics_valid") is not True or not getattr(native, "_valid", False):
            reasons.append("invalid_native_physics")
        if physical.get("physics_invalid_reason") or physical.get("physical_failure_reason"):
            reasons.append("native_physics_or_task_failure")
        if physical.get("robot_upright") is not True:
            reasons.append("robot_not_upright")
        objects = physical.get("objects")
        if (physical.get("robot_environment_contacts", {}).get("valid") is not True
                or not isinstance(objects, dict) or not objects
                or any(row.get("contacts_valid") is not True for row in objects.values())):
            reasons.append("unknown_native_contacts")
        if len(physical.get("qpos", [])) < 8 or len(physical.get("qvel", [])) < 7:
            reasons.append("missing_native_robot_readback")
        if (trace is None or not trace.complete() or trace.pending is not None
                or trace.uncertain_tail or not trace.observations):
            reasons.append("incomplete_native_prefix")
        elif physical.get("physics_tick") != trace.observations[-1]["physics_tick"]:
            reasons.append("native_clock_not_at_committed_boundary")
        if (getattr(native, "_native_pending_commands", [])
                or getattr(native, "_native_edge_active", False)):
            reasons.append("pending_or_active_native_command")
        self._record("live_continuation_check", status="rejected" if reasons else "passed",
                     reasons=reasons, native_boundary_sha256=_hash(json.dumps(state, sort_keys=True)))
        if reasons:
            raise NativeLiveContinuationRejected("native live continuation rejected: " + ", ".join(reasons))

    def source_excerpt(self, name, start=1, end=None):
        """Read frozen, already-authorized source bytes without another model call."""
        from .timing import timing_measure
        with timing_measure("capability.source_excerpt", category="planning"):
            if self._initial_contract is None:
                raise ValueError("source excerpts require the frozen initial contract")
            sources = self._initial_contract.get("authored_sources", {})
            if name in sources:
                record = sources[name]
                source = record["source"]
                if _hash(source) != record["source_sha256"]:
                    raise ValueError("frozen source excerpt hash differs")
            elif name in self._knowledge and isinstance(self._knowledge[name], str):
                source = self._knowledge[name]
            else:
                raise KeyError("unknown authorized source name: " + str(name))
            lines = source.splitlines(keepends=True)
            end = len(lines) if end is None else end
            if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
                raise ValueError("source range must select existing one-based inclusive lines")
            self._record("source_excerpt", name=name, source_sha256=_hash(source), start_line=start, end_line=end)
            return {"name": name, "source_sha256": _hash(source), "start_line": start, "end_line": end,
                    "total_lines": len(lines), "source": "".join(lines[start-1:end])}


def native_sorting_program_callback(policy, request):
    """Select an explicitly attached FEDE native-program hook, never ASPIRE."""
    integration = request.get("agent_integration") or {}
    if integration.get("agent") != "cap":
        return None
    callback = getattr(policy, "run_sorting_program", None)
    if callback is None:
        return None
    if (integration.get("agent_profile") != "offline_data_engine"
            or request.get("agent_profile") != "offline_data_engine"):
        raise ValueError("native FEDE programs require the offline Data Engine profile")
    if not callable(callback):
        raise TypeError("native FEDE sorting program hook must be callable")
    return callback


class ResearchSortingCaPExecutor(SortingCaPExecutor):
    """One synchronous native API program and its local repairs in one root."""

    def __init__(self, callback, request, backend, spec, task, output):
        integration = request.get("agent_integration") or {}
        if (integration.get("agent") != "cap"
                or integration.get("agent_profile") != "offline_data_engine"
                or request.get("agent_profile") != "offline_data_engine"):
            raise ValueError("native research executor requires an attached offline FEDE Agent")
        if not callable(callback):
            raise TypeError("native research program hook must be callable")
        super().__init__(request, backend, spec, task, output)
        self.callback = callback
        self.trial_output = Path(output) / "agent_trial"
        from .scenes.contracts import file_sha256
        prior_identity = self.metadata["executor_identity"]
        files = {**prior_identity.get("files", {}), **{
            name: file_sha256(ROOT / name) for name in (
                "src/fede/eal/research_native_cap.py", "src/fede/eal/interactive_trial.py",
                "src/fede/eal/research_entrypoints.py", "tools/run_eal_sorting_native.py")}}
        # Inspect the same implementation that the live proxy will wrap.
        # Attribute discovery does not construct a scene or call a method.
        methods = callable_api_methods(ResearchSortingDataEngineAPI.__new__(ResearchSortingDataEngineAPI))
        identity = {"schema": "fede.eal.research_native_cap_executor_identity.v1",
            "files": files, "syntax_allowlist": sorted(API_METHODS), "capabilities": methods,
            "capability_scope": "callable_methods_on_api_implementation",
            "api_implementation": ResearchSortingDataEngineAPI.__module__ + "." + ResearchSortingDataEngineAPI.__name__,
            "execution_mode": "native_api_program", "parent_executor_identity": prior_identity}
        self.metadata.update(
            schema="fede.eal.research_native_cap.v1",
            generator_version="fede.eal.research_native_cap.v1",
            model=integration.get("provider_contract", {}).get("model_id"),
            generated=True, execution_mode="native_api_program",
            capabilities=methods,
            syntax_allowlist=sorted(API_METHODS),
            capability_scope="callable_methods_on_api_implementation",
            native_state_setters_available=False,
            trial_local_rsi=True, reset_count=0,
            executor_identity={**identity, "sha256": _hash(json.dumps(identity, sort_keys=True,
                                                    separators=(",", ":")))},
        )
        self._report_synced = False

    def __call__(self, backend):
        self.metadata["phase"] = "context_setup"
        try:
            self._run(backend)
            self.metadata["program_execution_complete"] = True
        except Exception as exc:
            self.metadata["program_execution_complete"] = False
            record = {"phase": self.metadata["phase"], "type": type(exc).__name__,
                      "message": str(exc)}
            # Provider outcome uncertainty and host setup/storage faults are
            # infrastructure evidence. They must not become a policy failure
            # merely because generation happens inside the native executor.
            from .interactive_trial import TrialProgramError
            if isinstance(exc, NativeBudgetExceeded):
                self.metadata["budget_termination"] = record
            elif isinstance(exc, ProviderError) or self.metadata["phase"] == "context_setup":
                self.metadata["infrastructure_error"] = record
            elif isinstance(exc, (TrialProgramError, ValueError, TypeError, KeyError,
                                  IndexError, SyntaxError, NameError, AttributeError,
                                  ArithmeticError)):
                self.metadata["program_error"] = {**record, "kind": "program_execution"}
            else:
                # Native physical guards have their own independent backend
                # classification. Unknown host/native errors stay unknown.
                self.metadata["native_execution_error"] = record
            raise

    def _run(self, backend):
        native = backend.native
        trace = native._native_edge_sink
        if trace is None:
            raise ValueError("native FEDE execution requires the active native trace")
        guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
        if guard is None or guard is not getattr(backend, "budget_guard", None):
            raise ValueError("native FEDE execution requires its actual active native budget")
        emit = trace.observe_script_event
        if self.knowledge.get("robot_profile", {}).get("id") == "pal_tiago_dual":
            cell = _NativeSortingCell(native, emit)
        else:
            from logistics_benchmark.scripted import Cell
            cell = Cell(native, BENCHMARK, native.settings, emit=emit)
        cell._episode_evaluator = trace.evaluator
        cell._policy_source = "offline_cap"
        integration = self.request["agent_integration"]
        from .comparison_campaign import validate_provider_contract
        guard.provider_contract = validate_provider_contract(integration["provider_contract"])
        guard.agent_revision_sha256 = integration["revision_sha256"]
        guard.agent_profile = integration["agent_profile"]
        self.api = ResearchSortingDataEngineAPI(backend, cell, self.knowledge, self.output,
                                               self.request)
        initial = self.api.observe()
        saved = copy.deepcopy(initial)
        saved["robot_observable"].pop("rgb", None)
        saved["robot_observable"].pop("depth", None)
        saved["native_api"] = {"methods": callable_api_methods(self.api),
            "syntax_allowlist": sorted(API_METHODS),
            "capability_scope": "callable_methods_on_api_implementation",
            "knowledge_ref": "knowledge.json", "execution_mode": "native_api_program",
            "world_fact_and_robot_observable_authorized": True}
        write_new_json(self.output / "input_context.json", saved)
        # Direct native-program entry bypasses the ordinary callback wrapper;
        # preserve the same exact provider/task/physical-root binding here.
        # API.observe binds every fresh read, including recovery observations;
        # generation provenance therefore follows the actual current state.
        if getattr(native, "_eal_reference_bridge", None) is not None:
            raise ValueError("native sorting command bridge already has an owner")
        native._reference_deadline = native.time + self.effective_budget["sim_seconds"]
        native._eal_reference_bridge = backend
        native._next_eal_image = native.time
        self.metadata.update(agent_execution_started=True, phase="execution")
        try:
            # The driver wraps this host-owned API in CapabilityProxy before
            # calling generated code. No native simulator handle is supplied.
            self.callback(self.api, initial["robot_observable"].get("job_instruction"))
        finally:
            self.metadata["native_execution_started"] = guard.used["native_commands"] > 0
            native._eal_reference_bridge = None
            native._reference_deadline = None
            write_new_json(self.output / "primitive_events.json", {"events": cell.log})
            self._sync_trial_report()

    def _sync_trial_report(self):
        if self._report_synced:
            return
        report_path = self.trial_output / "report.json"
        if not report_path.is_file():
            return
        report = json.loads(report_path.read_text())
        revisions = report.get("program_revisions", [])
        self.metadata.update(
            agent_trial_report_ref="agent_trial/report.json",
            agent_trial_report_sha256=_hash(report_path.read_text()),
            program_revisions=copy.deepcopy(revisions),
            physical_attempts=copy.deepcopy(report.get("physical_attempts", [])),
            recovery_attempted=bool(report.get("recovery_attempted")),
            provider_requests=report.get("provider_requests", 0),
        )
        if revisions:
            latest = revisions[-1]
            relative = Path(latest["source_ref"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("trial program source must remain inside its native root")
            source_path = (self.trial_output / relative).resolve()
            if not source_path.is_relative_to(self.trial_output.resolve()):
                raise ValueError("trial program source escaped its native root")
            source = source_path.read_text()
            if _hash(source) != latest["source_sha256"]:
                raise ValueError("trial program bytes differ from their native revision")
            (self.output / "program.py").write_bytes(source_path.read_bytes())
            self.metadata.update(program_sha256=latest["source_sha256"],
                source_program_ref="agent_trial/" + relative.as_posix(),
                attempt_execution_identity={
                    "executor_sha256": self.metadata["executor_identity"]["sha256"],
                    "program_sha256": latest["source_sha256"],
                    "scene_identity_modified": False,
                    "program_revision_id": latest["revision_id"],
                })
        self._report_synced = True

    def finalize(self):
        self._sync_trial_report()
        return super().finalize()


def make_research_sorting_executor(callback, request, backend, spec, task, output):
    executor = ResearchSortingCaPExecutor(callback, request, backend, spec, task, output)
    return executor, executor.metadata
