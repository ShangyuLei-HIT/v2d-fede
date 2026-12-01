"""Frozen comparison limits shared by generators, facades and native controls.

Legacy interactive runs retain their small defaults. A comparison run must carry
its complete, hash-bound budget into both the episode and the attempt. This
module has no simulator imports, so admission can validate it before startup.
"""
from __future__ import annotations

import copy
import math
import os
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar

from .schema import sha256
from .native_task_context import public_task_block, validate_task_bound_request, task_bound_request
from .provider_wait_clock import (ProviderWaitClock, validate_provider_wait_policy,
                                  read_provider_wait_clock)

INTEGER_FIELDS = ("input_tokens", "output_tokens", "provider_calls", "high_level_decisions",
                  "native_commands", "physics_ticks", "facade_ticks", "facade_plan_calls",
                  "max_output_tokens_per_call", "max_input_tokens_per_call")
TIME_FIELDS = ("sim_seconds", "physics_hz", "policy_wall_seconds", "setup_wall_seconds",
               "finalize_wall_seconds", "provider_timeout_seconds", "block_timeout_seconds",
               "attempt_timeout_seconds", "process_wall_seconds", "watchdog_grace_seconds")
ACTIVE_NATIVE_BUDGET_GUARD = ContextVar("fede_native_budget_guard", default=None)
_PROVIDER_DEPTH = ContextVar("fede_native_provider_depth", default=0)


def observes_provider_output_limit(contract):
    """An explicit Codex contract acknowledges accounting without a hard cap."""
    return (isinstance(contract, Mapping) and contract.get("provider_kind") == "codex_cli"
            and contract.get("output_limit_enforcement") == "observed_after_response"
            and "output_limit_parameter" in contract and contract["output_limit_parameter"] is None)


@contextmanager
def activate_native_budget_guard(guard):
    token = ACTIVE_NATIVE_BUDGET_GUARD.set(guard)
    try:
        yield guard
    finally:
        ACTIVE_NATIVE_BUDGET_GUARD.reset(token)


def account_provider_call(generate, provider, request):
    """Used by Provider subclasses; outer cache/wrapper owns one logical call."""
    guard = ACTIVE_NATIVE_BUDGET_GUARD.get()
    if guard is None:
        return generate(provider, request)
    contract = getattr(guard, "provider_contract", None)
    if contract is not None and request.model != contract["model_id"]:
        from ..providers.base import ProviderError
        raise ProviderError("native request model differs from frozen integration model")
    checked, backend = set(), provider
    from ..providers.reliable import ReliableProvider
    while getattr(backend, "provider", None) is not None and id(backend) not in checked:
        if isinstance(backend, ReliableProvider):
            from ..providers.base import ProviderError
            raise ProviderError("frozen native retries require ReliableProvider outside accounted cache/provider wrappers")
        checked.add(id(backend))
        backend = backend.provider
    output_limit_enforced = getattr(backend, "native_output_limit_enforced", False) is True
    observed = observes_provider_output_limit(contract)
    if not output_limit_enforced and not observed:
        from ..providers.base import ProviderError
        raise ProviderError("frozen comparison requires an actual provider output cap; "
                            + type(backend).__name__ + " cannot acknowledge max_output_tokens")
    if observed and output_limit_enforced:
        from ..providers.base import ProviderError
        raise ProviderError("observed output contract differs from provider output capability")
    if contract is not None and (contract["provider_kind"] != getattr(backend, "native_provider_kind", "external_native")
            or contract["output_limit_parameter"] != getattr(backend, "native_output_limit_parameter", None)):
        from ..providers.base import ProviderError
        raise ProviderError("native transport/output parameter differs from frozen provider contract")
    task_context = copy.deepcopy(getattr(guard, "task_context", None))
    if task_context is not None:
        from ..providers.base import ProviderError
        try:
            validate_task_bound_request(request, task_context)
        except (ValueError, TypeError) as exc:
            raise ProviderError(str(exc)) from exc
        if not os.environ.get("FEDE_EAL_PROVIDER_TRACE_DIR"):
            raise ProviderError("task-bound native requests require durable provider_usage evidence")
    if not _PROVIDER_DEPTH.get():
        guard.before_provider(input_bound=guard.budget["max_input_tokens_per_call"],
                              output_bound=request.max_output_tokens)
    original_timeout = getattr(provider, "timeout_s", None)
    if original_timeout is not None:
        provider.timeout_s = guard.provider_timeout()
    if _PROVIDER_DEPTH.get():
        try:
            return generate(provider, request)
        finally:
            if original_timeout is not None:
                provider.timeout_s = original_timeout
    token = _PROVIDER_DEPTH.set(1)
    trace_directory = os.environ.get("FEDE_EAL_PROVIDER_TRACE_DIR")
    trace_index = guard.used["provider_calls"]
    try:
        if trace_directory:
            from pathlib import Path

            from .scenes.generator import write_new_json
            trace_root = Path(trace_directory)
            trace_root.mkdir(parents=True, exist_ok=True)
            write_new_json(trace_root / f"{trace_index:06d}_request.json", request.as_dict())
            if task_context is not None:
                write_new_json(trace_root / f"{trace_index:06d}_context.json", {
                    "task_context": task_context, "observation": copy.deepcopy(guard.task_observation_summary)})
        with guard.provider_wait(request_id=request.cache_key()):
            response = generate(provider, request)
        from ..providers.base import exact_usage
        if exact_usage(response):
            from .scenes.contracts import file_sha256
            guard.after_provider(response.usage, request_hash=request.cache_key(), response_hash=sha256(response.as_dict()),
                                 output_limit_enforced=output_limit_enforced,
                                 **({"task_context": task_context,
                                    "request_ref": f"provider_usage/{trace_index:06d}_request.json",
                                    "request_sha256": file_sha256(trace_root / f"{trace_index:06d}_request.json"),
                                    "context_ref": f"provider_usage/{trace_index:06d}_context.json",
                                    "context_sha256": file_sha256(trace_root / f"{trace_index:06d}_context.json")}
                                    if task_context is not None else {}))
        else:
            guard.abandon_provider("provider omitted exact usage")
        if trace_directory:
            write_new_json(trace_root / f"{trace_index:06d}_response.json", response.as_dict())
        return response
    except BaseException as exc:
        guard.abandon_provider("provider request failed; usage unknown")
        if trace_directory and not (isinstance(exc, OSError) and exc.errno == 122):
            write_new_json(trace_root / f"{trace_index:06d}_failure.json",
                {"error_type": type(exc).__name__, "reason": str(exc), "usage_is_exact": False,
                 "request_hash": request.cache_key(), "reserved_usage_retained": True})
        raise
    finally:
        _PROVIDER_DEPTH.reset(token)
        if original_timeout is not None:
            provider.timeout_s = original_timeout


def begin_policy_phase(request, output):
    """Measure initialized-worker setup independently before the first policy."""
    from pathlib import Path

    from .scenes.generator import write_new_json
    budget = freeze_budget(request)
    if budget is None:
        return
    started = os.environ.get("FEDE_EAL_WORKER_STARTED_MONOTONIC")
    if started is None:
        raise ValueError("frozen native run lacks measured worker setup clock")
    elapsed = time.monotonic() - float(started)
    if elapsed >= budget["setup_wall_seconds"]:
        raise NativeBudgetExceeded("frozen setup wall budget exhausted before policy")
    write_new_json(Path(output) / "budget_policy_start.json", {"setup_wall_seconds": elapsed,
        "budget_hash": sha256(budget), "policy_started_monotonic": time.monotonic(),
        **({"provider_wait_policy": budget["provider_wait_policy"],
            "wall_accounting": "raw wall minus measured provider service wait intervals"}
           if budget.get("provider_wait_policy") else {})})


def finish_policy_phase(output):
    """Mark the physical-policy boundary before potentially long media sealing."""
    import json
    from pathlib import Path

    from .scenes.generator import write_new_json
    output = Path(output)
    start, end = output / "budget_policy_start.json", output / "budget_policy_end.json"
    if not start.is_file() or end.exists():
        return
    value = json.loads(start.read_text())
    now = time.monotonic()
    fields = {"budget_hash": value["budget_hash"], "finalize_started_monotonic": now}
    if value.get("provider_wait_policy"):
        wait = read_provider_wait_clock(output, value["budget_hash"], now=now,
                                        beginning=value["policy_started_monotonic"], ending=now)
        raw = now - value["policy_started_monotonic"]
        fields.update(raw_policy_wall_seconds=raw, provider_wait_seconds=wait["provider_wait_seconds"],
            policy_wall_seconds=max(0., raw - wait["provider_wait_seconds"]),
            provider_wait_clock_status=wait["status"], provider_wait_policy=value["provider_wait_policy"])
    write_new_json(end, fields)


def seed_agent_runtime(request):
    """Seed the policy after cold world construction; never resample the scene."""
    context = request.get("episode_context") or {}
    if "agent_seed" not in context:
        return
    import random
    import sys

    import numpy as np
    seed = context["agent_seed"]
    random.seed(seed)
    np.random.seed(seed % (2**32))
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)
    os.environ["FEDE_EAL_AGENT_SEED"] = str(seed)
    if "execution_seed" in context:
        os.environ["FEDE_EAL_EXECUTION_SEED"] = str(context["execution_seed"])


class NativeBudgetExceeded(RuntimeError):
    """The next complete native command/request cannot fit its frozen budget."""


def is_budget_termination(error):
    """Recognize typed host stops, never a policy's free-text failure message."""
    name = error.split(":", 1)[0] if isinstance(error, str) else type(error).__name__
    return name in {"NativeBudgetExceeded", "ScriptBudgetExceeded"}


def physical_outcome_for_manifest(result):
    """Administrative truncation has no member of the four physical outcomes."""
    if result.get("truncated") is True or is_budget_termination(result.get("error")):
        return None
    return result.get("outcome")


def validate_journal_policy(value):
    """Freeze optional I/O durability without changing native control/physics."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("journal_policy must be an explicit mapping")
    result = copy.deepcopy(dict(value))
    if result == {"mode": "per_record_fsync"}:
        return result
    fields = {"mode", "durable_interval_s", "max_pending_records", "max_pending_bytes"}
    if set(result) != fields or result.get("mode") != "periodic_fsync":
        raise ValueError("journal_policy requires complete periodic_fsync bounds")
    interval = result["durable_interval_s"]
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("journal_policy durable_interval_s must be positive and finite")
    for key in ("max_pending_records", "max_pending_bytes"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError("journal_policy requires positive integer " + key)
    return result


def native_journal_options(request):
    policy = validate_journal_policy(request.get("journal_policy"))
    result = {key: value for key, value in policy.items() if key != "mode"} if policy and policy["mode"] == "periodic_fsync" else {}
    codec = request.get("sorting_journal_codec", "jsonl")
    if codec not in {"jsonl", "compact_delta_v1", "zstd_rows_v1"}:
        raise ValueError("unsupported sorting native journal codec")
    if codec != "jsonl":
        result["codec"] = codec
    return result


def validate_budget(budget):
    if not isinstance(budget, Mapping):
        raise ValueError("effective_budget must be a complete mapping")
    result = copy.deepcopy(dict(budget))
    if "provider_wait_policy" in result:
        result["provider_wait_policy"] = validate_provider_wait_policy(result["provider_wait_policy"])
    for field in INTEGER_FIELDS:
        value = result.get(field)
        if type(value) is not int or value < 1:
            raise ValueError("effective_budget requires positive integer " + field)
    for field in TIME_FIELDS:
        value = result.get(field)
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError("effective_budget requires positive finite " + field)
    if not math.isclose(result["physics_ticks"], result["sim_seconds"] * result["physics_hz"]):
        raise ValueError("physics_ticks differs from frozen simulation clock")
    if result["max_input_tokens_per_call"] > result["input_tokens"] or result["max_output_tokens_per_call"] > result["output_tokens"]:
        raise ValueError("one provider call cannot fit frozen token budgets")
    if result["block_timeout_seconds"] > result["policy_wall_seconds"] or result["attempt_timeout_seconds"] > result["policy_wall_seconds"]:
        raise ValueError("facade timeout exceeds policy phase")
    minimum = sum(result[key] for key in ("setup_wall_seconds", "policy_wall_seconds", "finalize_wall_seconds", "watchdog_grace_seconds"))
    if result["process_wall_seconds"] < minimum:
        raise ValueError("process watchdog cannot contain setup, policy and finalization")
    return result


def freeze_budget(request, episode_spec=None):
    """Resolve the frozen budget; reject changed hashes and lower inner limits."""
    episode_spec = episode_spec or {}
    requested, initialized = request.get("effective_budget"), episode_spec.get("effective_budget")
    if requested is None and initialized is None:
        if request.get("budget_hash") is not None or episode_spec.get("budget_hash") is not None:
            raise ValueError("budget_hash requires effective_budget")
        return None
    budget = validate_budget(initialized if initialized is not None else requested)
    digest = sha256(budget)
    for scope in (episode_spec, request):
        if scope.get("effective_budget") is not None and scope["effective_budget"] != budget:
            raise ValueError("attempt cannot override frozen episode budget")
        if scope.get("budget_hash") not in (None, digest):
            raise ValueError("effective budget hash mismatch")
    if "max_actions" in request and request["max_actions"] is not None:
        if type(request["max_actions"]) is not int or request["max_actions"] != budget["native_commands"]:
            raise ValueError("max_actions differs from frozen native command budget")
    return budget


def native_action_limit(request, episode_spec=None, *, legacy_default=4000):
    budget = freeze_budget(request, episode_spec)
    if budget is not None:
        return budget["native_commands"]
    limit = request.get("max_actions", legacy_default)
    if type(limit) is not int or not 1 <= limit <= 40000:
        raise ValueError("max_actions must be between 1 and 40000 without a frozen budget")
    return limit


def facade_limits(budget):
    budget = validate_budget(budget)
    return {"block_timeout_s": budget["block_timeout_seconds"],
            "attempt_timeout_s": budget["attempt_timeout_seconds"],
            "max_ticks": budget["facade_ticks"], "max_plan_calls": budget["facade_plan_calls"]}


def validate_executor_limits(budget, observed, *, native_commands=None, layer="executor"):
    """Require every inner executor to acknowledge the frozen native budget.

    The historical CaP/worker defaults (30 s, 500 ticks, and 4k/40k
    actions) are deliberately not treated as harmless fallbacks.  A run that
    supplies an effective budget must pass the exact derived limits through
    each executor layer, otherwise a long episode can be stopped by an inner
    watchdog before the outer accounting sees the stop.

    ``observed`` is intentionally a mapping rather than an executor type so
    this check can be used at SDK, facade, and subprocess boundaries without
    importing simulator code.  The optional ``native_commands`` value is the
    command ceiling used by a native adapter (``max_actions`` in legacy
    entrypoints).
    """
    expected = facade_limits(budget)
    if not isinstance(observed, Mapping):
        raise ValueError(f"{layer} did not report effective executor limits")
    missing = [key for key in expected if key not in observed]
    if missing:
        raise ValueError(f"{layer} omitted effective limits: {', '.join(missing)}")
    mismatches = {
        key: {"expected": expected[key], "observed": observed[key]}
        for key in expected
        if observed[key] != expected[key]
    }
    if native_commands is not None:
        if type(native_commands) is not int or native_commands != budget["native_commands"]:
            mismatches["native_commands"] = {"expected": budget["native_commands"],
                                               "observed": native_commands}
    if mismatches:
        raise ValueError(f"{layer} limits differ from frozen native budget: {mismatches}")
    return {**copy.deepcopy(expected), "native_commands": budget["native_commands"],
            "budget_hash": sha256(validate_budget(budget))}


def request_budget_fields(request, episode_spec=None):
    budget = freeze_budget(request, episode_spec)
    return {} if budget is None else {"effective_budget": budget, "budget_hash": sha256(budget),
                                      "max_actions": budget["native_commands"]}


class NativeBudgetGuard:
    """Reserve before physical work; record actual ticks after it completes.

    A failed/unknown command retains its tick reservation. Setup physics is
    deliberately outside this guard. Instantiate at the first policy operation,
    including generation, and retain one instance through the continuous job.
    """
    def __init__(self, budget, *, clock=time.monotonic, deadline=None):
        self.budget = validate_budget(budget)
        self.clock, self.started = clock, clock()
        self.elapsed_before_resume = 0.
        self.provider_wait_before_resume = 0.
        self.provider_wait_clock = (ProviderWaitClock(budget_hash=sha256(self.budget),
            policy_started_monotonic=self.started, clock=clock)
            if self.budget.get("provider_wait_policy") else None)
        # The parent may be a candidate, root, session or campaign deadline.
        # It retains finalization reserve while the policy keeps its own cap.
        self.deadline = deadline
        self.used = dict.fromkeys(("native_commands", "physics_ticks", "input_tokens", "output_tokens",
                                  "provider_calls", "high_level_decisions"), 0)
        self.pending_ticks = 0
        self.provider_reserved = None
        self.provider_uncertain = []
        self.provider_events = []
        self.provider_dispatch_events = []
        self.provider_overrun_events = []
        self.stops = []

    def _check(self, kind, amount):
        if type(amount) is not int or amount < 0:
            raise ValueError("budget work amount must be a nonnegative integer")
        reserved = self.pending_ticks if kind == "physics_ticks" else (
            sum(row[kind] for row in self.provider_uncertain) if kind in {"input_tokens", "output_tokens"} else 0)
        if self.used[kind] + reserved + amount > self.budget[kind]:
            self.stops.append({"kind": kind, "requested": amount, "used": self.used[kind], "reserved": reserved})
            raise NativeBudgetExceeded("frozen " + kind + " budget exhausted before work")

    def check_wall(self):
        if self.remaining_wall() <= 0:
            self.stops.append({"kind": "policy_wall_seconds"})
            raise NativeBudgetExceeded("frozen policy wall budget exhausted")

    def remaining_wall(self):
        own = self.budget["policy_wall_seconds"] - self.execution_elapsed()
        parent = self.deadline.remaining() if self.deadline else None
        parent_clock = getattr(self.deadline, "clock", None)
        parent_already_adjusted = (getattr(parent_clock, "__self__", None) is self
                                  and getattr(parent_clock, "__func__", None) is NativeBudgetGuard.execution_clock)
        if self.deadline and self.provider_wait_clock is not None and not parent_already_adjusted:
            # Deadline.remaining clamps at zero; reconstruct before clamping
            # so a long wait cannot hide the amount by which raw wall exceeded it.
            if all(hasattr(self.deadline, key) for key in ("limit_s", "reserve_s", "started_monotonic", "clock")):
                raw = self.deadline.clock() - self.deadline.started_monotonic
                wait = self.provider_wait_clock.elapsed(beginning=self.deadline.started_monotonic)
                parent = self.deadline.limit_s - self.deadline.reserve_s - raw + wait
        return max(0., min(own, parent) if parent is not None else own)

    def execution_elapsed(self):
        wait = self.provider_wait_clock.elapsed() if self.provider_wait_clock is not None else 0.
        return self.elapsed_before_resume + max(0., self.clock() - self.started - wait)

    def execution_clock(self):
        """Host-only monotonic execution clock for opt-in inner deadlines."""
        wait = self.provider_wait_clock.elapsed() if self.provider_wait_clock is not None else 0.
        return self.clock() - wait

    def provider_timeout(self):
        # Independent request liveness still has a finite limit. Service wait
        # does not spend the policy's remaining physical execution allowance.
        timeout = self.budget["provider_timeout_seconds"]
        return timeout if self.provider_wait_clock is not None else min(timeout, self.remaining_wall())

    @contextmanager
    def provider_wait(self, *, request_id=None, kind="provider_call"):
        if self.provider_wait_clock is None:
            yield
            return
        trace = os.environ.get("FEDE_EAL_PROVIDER_TRACE_DIR")
        if trace:
            from pathlib import Path
            self.provider_wait_clock.bind_output(Path(trace).parent)
        with self.provider_wait_clock.wait(kind=kind, request_id=request_id):
            yield

    @classmethod
    def from_report(cls, budget, report, *, clock=time.monotonic, deadline=None,
                    wall_clock=time.time, boot=None):
        """Resume accounting conservatively; unknown work keeps its reservation."""
        guard = cls(budget, clock=clock, deadline=deadline)
        if report.get("budget_hash") != sha256(guard.budget):
            raise ValueError("cannot resume native accounting with a different frozen budget")
        for name in ("provider_contract", "agent_revision_sha256", "agent_profile"):
            if report.get(name) is not None:
                setattr(guard, name, copy.deepcopy(report[name]))
        observed = observes_provider_output_limit(getattr(guard, "provider_contract", None))
        guard.provider_events = copy.deepcopy(report.get("provider_usage_events", []))
        for kind in guard.used:
            amount = report.get("used", {}).get(kind)
            if type(amount) is not int or amount < 0:
                raise ValueError("invalid persisted native budget counter: " + kind)
            if amount > guard.budget[kind]:
                events = guard.provider_events
                if (not observed or kind not in {"input_tokens", "output_tokens"}
                        or any(event.get("output_limit_enforcement") != "observed_after_response"
                               or event.get("output_limit_enforced") is not False
                               or type(event.get("usage", {}).get(kind)) is not int
                               or event["usage"][kind] < 0 for event in events)
                        or sum(event["usage"][kind] for event in events) != amount):
                    raise ValueError("invalid persisted native budget counter: " + kind)
            guard.used[kind] = amount
        guard.pending_ticks = report.get("unsettled_physics_ticks", 0)
        if type(guard.pending_ticks) is not int or not 0 <= guard.pending_ticks <= guard.budget["physics_ticks"] - guard.used["physics_ticks"]:
            raise ValueError("invalid persisted physics reservation")
        reservations = report.get("unsettled_provider_reservation") or {}
        guard.provider_uncertain = copy.deepcopy(reservations.get("uncertain", []))
        # A request running when the host died has unknown execution status.
        if reservations.get("active"):
            guard.provider_uncertain.append({**reservations["active"],
                                             "reason": "host restarted with request in flight"})
        for row in guard.provider_uncertain:
            for kind in ("input_tokens", "output_tokens"):
                if type(row.get(kind)) is not int or row[kind] < 0:
                    raise ValueError("invalid persisted provider reservation")
        guard.provider_dispatch_events = copy.deepcopy(report.get("provider_dispatch_events", []))
        guard.provider_overrun_events = copy.deepcopy(report.get("provider_budget_overrun_events", []))
        guard.stops = copy.deepcopy(report.get("stops", []))
        anchor = report.get("wall_checkpoint")
        if anchor is None:
            raise ValueError("restart requires a persisted wall checkpoint; elapsed alone omits downtime")
        from ..deadlines import Deadline
        restored = Deadline.restore(anchor, clock=clock, wall_clock=wall_clock, boot=boot)
        guard.elapsed_before_resume = guard.budget["policy_wall_seconds"] - restored.remaining(include_reserve=True)
        if guard.provider_wait_clock is not None:
            wait = report.get("provider_wait_seconds", 0.)
            if type(wait) not in (float, int) or not math.isfinite(wait) or wait < 0:
                raise ValueError("invalid persisted provider wait duration")
            guard.provider_wait_before_resume = wait
        return guard

    def before_command(self, physics_ticks):
        self.check_wall()
        self._check("native_commands", 1)
        self._check("physics_ticks", physics_ticks)
        self.used["native_commands"] += 1
        self.pending_ticks += physics_ticks

    def after_command(self, actual_ticks, *, reserved_ticks=None):
        reserved_ticks = actual_ticks if reserved_ticks is None else reserved_ticks
        if (type(actual_ticks) is not int or type(reserved_ticks) is not int
                or not 0 <= actual_ticks <= reserved_ticks <= self.pending_ticks):
            raise ValueError("native ticks exceeded command reservation")
        self.pending_ticks -= reserved_ticks
        self.used["physics_ticks"] += actual_ticks

    def cancel_unapplied_command(self, reserved_ticks):
        if (type(reserved_ticks) is not int or reserved_ticks < 1 or reserved_ticks > self.pending_ticks
                or self.used["native_commands"] < 1):
            raise ValueError("cannot cancel an unknown or applied native command")
        self.pending_ticks -= reserved_ticks
        self.used["native_commands"] -= 1

    def decision(self):
        self.check_wall()
        self._check("high_level_decisions", 1)
        self.used["high_level_decisions"] += 1

    def before_provider(self, *, input_bound, output_bound):
        self.check_wall()
        if self.provider_reserved is not None:
            raise ValueError("provider request is already reserved")
        event = {"provider_call": self.used["provider_calls"] + 1,
                 "reserved_usage": {"input_tokens": input_bound, "output_tokens": output_bound},
                 "used_before": dict(self.used), "admitted": False}
        try:
            for kind, amount in (("provider_calls", 1), ("high_level_decisions", 1),
                                 ("input_tokens", input_bound), ("output_tokens", output_bound)):
                self._check(kind, amount)
            if input_bound > self.budget["max_input_tokens_per_call"] or output_bound > self.budget["max_output_tokens_per_call"]:
                raise NativeBudgetExceeded("provider request exceeds frozen per-call budget")
        except NativeBudgetExceeded as exc:
            event["reason"] = str(exc)
            self.provider_dispatch_events.append(event)
            raise
        self.used["provider_calls"] += 1
        self.used["high_level_decisions"] += 1
        self.provider_reserved = {"input_tokens": input_bound, "output_tokens": output_bound}
        event["admitted"] = True
        self.provider_dispatch_events.append(event)

    def after_provider(self, usage, *, request_hash=None, response_hash=None, output_limit_enforced=False,
                       task_context=None, request_ref=None, request_sha256=None, context_ref=None, context_sha256=None):
        if self.provider_reserved is None:
            raise ValueError("provider usage has no reservation")
        observed = observes_provider_output_limit(getattr(self, "provider_contract", None))
        if observed and output_limit_enforced is not False:
            raise ValueError("observed output accounting cannot claim an enforced output limit")
        for kind, bound in self.provider_reserved.items():
            amount = usage.get(kind)
            if type(amount) is not int or amount < 0 or not observed and amount > bound:
                raise ValueError("provider must report exact usage within frozen reservation: " + kind)
        overruns = []
        if observed:
            for kind, bound in self.provider_reserved.items():
                for scope, amount, limit in (("reservation", usage[kind], bound),
                        ("per_call", usage[kind], self.budget["max_" + kind + "_per_call"]),
                        ("episode", self.used[kind] + usage[kind], self.budget[kind])):
                    if amount > limit:
                        overruns.append({"kind": kind, "scope": scope, "observed": amount, "limit": limit})
        for kind in self.provider_reserved:
            self.used[kind] += usage[kind]
        self.provider_events.append({"usage": dict(usage), "request_hash": request_hash,
                                     "response_hash": response_hash, "output_limit_enforced": output_limit_enforced,
                                     "output_limit_enforcement": "observed_after_response" if observed else "provider_enforced",
                                     "reserved_usage": dict(self.provider_reserved), "overruns": copy.deepcopy(overruns),
                                     **({"task_context": copy.deepcopy(task_context), "request_ref": request_ref,
                                         "request_sha256": request_sha256, "context_ref": context_ref,
                                         "context_sha256": context_sha256} if task_context is not None else {})})
        if overruns:
            self.provider_overrun_events.append({"provider_call": self.used["provider_calls"],
                "request_hash": request_hash, "response_hash": response_hash, "overruns": overruns})
        self.provider_reserved = None

    def abandon_provider(self, reason):
        if self.provider_reserved is not None:
            self.provider_uncertain.append({**self.provider_reserved, "reason": reason})
            self.provider_reserved = None

    def report(self):
        from ..deadlines import Deadline
        wall = Deadline("native_policy", self.budget["policy_wall_seconds"], clock=self.clock)
        elapsed = self.execution_elapsed()
        wall.started_monotonic = self.clock() - elapsed
        wall.started_wall -= elapsed
        wait = (self.provider_wait_before_resume + self.provider_wait_clock.elapsed()
                if self.provider_wait_clock is not None else 0.)
        return {"schema": "fede.eal.native_budget_enforcement.v1", "budget_hash": sha256(self.budget),
                "limits": copy.deepcopy(self.budget), "used": dict(self.used),
                "unsettled_physics_ticks": self.pending_ticks,
                "unsettled_provider_reservation": ({"active": copy.deepcopy(self.provider_reserved),
                    "uncertain": copy.deepcopy(self.provider_uncertain)}
                    if self.provider_reserved is not None or self.provider_uncertain else None),
                "provider_usage_events": copy.deepcopy(self.provider_events),
                "provider_dispatch_events": copy.deepcopy(self.provider_dispatch_events),
                "provider_budget_overrun_events": copy.deepcopy(self.provider_overrun_events),
                "provider_contract": copy.deepcopy(getattr(self, "provider_contract", None)),
                "agent_revision_sha256": getattr(self, "agent_revision_sha256", None),
                "agent_profile": getattr(self, "agent_profile", None),
                "policy_wall_seconds": elapsed,
                **({"raw_policy_wall_seconds": elapsed + wait, "provider_wait_seconds": wait,
                    "provider_wait_accounting": self.provider_wait_clock.snapshot(),
                    "provider_wait_policy": self.budget["provider_wait_policy"]}
                   if self.provider_wait_clock is not None else {}),
                "wall_checkpoint": wall.checkpoint(), "stops": copy.deepcopy(self.stops),
                "scope": "generation_and_continuous_native_policy; setup_and_finalization_excluded"}
