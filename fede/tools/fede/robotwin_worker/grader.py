"""Frozen grader adapter; task code is only loaded in the worker."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap

from fede_runtime.contracts import Verdict, VerdictRecord


class FrozenGrader:
    def __init__(self, task=None, version="rtg-1", *, sustain_checks: int = 1):
        self.task = task
        self.version = version
        self.latched = False
        self.first_success_tick = None
        self.sustain_checks = max(1, int(sustain_checks))
        self.success_checks = 0
        self._last_tick = None
        self.physics_invalid = False
        self.tick_offset = 0

    def inherit_prefix(self, prefix, checkpoint_tick):
        """Continue only a worker-owned grader from the verified physical prefix."""
        if prefix.task is not self.task or (prefix.version, prefix.sustain_checks) != (
            self.version,
            self.sustain_checks,
        ):
            raise ValueError("prefix grader task or protocol does not match continuation")
        checkpoint_tick = int(checkpoint_tick)
        if checkpoint_tick < 0 or prefix._last_tick not in {None, checkpoint_tick}:
            raise ValueError("prefix grader tick does not match the physical checkpoint")
        self.first_success_tick = prefix.first_success_tick
        self.success_checks = prefix.success_checks
        self._last_tick = prefix._last_tick
        self.physics_invalid = prefix.physics_invalid
        self.tick_offset = checkpoint_tick

    def protocol_provenance(self):
        from fede_runtime import native_gate

        config = {
            "grader_version": self.version,
            "sustain_checks": self.sustain_checks,
            "wrapper_sha256": "sha256:"
            + hashlib.sha256(inspect.getsource(type(self)).encode()).hexdigest(),
            "native_action_gate_sha256": "sha256:"
            + hashlib.sha256(inspect.getsource(native_gate).encode()).hexdigest(),
        }
        return {
            **config,
            "protocol_sha256": "sha256:"
            + hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        }

    def source_hash(self):
        try:
            src = (
                textwrap.dedent(inspect.getsource(self.task.check_success))
                if self.task is not None and hasattr(self.task, "check_success")
                else ""
            )
        except (OSError, TypeError):
            src = ""
        legacy = (
            "sha256:"
            + hashlib.sha256((ast.dump(ast.parse(src)) + self.version).encode()).hexdigest()
        )
        if self.sustain_checks == 1:
            return legacy
        # New strict campaigns freeze the called task helpers and wrapper
        # configuration as well as the top-level predicate. Legacy one-check
        # receipts retain their original task-predicate hash for comparison.
        sources, pending = {}, ["check_success", "planned_joints_legal"]
        while pending:
            name = pending.pop()
            if name in sources:
                continue
            method = getattr(self.task, name, None)
            try:
                source = textwrap.dedent(inspect.getsource(method))
                tree = ast.parse(source)
            except (OSError, TypeError, SyntaxError):
                continue
            sources[name] = ast.dump(tree)
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in {"self", "cls"}
                    and node.func.attr not in sources
                ):
                    pending.append(node.func.attr)
        frozen = {"task_methods": sources, "protocol": self.protocol_provenance()}
        return "sha256:" + hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()

    def check(self, tick=0):
        tick = int(tick) + self.tick_offset
        try:
            ok = (
                (bool(self.task.check_success()) and bool(getattr(self.task, "plan_success", True)))
                if self.task is not None
                else False
            )
        except Exception:  # noqa: BLE001
            ok = False
        if ok and self.first_success_tick is None:
            self.first_success_tick = tick
        # Repeated checks at one terminal tick cannot satisfy a sustained
        # physical-time window. Preserve legacy one-check grading otherwise.
        if tick != self._last_tick:
            if ok:
                self.success_checks += 1
            else:
                self.success_checks = 0
            self._last_tick = tick
        return ok

    def verdict(self, *, strict=None):
        native = self.first_success_tick is not None
        strict = (
            (native and self.success_checks >= self.sustain_checks)
            if strict is None
            else bool(strict and native)
        )
        if self.sustain_checks > 1:
            check = getattr(self.task, "planned_joints_legal", None)
            try:
                legality = check() if check is not None else True
                legal = bool(legality[0] if isinstance(legality, tuple) else legality)
                strict = strict and legal and not self.physics_invalid
            except Exception:  # noqa: BLE001
                strict = False
        return VerdictRecord(
            rt_native=Verdict.SUCCESS if native else Verdict.FAIL,
            hb_strict=Verdict.SUCCESS if strict else Verdict.FAIL,
            first_success_tick=self.first_success_tick,
            grader_version=self.version,
            grader_sha256=self.source_hash(),
        )
