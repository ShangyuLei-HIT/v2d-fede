"""Trace-first robot execution engine primitives for ASPIRE-style debugging.

The native task owner remains authoritative for physics, actions and predicates.
This module only wraps an already-authorized primitive callback and records an
immutable, actor-facing trace for that call.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from .schema import sha256
from .timing import timing_measure


def _json_safe(value: Any, *, path: str = "value") -> Any:
    """Copy common sensor/trace values into finite JSON without stringifying handles."""
    if isinstance(value, Enum):
        return _json_safe(value.value, path=path)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite trace value at {path}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        if any(not isinstance(key, (str, int, float, bool)) for key in value):
            raise TypeError(f"trace mapping key is not JSON-safe at {path}")
        return {str(key): _json_safe(item, path=f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    if hasattr(value, "to_dict"):
        return _json_safe(value.to_dict(), path=path)
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist(), path=path)
    raise TypeError(f"unsupported trace value at {path}: {type(value).__name__}")


def _write_once(path: Path, value: Mapping[str, Any]) -> None:
    """Publish one trace without allowing a later callback to rewrite it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with timing_measure("trace.primitive_json_serialize", category="trace_io") as span:
        data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        span["metrics"]["serialized_bytes"] = len(data)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"immutable execution trace differs: {path}")
        return
    temporary = path.with_name("." + path.name + ".part")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"concurrent execution trace differs: {path}")
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PrimitiveTrace:
    """One primitive invocation and its multimodal evidence references."""

    trace_id: str
    primitive: str
    stage: str = "program"
    call_index: int = 0
    tick_start: int | None = None
    tick_end: int | None = None
    status: str = "ok"
    inputs: Mapping[str, Any] = field(default_factory=dict)
    outputs: Mapping[str, Any] = field(default_factory=dict)
    observation_before: Mapping[str, Any] = field(default_factory=dict)
    observation_after: Mapping[str, Any] = field(default_factory=dict)
    visual_evidence: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    error: str | None = None
    failure_signature: str | None = None

    def as_dict(self) -> dict[str, Any]:
        row = {
            "schema": "fede.eal.primitive_trace.v1",
            "trace_id": self.trace_id,
            "primitive": self.primitive,
            "stage": self.stage,
            "call_index": self.call_index,
            "tick_start": self.tick_start,
            "tick_end": self.tick_end,
            "status": self.status,
            "inputs": _json_safe(self.inputs, path="inputs"),
            "outputs": _json_safe(self.outputs, path="outputs"),
            "observation_before": _json_safe(self.observation_before, path="observation_before"),
            "observation_after": _json_safe(self.observation_after, path="observation_after"),
            "visual_evidence": _json_safe(self.visual_evidence, path="visual_evidence"),
            "diagnostics": _json_safe(self.diagnostics, path="diagnostics"),
            "error_type": self.error_type,
            "error": self.error,
            "failure_signature": self.failure_signature,
        }
        row["trace_sha256"] = sha256({key: value for key, value in row.items() if key != "trace_sha256"})
        return row

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PrimitiveTrace":
        if value.get("schema") != "fede.eal.primitive_trace.v1":
            raise ValueError("unexpected primitive trace schema")
        expected = value.get("trace_sha256")
        body = {key: value[key] for key in value if key != "trace_sha256"}
        if expected != sha256(body):
            raise ValueError("primitive trace hash mismatch")
        body.pop("schema", None)
        return cls(**body)


class RobotExecutionEngine:
    """Closed-loop trace recorder around an existing native primitive callback.

    ``execute`` receives ``(primitive, inputs)`` and must return the native
    callback result. The engine never synthesizes an action, task verdict or
    pose; it only captures evidence before and after the call.
    """

    def __init__(self, execute: Callable[[str, Mapping[str, Any]], Any], *,
                 observe: Callable[[], Mapping[str, Any]] | None = None,
                 output_dir: str | os.PathLike[str] | None = None,
                 trace_id_prefix: str = "primitive") -> None:
        if not callable(execute):
            raise TypeError("execution engine requires a primitive callback")
        self.execute = execute
        self.observe = observe
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.trace_id_prefix = trace_id_prefix
        self._traces: list[PrimitiveTrace] = []

    @property
    def traces(self) -> tuple[PrimitiveTrace, ...]:
        return tuple(self._traces)

    def _observation(self) -> Mapping[str, Any]:
        if self.observe is None:
            return {}
        with timing_measure("trace.primitive_observe", category="observation"):
            value = self.observe()
        if not isinstance(value, Mapping):
            raise TypeError("execution engine observation must be a mapping")
        return copy.deepcopy(_json_safe(value, path="observation"))

    def _publish(self, trace: PrimitiveTrace) -> None:
        with timing_measure("trace.primitive_validation", category="trace_io"):
            serialized = trace.as_dict()  # validate JSON-safe evidence before retention
        self._traces.append(trace)
        if self.output_dir is not None:
            with timing_measure("trace.primitive_publish", category="trace_io"):
                _write_once(self.output_dir / "traces" / f"{trace.call_index:06d}_{trace.trace_id}.json", serialized)

    def record(self, primitive: str, *, inputs: Mapping[str, Any] | None = None,
               outputs: Mapping[str, Any] | None = None, status: str = "ok",
               stage: str = "program", tick_start: int | None = None,
               tick_end: int | None = None, observation_before: Mapping[str, Any] | None = None,
               observation_after: Mapping[str, Any] | None = None,
               visual_evidence: Mapping[str, Any] | None = None,
               diagnostics: Mapping[str, Any] | None = None,
               error: BaseException | str | None = None,
               failure_signature: str | None = None) -> PrimitiveTrace:
        """Record an already-executed primitive without touching native state."""
        if not isinstance(primitive, str) or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,160}", primitive):
            raise ValueError("primitive must be a bounded identifier")
        if status not in {"ok", "error", "skipped", "aborted"}:
            raise ValueError("invalid primitive trace status")
        if error is not None and isinstance(error, BaseException):
            error_type, error_text = type(error).__name__, str(error)
        elif error is None:
            error_type, error_text = None, None
        else:
            error_type, error_text = "ExecutionError", str(error)
        if error_text is not None:
            from .primitive_summary import bounded_diagnostic_text
            error_text = bounded_diagnostic_text(error_text)
        trace = PrimitiveTrace(
            trace_id=f"{self.trace_id_prefix}-{len(self._traces):06d}",
            primitive=primitive,
            stage=stage,
            call_index=len(self._traces),
            tick_start=tick_start,
            tick_end=tick_end,
            status=status,
            inputs=copy.deepcopy(dict(inputs or {})),
            outputs=copy.deepcopy(dict(outputs or {})),
            observation_before=copy.deepcopy(dict(observation_before or {})),
            observation_after=copy.deepcopy(dict(observation_after or {})),
            visual_evidence=copy.deepcopy(dict(visual_evidence or {})),
            diagnostics=copy.deepcopy(dict(diagnostics or {})),
            error_type=error_type,
            error=error_text,
            failure_signature=failure_signature,
        )
        self._publish(trace)
        return trace

    def call(self, primitive: str, inputs: Mapping[str, Any] | None = None, *,
             stage: str = "program", tick_start: int | None = None,
             visual_evidence: Mapping[str, Any] | None = None,
             diagnostics: Mapping[str, Any] | None = None,
             failure_signature: str | None = None) -> Any:
        """Capture before/after state around one primitive and execute it."""
        before = self._observation()
        inputs = dict(inputs or {})
        try:
            with timing_measure("trace.primitive_execute", category="action",
                    includes_native_action_wait=True):
                result = self.execute(primitive, copy.deepcopy(inputs))
        except Exception as exc:
            after = self._observation()
            self.record(primitive, inputs=inputs, outputs={}, status="error", stage=stage,
                        tick_start=tick_start, tick_end=tick_start,
                        observation_before=before, observation_after=after,
                        visual_evidence=visual_evidence, diagnostics=diagnostics,
                        error=exc, failure_signature=failure_signature or type(exc).__name__)
            raise
        after = self._observation()
        output = result if isinstance(result, Mapping) else {"result": result}
        self.record(primitive, inputs=inputs, outputs=output, status="ok", stage=stage,
                    tick_start=tick_start, tick_end=tick_start,
                    observation_before=before, observation_after=after,
                    visual_evidence=visual_evidence, diagnostics=diagnostics,
                    failure_signature=failure_signature)
        return result

    def prompt_view(self, *, failure_signature: str | None = None, limit: int = 8) -> dict[str, Any]:
        """Return focused trace metadata; visual files remain references, not copied pixels."""
        if type(limit) is not int or limit < 1:
            raise ValueError("trace prompt limit must be positive")
        traces = list(self._traces)
        if failure_signature:
            matched = [trace for trace in traces if trace.failure_signature == failure_signature]
            traces = matched or traces
        selected = traces[-limit:]
        return {
            "schema": "fede.eal.primitive_trace_prompt.v1",
            "selected_trace_ids": [trace.trace_id for trace in selected],
            "traces": [trace.as_dict() for trace in selected],
            "full_trace_count": len(self._traces),
            "visual_policy": "references_only; actor must request selected evidence explicitly",
        }

