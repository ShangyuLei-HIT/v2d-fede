"""Low-overhead, append-only wall-clock instrumentation for native workflows.

Coarse spans emit begin/end events. ``measure`` emits only periodic aggregate
*deltas*, never a record per physics tick. Durations use one monotonic clock;
UTC is for correlation only. Exclusive time subtracts the union of direct-child
intervals, so overlapping async children are not subtracted twice. Across threads
or processes, totals are worker-seconds, not wall-clock makespan.

Metrics are caller-observed values. Numeric metrics are summed; ``None`` remains
unknown. In particular this module cannot infer network versus model latency.
"""
from __future__ import annotations

import atexit
import contextlib
import contextvars
import datetime as dt
import hashlib
import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

_STACK = contextvars.ContextVar("fede_timing_stack", default=())
_FRAME_LOCK = threading.RLock()
_DEFAULT_LOCK = threading.RLock()
_DEFAULT = None
_SCHEMA = "fede.timing.event.v1"


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _identity():
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        boot = None
    try:
        start = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        start = None
    pid = os.getpid()
    return {"pid": pid, "boot_id": boot, "process_start_ticks": start,
            "process_id": f"{boot or 'unknown-boot'}:{pid}:{start if start is not None else 'unknown-start'}"}


@dataclass(slots=True)
class _Frame:
    recorder: object
    span_id: str
    stage: str
    category: str | None
    attributes: dict
    start: int
    parent: object
    parent_span_id: str | None
    measure_path: tuple
    aggregate: bool
    handle: dict
    thread_id: int
    child_count: int = 0
    child_started: int = 0
    child_ns: int = 0
    finished: bool = False
    aggregate_key: object = None


class TimingRecorder:
    def __init__(self, output, context=None, *, flush_interval_seconds=5.0, durable=False):
        if not math.isfinite(flush_interval_seconds) or flush_interval_seconds <= 0:
            raise ValueError("flush_interval_seconds must be positive and finite")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.context = _json_copy(context or {})
        self.identity = _identity()
        self.pid = self.identity["pid"]
        self.recorder_id = uuid.uuid4().hex
        self.path = self.output / f"timing_{self.pid}_{self.identity['process_start_ticks']}_{self.recorder_id}.jsonl"
        self._fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self._lock = threading.RLock()
        self._sequence = self._span_sequence = 0
        self._active, self._aggregates = {}, {}
        self._closed, self._write_error = False, None
        self._flush_interval_ns = int(flush_interval_seconds * 1e9)
        self._next_flush = time.monotonic_ns() + self._flush_interval_ns
        self._durable = bool(durable)
        self._serialization_write_ns = 0
        # Read the process CPU clock only at recorder boundaries. This includes
        # its native worker threads, excludes child processes and adds no work
        # to the physics-tick measurement path.
        self._process_cpu_start_ns = time.process_time_ns()
        try:
            self._emit("recorder_start", clock="time.monotonic_ns", units="seconds",
                       process_cpu_clock="time.process_time_ns",
                       process_cpu_ns=self._process_cpu_start_ns,
                       aggregate_mode="periodic_delta", flush_interval_seconds=flush_interval_seconds,
                       network_service_breakdown="unobservable unless caller supplies measured phases")
        except BaseException:
            self._closed = True
            os.close(self._fd)
            raise
        atexit.register(self.close)

    def _emit(self, event_type, **fields):
        with self._lock:
            if self._write_error is not None:
                raise self._write_error
            if self._closed:
                raise RuntimeError("timing recorder is closed")
            before = time.monotonic_ns()
            utc_ns = time.time_ns()
            self._sequence += 1
            row = {"schema": _SCHEMA, "event_type": event_type, "recorder_id": self.recorder_id,
                   "sequence": self._sequence, **self.identity, "thread_id": threading.get_ident(),
                   "monotonic_ns": before, "utc_unix_ns": utc_ns,
                   "timestamp_utc": dt.datetime.fromtimestamp(utc_ns / 1e9, dt.timezone.utc).isoformat(),
                   "context": self.context, **fields}
            data = (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
            try:
                offset = 0
                while offset < len(data):
                    written = os.write(self._fd, data[offset:])
                    if written <= 0:
                        raise OSError("timing event write made no progress")
                    offset += written
                if self._durable:
                    os.fsync(self._fd)
            except OSError as exc:
                self._write_error = exc  # no retry, alternate path, or silent EDQUOT fallback
                raise
            finally:
                self._serialization_write_ns += time.monotonic_ns() - before

    def _start(self, stage, category, attributes, aggregate):
        if not isinstance(stage, str) or not stage:
            raise ValueError("timing stage must be a nonempty string")
        if category is not None and not isinstance(category, str):
            raise TypeError("timing category must be a string or None")
        if self._closed:
            raise RuntimeError("timing recorder is closed")
        if self.pid != os.getpid():
            raise RuntimeError("a forked child must configure its own timing recorder")
        started = time.monotonic_ns()
        stack = tuple(frame for frame in _STACK.get() if not frame.finished)
        parent = stack[-1] if stack else None
        coarse = next((frame for frame in reversed(stack) if not frame.aggregate), None)
        parent_id = coarse.span_id if coarse else self.context.get("parent_span_id")
        measure_path = tuple(frame.stage for frame in stack if frame.aggregate)
        with _FRAME_LOCK:
            self._span_sequence += 1
            span_id = f"{self.recorder_id}:{self._span_sequence}"
            handle = {"span_id": span_id, "metrics": {}}
            frame = _Frame(self, span_id, stage, category, attributes, started, parent,
                           parent_id, measure_path, aggregate, handle, threading.get_ident())
            if parent is not None and not parent.finished:
                if parent.child_count == 0:
                    parent.child_started = started
                parent.child_count += 1
            self._active[span_id] = frame
        if aggregate:
            # Constant primitive attributes take the allocation-light path.
            try:
                key = (stage, category, parent_id, measure_path, tuple(sorted(attributes.items())))
                hash(key)
            except TypeError:
                key = (stage, category, parent_id, measure_path,
                       json.dumps(attributes, sort_keys=True, ensure_ascii=False, allow_nan=False))
            frame.aggregate_key = key
        return frame, _STACK.set((*stack, frame))

    def _finish(self, frame, *, status, error_type=None, complete=True):
        ended = time.monotonic_ns()
        with _FRAME_LOCK:
            if frame.finished:
                return
            frame.finished = True
            self._active.pop(frame.span_id, None)
            child_ns = frame.child_ns
            if frame.child_count:
                child_ns += max(0, ended - frame.child_started)
            parent = frame.parent
            if parent is not None and not parent.finished:
                parent.child_count -= 1
                if parent.child_count == 0:
                    parent.child_ns += max(0, ended - parent.child_started)
        elapsed = max(0, ended - frame.start)
        child_ns = min(elapsed, child_ns)
        metrics = frame.handle.get("metrics", {})
        if not isinstance(metrics, dict):
            raise TypeError("timing metrics must be a mapping")
        if frame.aggregate:
            self._aggregate(frame, ended, elapsed, child_ns, metrics, status, complete)
            if ended >= self._next_flush:
                self.flush()
        else:
            self._emit("span_end", span_id=frame.span_id, parent_span_id=frame.parent_span_id,
                stage=frame.stage, category=frame.category, attributes=frame.attributes,
                measure_path=list(frame.measure_path), start_monotonic_ns=frame.start,
                end_monotonic_ns=ended, duration_ns=elapsed, inclusive_wall_seconds=elapsed / 1e9,
                exclusive_wall_seconds=(elapsed - child_ns) / 1e9, child_union_wall_seconds=child_ns / 1e9,
                status=status, complete=complete, duration_is_lower_bound=not complete,
                metrics=metrics, error_type=error_type, thread_id=frame.thread_id)

    def _aggregate(self, frame, ended, elapsed, child_ns, metrics, status, complete):
        with self._lock:
            row = self._aggregates.get(frame.aggregate_key)
            if row is None:
                identity = {"stage": frame.stage, "category": frame.category,
                            "parent_span_id": frame.parent_span_id, "measure_path": list(frame.measure_path),
                            "attributes": _json_copy(frame.attributes)}
                row = {**identity, "aggregation_id": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                       "count": 0, "exception_count": 0, "partial_count": 0,
                       "inclusive_wall_seconds": 0.0, "exclusive_wall_seconds": 0.0,
                       "child_union_wall_seconds": 0.0, "metric_totals": {},
                       "metric_observation_counts": {}, "metric_unavailable_counts": {}, "metric_last_values": {},
                       "first_start_monotonic_ns": frame.start, "last_end_monotonic_ns": ended,
                       "minimum_wall_seconds": elapsed / 1e9, "maximum_wall_seconds": elapsed / 1e9}
                self._aggregates[frame.aggregate_key] = row
            row["count"] += 1
            row["exception_count"] += status == "error"
            row["partial_count"] += not complete
            row["inclusive_wall_seconds"] += elapsed / 1e9
            row["exclusive_wall_seconds"] += (elapsed - child_ns) / 1e9
            row["child_union_wall_seconds"] += child_ns / 1e9
            row["first_start_monotonic_ns"] = min(row["first_start_monotonic_ns"], frame.start)
            row["last_end_monotonic_ns"] = max(row["last_end_monotonic_ns"], ended)
            row["minimum_wall_seconds"] = min(row["minimum_wall_seconds"], elapsed / 1e9)
            row["maximum_wall_seconds"] = max(row["maximum_wall_seconds"], elapsed / 1e9)
            for key, value in metrics.items():
                if not isinstance(key, str):
                    raise TypeError("timing metric names must be strings")
                if value is None:
                    row["metric_unavailable_counts"][key] = row["metric_unavailable_counts"].get(key, 0) + 1
                    row["metric_totals"].setdefault(key, None)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    if not math.isfinite(value):
                        raise ValueError("non-finite timing metric")
                    row["metric_totals"][key] = (row["metric_totals"].get(key) or 0) + value
                    row["metric_observation_counts"][key] = row["metric_observation_counts"].get(key, 0) + 1
                else:
                    row["metric_last_values"][key] = _json_copy(value)

    @contextlib.contextmanager
    def _scope(self, stage, category, attributes, aggregate):
        frame, token = self._start(stage, category, attributes, aggregate)
        status, error_type = "ok", None
        try:
            if not aggregate:
                self._emit("span_begin", span_id=frame.span_id, parent_span_id=frame.parent_span_id,
                    stage=stage, category=category, attributes=attributes, measure_path=list(frame.measure_path),
                    start_monotonic_ns=frame.start)
            yield frame.handle
        except BaseException as exc:
            status, error_type = "error", type(exc).__name__
            raise
        finally:
            _STACK.reset(token)
            if self._write_error is None:
                self._finish(frame, status=status, error_type=error_type)

    def span(self, stage, category=None, **attributes):
        return self._scope(stage, category, attributes, False)

    def measure(self, stage, category=None, **attributes):
        return self._scope(stage, category, attributes, True)

    def increment(self, stage, counters, category=None, **attributes):
        """Record measured counters without claiming an operation duration."""
        frame, token = self._start(stage, category, {**attributes, "measurement_kind": "counter"}, True)
        try:
            with _FRAME_LOCK:
                frame.finished = True
                self._active.pop(frame.span_id, None)
                if frame.parent is not None and not frame.parent.finished:
                    frame.parent.child_count -= 1
                    if frame.parent.child_count == 0:
                        frame.parent.child_ns += max(0, time.monotonic_ns() - frame.parent.child_started)
            self._aggregate(frame, frame.start, 0, 0, counters, "ok", True)
            if time.monotonic_ns() >= self._next_flush:
                self.flush()
        finally:
            _STACK.reset(token)

    def flush(self):
        """Append aggregate deltas; completed deltas are never emitted twice."""
        with self._lock:
            if self._closed:
                return
            if self._write_error is not None:
                raise self._write_error
            if self._aggregates:
                rows = list(self._aggregates.values())
                self._emit("aggregate_flush", snapshot_mode="delta", aggregates=rows)
                self._aggregates.clear()
            self._next_flush = time.monotonic_ns() + self._flush_interval_ns

    def close(self):
        with self._lock:
            if self.pid != os.getpid() or self._closed:
                return
            try:
                if self._write_error is None:
                    with _FRAME_LOCK:
                        active = sorted(self._active.values(), key=lambda frame: frame.start, reverse=True)
                    for frame in active:
                        self._finish(frame, status="partial", complete=False)
                    self.flush()
                    cpu_ended = time.process_time_ns()
                    self._emit("recorder_close", serialization_write_wall_seconds=self._serialization_write_ns / 1e9,
                               process_cpu_ns=cpu_ended,
                               process_cpu_seconds=max(0,cpu_ended-self._process_cpu_start_ns)/1e9)
            finally:
                self._closed = True
                os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def configure_timing(output, context=None, **options):
    """Set this process's default recorder; callers retain ownership of old ones."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if context is None:
            context = json.loads(os.environ.get("FEDE_TIMING_CONTEXT_JSON", "{}"))
            if not isinstance(context, dict):
                raise ValueError("FEDE_TIMING_CONTEXT_JSON must be a JSON object")
        _DEFAULT = TimingRecorder(output, context=context, **options)
        return _DEFAULT


def get_timing_recorder():
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is not None and _DEFAULT.pid == os.getpid() and not _DEFAULT._closed:
            return _DEFAULT
        directory = os.environ.get("FEDE_TIMING_DIR")
        if not directory:
            return None
        context = json.loads(os.environ.get("FEDE_TIMING_CONTEXT_JSON", "{}"))
        if not isinstance(context, dict):
            raise ValueError("FEDE_TIMING_CONTEXT_JSON must be a JSON object")
        _DEFAULT = TimingRecorder(directory, context=context)
        return _DEFAULT


@contextlib.contextmanager
def timing_span(stage, category=None, **attributes):
    recorder = get_timing_recorder()
    if recorder is None:
        yield {"span_id": None, "metrics": {}}
    else:
        with recorder.span(stage, category=category, **attributes) as interval:
            yield interval


@contextlib.contextmanager
def timing_measure(stage, category=None, **attributes):
    recorder = get_timing_recorder()
    if recorder is None:
        yield {"span_id": None, "metrics": {}}
    else:
        with recorder.measure(stage, category=category, **attributes) as interval:
            yield interval
