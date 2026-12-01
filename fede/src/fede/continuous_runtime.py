"""Persistent orchestration for continuous CaP without resetting frozen budgets.

Deadline is the sole wall-budget clock; NativeBudgetGuard remains the native
work/usage accountant. This layer connects their existing receipts to phase
spans and reconciles interrupted work without replaying ambiguous requests.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import signal
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from fede_runtime.ids import canonical_bytes, sha256_bytes

from .deadlines import Deadline, boot_id
from .eal.native_certification import process_identity, process_still_live
from .tracing import SpanRecorder

IDENTITY_FIELDS = {"campaign_id", "session_id", "candidate_id", "episode_id", "attempt_id", "request_id"}
PROVIDER_TERMINAL = {"completed", "failed", "cancelled", "unknown"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(value):
    return sha256_bytes(value if isinstance(value, bytes) else canonical_bytes(value))


def _name(value):
    if not isinstance(value, str) or not value or value in {".", ".."} or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in value):
        raise ValueError("runtime identifiers must be safe nonempty path components")
    return value


def _publish(path, value, *, replace=False):
    """Atomic bytes on the selected filesystem; EDQUOT never selects a fallback."""
    path = Path(path)
    data = canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        if path.read_bytes() != data:
            raise ValueError("immutable runtime record differs: " + str(path))
        return
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError("concurrent runtime publication differs") from None
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _group_members(pgid):
    members = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        try:
            stat = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            if int(stat[2]) == pgid and stat[0] not in {"Z", "X"}:
                identity = process_identity(int(directory.name))
                members.append({"identity": identity, "process_group": int(stat[2]), "state": stat[0]})
        except (FileNotFoundError, ProcessLookupError):
            continue
    return sorted(members, key=lambda row: row["identity"]["pid"])


class ContinuousRuntime:
    def __init__(self, root, manifest, deadline, *, clock=time.monotonic, wall_clock=time.time):
        self.root, self.manifest, self.deadline = Path(root), manifest, deadline
        self.clock, self.wall_clock = clock, wall_clock
        self.identity = dict(manifest["identity"])
        span_path = self.root / "spans" / (deadline.boot + ".jsonl")
        if span_path.is_file():
            data = span_path.read_bytes()
            try:
                for line in data.splitlines():
                    json.loads(line)
                torn = bool(data) and not data.endswith(b"\n")
            except json.JSONDecodeError:
                torn = True
            if torn:
                span_path = span_path.with_name(deadline.boot + "-recovery-" + uuid.uuid4().hex + ".jsonl")
        self.spans = SpanRecorder(span_path,
                                  identity={**self.identity, "clock_boot_id": deadline.boot}, clock=clock)
        self.budget_guard = None

    @contextmanager
    def _lock(self):
        with (self.root / ".runtime.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _mutable(self):
        if (self.root / "runtime_seal.json").exists():
            raise ValueError("runtime is sealed")

    @classmethod
    def create(cls, root, identity, *, limit_s, reserve_s, scope="campaign", parent=None,
               clock=time.monotonic, wall_clock=time.time, boot=None, elapsed_s=0.):
        root = Path(root)
        if set(identity) - IDENTITY_FIELDS or not identity.get("campaign_id"):
            raise ValueError("runtime identity requires campaign_id and known identity fields")
        for value in identity.values():
            _name(value)
        if (root / "runtime_manifest.json").exists():
            raise ValueError("runtime already exists; load it without resetting its budget")
        root.mkdir(parents=True, exist_ok=True)
        deadline = (parent.deadline.child(scope, limit_s, reserve_s=reserve_s) if parent else
                    Deadline(scope, limit_s, reserve_s, clock, wall_clock, boot or boot_id()))
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("initial elapsed budget must be finite and nonnegative")
        deadline.started_monotonic -= elapsed_s
        deadline.started_wall -= elapsed_s
        if parent:
            parent.admit(limit_s)
            if any(identity.get(k) != v for k, v in parent.identity.items()):
                raise ValueError("child runtime cannot change parent identities")
        manifest = {"schema": "fede.continuous_runtime.v1", "identity": identity,
                    "scope": scope, "budget_hash": deadline.budget_hash,
                    "limit_s": deadline.limit_s, "reserve_s": deadline.reserve_s,
                    "parent": {"root": str(parent.root.resolve()),
                               "manifest_hash": _hash(parent.manifest)} if parent else None,
                    "initial_deadline": deadline.checkpoint()}
        _publish(root / "runtime_manifest.json", manifest)
        value = cls(root, manifest, deadline, clock=clock, wall_clock=wall_clock)
        value.checkpoint("initialized")
        if parent:
            with parent._lock():
                parent._mutable()
                _publish(parent.root / "children" / (_hash(manifest)[7:] + ".json"), {
                    "root": str(root.resolve()), "manifest_hash": _hash(manifest)})
        return value

    @classmethod
    def load(cls, root, *, clock=time.monotonic, wall_clock=time.time, boot=None):
        root = Path(root)
        manifest = _read(root / "runtime_manifest.json")
        anchor = manifest["initial_deadline"]
        if (root / "latest_checkpoint.json").is_file():
            pointer = _read(root / "latest_checkpoint.json")
            path = root / pointer["path"]
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("checkpoint pointer escapes runtime")
            state = _read(path)
            if _hash(state) != pointer["sha256"] or state["manifest_hash"] != _hash(manifest):
                raise ValueError("runtime checkpoint identity changed")
            anchor = state["deadline"]
        deadline = Deadline.restore(anchor, clock=clock, wall_clock=wall_clock, boot=boot)
        if deadline.budget_hash != manifest["budget_hash"]:
            raise ValueError("persisted deadline differs from frozen runtime budget")
        return cls(root, manifest, deadline, clock=clock, wall_clock=wall_clock)

    def remaining(self, *, include_reserve=False):
        remaining = self.deadline.remaining(include_reserve=include_reserve)
        parent = self.manifest.get("parent")
        if parent:
            loaded = self.load(parent["root"], clock=self.clock, wall_clock=self.wall_clock, boot=self.deadline.boot)
            if _hash(loaded.manifest) != parent["manifest_hash"]:
                raise ValueError("parent runtime identity changed")
            remaining = min(remaining, loaded.remaining())
        return remaining

    def admit(self, requested_s=None):
        self._mutable()
        timeout = self.deadline.admit(requested_s)
        parent_remaining = self.remaining()
        if parent_remaining <= 0:
            from .deadlines import DeadlineExceeded
            raise DeadlineExceeded("parent runtime exhausted before dispatch")
        return min(timeout, parent_remaining)

    def attach_guard(self, guard):
        if self.budget_guard is not guard and (self.root / "latest_checkpoint.json").exists():
            pointer = _read(self.root / "latest_checkpoint.json")
            if _read(self.root / pointer["path"]).get("native_budget"):
                raise ValueError("persisted native accounting exists; restore_guard instead of resetting counters")
        guard.deadline = self.deadline
        self.budget_guard = guard
        return guard

    def restore_guard(self, budget):
        from .eal.native_budget import NativeBudgetGuard
        pointer = _read(self.root / "latest_checkpoint.json")
        state = _read(self.root / pointer["path"])
        if not state.get("native_budget"):
            raise ValueError("no persisted native accounting to restore")
        self.budget_guard = NativeBudgetGuard.from_report(budget, state["native_budget"], clock=self.clock,
            wall_clock=self.wall_clock, boot=self.deadline.boot, deadline=self.deadline)
        return self.budget_guard

    def checkpoint(self, reason, *, error=None):
        with self._lock():
            return self._checkpoint_locked(reason, error=error)

    def _checkpoint_locked(self, reason, *, error=None):
        self._mutable()
        native = self.budget_guard.report() if self.budget_guard else None
        if native is not None:
            # NativeBudgetGuard supplies the counters and elapsed policy clock.
            # Use the orchestration clock anchors for deterministic fake-clock
            # tests and correct cross-boot restoration of that same clock.
            native["wall_checkpoint"]["boot_id"] = self.deadline.boot
            native["wall_checkpoint"]["saved_wall"] = self.wall_clock()
            native["wall_checkpoint"]["started_wall"] = self.wall_clock() - native["policy_wall_seconds"]
        if native is None and (self.root / "latest_checkpoint.json").is_file():
            pointer = _read(self.root / "latest_checkpoint.json")
            previous = _read(self.root / pointer["path"])
            if _hash(previous) != pointer["sha256"] or previous["manifest_hash"] != _hash(self.manifest):
                raise ValueError("previous runtime checkpoint changed")
            native = previous.get("native_budget")
        state = {"schema": "fede.continuous_runtime.checkpoint.v1", "manifest_hash": _hash(self.manifest),
                 "identity": self.identity, "reason": reason, "error": error,
                 "deadline": self.deadline.checkpoint(),
                 "native_budget": native}
        key = _hash(state)[7:]
        relative = "checkpoints/" + key + ".json"
        _publish(self.root / relative, state)
        _publish(self.root / "latest_checkpoint.json", {"path": relative, "sha256": _hash(state)}, replace=True)
        return state

    @contextmanager
    def phase(self, phase, *, finalizing=False, **identity):
        if finalizing:
            self._mutable()
            if self.remaining(include_reserve=True) <= 0:
                from .deadlines import DeadlineExceeded
                raise DeadlineExceeded("finalization reserve exhausted")
        else:
            self.admit()
        if set(identity) - IDENTITY_FIELDS or any(k in self.identity and self.identity[k] != v for k, v in identity.items()):
            raise ValueError("phase identity cannot change its frozen parent identity")
        span_id, started = uuid.uuid4().hex, self.clock()
        with self._lock():
            self._checkpoint_locked("before:" + phase)
            self.spans._append({**self.identity, **identity, "clock_boot_id": self.deadline.boot,
                "owner_process_identity": process_identity(),
                "span_id": span_id, "phase": phase, "event": "span_started", "start_monotonic": started})
        error, quota_failed = None, False
        try:
            yield self
        except BaseException as exc:
            quota_failed = isinstance(exc, OSError) and exc.errno == 122
            error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            if not quota_failed:
                ended = self.clock()
                with self._lock():
                    self._mutable()
                    self.spans._append({**self.identity, **identity, "clock_boot_id": self.deadline.boot,
                        "span_id": span_id, "phase": phase, "event": "span_finished", "start_monotonic": started,
                        "end_monotonic": ended, "wall_seconds": ended - started,
                        "status": "failed" if error else "completed"})
                    self._checkpoint_locked("after:" + phase, error=error)

    def register_work(self, kind, work_id, directory, *, result_file=None, process_file="process.json"):
        if kind not in {"native", "provider"}:
            raise ValueError("work kind must be native or provider")
        _name(work_id)
        for filename in (result_file or ("result.json" if kind == "native" else "response.json"), process_file):
            if Path(filename).is_absolute() or ".." in Path(filename).parts:
                raise ValueError("work artifact must be relative to its registered directory")
        directory = Path(directory).resolve()
        registration = {"schema": "fede.continuous_runtime.work.v1", "work_id": work_id, "kind": kind,
            "identity": self.identity, "directory": str(directory), "process_file": process_file,
            "result_file": result_file or ("result.json" if kind == "native" else "response.json"),
            "budget_hash": self.manifest["budget_hash"], "manifest_hash": _hash(self.manifest)}
        with self._lock():
            self.admit()
            _publish(self.root / "work" / work_id / "registration.json", registration)
        return registration

    def bind_native_process(self, work_id):
        """Capture verifiable group members while the launched identity is live."""
        with self._lock():
            self._mutable()
            registration = _read(self.root / "work" / _name(work_id) / "registration.json")
            record = _read(Path(registration["directory"]) / registration["process_file"])
            identity, pgid = record.get("identity"), record.get("owned_process_group")
            if not identity or pgid != identity.get("pid") or not process_still_live(identity):
                raise ValueError("cannot bind a dead, replaced or unowned native process group")
            binding = {"identity": identity, "owned_process_group": pgid, "members": _group_members(pgid)}
            _publish(self.root / "work" / work_id / "process_binding.json", binding)
        return binding

    def _inspect_process(self, registration, work_id):
        process_path = Path(registration["directory"]) / registration["process_file"]
        if not process_path.is_file():
            return {"state": "unregistered_process", "live": False, "owned_group_verified": False}
        try:
            record = _read(process_path)
        except json.JSONDecodeError:
            return {"state": "malformed_process_registration", "live": False, "owned_group_verified": False}
        identity, pgid = record.get("identity"), record.get("owned_process_group")
        if not identity or pgid != identity.get("pid"):
            return {"state": "unknown_process_identity", "live": False, "owned_group_verified": False}
        members = _group_members(pgid) if identity.get("boot_id") == boot_id() else []
        live = process_still_live(identity)
        binding_path = self.root / "work" / work_id / "process_binding.json"
        known = _read(binding_path)["members"] if binding_path.is_file() else []
        anchor = live or any(row["identity"] == prior["identity"] for row in members for prior in known)
        state = "alive" if live else "owned_descendants_alive" if members and anchor else "group_ownership_unknown" if members else "dead"
        if not live and not members:
            try:
                if process_identity(identity["pid"]) != identity:
                    state = "pid_reused"
            except (FileNotFoundError, ProcessLookupError):
                pass
        return {"state": state, "identity": identity, "owned_process_group": pgid,
                "live": live or bool(members), "owned_group_verified": anchor, "members": members}

    def _cancel_local_group(self, inspection, grace_s):
        if not inspection["owned_group_verified"]:
            return {"local_group_stopped": False, "reason": "group ownership unverified; no signal sent"}
        pgid = inspection["owned_process_group"]
        # PID/start/boot identities are rechecked before either signal. This
        # cannot signal a replacement process just because it reused a PID.
        known = [row["identity"] for row in inspection["members"]]
        if inspection.get("identity"):
            known.append(inspection["identity"])
        for sig in (signal.SIGTERM, signal.SIGKILL):
            current = _group_members(pgid)
            if not current:
                return {"local_group_stopped": True, "signals_sent": True}
            if not any(row["identity"] in known for row in current):
                return {"local_group_stopped": False, "reason": "group identity changed before cancellation"}
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                return {"local_group_stopped": True, "signals_sent": True}
            # A bounded poll count also stays bounded under a frozen fake clock.
            polls = max(1, math.ceil(min(grace_s, self.remaining(include_reserve=True)) / .01))
            for _ in range(polls):
                if not _group_members(pgid):
                    break
                time.sleep(.01)
        return {"local_group_stopped": not _group_members(pgid), "signals_sent": True}

    def reconcile_pending(self, *, cancel_alive=False, grace_s=.25):
        """Produce status receipts; never dispatch a model call or physical retry."""
        if not math.isfinite(grace_s) or not 0 <= grace_s <= 5.:
            raise ValueError("reconciliation grace must be bounded to 0..5 seconds")
        with self._lock():
            self._mutable()
            return self._reconcile_locked(cancel_alive=cancel_alive, grace_s=grace_s)

    def reconcile_tree(self, *, cancel_alive=False):
        """Inspect linked scopes without re-dispatching any registered work."""
        own = self.verify_seal() if (self.root / "runtime_seal.json").exists() else self.reconcile_pending(cancel_alive=cancel_alive)
        children = []
        for path in sorted((self.root / "children").glob("*.json")):
            reference = _read(path)
            child = self.load(reference["root"], clock=self.clock, wall_clock=self.wall_clock, boot=self.deadline.boot)
            if _hash(child.manifest) != reference["manifest_hash"]:
                raise ValueError("linked child runtime changed")
            children.append(child.reconcile_tree(cancel_alive=cancel_alive))
        return {"runtime": str(self.root), "identity": self.identity, "own": own, "children": children}

    def _reconcile_locked(self, *, cancel_alive=False, grace_s=.25):
        reports = []
        for path in sorted((self.root / "work").glob("*/registration.json")):
            registration = _read(path)
            work_id, directory = registration["work_id"], Path(registration["directory"])
            inspection = self._inspect_process(registration, work_id)
            cancellation = None
            if cancel_alive and inspection["live"]:
                cancellation = self._cancel_local_group(inspection, grace_s)
                inspection = self._inspect_process(registration, work_id)
            result = directory / registration["result_file"]
            result_readable = False
            if result.is_file():
                try:
                    _read(result)
                    result_readable = True
                except json.JSONDecodeError:
                    pass
            state = "alive_pending" if inspection["live"] else "result_available_closed" if result_readable and inspection["state"] not in {"unregistered_process", "unknown_process_identity"} else "terminated_without_result" if inspection["state"] == "dead" else "unknown"
            provider_state = None
            if registration["kind"] == "provider":
                journal = directory / "lifecycle.jsonl"
                if journal.is_file():
                    for line in journal.read_text().splitlines():
                        try:
                            provider_state = json.loads(line)["state"]
                        except (json.JSONDecodeError, KeyError):
                            continue
                if provider_state in PROVIDER_TERMINAL and not inspection["live"]:
                    state = provider_state if provider_state != "completed" or result_readable else "unknown"
                elif not inspection["live"]:
                    state = "unknown"
            report = {"schema": "fede.continuous_runtime.reconciliation.v1", "work_id": work_id,
                "kind": registration["kind"], "registration_hash": _hash(registration),
                "identity": registration["identity"], "state": state, "process": inspection,
                "provider_state": provider_state, "cancellation": cancellation,
                "result_sha256": _hash(result.read_bytes()) if result.is_file() else None,
                "result_readable": result_readable,
                "last_reliable_tick": self._last_tick(directory),
                "replay_allowed": False, "fresh_reset_required_for_physical_retry": registration["kind"] == "native"}
            _publish(self.root / "work" / work_id / "reconciliations" / (_hash(report)[7:] + ".json"), report)
            reports.append(report)
        return reports

    @staticmethod
    def _last_tick(directory):
        from .native_prefix import progress_tick
        last = None
        for name in ("host/trajectory.jsonl", "action_edges.jsonl", "native_edges.jsonl"):
            path = directory / name
            if not path.is_file():
                continue
            tick = progress_tick(path)
            if tick is not None:
                return tick  # Never compare environment-action ticks with physics ticks.
        return last

    def span_summary(self):
        summaries = {}
        for path in sorted((self.root / "spans").glob("*.jsonl")):
            try:
                summary = SpanRecorder(path).summary()
            except json.JSONDecodeError:
                rows, corrupt = self._span_rows(path)
                finished = {row["span_id"] for row in rows if row.get("event") == "span_finished"}
                summary = {"phases": {}, "trace_integrity_valid": False, "malformed_records": corrupt,
                           "known_completed_span_count": len(finished),
                           "unfinished_span_ids": [row["span_id"] for row in rows
                               if row.get("event") == "span_started" and row["span_id"] not in finished]}
            interrupted = []
            for span_id in list(summary["unfinished_span_ids"]):
                receipt = self.root / "span_reconciliations" / (span_id + ".json")
                if receipt.exists():
                    interrupted.append(_read(receipt))
                    summary["unfinished_span_ids"].remove(span_id)
            summary["interrupted_spans"] = interrupted
            summaries[path.stem] = summary
        return {"schema": "fede.continuous_runtime.spans.v1", "identity": self.identity,
            "by_boot": summaries,
            "rule": "sum per-boot interval unions; concurrent request durations are not process wall"}

    @staticmethod
    def _span_rows(path):
        rows, corrupt = [], 0
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                corrupt += 1
        return rows, corrupt

    def reconcile_interrupted_phases(self):
        with self._lock():
            self._mutable()
            return self._reconcile_phases_locked()

    def _reconcile_phases_locked(self):
        reports = []
        for path in sorted((self.root / "spans").glob("*.jsonl")):
            rows, _ = self._span_rows(path)
            finished = {row["span_id"] for row in rows if row.get("event") == "span_finished"}
            for row in rows:
                if row.get("event") != "span_started" or row["span_id"] in finished:
                    continue
                owner = row.get("owner_process_identity")
                if not owner or process_still_live(owner):
                    continue
                report = {"schema": "fede.continuous_runtime.interrupted_span.v1", "span_id": row["span_id"],
                    "start_record_hash": _hash(row), "owner_process_identity": owner,
                    "status": "interrupted_by_host_exit", "end_monotonic": None, "wall_seconds": None,
                    "reason": "registered phase owner is dead or has a different boot/start identity"}
                _publish(self.root / "span_reconciliations" / (row["span_id"] + ".json"), report)
                reports.append(report)
        return reports

    def finalize(self, *, status="complete", reason=None):
        if status not in {"complete", "aborted"} or status == "aborted" and not reason:
            raise ValueError("finalization requires complete or an explicitly explained aborted status")
        with self._lock():
            if (self.root / "runtime_seal.json").exists():
                seal = self.verify_seal()
                if seal["status"] != status or seal["reason"] != reason:
                    raise ValueError("runtime was already sealed with a different outcome")
                return seal
            pending = self._reconcile_locked()
            self._reconcile_phases_locked()
            unresolved = [row["work_id"] for row in pending if row["state"] in {"unknown", "alive_pending"}]
            spans = self.span_summary()
            unfinished = [span for group in spans["by_boot"].values() for span in group["unfinished_span_ids"]]
            if status == "complete" and (unresolved or unfinished):
                raise ValueError("runtime has unresolved registered work or phase spans; reconcile or explicitly abort")
            checkpoint = self._checkpoint_locked("finalize:" + status)
            seal = {"schema": "fede.continuous_runtime.seal.v1", "identity": self.identity,
                "status": status, "reason": reason, "manifest_hash": _hash(self.manifest),
                "checkpoint_hash": _hash(checkpoint), "reconciliations": [_hash(row) for row in pending],
                "unresolved_work_ids": unresolved, "spans": spans,
                "files": {str(path.relative_to(self.root)): _hash(path.read_bytes()) for path in self.root.rglob("*")
                          if path.is_file() and path.name not in {"runtime_seal.json", ".runtime.lock"}}}
            _publish(self.root / "runtime_seal.json", seal)
        return seal

    def verify_seal(self):
        seal = _read(self.root / "runtime_seal.json")
        files = {str(path.relative_to(self.root)): _hash(path.read_bytes()) for path in self.root.rglob("*")
                 if path.is_file() and path.name not in {"runtime_seal.json", ".runtime.lock"}}
        if files != seal["files"]:
            raise ValueError("runtime seal file inventory or content changed")
        return seal
