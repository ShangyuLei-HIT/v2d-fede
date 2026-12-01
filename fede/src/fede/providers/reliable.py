"""Bounded request orchestration that never replays ambiguous inference.

This wrapper deliberately accounts each physical provider attempt through the
underlying Provider. It is duck-compatible with Provider rather than subclassing
it, so an outer logical call cannot conceal retry/token costs from budget guards.
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar
from urllib.error import HTTPError

from fede_runtime.ids import canonical_bytes, sha256_bytes

from .base import BusyError, ProviderError, ProviderTimeout, exact_usage, scrub_secrets


class RequestJournal:
    TRANSITIONS: ClassVar[dict] = {
        None: {"submitted"}, "submitted": {"running", "failed", "unknown"},
        "running": {"completed", "failed", "cancel_requested", "unknown"},
        "cancel_requested": {"cancelled", "completed", "unknown"},
        "completed": set(), "failed": set(), "cancelled": set(), "unknown": set(),
    }

    def __init__(self, path, request_id):
        self.path, self.request_id, self.state = Path(path), request_id, None
        if self.path.exists():
            rows = [json.loads(line) for line in self.path.read_text().splitlines() if line]
            if rows:
                if any(row["request_id"] != request_id for row in rows):
                    raise ValueError("request journal identity changed")
                self.state = rows[-1]["state"]

    def transition(self, state, **details):
        if state not in self.TRANSITIONS[self.state]:
            raise ValueError(f"invalid request transition {self.state!r} -> {state!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"schema": "fede.provider.request_lifecycle.v1", "request_id": self.request_id,
               "state": state, "at_monotonic": time.monotonic(), "at_unix": time.time(),
               **scrub_secrets(details)}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.state = state
        return row


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_backoff_s: float = .5
    maximum_backoff_s: float = 4.

    def __post_init__(self):
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 10:
            raise ValueError("retry attempts must be bounded to 1..10")
        if any(not math.isfinite(x) or x < 0 for x in (self.initial_backoff_s, self.maximum_backoff_s)):
            raise ValueError("retry backoff must be finite and nonnegative")


class ReliableProvider:
    def __init__(self, provider, journal_root, *, policy=None, deadline=None, sleeper=time.sleep,
                 observer=None):
        self.provider, self.journal_root = provider, Path(journal_root)
        self.policy, self.deadline, self.sleeper = policy or RetryPolicy(), deadline, sleeper
        self.observer = observer

    @staticmethod
    def _known_rejection(error):
        # 500 may follow accepted inference. Only an explicit transport rejection
        # or HTTP 429 is safe to retry; a broad BusyError is insufficient evidence.
        return (getattr(error, "request_not_submitted", False) is True or
                isinstance(error.__cause__, HTTPError) and error.__cause__.code == 429)

    def _cancel(self, journal):
        journal.transition("cancel_requested")
        cancel = getattr(self.provider, "cancel", None)
        if cancel is None:
            journal.transition("unknown", cancellation_confirmed=False,
                               cancellation_error="transport exposes no per-request cancellation")
            return
        try:
            result = cancel(journal.request_id)
        except Exception as exc:  # noqa: BLE001 - cancellation failure must remain unknown.
            journal.transition("unknown", cancellation_confirmed=False,
                               cancellation_error=str(exc))
            return
        # An acknowledgement alone is insufficient: the transport must confirm
        # the downstream terminal state, not just delivery of a cancel request.
        if isinstance(result, dict) and result.get("state") == "cancelled" and result.get("confirmed") is True:
            journal.transition("cancelled", cancellation_confirmed=True)
        else:
            journal.transition("unknown", cancellation_confirmed=False, cancellation_result=result)

    def generate(self, request):
        from ..eal.timing import timing_span
        with timing_span("provider.logical_request_total", category="provider",
                provider="ReliableProvider", requested_model_id=request.model,
                includes_safe_retry_backoff_and_journaling=True) as span:
            try:
                response = self._generate_impl(request)
                known_usage = exact_usage(response)
                span["metrics"].update(input_tokens=response.usage.get("input_tokens") if known_usage else None,
                    output_tokens=response.usage.get("output_tokens") if known_usage else None,
                    usage_is_exact=known_usage, response_model_id=response.model_id)
                return response
            finally:
                span["metrics"]["attempt_count"] = self.last_attempt_count

    def _generate_impl(self, request):
        self.last_attempt_count = 0
        parent_request_id = None
        for index in range(self.policy.max_attempts):
            self.last_attempt_count = index + 1
            request_id = uuid.uuid4().hex
            root = self.journal_root / request_id
            root.mkdir(parents=True, exist_ok=False)
            if self.observer is not None:
                self.observer(request_id, root)
            journal = RequestJournal(root / "lifecycle.jsonl", request_id)
            actual = replace(request, metadata={**request.metadata, "request_id": request_id,
                                                "parent_request_id": parent_request_id,
                                                "request_artifact_dir": str(root.resolve())})
            journal.transition("submitted", attempt=index + 1, parent_request_id=parent_request_id,
                               request_hash=actual.cache_key())
            (root / "request.json").write_text(json.dumps(scrub_secrets(actual.as_dict()),
                                                           ensure_ascii=False, indent=2) + "\n")
            original_timeout = getattr(self.provider, "timeout_s", None)
            try:
                if self.deadline is not None and original_timeout is not None:
                    self.provider.timeout_s = self.deadline.admit(original_timeout)
                journal.transition("running")
                response = self.provider.generate(actual)
            except BusyError as exc:
                safe = self._known_rejection(exc)
                journal.transition("failed" if safe else "unknown", error=str(exc),
                                   request_not_submitted=safe, replay_allowed=safe)
                if not safe or index + 1 >= self.policy.max_attempts:
                    raise
                delay = min(self.policy.maximum_backoff_s, self.policy.initial_backoff_s * 2**index)
                if self.deadline is not None:
                    delay = min(delay, self.deadline.admit())
                from ..eal.timing import timing_span
                with timing_span("provider.safe_rejection_backoff", category="provider_wait",
                        provider=type(self.provider).__name__, attempt=index + 1, scheduled_seconds=delay):
                    self.sleeper(delay)
                parent_request_id = request_id
            except (ProviderTimeout, TimeoutError):
                if journal.state == "running":
                    self._cancel(journal)
                else:
                    journal.transition("failed", request_not_submitted=True)
                raise
            except Exception as exc:
                journal.transition("unknown" if journal.state == "running" else "failed", error=str(exc),
                                   replay_allowed=False)
                raise
            else:
                (root / "response.json").write_text(json.dumps(response.as_dict(),
                                                               ensure_ascii=False, indent=2) + "\n")
                journal.transition("completed", response_hash=sha256_bytes(canonical_bytes(response.as_dict())),
                                   usage=dict(response.usage),
                                   latency_s=response.latency_s)
                return replace(response, request_id=response.request_id or request_id)
            finally:
                if original_timeout is not None:
                    self.provider.timeout_s = original_timeout
        raise ProviderError("bounded request attempts exhausted")  # pragma: no cover

    def close(self):
        return self.provider.close()
