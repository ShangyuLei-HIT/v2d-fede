"""Provider adapter for a locally installed Codex-compatible CLI."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from .base import (
    GenerationRequest,
    GenerationResponse,
    Provider,
    ProviderError,
    ProviderTimeout,
    response_from_text,
    scrub_secrets,
)
from ..eal.timing import timing_span


class _CapacityRejectedBeforeExecution(ProviderError):
    """An explicit known non-admission, never an ambiguous failed turn."""

    def __init__(self, evidence):
        super().__init__("Selected model is at capacity; request explicitly rejected before execution")
        self.evidence = evidence


@contextmanager
def _interruptible_provider_wait():
    """Use a non-OSError interruption, which communicate/select cannot swallow."""
    handlers = {}
    if threading.current_thread() is threading.main_thread():
        def interrupted(signum, frame):
            raise ProviderError(f"codex CLI interrupted by signal {signum}; downstream turn outcome unknown")
        for signum in (signal.SIGTERM, signal.SIGINT):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, interrupted)
    try:
        yield
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


class CodexCLIProvider(Provider):
    # The installed CLI exposes token usage, but no verified per-turn output
    # ceiling. Frozen comparisons must explicitly opt into observing its
    # actual usage after each response rather than claiming an enforced cap.
    native_output_limit_enforced = False
    native_provider_kind = "codex_cli"
    native_output_limit_parameter = None
    def __init__(
        self,
        command: Sequence[str] | str | None = None,
        *,
        timeout_s: float = 600.0,
        model_id: str = "codex-cli",
    ) -> None:
        if command is None:
            command = os.getenv("FEDE_CODEX_COMMAND")
        self.command = tuple(shlex.split(command) if isinstance(command, str) else command) if command else ("codex", "exec")
        if not self.command:
            raise ValueError("codex command cannot be empty")
        self.timeout_s, self.model_id = float(timeout_s), model_id
        self._cancellations = {}

    @staticmethod
    def _image_suffix(mime: str) -> str:
        return {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }.get(mime.lower(), ".bin")

    @classmethod
    def _message_inputs(cls, messages: Sequence[dict[str, Any]], temp: str) -> tuple[str, list[str]]:
        """Flatten chat messages for ``codex exec`` and materialize data images.

        The Codex CLI accepts images as local files rather than OpenAI data URI
        objects.  Keep role and text boundaries in the prompt, while replacing
        image payloads with a short marker; the actual bytes are passed through
        repeated ``--image`` options by :meth:`generate`.
        """
        lines: list[str] = []
        image_paths: list[str] = []
        image_index = 0

        def add_image(url: str, mime: str | None = None) -> None:
            nonlocal image_index
            if not isinstance(url, str) or not url.startswith("data:"):
                # Remote URLs cannot be safely fetched by this provider.  Keep
                # a marker so the prompt remains truthful instead of leaking a
                # huge URL or silently pretending the image was supplied.
                lines.append("[image attachment unavailable: non-local URL]")
                return
            header, separator, payload = url.partition(",")
            if not separator or ";base64" not in header.lower():
                raise ProviderError("Codex image attachment must be a base64 data URI")
            header_parts = header[5:].split(";")
            uri_mime = header_parts[0] if header_parts and "/" in header_parts[0] else None
            mime_value = mime or uri_mime or "application/octet-stream"
            try:
                data = base64.b64decode(payload, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ProviderError("invalid base64 Codex image attachment") from exc
            if not data:
                raise ProviderError("empty Codex image attachment")
            image_index += 1
            path = Path(temp) / f"input_{image_index:03d}{cls._image_suffix(mime_value)}"
            path.write_bytes(data)
            image_paths.append(str(path))
            lines.append(f"[image attachment {image_index}: {path.name}]")

        for message in messages:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            lines.append(f"{role}:")
            if isinstance(content, str):
                lines.append(content)
                continue
            if not isinstance(content, (list, tuple)):
                lines.append(str(content))
                continue
            for part in content:
                if isinstance(part, str):
                    lines.append(part)
                    continue
                if not isinstance(part, dict):
                    lines.append(str(part))
                    continue
                part_type = part.get("type")
                if part_type == "text":
                    lines.append(str(part.get("text", "")))
                elif part_type == "image_url":
                    image_url = part.get("image_url")
                    if isinstance(image_url, dict):
                        image_url = image_url.get("url")
                    add_image(image_url)
                elif part_type in {"image", "input_image"}:
                    image_url = part.get("image_url") or part.get("url")
                    if image_url:
                        add_image(image_url, part.get("mime_type") or part.get("mimeType"))
                    elif part.get("data"):
                        mime_value = part.get("mime_type") or part.get("mimeType") or "application/octet-stream"
                        add_image(f"data:{mime_value};base64,{part['data']}", mime_value)
                    else:
                        lines.append("[image attachment unavailable: missing data]")
                else:
                    # Preserve unknown content as text without serializing any
                    # nested base64 fields into the prompt.
                    lines.append(str({key: value for key, value in part.items() if key not in {"data", "image_url"}}))
        return "\n".join(lines), image_paths

    def _command_for_request(self, request: GenerationRequest, image_paths: Sequence[str], temp: str) -> list[str]:
        """Build a deterministic Codex command for one request."""
        command = list(self.command)
        if not command or command[-1] != "exec":
            # Explicit custom commands are left untouched for tests and local
            # wrappers; callers that provide one own its argument contract.
            return command
        if self._pure_generation(request):
            # Verified by the installed `codex features list`; disabling the
            # legacy shell_tool alone does not disable unified execution.
            command[-1:-1] = ["--disable", "unified_exec"]
        model = request.model or (self.model_id if self.model_id != "codex-cli" else "")
        if model:
            command.extend(["--model", model])
        effort = request.metadata.get("reasoning_effort") if request.metadata else None
        if isinstance(effort, str) and effort.strip():
            command.extend(["-c", f"model_reasoning_effort={json.dumps(effort.strip())}"])
        command.extend([
            "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "-s", "danger-full-access", "-C", temp,
            "--output-last-message", str(Path(temp) / "reply.txt"),
            "-c", 'approval_policy="never"',
            "-c", "suppress_unstable_features_warning=true",
        ])
        for path in image_paths:
            command.extend(["--image", path])
        return command

    @staticmethod
    def _pure_generation(request):
        return (request.metadata.get("no_external_io") is True
                or request.metadata.get("execution_tooling") is False)

    @classmethod
    def _audit_directory(cls, request):
        if not cls._pure_generation(request):
            return None
        explicit = request.metadata.get("request_artifact_dir")
        if explicit:
            directory = Path(explicit).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            if any((directory / name).exists() for name in
                   ("codex_events.jsonl", "codex_tool_audit.json", "process_registration.json",
                    "capacity_retry_registration.json")):
                raise ProviderError("pure-generation request artifacts already exist; never replay an ambiguous request")
            return directory
        trace = os.environ.get("FEDE_EAL_PROVIDER_TRACE_DIR")
        if not trace:
            raise ProviderError("pure Codex generation requires a durable request_artifact_dir or provider trace directory")
        root = Path(trace).resolve() / "codex"
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=request.cache_key()[7:19] + "-", dir=root))

    @staticmethod
    def _write_audit_file(path, payload):
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

    @classmethod
    def _audit_events(cls, stdout, request, directory, *, require_complete=True, reject=True,
                      capacity_rejection=False):
        """Only reasoning/assistant items may contribute to pure generation.

        This is a post-execution contamination gate, not a security sandbox.
        Complete structured events survive failed requests; known secret-shaped
        values are redacted and the original event bytes retain their digest.
        """
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        stdout = stdout or ""
        events, violations, item_types, completed = [], [], {}, 0
        transport_diagnostics = []
        lifecycle = {"thread.started", "turn.started", "turn.completed"}
        item_events = {"item.started", "item.updated", "item.completed"}
        action_keys = {"tool", "tool_calls", "tool_call", "function_call", "command", "tool_name",
                       "mcp_server", "recipient_name", "web_search", "shell_command"}

        def action_field(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in action_keys and child not in (None, [], {}, ""):
                        return key
                    found = action_field(child)
                    if found:
                        return found
            elif isinstance(value, list):
                for child in value:
                    found = action_field(child)
                    if found:
                        return found
            return None

        for number, line in enumerate(stdout.splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                events.append({"unparsed_line": scrub_secrets(line), "line": number})
                violations.append({"line": number, "reason": "non-JSON Codex event"})
                continue
            events.append(scrub_secrets(event))
            if not isinstance(event, dict):
                violations.append({"line": number, "reason": "Codex event must be an object"})
                continue
            kind = event.get("type")
            if isinstance(kind, str) and kind in item_events:
                item = event.get("item")
                item_kind = item.get("type") if isinstance(item, dict) else None
                label = item_kind if isinstance(item_kind, str) else "missing"
                item_types[label] = item_types.get(label, 0) + 1
                if not isinstance(item_kind, str) or item_kind not in {"reasoning", "agent_message"}:
                    violations.append({"line": number, "reason": "tool or unknown Codex item type", "item_type": label})
                elif action_field(item):
                    violations.append({"line": number, "reason": "assistant item contains structured execution fields"})
            elif kind == "error" and isinstance(event.get("message"), str):
                # The CLI reports reconnect attempts as error events even when
                # the same turn subsequently completes. Keep those events for
                # provenance; a recovered transport is not an execution tool.
                # Failed turns and all structured action fields still reject.
                transport_diagnostics.append({"line": number, "event": scrub_secrets(event)})
            elif capacity_rejection and kind == "turn.failed":
                # Only the strict pre-admission classifier may activate this
                # path. No assistant/reasoning/tool item or usage can be present.
                transport_diagnostics.append({"line": number, "event": scrub_secrets(event)})
            elif not isinstance(kind, str) or kind not in lifecycle:
                violations.append({"line": number, "reason": "failed or unknown Codex event type", "event_type": str(kind)})
            elif "item" in event:
                violations.append({"line": number, "reason": "unexpected item inside lifecycle event"})
            if action_field(event):
                violations.append({"line": number, "reason": "Codex event contains structured execution fields"})
            completed += kind == "turn.completed"
        if not events or require_complete and (not completed or not item_types.get("agent_message")):
            violations.append({"reason": "pure generation lacks a complete JSONL turn"})
        event_path = directory / "codex_events.jsonl"
        cls._write_audit_file(event_path, "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in events))
        audit = {"schema": "fede.codex.pure_generation_audit.v1",
            "request_sha256": request.metadata.get("_codex_audit_request_sha256", request.cache_key()),
            "passed": not violations, "event_count": len(events), "completed_turns": completed,
            "item_types": item_types, "violations": violations,
            "transport_diagnostics": transport_diagnostics,
            "transport_recovered": bool(transport_diagnostics) and bool(completed) and not violations,
            **({"capacity_rejection_before_execution": True, "generation_completed": False,
                "safe_to_retry_same_model": not violations} if capacity_rejection else {}),
            "events_ref": str(event_path), "events_sha256": "sha256:" + hashlib.sha256(event_path.read_bytes()).hexdigest(),
            "original_stdout_sha256": "sha256:" + hashlib.sha256(stdout.encode("utf-8")).hexdigest(),
            "redaction": "known secret formats scrubbed; original stdout digest retained",
            "enforcement": "post-execution output rejection; no hardened process sandbox claimed"}
        cls._write_audit_file(directory / "codex_tool_audit.json",
                              json.dumps(audit, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
        if violations and reject:
            raise ProviderError("Codex pure generation rejected tool use, unknown events or incomplete event evidence; audit: " + str(directory))
        return audit

    @staticmethod
    def _capacity_retry_policy(request):
        value = request.metadata.get("codex_capacity_retry")
        if value is None:
            return None
        fields = {"mode", "initial_backoff_seconds", "max_backoff_seconds"}
        if not isinstance(value, dict) or set(value) != fields or value.get("mode") != "until_admitted":
            raise ProviderError("codex_capacity_retry requires explicit until_admitted and bounded backoff")
        for field in fields - {"mode"}:
            number = value[field]
            if type(number) not in (int, float) or not math.isfinite(number) or not 0 < number <= 60:
                raise ProviderError("capacity backoff must be finite and between zero and 60 seconds")
        if value["initial_backoff_seconds"] > value["max_backoff_seconds"]:
            raise ProviderError("initial capacity backoff exceeds maximum")
        return dict(value)

    @staticmethod
    def _response_wait_policy(request):
        value = request.metadata.get("codex_response_wait_policy")
        if value is not None and value != {"mode": "wait_until_terminal"}:
            raise ProviderError("codex_response_wait_policy must explicitly select wait_until_terminal")
        return value

    @staticmethod
    def _explicit_capacity_rejection(stdout, *, output_text):
        """Fail closed unless JSONL proves a capacity refusal before any item.

        CLI reconnects, generic 429/5xx, stderr text and lost responses do not
        prove non-execution. They must never authorize another model request.
        """
        if output_text.strip():
            return None
        events, messages = [], []
        action_fields = {"item", "usage", "token_usage", "input_tokens", "output_tokens", "tool", "tools",
                         "tool_calls", "tool_call", "function_call", "command", "mcp_server", "recipient_name"}

        def has_execution(value):
            if isinstance(value, dict):
                return any(k in action_fields or has_execution(v) for k, v in value.items())
            if isinstance(value, list):
                return any(has_execution(v) for v in value)
            return False

        for line in stdout.splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                return None
            if not isinstance(event, dict) or has_execution(event):
                return None
            kind = event.get("type")
            if kind not in {"thread.started", "turn.started", "error", "turn.failed"}:
                return None
            if kind in {"error", "turn.failed"}:
                error = event.get("error")
                message = event.get("message") if kind == "error" else error.get("message") if isinstance(error, dict) else None
                if (not isinstance(message, str)
                        or "selected model is at capacity" not in message.lower()):
                    return None
                messages.append(message)
            events.append(event)
        # Require an explicit terminal failure; a lone reconnect/error stream
        # ending unexpectedly could have lost an accepted turn's output.
        if not messages or not events or events[-1].get("type") != "turn.failed":
            return None
        return {"classification": "capacity_rejected_before_execution", "safe_to_retry": True,
                "messages": scrub_secrets(messages), "event_count": len(events),
                "usage": None, "usage_is_exact": False,
                "usage_source": "no usage reported on explicit pre-admission rejection"}

    @classmethod
    def _retry_event(cls, directory, kind, **fields):
        payload = {"kind": kind, "at_unix": time.time(), "at_monotonic": time.monotonic(), **fields}
        with (directory / "capacity_retry_lifecycle.jsonl").open("a") as stream:
            stream.write(json.dumps(scrub_secrets(payload), sort_keys=True, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _generate_with_capacity_wait(self, request, policy):
        root = self._audit_directory(request)
        if root is None:
            explicit = request.metadata.get("request_artifact_dir")
            if explicit:
                root = Path(explicit).resolve()
                root.mkdir(parents=True, exist_ok=True)
            else:
                raise ProviderError("capacity retry requires durable request_artifact_dir")
        model = request.model or self.model_id
        response_wait = self._response_wait_policy(request)
        effective_timeout = None if response_wait else self.timeout_s
        registration = {"schema": "fede.codex.capacity_retry.v1", "request_sha256": request.cache_key(),
            "requested_model": model, "policy": policy, "per_attempt_timeout_seconds": effective_timeout,
            "configured_timeout_seconds": self.timeout_s, "response_wait_policy": response_wait,
            "unknown_outcome_replay": False, "model_switch_allowed": False,
            "capacity_backoff_consumes_provider_attempt_timeout": False,
            "policy_wall_pause": "supplied by preregistered native provider-wait timing contract"}
        self._write_audit_file(root / "capacity_retry_registration.json",
                               json.dumps(registration, ensure_ascii=False, indent=2) + "\n")
        attempts = root / "attempts"
        attempts.mkdir()
        started, waits, rejections, delay = time.monotonic(), 0., [], policy["initial_backoff_seconds"]
        index = 0
        while True:
            index += 1
            directory = attempts / f"{index:06d}"
            directory.mkdir()
            attempt_request = replace(request, metadata={**request.metadata,
                "request_artifact_dir": str(directory), "_codex_audit_request_sha256": request.cache_key(),
                "request_id": str(request.metadata.get("request_id", request.cache_key())) + f"-capacity-{index:06d}"})
            self._retry_event(root, "attempt_started", attempt=index, requested_model=model,
                              attempt_directory=str(directory), timeout_seconds=effective_timeout)
            try:
                response = self._generate_once(attempt_request)
            except _CapacityRejectedBeforeExecution as exc:
                evidence = {**exc.evidence, "attempt": index, "requested_model": model,
                            "attempt_directory": str(directory)}
                self._write_audit_file(directory / "capacity_rejection.json",
                    json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
                rejections.append(evidence)
                self._retry_event(root, "known_capacity_rejection", **evidence)
                before_wait = time.monotonic()
                self._retry_event(root, "backoff_started", attempt=index, scheduled_seconds=delay,
                                  requested_model=model)
                try:
                    with timing_span("provider.capacity_backoff", category="provider_wait",
                            provider="CodexCLIProvider", admission="explicitly_rejected_before_execution",
                            attempt=index, scheduled_seconds=delay):
                        time.sleep(delay)
                finally:
                    waited = max(0., time.monotonic() - before_wait)
                    waits += waited
                    self._retry_event(root, "backoff_finished", attempt=index, actual_seconds=waited,
                                      cumulative_backoff_seconds=waits)
                delay = min(policy["max_backoff_seconds"], delay * 2)
                continue
            except BaseException as exc:
                if isinstance(exc, OSError) and exc.errno == 122:
                    raise
                attempt_id = attempt_request.metadata["request_id"]
                logical_id = request.metadata.get("request_id", request.cache_key())
                if attempt_id in self._cancellations:
                    self._cancellations[logical_id] = {**self._cancellations[attempt_id],
                        "actual_attempt_request_id": attempt_id}
                self._retry_event(root, "attempt_stopped_without_retry", attempt=index,
                    error_type=type(exc).__name__, reason=str(exc), automatic_replay=False,
                    known_rejected_attempts=len(rejections), cumulative_backoff_seconds=waits)
                raise
            self._write_audit_file(directory / "response.json",
                json.dumps(scrub_secrets(response.as_dict()), ensure_ascii=False, indent=2) + "\n")
            metadata = {"schema": "fede.codex.capacity_wait_summary.v1", "requested_model": model,
                "returned_model": response.model_id, "attempt_count": index,
                "known_rejected_attempts": len(rejections), "backoff_seconds": waits,
                "total_provider_wall_seconds": time.monotonic() - started,
                "successful_attempt_latency_seconds": response.latency_s,
                "attempts_ref": str(attempts), "model_switched": False,
                "rejection_usage": "unreported; not fabricated as zero", "per_attempt_timeout_seconds": effective_timeout,
                "configured_timeout_seconds": self.timeout_s, "response_wait_policy": response_wait}
            self._write_audit_file(root / "capacity_wait_summary.json",
                                  json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
            self._retry_event(root, "response_completed", **metadata)
            return replace(response, latency_s=time.monotonic() - started,
                           raw={**(response.raw or {}), "capacity_wait": metadata,
                                "provider_attempt_count": index,
                                "fede_timing": {**(response.raw or {}).get("fede_timing", {}),
                                    "capacity_backoff_seconds": waits, "provider_attempt_count": index,
                                    "provider_total_including_capacity_wait_seconds": time.monotonic() - started},
                                "usage_scope": "accepted completed turn; explicit pre-admission rejection usage separately unreported"})

    @staticmethod
    def _usage_from_events(stdout: str):
        """Read native Codex turn counters; reasoning is already in output."""
        totals = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
        completed = 0
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict) or event.get("type") != "turn.completed":
                continue
            usage = event.get("usage")
            if not isinstance(usage, dict):
                raise ProviderError("Codex turn.completed omitted token usage")
            for field in ("input_tokens", "output_tokens"):
                if type(usage.get(field)) is not int or usage[field] < 0:
                    raise ProviderError("Codex reported invalid exact token usage: " + field)
            cached = usage.get("cached_input_tokens", 0)
            if type(cached) is not int or not 0 <= cached <= usage["input_tokens"]:
                raise ProviderError("Codex reported invalid cached token usage")
            for field in totals:
                totals[field] += usage.get(field, 0)
            completed += 1
        return totals if completed else None

    @staticmethod
    def _reported_model_from_events(stdout):
        """A requested CLI flag is not an observed returned model identity."""
        reported = set()
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") in {"thread.started", "turn.started", "turn.completed"}:
                model = event.get("model") or event.get("model_id")
                if isinstance(model, str) and model.strip():
                    reported.add(model)
        return next(iter(reported)) if len(reported) == 1 else None

    def cancel(self, request_id):
        # Stopping a local process group cannot prove the remote inference was
        # cancelled. Expose both facts without treating an unknown turn as safe
        # to replay through another CLI process.
        return self._cancellations.get(request_id, {
            "state": "unknown", "confirmed": False,
            "reason": "no active local process registration for this request"})

    def _run(self, actual, *, input, cwd, request):
        from ..eal.native_certification import process_identity
        from ..eal.scenes.native import terminate_owned_process_group

        request_id = request.metadata.get("request_id", "untracked")
        response_wait = self._response_wait_policy(request)
        effective_timeout = None if response_wait else self.timeout_s
        artifact_dir = Path(request.metadata.get("request_artifact_dir", cwd))
        registration = artifact_dir / "process_registration.json"
        self._write_audit_file(registration, json.dumps({"schema": "fede.provider.process.v1",
            "request_id": request_id, "state": "submitted", "command": actual,
            "timeout_seconds": effective_timeout, "configured_timeout_seconds": self.timeout_s,
            "response_wait_policy": response_wait, "requested_model": request.model or self.model_id,
            "cwd": cwd}, indent=2) + "\n")
        process, timed_out, launched_identity, cleaned = None, False, None, False
        with _interruptible_provider_wait():
            try:
                with timing_span("provider.cli_process_spawn", category="provider_local"):
                    process = subprocess.Popen(actual, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True, env=os.environ.copy(), cwd=cwd,
                        start_new_session=True)
                try:
                    launched_identity = process_identity(process.pid)
                except FileNotFoundError:
                    pass
                self._write_audit_file(artifact_dir / "process.json", json.dumps({
                    "request_id": request_id, "identity": launched_identity,
                    "owned_process_group": process.pid}, indent=2) + "\n")
                try:
                    with timing_span("provider.cli_process_wait", category="provider_wait",
                            includes_local_process_and_remote_service=True) as wait_span:
                        wait_span["metrics"].update(first_cli_event_seconds=None,
                            time_to_first_token_seconds=None, dns_seconds=None, tcp_connect_seconds=None,
                            tls_seconds=None, server_queue_seconds=None, inference_seconds=None,
                            unavailable_reason="opaque CLI; stdout is collected at process completion")
                        stdout, stderr = process.communicate(input=input, timeout=effective_timeout)
                except subprocess.TimeoutExpired as timeout:
                    timed_out = True
                    terminate_owned_process_group(process, grace_s=.25)
                    cleaned = True
                    tail, _ = process.communicate(timeout=1.)
                    if self._pure_generation(request):
                        self._audit_events(tail or timeout.stdout, request, artifact_dir,
                                           require_complete=False, reject=False)
                    self._cancellations[request_id] = {
                        "state": "unknown", "confirmed": False, "local_process_group_stopped": True,
                        "owned_process_group": process.pid, "downstream_turn_state": "unknown"}
                    raise
                terminate_owned_process_group(process, grace_s=.25)
                cleaned = True
                return subprocess.CompletedProcess(actual, process.returncode, stdout, stderr)
            except BaseException:
                if process is not None and not cleaned:
                    terminate_owned_process_group(process, grace_s=.25)
                    cleaned = True
                    self._cancellations[request_id] = {
                        "state": "unknown", "confirmed": False, "local_process_group_stopped": True,
                        "owned_process_group": process.pid, "downstream_turn_state": "unknown"}
                raise
            finally:
                # EDQUOT must stop the affected write, not trigger another write
                # or a storage fallback from within cleanup.
                import sys
                exception = sys.exc_info()[1]
                if not (isinstance(exception, OSError) and exception.errno == 122):
                    self._write_audit_file(artifact_dir / "process_termination.json", json.dumps({
                        "request_id": request_id, "identity": launched_identity,
                        "returncode": process.returncode if process else None, "timed_out": timed_out,
                        "downstream_turn_state": "unknown" if timed_out else "completed" if process and process.returncode == 0 else "unknown",
                        "local_process_group_stopped": cleaned,
                        **({"error_type": type(exception).__name__, "reason": scrub_secrets(str(exception))}
                           if exception is not None else {}),
                    }, indent=2) + "\n")

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        policy = self._capacity_retry_policy(request)
        self._response_wait_policy(request)
        return self._generate_with_capacity_wait(request, policy) if policy is not None else self._generate_once(request)

    def _generate_once(self, request: GenerationRequest) -> GenerationResponse:
        with timing_span("provider.codex_attempt", category="provider",
                requested_model_id=request.model or self.model_id):
            return self._generate_once_impl(request)

    def _generate_once_impl(self, request: GenerationRequest) -> GenerationResponse:
        started = time.monotonic()
        audit_directory = self._audit_directory(request)
        run_request = (replace(request, metadata={**request.metadata,
            "request_artifact_dir": str(audit_directory),
            "_codex_audit_request_sha256": request.metadata.get("_codex_audit_request_sha256", request.cache_key()),
            "request_id": request.metadata.get("request_id", request.cache_key())})
            if audit_directory is not None else request)
        audit = None
        try:
            with tempfile.TemporaryDirectory(prefix="fede-codex-", dir=audit_directory) as temp:
                with timing_span("provider.cli_input_assembly", category="provider_local") as assembly:
                    prompt, image_paths = self._message_inputs(request.messages, temp)
                    actual = self._command_for_request(request, image_paths, temp)
                    assembly["metrics"].update(prompt_characters=len(prompt), image_count=len(image_paths))
                output_path = None
                if "--output-last-message" in actual:
                    output_index = actual.index("--output-last-message") + 1
                    if output_index < len(actual):
                        output_path = actual[output_index]
                completed = self._run(actual, input=prompt, cwd=temp, request=run_request)
                text = Path(output_path).read_text() if output_path and os.path.exists(output_path) else ""
                rejection = (self._explicit_capacity_rejection(completed.stdout, output_text=text)
                    if self._capacity_retry_policy(request) is not None else None)
                if audit_directory is not None:
                    stderr = completed.stderr or ""
                    self._write_audit_file(audit_directory / "stderr.log", scrub_secrets(stderr))
                    self._write_audit_file(audit_directory / "cli_completion.json", json.dumps({
                        "returncode": completed.returncode, "requested_model": request.model or self.model_id,
                        "original_stderr_sha256": "sha256:" + hashlib.sha256(stderr.encode()).hexdigest(),
                        "wall_seconds": time.monotonic() - started,
                        "known_capacity_rejection_before_execution": rejection is not None}, indent=2) + "\n")
                if rejection is not None:
                    if audit_directory is not None:
                        audit = self._audit_events(completed.stdout, run_request, audit_directory,
                            require_complete=False, capacity_rejection=True)
                        rejection["pure_generation_audit_ref"] = str(audit_directory / "codex_tool_audit.json")
                    raise _CapacityRejectedBeforeExecution(rejection)
                if audit_directory is not None:
                    with timing_span("provider.cli_event_audit", category="provider_local"):
                        audit = self._audit_events(completed.stdout, run_request, audit_directory)
                text = text if output_path and os.path.exists(output_path) else completed.stdout
        except subprocess.TimeoutExpired as exc:
            raise ProviderTimeout("codex CLI timed out") from exc
        except OSError as exc:
            if exc.errno == 122:
                raise
            raise ProviderError(f"cannot run codex CLI: {exc}") from exc
        if completed.returncode:
            stderr = scrub_secrets(completed.stderr)[-500:]
            raise ProviderError(f"codex CLI exited {completed.returncode}: {stderr}")
        with timing_span("provider.response_parse", category="provider_local", provider="CodexCLIProvider"):
            return self._decode_response(completed, text, prompt, request, started, audit)

    def _decode_response(self, completed, text, prompt, request, started, audit):
        text = text.strip()
        # Some CLI versions emit one JSON envelope; accept it while retaining
        # plain text support for local wrappers and test fakes.
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                text = str(parsed.get("text", parsed.get("output", parsed.get("message", text))))
        except json.JSONDecodeError:
            pass
        # Account against the exact flattened prompt sent to Codex.  Using
        # ``request.prompt`` here would stringify the original multimodal list
        # and charge the embedded base64 image bytes as input tokens.
        exact_usage = self._usage_from_events(completed.stdout)
        usage = exact_usage if exact_usage is not None else {
            "input_tokens": len(prompt.split()), "output_tokens": len(text.split())}
        result = response_from_text(text, request, model_id=request.model or self.model_id)
        observed_model = self._reported_model_from_events(completed.stdout)
        return GenerationResponse(
            result.text,
            result.model_id,
            usage,
            time.monotonic() - started,
            raw={"returncode": completed.returncode, "usage_source": "codex_turn_completed" if exact_usage is not None else "estimated_whitespace_units",
                 "usage_is_exact": exact_usage is not None,
                 "reported_model_id": observed_model,
                 "fede_timing": {"requested_model_id": request.model or self.model_id,
                    "returned_model_id": observed_model,
                    "returned_model_identity_source": "cli_lifecycle_event" if observed_model else "unavailable_from_cli",
                    "cli_attempt_wall_seconds": time.monotonic() - started,
                    "first_cli_event_seconds": None, "time_to_first_token_seconds": None,
                    "dns_seconds": None, "tcp_connect_seconds": None, "tls_seconds": None,
                    "server_queue_seconds": None, "inference_seconds": None,
                    "unavailable_reason": "opaque CLI; stdout is collected at process completion"},
                 **({"pure_generation_audit": audit} if audit is not None else {})},
            cache_hit=False,
        )
