#!/usr/bin/env python3
"""OpenAI-compatible relay from ASPIRE's HTTP client to Codex CLI.

This is a bounded local-trial bridge. It runs Codex in a clean temporary
directory, binds model/reasoning explicitly, and stores request metadata under
the caller-provided formal output root. The default transport reuses one local
app-server process, but starts a new ephemeral conversation for EVERY HTTP
request. Ensemble samples are never coalesced, cached, or given shared history.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fede.providers.reliable import RequestJournal


class RelayAdmissionError(RuntimeError):
    """The bounded queue did not dispatch this request."""


class RelayRateLimitError(RuntimeError):
    """A native provider event reported throttling; no inference is replayed."""


def _native_http_status(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"httpStatusCode", "statusCode"} and type(item) is int:
                return item
            found = _native_http_status(item)
            if found is not None:
                return found
    return None


def _append_jsonl(path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _request_timeout(maximum, header):
    requested = maximum if header is None else float(header)
    if not math.isfinite(requested) or requested <= 0:
        raise ValueError("request timeout must be positive and finite")
    return min(maximum, requested)


def _suffix(mime: str) -> str:
    return {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg",
            "image/webp": ".webp"}.get(mime.lower(), ".bin")


def _flatten(messages: list[dict[str, Any]], root: Path) -> tuple[str, list[str], int]:
    lines: list[str] = []
    images: list[str] = []
    image_bytes = 0
    index = 0

    def add(url: str, mime: str | None = None) -> None:
        nonlocal index, image_bytes
        if not isinstance(url, str) or not url.startswith("data:"):
            lines.append("[image attachment unavailable: non-local URL]")
            return
        header, sep, payload = url.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("image attachment is not a base64 data URI")
        parts = header[5:].split(";")
        uri_mime = parts[0] if parts and "/" in parts[0] else None
        mime_value = mime or uri_mime or "application/octet-stream"
        try:
            data = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("invalid base64 image attachment") from exc
        if not data:
            raise ValueError("empty image attachment")
        index += 1
        path = root / f"input_{index:03d}{_suffix(mime_value)}"
        path.write_bytes(data)
        images.append(str(path))
        image_bytes += len(data)
        lines.append(f"[image attachment {index}: {path.name}]")

    for message in messages:
        lines.append(f"{message.get('role', 'user')}:")
        content = message.get("content", "")
        if isinstance(content, str):
            lines.append(content)
            continue
        if not isinstance(content, list):
            lines.append(str(content))
            continue
        for part in content:
            if isinstance(part, str):
                lines.append(part)
                continue
            if not isinstance(part, dict):
                lines.append(str(part))
                continue
            kind = part.get("type")
            if kind == "text":
                lines.append(str(part.get("text", "")))
            elif kind == "image_url":
                value = part.get("image_url")
                add(value.get("url") if isinstance(value, dict) else value)
            elif kind in {"image", "input_image"}:
                value = part.get("image_url") or part.get("url")
                if value:
                    add(value, part.get("mime_type") or part.get("mimeType"))
                elif part.get("data"):
                    mime = part.get("mime_type") or part.get("mimeType") or "application/octet-stream"
                    add(f"data:{mime};base64,{part['data']}", mime)
                else:
                    lines.append("[image attachment unavailable: missing data]")
            else:
                lines.append(str({k: v for k, v in part.items() if k not in {"data", "image_url"}}))
    return "\n".join(lines), images, image_bytes


class AppServerTransport:
    """One warm JSON-RPC process; isolated inference for each HTTP request.

    ASPIRE executes the returned program in its own simulator. Offering Codex
    shell/environment tools here makes the model try those simulator APIs in
    the relay process, which both wastes time and changes the benchmark input.
    ``environments=[]`` disables that extra execution environment. The original
    ASPIRE system text replaces the coding-agent base instructions verbatim.
    """

    def __init__(self, output_root: Path, *, model: str, effort: str, abort_on_rate_limit=False):
        self.model, self.effort = model, effort
        self.abort_on_rate_limit = bool(abort_on_rate_limit)
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.pending: dict[int, queue.Queue] = {}
        self.threads: dict[str, queue.Queue] = {}
        self.counter = 0
        self.closed = False
        runtime = output_root / "_runtime" / uuid.uuid4().hex
        runtime.mkdir(parents=True)
        # Isolate config/plugins/skills from the research model request while
        # reusing the already-authorized account. No token is read or copied.
        auth = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
        if not auth.is_file():
            raise RuntimeError("Codex auth.json is unavailable for the relay account")
        (runtime / "auth.json").symlink_to(auth.resolve())
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("CODEX_")}
        environment["CODEX_HOME"] = str(runtime)
        self.command = ["codex", "app-server", "--listen", "stdio://"]
        # Keep the provider bridge separate from the caller's CaP tool layer.
        # These are supported local CLI feature switches, not model changes.
        for feature in ("apps", "multi_agent", "shell_tool", "image_generation",
                        "computer_use", "browser_use", "skill_search", "hooks", "goals"):
            self.command.extend(["--disable", feature])
        self.command.extend(["--enable", "skip_host_skill_discovery"])
        self.runtime = runtime
        self.started_unix = time.time()
        self.stderr = (runtime / "app-server.stderr.txt").open("w")
        started = time.monotonic()
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.stderr, text=True, bufsize=1, env=environment,
                                     cwd=runtime, start_new_session=True)
        self._lifecycle("starting")
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.rpc("initialize", {"clientInfo": {"name": "fede_aspire_relay",
                 "title": "FEDE ASPIRE inference relay", "version": "2"},
                 "capabilities": {"experimentalApi": True}}, timeout=30)
        self._write({"method": "initialized", "params": {}})
        self.startup_s = time.monotonic() - started
        self._lifecycle("ready")

    def _lifecycle(self, status):
        value = {"status": status, "pid": self.proc.pid,
                 "parent_pid": os.getpid(), "process_group": self.proc.pid,
                 "started_unix": self.started_unix, "updated_unix": time.time(),
                 "returncode": self.proc.poll(), "closed": self.closed}
        (self.runtime / "process.json").write_text(json.dumps(value, indent=2) + "\n")

    def health(self):
        return {"running": not self.closed and self.proc.poll() is None and self.reader.is_alive(),
                "pid": self.proc.pid, "returncode": self.proc.poll(),
                "closed": self.closed, "reader_alive": self.reader.is_alive(),
                "runtime": str(self.runtime)}

    def _write(self, value):
        # Pipe backpressure must not prevent the reader from routing responses.
        # In particular, never hold the pending/thread-map lock during flush.
        with self.write_lock:
            if self.closed or self.proc.poll() is not None:
                raise RuntimeError(f"Codex app-server is not running (pid={self.proc.pid}, returncode={self.proc.poll()}, closed={self.closed})")
            self.proc.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()

    def rpc(self, method, params, *, timeout=30):
        target = queue.Queue()
        with self.lock:
            self.counter += 1
            request_id = self.counter
            self.pending[request_id] = target
        try:
            self._write({"id": request_id, "method": method, "params": params})
            response = target.get(timeout=timeout)
            if "error" in response:
                raise RuntimeError(f"{method}: {response['error']}")
            return response.get("result", {})
        except queue.Empty as exc:
            raise TimeoutError(f"Codex app-server {method} timed out") from exc
        finally:
            with self.lock:
                self.pending.pop(request_id, None)

    def _read(self):
        try:
            for line in self.proc.stdout:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "id" in value and "method" not in value:
                    with self.lock:
                        target = self.pending.get(value["id"])
                    if target:
                        target.put(value)
                    continue
                params = value.get("params", {})
                with self.lock:
                    target = self.threads.get(params.get("threadId"))
                if target:
                    target.put(value)
                # There should be no local tools in inference-only threads.
                # Fail a surprise request explicitly instead of hanging.
                if "id" in value and "method" in value:
                    self._write({"id": value["id"], "error": {"code": -32601,
                                 "message": "Relay inference has no local tools"}})
        finally:
            self._lifecycle("output_closed")
            failure = {"error": f"Codex app-server output closed (pid={self.proc.pid}, returncode={self.proc.poll()})"}
            with self.lock:
                targets = list(self.pending.values()) + list(self.threads.values())
            for target in targets:
                target.put(failure)

    def generate(self, payload, root, *, timeout):
        started = time.monotonic()
        journal = RequestJournal(root / "lifecycle.jsonl", root.name)
        journal.transition("submitted", timeout_s=timeout)
        messages = payload["messages"]
        systems = [str(row.get("content", "")) for row in messages
                   if row.get("role") == "system"]
        conversational = [row for row in messages if row.get("role") != "system"]
        prompt, images, image_bytes = _flatten(conversational, root)
        (root / "prompt.txt").write_text(prompt)
        system = "\n\n".join(systems)
        (root / "system.txt").write_text(system)
        try:
            thread = self.rpc("thread/start", {
                "model": self.model, "ephemeral": True, "cwd": str(root),
                "approvalPolicy": "never", "sandbox": "read-only",
                "baseInstructions": system, "developerInstructions": "",
                "environments": [], "dynamicTools": [],
                "config": {"model_reasoning_effort": self.effort},
            }, timeout=min(timeout, 30))["thread"]["id"]
        except Exception as exc:
            journal.transition("failed", phase="thread_start", request_not_submitted=True, error=str(exc))
            raise
        target = queue.Queue()
        with self.lock:
            self.threads[thread] = target
        turn_id = None
        events = []
        usage = None
        texts = []
        first_message_s = None
        try:
            inputs = [{"type": "text", "text": prompt}]
            inputs.extend({"type": "localImage", "path": path} for path in images)
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                journal.transition("failed", request_not_submitted=True,
                                   reason="request budget exhausted before turn/start")
                raise TimeoutError("Codex relay budget exhausted before inference dispatch")
            turn = self.rpc("turn/start", {"threadId": thread, "input": inputs,
                         "model": self.model, "effort": self.effort,
                         "summary": "none"}, timeout=min(remaining, 30))
            turn_id = turn["turn"]["id"]
            journal.transition("running", thread_id=thread, turn_id=turn_id)
            while True:
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Codex relay inference timed out")
                try:
                    event = target.get(timeout=remaining)
                except queue.Empty as exc:
                    raise TimeoutError("Codex relay inference timed out") from exc
                if "error" in event and "method" not in event:
                    raise RuntimeError(event["error"])
                method, params = event.get("method"), event.get("params", {})
                if method == "thread/tokenUsage/updated":
                    usage = params.get("tokenUsage", {}).get("total")
                elif method == "item/agentMessage/delta":
                    if first_message_s is None:
                        first_message_s = time.monotonic() - started
                elif method == "item/completed":
                    item = params.get("item", {})
                    if item.get("type") == "agentMessage":
                        texts.append(item)
                        events.append({"method": method, "item": item})
                    elif item.get("type") not in {"reasoning", "userMessage"}:
                        raise RuntimeError(f"Unexpected relay tool item: {item.get('type')}")
                elif method == "error":
                    observed = {"method": method, "params": params,
                        "observed_elapsed_s": time.monotonic() - started,
                        "output_observed": first_message_s is not None or bool(texts)}
                    events.append(observed)
                    _append_jsonl(root / "provider_events.jsonl", observed)
                    if _native_http_status(params.get("error")) == 429 and getattr(self, "abort_on_rate_limit", False):
                        raise RelayRateLimitError("native provider HTTP 429; request interrupted without replay")
                elif method == "turn/completed":
                    completed = params["turn"]
                    events.append({"method": method, "status": completed.get("status"),
                                   "error": completed.get("error")})
                    if completed.get("status") != "completed":
                        journal.transition("failed", native_turn_status=completed.get("status"),
                                           error=completed.get("error"))
                        raise RuntimeError(f"Codex turn {completed.get('status')}: {completed.get('error')}")
                    break
            finals = [item["text"] for item in texts if item.get("phase") == "final_answer"]
            reply = "\n".join(finals or [item["text"] for item in texts]).strip()
            if not reply:
                raise RuntimeError("Codex returned an empty relay answer")
            (root / "reply.txt").write_text(reply)
            journal.transition("completed", thread_id=thread, turn_id=turn_id,
                               wall_seconds=time.monotonic() - started)
            return reply, usage, {"transport": "app-server", "thread_id": thread,
                       "turn_id": turn_id, "duration_s": time.monotonic() - started,
                       "first_message_s": first_message_s, "image_count": len(images),
                       "image_bytes": image_bytes, "independent_ephemeral_request": True,
                       "local_environment_enabled": False, "returncode": 0}
        finally:
            failure = sys.exc_info()[1]
            quota_failed = isinstance(failure, OSError) and failure.errno == 122
            if not quota_failed:
                (root / "events.json").write_text(json.dumps(events, indent=2) + "\n")
            if turn_id and journal.state == "running":
                if not quota_failed:
                    journal.transition("cancel_requested", thread_id=thread, turn_id=turn_id)
                try:
                    acknowledgement = self.rpc("turn/interrupt", {"threadId": thread, "turnId": turn_id}, timeout=5)
                    # RPC acknowledgement only confirms delivery. Require an
                    # actual turn/completed event to claim cancellation.
                    cancel_deadline, terminal = time.monotonic() + 2., None
                    while time.monotonic() < cancel_deadline:
                        try:
                            event = target.get(timeout=max(.001, cancel_deadline - time.monotonic()))
                        except queue.Empty:
                            break
                        if event.get("method") == "turn/completed":
                            terminal = event.get("params", {}).get("turn", {}).get("status")
                            break
                    state = "cancelled" if terminal in {"interrupted", "cancelled"} else "completed" if terminal == "completed" else "unknown"
                    cancellation = {"cancellation_acknowledgement": acknowledgement,
                                    "cancellation_confirmed": state == "cancelled", "native_turn_status": terminal}
                    if not quota_failed:
                        journal.transition(state, **cancellation)
                    else:
                        self.quota_cancellation_memory = {"thread_id": thread, "turn_id": turn_id, **cancellation}
                except (RuntimeError, TimeoutError) as exc:
                    if not quota_failed:
                        journal.transition("unknown", cancellation_confirmed=False, cancellation_error=str(exc))
                    else:
                        self.quota_cancellation_memory = {"thread_id": thread, "turn_id": turn_id,
                            "cancellation_confirmed": False, "cancellation_error": str(exc)}
            elif journal.state == "submitted" and not quota_failed:
                journal.transition("unknown", reason="turn/start response missing; turn identity unavailable",
                                   cancellation_confirmed=False, replay_allowed=False)
            try:
                self.rpc("thread/unsubscribe", {"threadId": thread}, timeout=5)
            except (RuntimeError, TimeoutError):
                pass
            with self.lock:
                self.threads.pop(thread, None)

    def close(self):
        with self.lock:
            self.closed = True
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.stderr.close()
        self._lifecycle("stopped")


class TransportManager:
    """Restart only an idle dead process, never retry a submitted inference.

    Transport recovery consumes the original HTTP/trial wall-clock budget.
    A child dying while requests are active fails those requests and remains
    an infrastructure event; this manager never resends their turn/start.
    """

    def __init__(self, root: Path, *, model: str, effort: str, max_inflight=None,
                 max_queued=None, abort_on_rate_limit=False):
        self.root, self.model, self.effort = root, model, effort
        self.lock = threading.Lock()
        self.inflight = 0
        self.restarts = 0
        if max_inflight is not None and (type(max_inflight) is not int or not 1 <= max_inflight <= 16):
            raise ValueError("model request concurrency must be 1..16")
        self.max_inflight, self.queued = max_inflight, 0
        if max_queued is not None and (type(max_queued) is not int or not 0 <= max_queued <= 256):
            raise ValueError("waiting model requests must be bounded to 0..256")
        self.max_queued = max_queued
        self.admission = threading.BoundedSemaphore(max_inflight) if max_inflight is not None else None
        self.transport_options = {"abort_on_rate_limit": True} if abort_on_rate_limit else {}
        self.transport = AppServerTransport(root, model=model, effort=effort, **self.transport_options)

    @property
    def command(self):
        return self.transport.command

    @property
    def startup_s(self):
        return self.transport.startup_s

    def _ready_locked(self):
        status = self.transport.health()
        if not status["running"]:
            if self.inflight:
                raise RuntimeError(f"Codex app-server died with {self.inflight} requests active: {status}")
            previous = status
            self.transport.close()
            self.transport = AppServerTransport(self.root, model=self.model, effort=self.effort, **self.transport_options)
            self.restarts += 1
            with (self.root / "transport_restarts.jsonl").open("a") as stream:
                stream.write(json.dumps({"at_unix": time.time(), "previous": previous,
                    "replacement": self.transport.health(), "restarts": self.restarts,
                    "inference_requests_replayed": 0}) + "\n")
        return self.transport

    def health(self):
        with self.lock:
            transport = self._ready_locked()
            return {**transport.health(), "inflight": self.inflight, "restarts": self.restarts,
                    "queued": self.queued, "max_inflight": self.max_inflight, "max_queued": self.max_queued}

    def generate(self, payload, root, *, timeout):
        started = time.monotonic()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        journal = RequestJournal(root / "queue_lifecycle.jsonl", root.name)
        journal.transition("submitted", timeout_seconds=timeout, max_inflight=self.max_inflight)
        acquired, dispatched, waiting = False, False, False
        try:
            acquired = self.admission.acquire(blocking=False) if self.admission else True
            if not acquired:
                with self.lock:
                    if self.max_queued is not None and self.queued >= self.max_queued:
                        journal.transition("failed", request_not_submitted=True, reason="bounded queue is full")
                        raise RelayAdmissionError("model request queue is full before dispatch")
                    self.queued += 1
                    waiting = True
                acquired = self.admission.acquire(timeout=max(0., timeout))
                with self.lock:
                    self.queued -= 1
                    waiting = False
            if not acquired:
                journal.transition("failed", request_not_submitted=True, queue_wall_seconds=time.monotonic()-started)
                raise RelayAdmissionError("model request queue exhausted its bounded deadline")
            with self.lock:
                transport = self._ready_locked()
                self.inflight += 1
                dispatched = True
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                journal.transition("failed", request_not_submitted=True, queue_wall_seconds=time.monotonic()-started)
                raise RelayAdmissionError("transport startup exhausted request budget before inference")
            queue_wall = time.monotonic() - started
            journal.transition("running", queue_wall_seconds=queue_wall, remaining_seconds=remaining)
            try:
                result = transport.generate(payload, root, timeout=remaining)
            except Exception as exc:
                if not (isinstance(exc, OSError) and exc.errno == 122):
                    journal.transition("unknown", error_type=type(exc).__name__, automatic_replay=False)
                raise
            journal.transition("completed", queue_wall_seconds=queue_wall,
                               request_wall_seconds=time.monotonic() - started)
            result[2]["queue_wall_seconds"] = queue_wall
            result[2]["total_request_wall_seconds"] = time.monotonic() - started
            result[2]["model_max_inflight"] = self.max_inflight
            return result
        except Exception as exc:
            if journal.state == "submitted":
                journal.transition("failed", request_not_submitted=True, error_type=type(exc).__name__)
            raise
        finally:
            with self.lock:
                if dispatched:
                    self.inflight -= 1
                if waiting:
                    self.queued -= 1
            if acquired and self.admission:
                self.admission.release()

    def close(self):
        with self.lock:
            self.transport.close()


def _usage(value, prompt, reply):
    if value is not None:
        return {"prompt_tokens": value.get("inputTokens", 0),
                "completion_tokens": value.get("outputTokens", 0),
                "total_tokens": value.get("totalTokens", 0),
                "prompt_tokens_details": {"cached_tokens": value.get("cachedInputTokens", 0)},
                "completion_tokens_details": {"reasoning_tokens": value.get("reasoningOutputTokens", 0)}}
    return {"prompt_tokens": len(prompt.split()), "completion_tokens": len(reply.split()),
            "total_tokens": len(prompt.split()) + len(reply.split())}


class RelayHandler(BaseHTTPRequestHandler):
    server_version = "codex-openai-relay/2"

    def do_GET(self) -> None:
        if urlparse(self.path).path in {"/health", "/v1/models"}:
            try:
                transport = self.server.transport.health() if self.server.transport else {"running": True}
                self._send(200, {"status": "ok", "model": self.server.model_id,
                                 "reasoning_effort": self.server.reasoning_effort,
                                 "transport": self.server.transport_name,
                                 "transport_health": transport,
                                 "request_timeout_seconds": self.server.timeout_s,
                                 "upstream_http_timeout_seconds": getattr(self.server, "upstream_timeout_s", None),
                                 "response_reserve_seconds": getattr(self.server, "response_reserve_s", None)})
            except Exception as exc:  # noqa: BLE001 - health reports transport failures.
                self._send(503, {"status": "unavailable", "error": str(exc)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if getattr(self.server, "quota_exhausted", False):
            self._send(507, {"error": "storage quota exhausted; dispatch stopped"})
            return
        if urlparse(self.path).path not in {"/chat/completions", "/v1/chat/completions"}:
            self._send(404, {"error": "not found"})
            return
        root = None
        started = time.monotonic()
        try:
            length = int(self.headers.get("content-length", "0"))
            payload = json.loads(self.rfile.read(length))
            messages = payload.get("messages")
            if not isinstance(messages, list):
                raise TypeError("messages must be a list")
            request_timeout = _request_timeout(self.server.timeout_s,
                self.headers.get("X-FEDE-Request-Timeout-Seconds"))
            # Ensemble requests arrive concurrently; a timestamp+PID name can
            # collide within the same millisecond and make the official client
            # retry a request that was never dispatched.
            diagnostic = self.headers.get("X-FEDE-Diagnostic-Request") == "1"
            request_parent = getattr(self.server, "diagnostic_output_root", None) if diagnostic else self.server.output_root
            if request_parent is None:
                raise ValueError("diagnostic requests require an explicitly configured diagnostic output root")
            self._diagnostic_request = diagnostic
            root = request_parent / f"request_{time.time_ns()}_{uuid.uuid4().hex}"
            root.mkdir(parents=True, exist_ok=False)
            prompt, images, image_bytes = _flatten(messages, root)
            request_meta = {"model_requested": payload.get("model"),
                            "model_used": self.server.model_id,
                            "reasoning_effort": self.server.reasoning_effort,
                            "temperature": payload.get("temperature"),
                            "max_tokens": payload.get("max_tokens", payload.get("max_completion_tokens")),
                            "message_count": len(messages), "prompt_chars": len(prompt),
                            "image_count": len(images), "image_bytes": image_bytes}
            request_meta["effective_request_timeout_seconds"] = request_timeout
            (root / "request_meta.json").write_text(json.dumps(request_meta, indent=2) + "\n")
            if self.server.transport is not None:
                text, actual_usage, timing = self.server.transport.generate(payload, root,
                                                        timeout=request_timeout)
                timing["command"] = self.server.transport.command
            else:
                reply_path = root / "reply.txt"
                command = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                           "--skip-git-repo-check", "-s", "danger-full-access", "-C", str(root),
                           "--output-last-message", str(reply_path), "--model", self.server.model_id,
                           "-c", f'model_reasoning_effort="{self.server.reasoning_effort}"',
                           "-c", 'approval_policy="never"']
                for path in images:
                    command.extend(["--image", path])
                proc = subprocess.run(command, input=prompt, text=True, capture_output=True,
                                      timeout=request_timeout, check=False, cwd=root,
                                      env=os.environ.copy())
                text = reply_path.read_text() if reply_path.is_file() else proc.stdout
                (root / "stderr.txt").write_text(proc.stderr)
                (root / "stdout.txt").write_text(proc.stdout)
                timing = {"command": command, "returncode": proc.returncode,
                          "duration_s": time.monotonic() - started, "transport": "cli"}
                actual_usage = None
                if proc.returncode != 0:
                    raise RuntimeError(f"codex exited {proc.returncode}: {proc.stderr[-500:]}")
            timing["usage_source"] = "provider" if actual_usage is not None else "estimated_words"
            (root / "command.json").write_text(json.dumps(timing, indent=2) + "\n")
            response = {"id": f"codex-relay-{root.name}", "object": "chat.completion",
                        "model": self.server.model_id, "choices": [{"index": 0,
                        "message": {"role": "assistant", "content": text.strip()},
                        "finish_reason": "stop"}],
                        "usage": _usage(actual_usage, prompt, text)}
            (root / "response_meta.json").write_text(json.dumps(response, indent=2) + "\n")
            self._send(200, response)
        except Exception as exc:  # noqa: BLE001 - HTTP response preserves provider failures.
            if isinstance(exc, OSError) and exc.errno == 122:
                self.server.quota_exhausted = True
                self._send(507, {"error": "storage quota exhausted; dispatch stopped", "automatic_replay": False})
                return
            if root is not None:
                (root / "error.json").write_text(json.dumps({"type": type(exc).__name__,
                    "message": str(exc), "duration_s": time.monotonic() - started}, indent=2) + "\n")
            state = "not_submitted" if isinstance(exc, RelayAdmissionError) else "unknown"
            if root is not None and (root / "lifecycle.jsonl").is_file():
                try:
                    state = json.loads((root / "lifecycle.jsonl").read_text().splitlines()[-1])["state"]
                except (KeyError, json.JSONDecodeError, IndexError):
                    pass
            self._send(429 if isinstance(exc, (RelayAdmissionError, RelayRateLimitError)) else 500,
                       {"error": {"message": str(exc), "type": type(exc).__name__},
                        "request_state": state, "automatic_replay": False})

    def _send(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except BrokenPipeError:
            # The official client may cancel a timed-out/retried request after
            # Codex has completed; the request artifact remains authoritative.
            return

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "quota_exhausted", False):
            return
        if getattr(self, "_diagnostic_request", False):
            with (self.server.diagnostic_output_root / "http.log").open("a") as handle:
                handle.write(fmt % args + "\n")
            return
        print(fmt % args, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--diagnostic-output-root", type=Path)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--transport", choices=["app-server", "cli"], default="app-server")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-inflight", type=int)
    parser.add_argument("--max-queued", type=int)
    parser.add_argument("--upstream-http-timeout", type=float)
    parser.add_argument("--response-reserve", type=float, default=20.)
    parser.add_argument("--abort-on-provider-429", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("relay request timeout must be positive and finite")
    if shutil.which("codex") is None:
        raise SystemExit("codex executable not found")
    args.output_root.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), RelayHandler)
    server.model_id = args.model
    server.reasoning_effort = args.reasoning_effort
    if args.upstream_http_timeout is not None and not 0 < args.response_reserve < args.upstream_http_timeout:
        raise ValueError("response reserve must fit the upstream HTTP timeout")
    server.timeout_s = min(args.timeout, args.upstream_http_timeout - args.response_reserve) if args.upstream_http_timeout is not None else args.timeout
    server.upstream_timeout_s, server.response_reserve_s = args.upstream_http_timeout, args.response_reserve
    server.output_root = args.output_root.resolve()
    server.diagnostic_output_root = args.diagnostic_output_root.resolve() if args.diagnostic_output_root else None
    if server.diagnostic_output_root:
        server.diagnostic_output_root.mkdir(parents=True, exist_ok=True)
    server.transport_name = args.transport
    server.transport = (TransportManager(server.output_root, model=args.model,
                        effort=args.reasoning_effort, max_inflight=args.max_inflight,
                        max_queued=args.max_queued,
                        abort_on_rate_limit=args.abort_on_provider_429) if args.transport == "app-server" else None)
    print(json.dumps({"status": "ready", "port": args.port, "model": args.model,
                      "reasoning_effort": args.reasoning_effort,
                      "output_root": str(server.output_root), "transport": args.transport,
                      "startup_s": server.transport.startup_s if server.transport else None}), flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if server.transport:
            server.transport.close()


if __name__ == "__main__":
    main()
