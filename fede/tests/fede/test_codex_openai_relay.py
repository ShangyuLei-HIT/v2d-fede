"""Relay lifecycle boundaries: independent requests and no inference replay."""
from __future__ import annotations

import json
import threading
from typing import ClassVar

import pytest

from tools.fede import codex_openai_relay as relay


class FakeTransport:
    instances: ClassVar[list] = []

    def __init__(self, root, *, model, effort):
        self.root, self.model, self.effort = root, model, effort
        self.running = True
        self.closed = False
        self.pid = len(self.instances) + 1
        self.calls = 0
        self.instances.append(self)

    def health(self):
        return {"running": self.running, "pid": self.pid, "returncode": None if self.running else -15}

    def generate(self, payload, root, *, timeout):
        self.calls += 1
        assert timeout > 0
        if payload.get("die"):
            self.running = False
            raise RuntimeError("provider child died during inference")
        return "answer", {}, {"pid": self.pid}

    def close(self):
        self.closed = True
        self.running = False


@pytest.fixture
def manager(tmp_path, monkeypatch):
    FakeTransport.instances = []
    monkeypatch.setattr(relay, "AppServerTransport", FakeTransport)
    value = relay.TransportManager(tmp_path, model="gpt-6.1-sol", effort="medium")
    yield value
    value.close()


def test_idle_dead_process_restarts_and_records_no_replayed_inference(manager):
    old = manager.transport
    old.running = False
    status = manager.health()
    assert status["running"] and status["pid"] != old.pid
    assert old.closed and status["restarts"] == 1
    log = json.loads((manager.root / "transport_restarts.jsonl").read_text())
    assert log["inference_requests_replayed"] == 0
    assert old.calls == manager.transport.calls == 0


def test_active_dead_process_cannot_restart(manager):
    old = manager.transport
    old.running = False
    manager.inflight = 1
    with pytest.raises(RuntimeError, match="1 requests active"):
        manager.health()
    assert manager.transport is old and manager.restarts == 0
    manager.inflight = 0


def test_failed_submitted_inference_is_never_automatically_replayed(manager, tmp_path):
    old = manager.transport
    with pytest.raises(RuntimeError, match="during inference"):
        manager.generate({"die": True}, tmp_path, timeout=10)
    assert manager.inflight == 0 and old.calls == 1
    assert manager.restarts == 0 and len(FakeTransport.instances) == 1
    # A later independent HTTP request may use a fresh idle transport.
    assert manager.generate({}, tmp_path / "next-request", timeout=10)[0] == "answer"
    assert old.calls == 1 and manager.transport.calls == 1


def test_each_generation_starts_a_new_ephemeral_thread_and_preserves_system(tmp_path):
    transport = object.__new__(relay.AppServerTransport)
    transport.model, transport.effort = "gpt-6.1-sol", "medium"
    transport.lock = threading.Lock()
    transport.threads = {}
    starts = []

    def rpc(method, params, **kwargs):
        if method == "thread/start":
            starts.append(params)
            return {"thread": {"id": f"thread-{len(starts)}"}}
        if method == "turn/start":
            target = transport.threads[params["threadId"]]
            target.put({"method": "item/completed", "params": {"item": {
                "type": "agentMessage", "phase": "final_answer", "text": "ANSWER"}}})
            target.put({"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {
                "total": {"inputTokens": 21, "outputTokens": 3, "totalTokens": 24}}}})
            target.put({"method": "turn/completed", "params": {"turn": {"status": "completed"}}})
            return {"turn": {"id": "turn"}}
        return {}

    transport.rpc = rpc
    request = {"messages": [{"role": "system", "content": "ORIGINAL ASPIRE SYSTEM"},
                            {"role": "user", "content": "TASK"}]}
    for index in range(2):
        root = tmp_path / str(index)
        root.mkdir()
        answer, usage, timing = transport.generate(request, root, timeout=5)
        assert answer == "ANSWER" and usage["totalTokens"] == 24
        assert timing["independent_ephemeral_request"]
    assert len(starts) == 2
    assert all(row["ephemeral"] and row["environments"] == [] and row["dynamicTools"] == [] for row in starts)
    assert all(row["baseInstructions"] == "ORIGINAL ASPIRE SYSTEM" for row in starts)
    assert transport.threads == {}


@pytest.mark.parametrize("confirmed", [True, False])
def test_timeout_records_interrupt_confirmation_without_replaying(tmp_path, confirmed):
    transport = object.__new__(relay.AppServerTransport)
    transport.model, transport.effort = "gpt-6.1-sol", "medium"
    transport.lock, transport.threads = threading.Lock(), {}
    calls = []

    def rpc(method, params, **kwargs):
        calls.append(method)
        if method == "thread/start":
            return {"thread": {"id": "thread"}}
        if method == "turn/start":
            return {"turn": {"id": "turn"}}
        if method == "turn/interrupt":
            if confirmed:
                transport.threads["thread"].put({"method": "turn/completed", "params": {
                    "turn": {"status": "interrupted"}}})
            else:
                raise TimeoutError("interrupt acknowledgement lost")
        return {}

    transport.rpc = rpc
    with pytest.raises(TimeoutError):
        transport.generate({"messages": [{"role": "user", "content": "task"}]}, tmp_path, timeout=.01)
    rows = [json.loads(line) for line in (tmp_path / "lifecycle.jsonl").read_text().splitlines()]
    assert [row["state"] for row in rows] == ["submitted", "running", "cancel_requested", "cancelled" if confirmed else "unknown"]
    assert calls.count("turn/start") == calls.count("turn/interrupt") == 1


def test_native_429_is_recorded_and_interrupted_without_waiting_request_timeout(tmp_path):
    import time
    transport = object.__new__(relay.AppServerTransport)
    transport.model, transport.effort = "gpt-6.1-sol", "medium"
    transport.lock, transport.threads = threading.Lock(), {}
    transport.abort_on_rate_limit = True
    calls = []

    def rpc(method, params, **kwargs):
        calls.append(method)
        if method == "thread/start":
            return {"thread": {"id": "thread"}}
        if method == "turn/start":
            transport.threads["thread"].put({"method": "error", "params": {
                "error": {"codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": 429}},
                          "additionalDetails": "429 Too Many Requests"}, "willRetry": True}})
            return {"turn": {"id": "turn"}}
        if method == "turn/interrupt":
            transport.threads["thread"].put({"method": "turn/completed", "params": {
                "turn": {"status": "interrupted"}}})
        return {}

    transport.rpc = rpc
    started = time.monotonic()
    with pytest.raises(relay.RelayRateLimitError):
        transport.generate({"messages": [{"role": "user", "content": "TASK"}]}, tmp_path, timeout=480.)
    assert time.monotonic() - started < 1.
    events = [json.loads(line) for line in (tmp_path / "provider_events.jsonl").read_text().splitlines()]
    assert len(events) == 1 and events[0]["output_observed"] is False
    lifecycle = [json.loads(line) for line in (tmp_path / "lifecycle.jsonl").read_text().splitlines()]
    assert lifecycle[-1]["state"] == "cancelled" and lifecycle[-1]["cancellation_confirmed"]
    assert calls.count("turn/start") == 1


def test_model_admission_cap_and_bounded_queue_keep_requests_independent(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    class SlowTransport(FakeTransport):
        active, peak = 0, 0
        lock = threading.Lock()

        def generate(self, payload, root, *, timeout):
            with self.lock:
                type(self).active += 1
                type(self).peak = max(type(self).peak, type(self).active)
            try:
                time.sleep(.08)
                return str(payload["sample"]), {}, {}
            finally:
                with self.lock:
                    type(self).active -= 1

    monkeypatch.setattr(relay, "AppServerTransport", SlowTransport)
    manager = relay.TransportManager(tmp_path, model="gpt-6.1-sol", effort="medium", max_inflight=2)
    try:
        def generate(index):
            return manager.generate({"sample": index}, tmp_path / f"request-{index}", timeout=2.)
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(generate, range(4)))
        assert SlowTransport.peak == 2
        assert {row[0] for row in replies} == {"0", "1", "2", "3"}
        assert max(row[2]["queue_wall_seconds"] for row in replies) >= .05
        assert manager.health()["inflight"] == manager.health()["queued"] == 0
    finally:
        manager.close()


def test_expired_queue_never_dispatches_or_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "AppServerTransport", FakeTransport)
    manager = relay.TransportManager(tmp_path, model="gpt-6.1-sol", effort="medium", max_inflight=1)
    manager.admission.acquire()
    try:
        with pytest.raises(relay.RelayAdmissionError):
            manager.generate({}, tmp_path / "expired", timeout=.01)
        assert manager.transport.calls == 0
        rows = [json.loads(line) for line in (tmp_path / "expired/queue_lifecycle.jsonl").read_text().splitlines()]
        assert rows[-1]["state"] == "failed" and rows[-1]["request_not_submitted"]
    finally:
        manager.admission.release()
        manager.close()


def test_stdin_backpressure_does_not_hold_response_routing_lock():
    entered, release = threading.Event(), threading.Event()

    class Input:
        def write(self, text):
            entered.set()
            assert release.wait(1.)
        def flush(self):
            pass

    class Process:
        stdin = Input()
        def poll(self):
            return None

    transport = object.__new__(relay.AppServerTransport)
    transport.lock, transport.write_lock = threading.Lock(), threading.Lock()
    transport.closed, transport.proc = False, Process()
    writer = threading.Thread(target=transport._write, args=({"method": "large-prompt"},))
    writer.start()
    try:
        assert entered.wait(1.)
        assert transport.lock.acquire(timeout=.1)
        transport.lock.release()
    finally:
        release.set()
        writer.join(1.)


def test_request_deadline_header_can_only_lower_the_frozen_server_cap():
    assert relay._request_timeout(480., None) == 480.
    assert relay._request_timeout(480., "1000") == 480.
    assert relay._request_timeout(480., "60") == 60.
    with pytest.raises(ValueError):
        relay._request_timeout(480., "nan")


def test_full_queue_rejects_before_model_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(relay, "AppServerTransport", FakeTransport)
    manager = relay.TransportManager(tmp_path, model="gpt-6.1-sol", effort="medium",
                                     max_inflight=1, max_queued=0)
    manager.admission.acquire()
    try:
        with pytest.raises(relay.RelayAdmissionError, match="full"):
            manager.generate({}, tmp_path / "full", timeout=480.)
        assert manager.transport.calls == 0 and manager.queued == 0
    finally:
        manager.admission.release()
        manager.close()
