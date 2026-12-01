from __future__ import annotations

import json
from typing import ClassVar
from urllib.error import HTTPError

import pytest

from fede.providers.base import BusyError, GenerationRequest, GenerationResponse, ProviderTimeout
from fede.providers.reliable import ReliableProvider, RetryPolicy


def states(root):
    return [[json.loads(line) for line in path.read_text().splitlines()]
            for path in sorted(root.glob("*/lifecycle.jsonl"))]


def test_429_has_bounded_backoff_and_distinct_request_ids(tmp_path):
    class Busy:
        timeout_s = 100.
        calls: ClassVar[list] = []

        def generate(self, request):
            self.calls.append(request.metadata["request_id"])
            exc = HTTPError("http://localhost", 429, "Busy", {}, None)
            raise BusyError("provider busy (HTTP 429)") from exc

    busy, delays = Busy(), []
    provider = ReliableProvider(busy, tmp_path, policy=RetryPolicy(max_attempts=3), sleeper=delays.append)
    with pytest.raises(BusyError):
        provider.generate(GenerationRequest())
    assert delays == [.5, 1.]
    assert len(set(busy.calls)) == 3
    assert provider.last_attempt_count == 3
    assert all([row["state"] for row in request] == ["submitted", "running", "failed"] for request in states(tmp_path))
    assert sum(request[0]["parent_request_id"] is None for request in states(tmp_path)) == 1


def test_500_is_unknown_and_never_replayed(tmp_path):
    class Unknown:
        calls = 0

        def generate(self, request):
            self.calls += 1
            raise BusyError("provider busy (HTTP 500)") from HTTPError("http://localhost", 500, "lost", {}, None)

    backend = Unknown()
    provider = ReliableProvider(backend, tmp_path, sleeper=lambda _: pytest.fail("500 must not back off/replay"))
    with pytest.raises(BusyError):
        provider.generate(GenerationRequest())
    assert backend.calls == 1
    assert states(tmp_path)[0][-1]["state"] == "unknown"


@pytest.mark.parametrize("confirmed", [False, True])
def test_timeout_attempts_downstream_cancel_and_records_confirmation(tmp_path, confirmed):
    class Slow:
        calls = 0
        cancellations: ClassVar[list] = []

        def generate(self, request):
            self.calls += 1
            raise ProviderTimeout("response lost")

        def cancel(self, request_id):
            self.cancellations.append(request_id)
            return {"state": "cancelled", "confirmed": confirmed}

    backend = Slow()
    with pytest.raises(ProviderTimeout):
        ReliableProvider(backend, tmp_path).generate(GenerationRequest())
    assert backend.calls == len(backend.cancellations) == 1
    assert [row["state"] for row in states(tmp_path)[0]] == [
        "submitted", "running", "cancel_requested", "cancelled" if confirmed else "unknown"]


def test_completed_response_has_durable_request_identity_and_real_usage(tmp_path):
    class Immediate:
        def generate(self, request):
            return GenerationResponse("OK", usage={"input_tokens": 17, "output_tokens": 3}, latency_s=12.)

    response = ReliableProvider(Immediate(), tmp_path).generate(GenerationRequest())
    assert response.request_id
    log = states(tmp_path)[0]
    assert log[-1]["state"] == "completed"
    assert log[-1]["usage"]["input_tokens"] == 17
    assert (tmp_path / response.request_id / "response.json").is_file()


def test_codex_timeout_stops_process_group_and_records_remote_unknown(tmp_path):
    import sys
    from pathlib import Path

    from fede.providers.codex_cli import CodexCLIProvider
    child_path = tmp_path / "owned-child.pid"
    script = (
        "import pathlib,subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid));time.sleep(60)"
    )
    backend = CodexCLIProvider(command=[sys.executable, "-c", script, str(child_path)], timeout_s=.5)
    with pytest.raises(ProviderTimeout):
        ReliableProvider(backend, tmp_path / "requests").generate(GenerationRequest())
    pid = int(child_path.read_text())
    stat = Path("/proc") / str(pid) / "stat"
    assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    log = states(tmp_path / "requests")[0]
    assert log[-1]["state"] == "unknown"
    assert log[-1]["cancellation_result"]["local_process_group_stopped"]
    termination = list((tmp_path / "requests").glob("*/process_termination.json"))
    assert len(termination) == 1
    assert json.loads(termination[0].read_text())["timed_out"]


def test_real_subprocess_latency_includes_wait_instead_of_response_parsing(tmp_path):
    import sys

    from fede.providers.codex_cli import CodexCLIProvider
    backend = CodexCLIProvider(command=[sys.executable, "-c", "import time;time.sleep(.04);print('OK')"])
    response = ReliableProvider(backend, tmp_path).generate(GenerationRequest())
    assert response.text == "OK"
    assert response.latency_s >= .04
    assert response.raw["usage_is_exact"] is False
