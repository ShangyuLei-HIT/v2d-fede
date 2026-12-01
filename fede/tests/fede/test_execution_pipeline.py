from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from fede import cli
from fede.execution import NativeExecutor

PROGRAM = '''PROGRAM = {"schema": "fede.program.v1"}
def block_00_wait(self):
    self.delay(1)
'''
RECOVERY_PROGRAM = '''PROGRAM = {"schema": "fede.program.v1", "recovery_strategy": "retry"}
def block_00_retry(self):
    self.delay(1)
'''


def _config():
    return {"backend": {"name": "robotwin2", "root": "/unused", "python": "/unused"},
            "generation": {"provider": "test-provider"},
            "execution": {"max_ticks_per_attempt": 15},
            "grader": {"sustain_checks": 50}, "recovery": {"max_depth": 2}}


def _cell(group="A", **options):
    return {"cell_id": "cell", "item_id": "item", "task": "stack_blocks_two", "seed": 7,
            "embodiment": "aloha-agilex", "split": "dev", "sample_idx": 0,
            "group": group, "options": {"candidate": {"program": PROGRAM, "usage": {}}, **options}}


class Sessions:
    def __init__(self, outcomes=(True,), *, mismatch=False):
        self.outcomes = list(outcomes)
        self.mismatch = mismatch
        self.sessions = []
        self.recordings = {}
        self.calls = []

    @asynccontextmanager
    async def factory(self):
        client = Client(self, len(self.sessions))
        self.sessions.append(client)
        yield client


class Client:
    def __init__(self, owner, index):
        self.owner, self.index = owner, index

    async def start_episode(self, spec):
        self.owner.calls.append((self.index, "start", spec))
        return {"status": "valid", "setup_digest": "same"}

    async def close_episode(self):
        self.owner.calls.append((self.index, "close", None))

    async def run_attempt(self, request):
        self.owner.calls.append((self.index, "run", request))
        success = self.owner.outcomes.pop(0)
        verdict = {"hb_strict": "success" if success else "fail",
                   "rt_native": "success" if success else "fail"}
        path = Path(request["out_dir"]) / "stream.npz"
        path.write_bytes(b"native-stream-placeholder")
        row = {"status": "valid", "attempt_id": request["attempt_id"],
               "stream_ref": str(path), "state_digest": "expected", "ticks": 10,
               "verdict": verdict, "settle": {"recorded": not success},
               "failure": None if success else {"type": "grasp_miss", "recoverable": True}}
        self.owner.recordings[str(path)] = row
        return row

    async def run_expert(self, request):
        return await self.run_attempt(request)

    async def replay(self, request):
        self.owner.calls.append((self.index, "replay", request))
        recorded = self.owner.recordings[request["stream_ref"]]
        return {"status": "valid", "digest_match": not self.owner.mismatch,
                "verdict": recorded["verdict"], "state_digest": "expected"}


def test_supplied_candidate_skips_provider_and_replays_in_fresh_worker(tmp_path):
    sessions = Sessions()
    executor = NativeExecutor(_config(), output=tmp_path, session_factory=sessions.factory)

    async def forbidden(*args, **kwargs):
        pytest.fail("a supplied candidate must not be regenerated")
    executor.generate = forbidden
    row = asyncio.run(executor.execute_cell(_cell(), tmp_path))
    assert row["status"] == "valid" and row["success"]
    assert len(sessions.sessions) == 2
    run = next(c for c in sessions.calls if c[1] == "run")
    replay = next(c for c in sessions.calls if c[1] == "replay")
    assert run[0] != replay[0]
    assert run[2]["program"] == PROGRAM
    assert "program" not in replay[2]
    assert row["attempts"][0]["verdict_source"] == "fresh_action_replay"
    assert row["attempts"][0]["replay"]["fresh_worker"] is True


def test_failed_replay_stays_invalid_and_keeps_original_execution(tmp_path):
    sessions = Sessions(mismatch=True)
    executor = NativeExecutor(_config(), output=tmp_path, session_factory=sessions.factory)
    row = asyncio.run(executor.execute_cell(_cell(), tmp_path))
    assert row["status"] == "infra_error" and not row["success"]
    assert row["attempts"][0]["execution_status"] == "valid"
    saved = json.loads((tmp_path / "attempt-000/execution.json").read_text())
    assert saved["status"] == "valid" and saved["verdict"]["hb_strict"] == "success"
    assert (tmp_path / "attempt-000/stream.npz").exists()


def test_reset_baseline_retains_failed_attempt_and_distinguishes_initial_success(tmp_path):
    sessions = Sessions((False, True))
    executor = NativeExecutor(_config(), output=tmp_path, session_factory=sessions.factory)
    row = asyncio.run(executor.execute_cell(_cell("A_k", max_attempts=2, reset_limit=2,
                                                  recovery=False), tmp_path))
    assert row["success"] and not row["initial_success"] and not row["recovered"]
    assert len(row["attempts"]) == 2
    assert row["attempts"][0]["outcome"] == "complete_fail"
    assert row["attempts"][1]["outcome"] == "first_success"
    assert len(sessions.sessions) == 4


def test_recovery_controller_calls_verified_recovery_helper(tmp_path, monkeypatch):
    sessions = Sessions((False,))
    executor = NativeExecutor(_config(), output=tmp_path, session_factory=sessions.factory)
    invoked = []

    async def generate(cell, output, *, feedback, token_budget=None):
        assert feedback["failure_type"] == "grasp_miss"
        assert token_budget > 0
        return {"program": RECOVERY_PROGRAM, "gate": {"ok": True}, "usage": {"input_tokens": 3}}

    async def recover(factory, spec, parent, program, output, **kwargs):
        invoked.append((spec, parent, output, kwargs))
        assert parent["verdict"]["hb_strict"] == "fail"
        assert program == RECOVERY_PROGRAM
        verdict = {"hb_strict": "success", "rt_native": "success"}
        return {"status": "valid", "attempt_id": kwargs["attempt_id"], "verdict": verdict,
                "ticks": 20, "replay": {"status": "valid", "digest_match": True,
                    "verdict_match": True, "fresh_worker": True, "verdict": verdict}}

    executor.generate = generate
    monkeypatch.setattr("fede.recovery.native.recover_attempt", recover)
    row = asyncio.run(executor.execute_cell(_cell("B", recovery=True, max_attempts=3,
        n_recovery=1, feedback=["F0", "F2"], checkpoint_kinds=["failure_settled"]), tmp_path))
    assert len(invoked) == 1
    assert invoked[0][3]["sustain_checks"] == 50
    assert row["outcome"] == "episode_recovery_success"
    assert len(row["attempts"]) == 2 and row["attempts"][0]["outcome"] == "complete_fail"
    assert row["attempts"][1]["parent_attempt_id"] == row["attempts"][0]["attempt_id"]
    assert row["cost"]["input_tokens"] == 3


@pytest.mark.parametrize("command", ["batch", "matrix", "baseline", "calibrate", "inject"])
def test_cli_dryrun_never_starts_workers_or_providers(tmp_path, monkeypatch, capsys, command):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run instantiated an executor")
    monkeypatch.setattr(cli, "NativeExecutor", forbidden)
    output = tmp_path / "output"
    code = cli.main([command, "--dry-run", "--task", "stack_blocks_two", "--limit", "1",
                     "--output", str(output)])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert not output.exists()


def test_cli_partial_campaign_returns_nonzero(tmp_path, monkeypatch, capsys):
    async def partial(*args, **kwargs):
        return {"status": "partial", "pending_cells": 1}
    monkeypatch.setattr(cli, "_campaign", partial)
    assert cli.main(["batch", "--output", str(tmp_path)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "partial"


def test_cli_replay_failure_is_not_reported_complete(tmp_path, monkeypatch, capsys):
    attempt = tmp_path / "attempt.json"
    attempt.write_text(json.dumps({"attempt_id": "a", "task": "stack_blocks_two", "seed": 0}))

    class UnavailableExecutor:
        def __init__(self, *args, **kwargs):
            pass

        def episode_spec(self, row):
            return row

        async def verify(self, *args, **kwargs):
            return {"status": "unavailable", "reason": "no stream"}

        def close(self):
            pass

    monkeypatch.setattr(cli, "NativeExecutor", UnavailableExecutor)
    code = cli.main(["replay", "--attempt", str(attempt), "--output", str(tmp_path / "out")])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "partial"


def test_actual_candidate_generator_returns_serializable_gate(tmp_path, monkeypatch):
    from fede.providers.base import GenerationResponse

    requests = []

    class Provider:
        def generate(self, request):
            requests.append(request)
            return GenerationResponse(text=PROGRAM, model_id="provider-model",
                                      usage={"input_tokens": 5, "output_tokens": 7})

    monkeypatch.setattr("fede.execution.public_instruction", lambda root, task: "Wait briefly.")
    config = _config()
    config["generation"].update(model="configured-model", max_gate_repairs=0)
    executor = NativeExecutor(config, output=tmp_path, provider=Provider())
    cell = _cell()
    cell["options"]["generator_spec"] = {
        "model": "patched-model", "sampler_params": {"temperature": 0.7, "top_p": 0.9}}
    candidate = asyncio.run(executor.generate(cell, tmp_path, setup={"actor_registry": []}))
    assert isinstance(candidate["gate"], dict)
    assert candidate["gate"].get("ok") is True or candidate["gate"].get("status") == "pass"
    assert candidate["usage"]["input_tokens"] == 5
    assert candidate["usage"]["output_tokens"] == 7
    assert candidate["model_id"] == "provider-model"
    assert requests[0].model == "patched-model"
    assert requests[0].temperature == 0.7 and requests[0].top_p == 0.9
    assert isinstance(json.loads((tmp_path / "candidate.json").read_text())["gate"], dict)


def test_invalid_candidate_is_preserved_without_starting_simulator(tmp_path):
    @asynccontextmanager
    async def forbidden():
        pytest.fail("invalid program started a simulator")
        yield None

    executor = NativeExecutor(_config(), output=tmp_path, session_factory=forbidden)
    cell = _cell(candidate={"program": "import os\n", "usage": {}})
    result = asyncio.run(executor.execute_cell(cell, tmp_path))
    assert result["status"] == "valid"
    assert result["executed"] is False
    assert result["success"] is False
    assert result["outcome"] == "complete_fail"
    assert result["replay_digest_match"] is None
    assert result["attempts"][0]["replay"]["status"] == "not_applicable"
    assert result["attempts"][0]["gate"]["status"] == "reject"
    assert (tmp_path / "attempt-000/program.py").read_text() == "import os\n"


def test_cached_generation_preserves_usage_provenance_without_rebilling():
    from fede.cap_generation.generator import CandidateGenerator
    from fede.providers.base import GenerationResponse

    class Cached:
        def generate(self, request):
            return GenerationResponse(PROGRAM, 'cached-model',
                {'input_tokens': 100, 'output_tokens': 20}, cache_hit=True)

    candidate = CandidateGenerator(Cached()).generate('prompt')
    assert candidate.usage['input_tokens'] == candidate.usage['output_tokens'] == 0
    assert candidate.usage['calls'] == 0 and candidate.usage['cache_hits'] == 1
    assert candidate.as_dict()['response_usage']['input_tokens'] == 100


def test_perceived_config_reaches_native_program_request(tmp_path):
    sessions = Sessions()
    config = _config()
    config['execution']['program_privilege'] = 'perceived'
    executor = NativeExecutor(config, output=tmp_path, session_factory=sessions.factory)
    result = asyncio.run(executor.execute_cell(_cell(), tmp_path))
    request = next(value for _, op, value in sessions.calls if op == 'run')
    assert request['program_privilege'] == 'perceived'
    assert result['attempts'][0]['program_privilege'] == 'perceived'
