"""CPU campaign doubles exercise sequence, no replay, and credential isolation."""
import json
import os
import sys
from pathlib import Path

import pytest

from tools.fede import run_eal_two_model_campaign as supervisor


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _complete():
    return {"status": "complete", "planned_episodes": 144, "registered_primary_intents": 144,
            "committed_episodes": 144, "all_trials_accounted": True, "all_trials_dispatched_once": True,
            "stopped": None, "interrupted_episode_ids": [], "rounds": {
                name: {"planned_cases": 72, "recorded_slots": 72,
                       "seal": {"status": "complete", "N_planned": 72, "N_closed": 72}}
                for name in ("aspire", "cap")}}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    rows = []
    for index, model in enumerate(supervisor.MODELS):
        config = tmp_path / f"config{index}.json"
        _write(config, {"model": model})
        rows.append({"model": model, "config": str(config), "campaign_output": str(tmp_path / f"campaign{index}")})
    _write(manifest, {"models": list(reversed(rows))})
    env_file = tmp_path / "private.env"
    env_file.write_text("export DEEPSEEK_API_KEY='cpu-private-fixture'\n")
    env_file.chmod(0o600)
    monkeypatch.setattr(supervisor, "DEEPSEEK_ENV_FILE", env_file)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-inherited-fixture")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    calls = []

    def run(config, output):
        calls.append(config["model"])
        assert "OPENAI_API_KEY" not in os.environ
        if config["model"] == supervisor.MODELS[0]:
            assert "DEEPSEEK_API_KEY" not in os.environ
        else:
            assert os.environ["DEEPSEEK_API_KEY"] == "cpu-private-fixture"
        _write(Path(output) / "cpu_summary.json", _complete())

    def summarize(output):
        return json.loads((Path(output) / "cpu_summary.json").read_text())

    def execute(**kwargs):
        return supervisor.run_supervisor(manifest, tmp_path / "supervisor", runner=kwargs.get("runner", run),
            summarizer=summarize, prepare_runtime=lambda output: {"cpu_fixture": True})

    return tmp_path, rows, calls, execute, run


def test_sequence_complete_seals_and_restart_never_dispatches_again(setup):
    root, rows, calls, execute, run = setup
    summary = execute()
    assert summary["status"] == "complete" and calls == list(supervisor.MODELS)
    assert execute() == summary and calls == list(supervisor.MODELS)
    assert os.environ["OPENAI_API_KEY"] == "unrelated-inherited-fixture"
    assert "DEEPSEEK_API_KEY" not in os.environ
    assert all("cpu-private-fixture" not in path.read_text()
               for path in (root / "supervisor").rglob("*") if path.is_file())
    events = [json.loads(line)["event"] for line in (root / "supervisor/lifecycle.jsonl").read_text().splitlines()]
    assert events == ["supervisor_started", "phase_started", "phase_complete", "phase_started", "phase_complete", "supervisor_sealed"]


def test_rejected_restart_does_not_rewrite_a_sealed_supervisor(setup):
    root, rows, calls, execute, run = setup
    execute()
    status = root / "supervisor/status.json"
    lifecycle = root / "supervisor/lifecycle.jsonl"
    status.write_text(status.read_text() + " ")
    before = status.read_bytes(), lifecycle.read_bytes()
    with pytest.raises(ValueError, match="sealed supervisor evidence changed"):
        execute()
    assert (status.read_bytes(), lifecycle.read_bytes()) == before
    assert calls == list(supervisor.MODELS)


@pytest.mark.parametrize("change", ["not_accounted", "aborted", "interrupted_ids"])
def test_non_normal_first_campaign_never_starts_deepseek_or_reads_secret(setup, monkeypatch, change):
    root, rows, calls, execute, run = setup
    monkeypatch.setattr(supervisor, "_deepseek_credentials", lambda: pytest.fail("DeepSeek secret read before GPT sealed"))

    def stopped(config, output):
        calls.append(config["model"])
        value = _complete()
        if change == "not_accounted":
            value["all_trials_accounted"] = False
        elif change == "aborted":
            value["rounds"]["cap"]["seal"]["status"] = "aborted"
        else:
            value["interrupted_episode_ids"] = ["unresolved-slot"]
        _write(Path(output) / "cpu_summary.json", value)

    summary = execute(runner=stopped)
    assert summary["status"] == "stopped" and calls == [supervisor.MODELS[0]]
    assert not Path(rows[1]["campaign_output"]).exists()


def test_interruption_is_sealed_unknown_and_never_replayed(setup, monkeypatch):
    root, rows, calls, execute, run = setup
    monkeypatch.setattr(supervisor, "_deepseek_credentials", lambda: pytest.fail("no DeepSeek phase"))

    def interrupted(config, output):
        calls.append(config["model"])
        raise KeyboardInterrupt("cpu-private-fixture must not enter exception output")

    summary = execute(runner=interrupted)
    assert summary["status"] == "interrupted" and summary["models"][0]["status"] == "unknown"
    assert execute(runner=interrupted) == summary and len(calls) == 1
    assert "cpu-private-fixture" not in (root / "supervisor/supervisor_seal.json").read_text()


def test_existing_unresolved_intent_is_only_inspected_and_never_dispatched(setup):
    root, rows, calls, execute, run = setup
    phase = root / "supervisor/phases/00_gpt-6.1-sol"
    _write(phase / "intent.json", {"automatic_replay": False})
    summary = execute()
    assert summary["status"] == "failed" and summary["requires_reconciliation"] is True
    assert calls == [] and summary["models"][0]["status"] == "unknown"


def test_complete_prior_phase_is_reconciled_read_only_before_deepseek(setup):
    root, rows, calls, execute, run = setup
    _write(Path(rows[0]["campaign_output"]) / "cpu_summary.json", _complete())
    summary = execute()
    assert summary["status"] == "complete" and calls == [supervisor.MODELS[1]]
    assert summary["models"][0]["reconciled_read_only"] is True


@pytest.mark.parametrize("bucket", ["infrastructure_error", "zero_action_error"])
def test_accounted_unclosed_case_does_not_block_next_model(setup, bucket):
    root, rows, calls, execute, run = setup

    def infrastructure_case(config, output):
        run(config, output)
        if config["model"] == supervisor.MODELS[0]:
            value = json.loads((Path(output) / "cpu_summary.json").read_text())
            value["rounds"]["aspire"]["seal"]["N_closed"] = 71
            value["rounds"]["aspire"]["metrics"] = {"counts": {bucket: 1}}
            value["physical_matrix_complete"] = False
            _write(Path(output) / "cpu_summary.json", value)

    summary = execute(runner=infrastructure_case)
    assert summary["status"] == "complete" and calls == list(supervisor.MODELS)
    assert summary["models"][0]["round_accounting"]["aspire"]["N_closed"] == 71
    assert summary["models"][0]["round_accounting"]["aspire"]["infrastructure_errors"] == int(bucket == "infrastructure_error")


def test_insecure_credential_file_stops_before_deepseek_dispatch(setup):
    root, rows, calls, execute, run = setup
    (root / "private.env").chmod(0o644)
    summary = execute()
    assert summary["status"] == "failed" and summary["error_type"] == "PermissionError"
    assert calls == [supervisor.MODELS[0]] and "DEEPSEEK_API_KEY" not in os.environ


def test_pyarrow_overlay_does_not_enter_sdk_pythonpath(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    site = (supervisor.ROOT / ".venv-production-export/lib" /
            f"python{sys.version_info.major}.{sys.version_info.minor}/site-packages").resolve()
    monkeypatch.setenv("PYTHONPATH", str(site) + os.pathsep + str(supervisor.ROOT / "src"))
    result = supervisor._install_pyarrow_overlay(tmp_path)
    assert result["added_to_PYTHONPATH"] is False
    assert str(site) not in os.environ["PYTHONPATH"]
    assert os.environ["PYTHONPATH"] == str(supervisor.ROOT / "src")
    assert [path.name for path in Path(result["overlay"]).iterdir()] == ["pyarrow"]
