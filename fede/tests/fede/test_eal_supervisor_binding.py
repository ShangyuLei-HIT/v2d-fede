"""A killed native worker retains registration and unknown physical verdicts."""
from __future__ import annotations

import hashlib
import json

import pytest

from fede.eal.native_budget import (
    is_budget_termination,
    native_journal_options,
    validate_journal_policy,
)
from fede.eal.scenes.native import last_native_prefix, supervisor_terminal_result
from fede.rsi.program import digest, native_verdict


def test_missing_worker_receipt_keeps_frozen_identity_and_committed_prefix(tmp_path):
    program = tmp_path / "program.py"
    program.write_text("def run(api):\n    api.observe()\n")
    binding = {name: digest(name) for name in (
        "agent_bundle_hash", "program_bundle_hash", "case_hash", "protocol_hash", "budget_hash")}
    binding.update(physical_episode_id="root", execution_role="program_validation")
    request = {"execution_binding": binding, "episode_context": {"episode_id": "root"}, "cap_program": str(program)}
    (tmp_path / "native_request.json").write_text(json.dumps(request))
    rows = [{"phase": "begin", "physics_tick": 100},
        {"phase": "commit", "physics_tick": 100, "physics_tick_end": 101},
        {"phase": "begin", "physics_tick": 101},
        {"phase": "commit", "physics_tick": 101, "physics_tick_end": 102}]
    (tmp_path / "native_edges.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"torn":')
    result = supervisor_terminal_result(tmp_path, request, {"timed_out": True, "exit_code": -15})
    assert all(result[k] == value for k, value in binding.items())
    assert result["last_reliable_tick"] == 102 and result["native_action_count"] == 2
    assert result["task_success"] is None and result["truncated"] is True
    assert result["trace_prefix_training_valid"] is False
    assert native_verdict(result, "eal")[:3] == (None, False, 2)


def test_sealed_but_budget_truncated_prefix_is_not_a_closed_task_failure():
    result = {"offline_task_outcome": {"status": "valid", "task_success": False, "truncated": True},
        "native_execution_verification_status": "passed", "levels": {"V3": {"measurements": {"actions": 123}}}}
    assert native_verdict(result, "eal")[:3] == (None, False, 123)


def test_periodic_journal_visible_tail_is_not_reliable_progress(tmp_path):
    prefix = ''.join(json.dumps(row) + '\n' for row in (
        {"phase": "begin", "physics_tick": 10},
        {"phase": "commit", "physics_tick": 10, "physics_tick_end": 11})).encode()
    journal = tmp_path / "native_edges.jsonl"
    journal.write_bytes(prefix + b'{"phase":"commit","physics_tick":11,"physics_tick_end":12}\n')
    marker = {"schema": "logistics.native_edge.durability.v1", "mode": "periodic_fsync",
        "durable_offset": len(prefix), "record_count": 2,
        "prefix_sha256": hashlib.sha256(prefix).hexdigest(), "last_committed_physics_tick": 11}
    journal.with_name(journal.name + '.durability.json').write_text(json.dumps(marker))
    progress = last_native_prefix(tmp_path)
    assert progress['last_reliable_tick'] == 11 and progress['native_action_count'] == 1
    assert progress['durability_verified'] is True and progress['unknown_tail_bytes'] > 0
    journal.write_bytes(prefix.replace(b'10', b'20') + b'visible unknown tail')
    corrupt = last_native_prefix(tmp_path)
    assert corrupt['last_reliable_tick'] is None
    assert 'checksum' in corrupt['progress_validation_error']


def test_empty_durable_prefix_does_not_use_visible_actions(tmp_path):
    journal = tmp_path / "native_edges.jsonl"
    journal.write_text('{"phase":"begin","physics_tick":0}\n{"phase":"commit","physics_tick":0,"physics_tick_end":1}\n')
    journal.with_name(journal.name + '.durability.json').write_text(json.dumps({
        "schema": "logistics.native_edge.durability.v1", "mode": "periodic_fsync",
        "durable_offset": 0, "record_count": 0, "prefix_sha256": hashlib.sha256(b'').hexdigest(),
        "last_committed_physics_tick": None}))
    progress = last_native_prefix(tmp_path)
    assert progress['last_reliable_tick'] is None and progress['native_action_count'] == 0
    assert progress['unknown_tail_bytes'] == journal.stat().st_size
    assert progress['native_action_count_source'] == 'no_committed_durable_edge_count_unknown'


def test_journal_policy_keeps_default_strict_and_requires_complete_bounds():
    assert native_journal_options({}) == {}
    assert native_journal_options({'journal_policy': {'mode': 'per_record_fsync'}}) == {}
    policy = {'mode': 'periodic_fsync', 'durable_interval_s': .25,
              'max_pending_records': 256, 'max_pending_bytes': 8 * 1024 * 1024}
    assert validate_journal_policy(policy) == policy
    assert native_journal_options({'journal_policy': policy}) == {k: v for k, v in policy.items() if k != 'mode'}
    for bad in ({'mode': 'periodic_fsync'}, {**policy, 'durable_interval_s': float('nan')},
                {**policy, 'max_pending_records': True}, {**policy, 'fsync': False}):
        with pytest.raises(ValueError):
            validate_journal_policy(bad)


def test_typed_script_simulation_budget_is_a_truncation_not_a_task_failure():
    from fede.annotations import classify_result
    result = {"status": "valid", "error": "ScriptBudgetExceeded: frozen simulation clock exhausted",
        "outcome": "complete_fail", "task_success": False,
        "task_verdict": {"success": False, "episode_complete": True}, "native_action_count": 1000}
    verdict = classify_result(result)
    assert verdict['outcome'] == 'truncated' and verdict['task_success'] is None
    assert verdict['terminated'] is False and verdict['truncated'] is True
    assert is_budget_termination(result['error'])
    assert not is_budget_termination('RuntimeError: ScriptBudgetExceeded text inside a program error')


def test_truncated_native_result_seals_unknown_physical_outcome_in_legacy_contract(tmp_path):
    from fede.eal.native_budget import physical_outcome_for_manifest
    from fede.eal.recorder import RunRecorder, read_finalized
    from fede.eal.schema import AttemptManifest, EpisodeManifest, RunManifest

    result = {'outcome': 'truncated', 'truncated': True, 'terminated': False,
              'error': 'ScriptBudgetExceeded: simulation budget exhausted'}
    recorder = RunRecorder(tmp_path, 'run', manifest=RunManifest(run_id='run'))
    episode = recorder.episode('root', manifest=EpisodeManifest(episode_id='root', run_id='run',
        outcome=physical_outcome_for_manifest(result)))
    attempt = episode.attempt('attempt', manifest=AttemptManifest(attempt_id='attempt', episode_id='root',
        outcome=physical_outcome_for_manifest(result), valid_for_metrics=False, validity_reason='external_budget_truncation'))
    attempt.write_json('execution_result.json', result, validate=False)
    attempt.seal()
    assert read_finalized(attempt.final_path)
    assert json.loads((attempt.final_path/'attempt.json').read_text())['outcome'] is None
    assert json.loads((attempt.final_path/'execution_result.json').read_text())['truncated'] is True
