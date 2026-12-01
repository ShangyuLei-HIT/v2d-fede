import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from run_delivery_validation import collect_train, inventory, main, stage_inventory

from fede.evaluation.campaign import CampaignRunner, fingerprint


def _driver_args(output):
    root = Path(__file__).resolve().parents[2]
    return ['--config', str(root / 'configs/fede/robotwin_deepseek_formal.toml'), '--output', str(output)]


def _verified_fixture_campaign(output):
    """Driver protocol fixture only; never presented as a native experiment."""
    cell = {'task': 'fixture', 'seed': 0, 'embodiment': 'aloha', 'split': 'train', 'group': 'E0',
            'sample_idx': 0, 'item_id': 'fixture', 'cell_id': 'fixture'}
    async def execute(cell, directory):
        (directory / 'evidence.txt').write_text('fixture artifact')
        return {'backend': 'robotwin2', 'status': 'valid', 'execution_complete': True,
                'success': True, 'verdict': {'hb_strict': 'success', 'rt_native': 'success'},
                'replay_digest_match': True, 'replay_verdict_match': True, 'outcome': 'first_success'}
    with CampaignRunner(output, [cell], frozen={}, backend='robotwin2') as runner:
        asyncio.run(runner.run(execute))


def test_delivery_dry_run_does_not_write_or_start_jobs(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('dry-run started a subprocess')
    monkeypatch.setattr('run_delivery_validation.subprocess.run', forbidden)
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / 'formal'
    assert main(['--config', str(root / 'configs/fede/robotwin_deepseek_formal.toml'),
                 '--output', str(output), '--dry-run']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'planned'
    assert set(result['commands']) == {'e1', 'train', 'rsi', 'dev_matrix', 'release'}
    budget = result['plan']['budget_scope']
    assert budget['global_max_llm_calls'] == 1200 and budget['vision_max_calls'] == 180
    assert budget['global_max_llm_usd'] == 0
    assert Path(budget['global_ledger_path']).is_relative_to(output)
    assert not output.exists()


def test_delivery_passes_frozen_budget_environment_without_writing_credentials(tmp_path, monkeypatch):
    captured = []
    def stop_after_first_stage(command, **kwargs):
        captured.append(kwargs['env'])
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr('run_delivery_validation.subprocess.run', stop_after_first_stage)
    monkeypatch.setenv('FEDE_API_KEY', 'synthetic-test-credential')
    root = Path(__file__).resolve().parents[2]
    config = root / 'configs/fede/robotwin_deepseek_formal.toml'
    before = config.read_bytes()
    assert main(['--config', str(config), '--output', str(tmp_path / 'formal')]) == 1
    scope_path = Path(captured[0]['FEDE_BUDGET_SCOPE_FILE'])
    scope = json.loads(scope_path.read_text())
    assert captured[0]['FEDE_BUDGET_SCOPE_SHA256'] == scope['sha256']
    assert captured[0]['FEDE_API_KEY'] == 'synthetic-test-credential'
    assert config.read_bytes() == before
    assert all('synthetic-test-credential' not in path.read_text()
               for path in (tmp_path / 'formal').rglob('*.json'))


def test_successful_child_with_missing_receipts_stops_with_partial_verify_status(tmp_path, monkeypatch):
    calls = []
    def empty_success(command, **kwargs):
        calls.append(command[3])
        Path(command[command.index('--output') + 1]).mkdir()
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr('run_delivery_validation.subprocess.run', empty_success)
    assert main(_driver_args(tmp_path)) == 2
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['status'] == state['stage_status'] == 'partial'
    assert state['stage'] == 'e1' and state['phase'] == 'verify'
    assert state['returncode'] == 0 and state['driver_returncode'] == 2
    assert state['error_type'] == 'ValueError' and 'missing or incomplete' in state['error']
    assert calls == ['baseline'] and not (tmp_path / 'train-status.json').exists()


def test_real_train_evidence_preparation_failure_never_marks_delivery_complete(tmp_path, monkeypatch):
    import run_delivery_validation as driver

    calls, delivery_states = [], []
    original_write = driver.write_json
    def observe_write(path, value):
        if path == tmp_path / 'status.json':
            delivery_states.append(dict(value))
        original_write(path, value)
    def complete_calibration_only(command, **kwargs):
        calls.append(command[3])
        output = Path(command[command.index('--output') + 1])
        target = output / 'Vanilla/aloha/fixture/round-00/evaluation' if command[3] == 'baseline' else output
        _verified_fixture_campaign(target)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(driver, 'write_json', observe_write)
    monkeypatch.setattr(driver.subprocess, 'run', complete_calibration_only)
    assert main(_driver_args(tmp_path)) == 2
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['stage'] == 'rsi' and state['phase'] == 'prepare' and state['status'] == 'partial'
    assert 'no replay-verified generated train evidence' in state['error']
    assert calls == ['baseline', 'matrix']
    assert all(state['status'] != 'complete' for state in delivery_states)
    assert any(state['stage_status'] == 'complete' for state in delivery_states)
    assert json.loads((tmp_path / 'train-status.json').read_text())['status'] == 'complete'
    assert not (tmp_path / 'dev_matrix-status.json').exists()


def test_inventory_failure_is_recorded_and_stops_before_next_stage(tmp_path, monkeypatch):
    calls = []
    def success(command, **kwargs):
        calls.append(command[3])
        output = Path(command[command.index('--output') + 1])
        _verified_fixture_campaign(output / 'Vanilla/aloha/fixture/round-00/evaluation')
        return SimpleNamespace(returncode=0)
    def failed_inventory(*args, **kwargs):
        raise OSError('inventory read failed')
    monkeypatch.setattr('run_delivery_validation.subprocess.run', success)
    monkeypatch.setattr('run_delivery_validation.stage_inventory', failed_inventory)
    assert main(_driver_args(tmp_path)) == 2
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['status'] == 'partial' and state['phase'] == 'inventory'
    assert state['error_type'] == 'OSError' and calls == ['baseline']


def test_resume_verification_failure_preserves_previous_completion_receipt(tmp_path, monkeypatch):
    calls = []
    def stop_at_train(command, **kwargs):
        calls.append(command[3])
        if command[3] == 'baseline':
            output = Path(command[command.index('--output') + 1])
            _verified_fixture_campaign(output / 'Vanilla/aloha/fixture/round-00/evaluation')
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=1)
    monkeypatch.setattr('run_delivery_validation.subprocess.run', stop_at_train)
    assert main(_driver_args(tmp_path)) == 1
    previous = json.loads((tmp_path / 'e1-status.json').read_text())
    assert previous['status'] == 'complete'
    artifact = next((tmp_path / 'e1').rglob('evidence.txt'))
    artifact.write_text('changed after completion')
    assert main(_driver_args(tmp_path)) == 2
    state = json.loads((tmp_path / 'status.json').read_text())
    assert state['stage'] == 'e1' and state['phase'] == 'verify_resume' and state['status'] == 'partial'
    saved = tmp_path / state['previous_completion']['path']
    assert json.loads(saved.read_text()) == previous
    assert fingerprint(previous) == state['previous_completion']['sha256']
    assert artifact.read_text() == 'changed after completion'
    assert calls == ['baseline', 'matrix']


def test_train_collection_filters_expert_and_invalid_replay(tmp_path):
    campaign = tmp_path / 'campaign'
    base = {'attempt_id': 'generated', 'task': 'stack_blocks_two', 'seed': 0,
            'split': 'train', 'group': 'A', 'status': 'valid', 'model_id': 'test-only',
            'replay': {'digest_match': True, 'verdict_match': True, 'fresh_worker': True},
            'verdict': {'hb_strict': 'fail'}, 'outcome': 'complete_fail'}
    cells = []
    for index, changes in enumerate([{}, {'group': 'E0'}, {'group': 'B'}, {'split': 'test'}]):
        cell = {'task': base['task'], 'seed': index, 'embodiment': 'aloha', 'split': 'train',
                'sample_idx': 0, 'group': 'A', **changes}
        cell['item_id'] = fingerprint(cell)
        cell['cell_id'] = fingerprint(cell)
        cells.append(cell)
    partial = True
    async def execute(cell, directory):
        row = {**base, **cell, 'attempt_id': cell['cell_id'], 'attempt_dir': str(directory)}
        if cell['group'] == 'B':
            row['replay'] = {'digest_match': False, 'verdict_match': True, 'fresh_worker': True}
        (directory / 'attempt.json').write_text(json.dumps(row))
        (directory / 'program.py').write_text('OLD\n' if partial else 'PROGRAM = {}\n')
        if partial and cell['seed'] == 0:
            return {'backend': 'robotwin2', 'status': 'infra_error'}
        return {'backend': 'robotwin2', 'status': 'valid', 'success': False,
                'replay_digest_match': cell['group'] != 'B', 'replay_state_match': True,
                'replay_verdict_match': True, 'verdict': {'hb_strict': 'fail'},
                'outcome': 'complete_fail', 'attempts': [row]}
    # These are explicit protocol fixtures, not actual native experiment data.
    with CampaignRunner(campaign, cells, frozen={}, backend='robotwin2') as runner:
        asyncio.run(runner.run(execute))
    partial = False
    with CampaignRunner(campaign, cells, frozen={}, backend='robotwin2', resume=True) as runner:
        asyncio.run(runner.run(execute, retry_infra=True))
    output = tmp_path / 'rows.json'
    assert collect_train(campaign, output) == 1
    row = json.loads(output.read_text())['rows'][0]
    assert row['source'] == 'PROGRAM = {}\n' and row['origin'] == 'generated'
    assert 'attempt-0002' in row['campaign_receipt']
    assert collect_train(campaign, output) == 1
    assert list(campaign.rglob('attempt-0001/program.py'))
    old = inventory(campaign)
    Path(row['artifact_path']).with_name('program.py').write_text('changed')
    assert inventory(campaign) != old
    with pytest.raises(ValueError, match='changed campaign artifact'):
        collect_train(campaign, output)


def test_rsi_snapshot_allows_release_changes_but_never_ignores_round_mutation(tmp_path):
    output = tmp_path / 'rsi'
    round_dir = output / 'round-0001'
    round_dir.mkdir(parents=True)
    (round_dir / 'decision.json').write_text('{"status":"completed"}')
    (output / 'state.json').write_text('before-release')
    frozen = stage_inventory(output, 'rsi')
    (tmp_path / 'release-status.json').write_text('{"status":"partial"}')
    (output / 'state.json').write_text('after-release')
    releases = output / 'releases'
    releases.mkdir()
    (releases / 'access.json').write_text('recorded')
    assert stage_inventory(output, 'rsi') == frozen
    (round_dir / 'decision.json').write_text('tampered')
    assert stage_inventory(output, 'rsi') != frozen
