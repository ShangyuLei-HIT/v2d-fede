import asyncio

from test_execution_pipeline import RECOVERY_PROGRAM, Sessions, _cell, _config

from fede.execution import NativeExecutor


def test_child_infrastructure_error_keeps_valid_root_for_itt(tmp_path, monkeypatch):
    executor = NativeExecutor(_config(), output=tmp_path, session_factory=Sessions((False,)).factory)

    async def generate(*args, **kwargs):
        return {'program': RECOVERY_PROGRAM, 'gate': {'ok': True}, 'usage': {}}

    async def failed_recovery(*args, **kwargs):
        raise ConnectionError('worker disappeared')

    executor.generate = generate
    monkeypatch.setattr('fede.recovery.native.recover_attempt', failed_recovery)
    result = asyncio.run(executor.execute_cell(_cell('B', max_attempts=2, n_recovery=1,
        feedback=['F0', 'F2']), tmp_path))
    assert result['status'] == 'valid'
    assert result['execution_complete'] is False
    assert result['attempts'][0]['status'] == 'valid'
    assert result['attempts'][1]['status'] == 'infra_error'
    assert result['attempts'][1]['outcome'] is None
    assert 'worker disappeared' in result['attempts'][1]['reason']


def test_tolerance_state_match_preserves_raw_digest_mismatch(tmp_path):
    sessions = Sessions(mismatch=True)
    factory = sessions.factory
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tolerance_factory():
        async with factory() as client:
            replay = client.replay

            async def compare(request):
                return {**await replay(request), 'state_match': True,
                        'state_comparison': {'atol': 1e-6, 'max_abs_error': 1e-8}}
            client.replay = compare
            yield client

    executor = NativeExecutor(_config(), output=tmp_path, session_factory=tolerance_factory)
    result = asyncio.run(executor.execute_cell(_cell(), tmp_path))
    assert result['status'] == 'valid' and result['success']
    assert result['replay_digest_match'] is False
    assert result['replay_state_match'] is True
    assert result['attempts'][0]['replay']['digest_match'] is False


def test_quota_rejects_new_native_work_without_removing_evidence(tmp_path):
    import pytest
    prior = tmp_path / 'existing.bin'
    prior.write_bytes(b'preserved')
    config = _config()
    config['storage'] = {'disk_quota_gb': 1 / 1024 ** 3}
    executor = NativeExecutor(config, output=tmp_path)
    with pytest.raises(RuntimeError, match='quota exhausted'):
        executor.check_storage()
    assert prior.read_bytes() == b'preserved'
