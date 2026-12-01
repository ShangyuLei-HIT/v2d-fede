"""Explicit opt-in: real worker handshake, physics recording and fresh replay."""
import asyncio
import os

import pytest

from fede.config import load_config
from fede.execution import NativeExecutor


def test_native_worker_and_recorded_action_replay(tmp_path, request):
    if not (request.config.getoption('--robotwin') or os.getenv('FEDE_ROBOTWIN_TESTS') == '1'):
        pytest.skip('native RoboTwin requires --robotwin')
    config = load_config(os.getenv('FEDE_ROBOTWIN_TEST_CONFIG',
                                  'configs/fede/robotwin_deepseek_local.toml')).to_dict()
    executor = NativeExecutor(config, output=tmp_path)
    spec = {**executor.episode_spec({'task': 'stack_blocks_two', 'seed': 0}), 'replay_only': True}

    async def check():
        async with executor.session(tmp_path / 'worker') as client:
            hello = await client.hello()
            assert hello['worker'] == 'robotwin'
            assert all(not str(v).startswith('unavailable') for v in hello['versions'].values())
            started = await client.start_episode(spec)
            assert started['setup_digest']
            result = await client.run_attempt({'attempt_id': 'native-hold',
                'program': 'PROGRAM = {"schema": "fede.program.v1"}\ndef block_01_hold(self):\n    self.delay(2)\n',
                'out_dir': str(tmp_path / 'recording'), 'pause_after_program': True,
                'sustain_checks': 50, 'settle_ticks': 0})
            await client.close_episode()
        replay = await executor.verify(spec, result, tmp_path / 'replay')
        assert result['status'] == 'valid' and result['ticks'] == 2
        assert replay['digest_match'] is True and replay['verdict_match'] is True
        assert replay['fresh_worker'] is True
    try:
        asyncio.run(check())
    finally:
        executor.close()
