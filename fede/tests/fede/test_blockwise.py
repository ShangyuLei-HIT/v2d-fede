import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
from robotwin_worker.actors import ActorProxy, Pose
from robotwin_worker.continuation import restore, snapshot
from robotwin_worker.facade import ArmTag, Facade
from test_execution_pipeline import _config
from test_recovery_native import stream

from fede.execution import NativeExecutor
from fede.generation.blockwise import split_first
from fede_runtime.stream import read_stream

PROGRAM = '''PROGRAM = {"schema": "fede.program.v1"}
def helper_ticks():
    return 1
def block_01_first(self):
    self.mem['ticks'] = helper_ticks()
    self.delay(self.mem['ticks'])
def block_02_second(self):
    self.delay(self.mem['ticks'])
'''


def test_memory_roundtrip_preserves_rng_numeric_types_and_rebinds_actor():
    old = ActorProxy('cup')
    source = Facade(actors=[old], rng=np.random.default_rng(17))
    source.mem = {'vector': np.array([1, 2], dtype=np.int32), 'pose': Pose((1, 2, 3)),
                  'arm': ArmTag('left'), 'actor': old, 'tuple': (3, True)}
    source.rng.random(3)
    encoded = json.loads(json.dumps(snapshot(source)))
    new = ActorProxy('cup')
    target = Facade(actors=[new], rng=np.random.default_rng(0))
    restore(target, encoded)
    assert target.mem['actor'] is new
    assert isinstance(target.mem['arm'], ArmTag)
    assert target.mem['pose'] == source.mem['pose']
    assert target.mem['tuple'] == (3, True)
    np.testing.assert_array_equal(target.mem['vector'], source.mem['vector'])
    assert target.mem['vector'].dtype == np.int32
    np.testing.assert_array_equal(target.rng.random(10), source.rng.random(10))
    source.mem['function'] = lambda: None
    with pytest.raises(ValueError, match='only supports'):
        snapshot(source)


def test_split_does_not_execute_or_drop_helpers():
    first, rest = split_first(PROGRAM)
    assert 'def block_01_first' in first and 'def block_02_second' not in first
    assert 'def block_02_second' in rest and 'def block_01_first' not in rest
    assert 'def helper_ticks' in first and 'def helper_ticks' in rest
    assert split_first(rest)[1] is None


def test_memory_keeps_aliases_and_empty_shape_and_rejects_shared_views():
    source = Facade(rng=np.random.default_rng(0))
    value = np.zeros((2, 0, 3))
    shared = [value]
    source.mem = {'first': shared, 'second': shared, 'array': value}
    target = Facade(rng=np.random.default_rng(1))
    restore(target, snapshot(source))
    assert target.mem['first'] is target.mem['second']
    assert target.mem['first'][0] is target.mem['array']
    assert target.mem['array'].shape == (2, 0, 3)
    base = np.arange(5)
    source.mem = {'base': base, 'view': base[1:]}
    with pytest.raises(ValueError, match='shared-memory'):
        snapshot(source)


def test_mining_distinguishes_revised_blocks_with_reused_names():
    from fede.mining.candidates import _block_calls
    blocks = [{'block_id': 'block_01_move', 'blockwise_step': index} for index in range(2)]
    calls = [{'block_id': 'block_01_move', 'blockwise_step': index, 'api': api}
             for index, api in enumerate(('grasp_actor', 'place_actor'))]
    assert _block_calls(calls, blocks, 0) == ([calls[0]], 0)
    assert _block_calls(calls, blocks, 1) == ([calls[1]], 0)


@pytest.mark.parametrize('mismatch', [False, True])
@pytest.mark.parametrize('profile,privilege', [('offline_data_engine', 'P2'), ('online_runtime', 'perceived')])
def test_blockwise_releases_worker_checks_prefix_and_preserves_complete_path(tmp_path, mismatch, profile, privilege):
    sessions, runs, decisions = [], [], []
    verdict = {'hb_strict': 'fail', 'rt_native': 'fail'}

    class Client:
        async def start_episode(self, spec):
            assert spec['agent_profile'] == profile and spec['program_privilege'] == privilege
            return {'status': 'valid'}

        async def close_episode(self):
            pass

        async def replay(self, request):
            return {'status': 'valid', 'checkpoint_digest_match': not mismatch,
                    'replayed_ticks': 1}

        async def run_attempt(self, request):
            assert request['program_privilege'] == privilege
            runs.append(request)
            path = Path(request['out_dir'])
            path.mkdir(parents=True)
            stream(path / 'stream.npz', [len(runs)])
            assert request['pause_after_program'] is True
            if len(runs) == 2:
                assert request['continuation_state'] == {'test': 'memory'}
            return {'status': 'valid', 'verdict': verdict, 'failure': None, 'paused': True,
                    'ticks': 1, 'stream_ref': str(path / 'stream.npz'), 'state_digest': 'state',
                    'continuation_state': {'test': 'memory'}, 'blocks': []}

    @asynccontextmanager
    async def factory():
        client = Client()
        sessions.append(client)
        yield client
        decisions.append('released')

    config = _config()
    config['execution']['agent_profile'] = profile
    executor = NativeExecutor(config, output=tmp_path, session_factory=factory)

    async def generate(*args, **kwargs):
        assert ('privileged_generation_context' in kwargs['feedback']) == (profile == 'offline_data_engine')
        assert decisions[-1] == 'released'
        decision = 'continue' if len(runs) == 1 else 'stop'
        decisions.append(decision)
        return {'program': 'PROGRAM = {"schema": "fede.program.v1", "blockwise_decision": "' + decision + '"}\ndef block_01_wait(self):\n    pass\n',
                'usage': {'input_tokens': 2}, 'gate': {'ok': True}}

    async def verify(spec, execution, output):
        return {'status': 'valid', 'digest_match': True, 'verdict_match': True,
                'ticks': execution['ticks'], 'verdict': verdict, 'fresh_worker': True}

    executor.generate, executor.verify = generate, verify
    result = asyncio.run(executor.execute_cell({'task': 'test', 'seed': 0, 'group': 'A',
        'options': {'generation_mode': 'blockwise', 'program_source': PROGRAM}}, tmp_path))
    assert not result['success'] and not result['recovered']
    assert result['agent_profile'] == profile and result['program_privilege'] == privilege
    if mismatch:
        assert result['status'] == 'infra_error'
        assert len(runs) == 1
    else:
        assert result['status'] == 'valid'
        assert len(sessions) == 2
        assert len(runs) == 2
        row = result['attempts'][0]
        np.testing.assert_array_equal(read_stream(row['stream_ref'])['drive_pos'].ravel(), [1, 2])
        assert row['failure']['type'] == 'premature_finish'
        assert row['cost']['input_tokens'] == 4
        assert row['cost']['prefix_replay_ticks'] == 1
