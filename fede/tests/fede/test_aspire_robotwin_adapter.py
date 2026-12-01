"""Semantic and independent-replay checks for the actual upstream executor port."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from robotwin_worker.executor import BlockExecutor
from robotwin_worker.facade import Facade

from fede.providers.base import GenerationResponse, Provider
from tools.fede.aspire_robotwin import AspireRobotwinExecutor, gate_policy, upstream_guidance
from tools.fede.aspire_robotwin_worker import AspireBlockExecutor


class Backend:
    def get_arm_pose(self, arm):
        return [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


PROGRAM = """PROGRAM = {'schema': 'fede.program.v1'}
def block_01_observe(self):
    p = self.get_arm_pose(ArmTag('left'))
    p[2] += 0.1
    self.mem = {'pose': p}
    self.mem['copy'] = deepcopy([1, 2])
    self.mem['is_pose'] = isinstance(Pose([0, 0, 0]), Pose)
    self.mem['norm'] = float(np.linalg.norm(np.array([3.0, 4.0])))
    self.mem['quat'] = list(t3d.euler2quat(0, 0, 0))
def block_02_wait(self):
    self.mem['copy'].append(3)
    self.delay(1)
"""


def test_real_upstream_executor_preserves_mutable_benchmark_values_and_memory():
    old, new = Facade(Backend()), Facade(Backend())
    a = BlockExecutor(old).run(PROGRAM)
    b = AspireBlockExecutor(new).run(PROGRAM)
    assert a.ok and b.ok, (a.error, b.error)
    assert old.mem == new.mem
    assert old.mem['pose'][2] == .1
    assert new.mem['copy'] == [1, 2, 3]
    assert a.ticks == b.ticks == 1


def test_native_error_classification_and_upstream_rejection():
    source = "PROGRAM={'schema':'fede.program.v1'}\ndef block_01_bad(self):\n self.get_arm_pose('bad')\n"
    result = AspireBlockExecutor(Facade(Backend())).run(source)
    assert not result.ok and result.error.startswith('ApiArgumentError:')
    source = "PROGRAM={'schema':'fede.program.v1'}\ndef block_01_delete(self):\n self.mem['a']=1\n del self.mem['a']\n"
    assert not gate_policy(source, {})['ok']
    result = AspireBlockExecutor(Facade()).run(source)
    assert not result.ok and result.error.startswith('code_contract:')


class Model(Provider):
    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse(text="PROGRAM={'schema':'fede.program.v1'}\ndef block_01_wait(self):\n self.delay(1)\n",
            model_id='diagnostic-only', usage={'input_tokens': 20, 'output_tokens': 20})


class Sessions:
    def __init__(self, digest='same', mismatch=False):
        self.digest, self.mismatch = digest, mismatch
        self.calls, self.sessions = [], 0

    @asynccontextmanager
    async def factory(self):
        owner = self
        index = self.sessions
        self.sessions += 1

        class Client:
            async def start_episode(self, spec):
                owner.calls.append((index, 'start', spec))
                return {'status': 'valid', 'setup_digest': owner.digest}

            async def close_episode(self):
                pass

            async def run_attempt(self, request):
                owner.calls.append((index, 'run', request))
                return {'status': 'valid', 'attempt_id': request['attempt_id'], 'ticks': 1,
                        'stream_ref': '/unused/diagnostic.npz', 'state_digest': 'final',
                        'verdict': {'hb_strict': 'success', 'rt_native': 'success'}}

            async def replay(self, request):
                owner.calls.append((index, 'replay', request))
                return {'status': 'valid', 'ticks': 1, 'digest_match': not owner.mismatch,
                        'verdict': {'hb_strict': 'success', 'rt_native': 'success'}}

        yield Client()


def configuration(tmp_path):
    root = tmp_path / 'backend'
    instructions = root / 'description/task_instruction'
    instructions.mkdir(parents=True)
    (instructions / 'diagnostic.json').write_text(json.dumps({'full_description': 'Observe the robot.'}))
    return {'backend': {'name': 'robotwin2', 'root': str(root), 'python': '/unused'},
            'generation': {'provider': 'test-provider', 'model': 'diagnostic-only'},
            'execution': {'max_ticks_per_attempt': 100}, 'recovery': {'max_depth': 2}}


def cell():
    return {'task': 'diagnostic', 'seed': 50000, 'group': 'B_prime', 'cell_id': 'diag',
            'embodiment': 'aloha-agilex', 'expected_setup_digest': 'same',
            'options': {'max_attempts': 7}}


def test_host_requires_fresh_independent_replay_and_loads_upstream_prompt(tmp_path):
    model, sessions = Model(), Sessions()
    executor = AspireRobotwinExecutor(configuration(tmp_path), output=tmp_path,
        provider=model, session_factory=sessions.factory)
    result = asyncio.run(executor.execute_cell(cell(), tmp_path / 'episode'))
    assert result['success'] and result['initial_success']
    run = next(call for call in sessions.calls if call[1] == 'run')
    replay = next(call for call in sessions.calls if call[1] == 'replay')
    assert run[0] != replay[0]
    assert 'program' not in replay[2]
    assert result['episode_budget']['used']['sim_ticks'] == 2
    prompt = model.requests[0].messages[0]['content']
    assert 'You are improving ONE program' in prompt
    assert 'No extra training runs' in prompt
    assert len(upstream_guidance()[1]) == 7


def test_mismatched_initial_setup_stops_before_any_model_request(tmp_path):
    model, sessions = Model(), Sessions(digest='different')
    executor = AspireRobotwinExecutor(configuration(tmp_path), output=tmp_path,
        provider=model, session_factory=sessions.factory)
    result = asyncio.run(executor.execute_cell(cell(), tmp_path / 'episode'))
    assert result['status'] == 'infra_error' and not result['success']
    assert not model.requests
    assert not any(call[1] == 'run' for call in sessions.calls)


def test_failed_independent_replay_never_counts_as_success(tmp_path):
    sessions = Sessions(mismatch=True)
    executor = AspireRobotwinExecutor(configuration(tmp_path), output=tmp_path,
        provider=Model(), session_factory=sessions.factory)
    result = asyncio.run(executor.execute_cell(cell(), tmp_path / 'episode'))
    assert result['status'] == 'infra_error' and not result['success']
    assert result['attempts'][0]['execution_status'] == 'valid'


def test_offline_read_tools_execute_as_copied_data_with_access_ledger():
    from fede_runtime.permissions import OFFLINE_READ_APIS

    snapshots = {
        'world_fact': {'actors': {'parcel': {'position': [1.0, 2.0, 3.0]}}},
        'robot_observable': {'joint_positions': [0.25]},
        'scene_metadata': {'workspace': {'height': 0.9}},
        'task_context': {'authored_controller': {'source': 'authored phases'}},
    }
    facade = Facade(information_readers={name: lambda name=name: snapshots[name] for name in snapshots})
    source = """PROGRAM = {'schema': 'fede.program.v1'}
def block_01_read(self):
    facts = self.world_fact()
    facts['actors']['parcel']['position'][0] = 99.0
    self.mem['facts'] = self.world_fact()
    self.mem['robot'] = self.robot_observable()
    self.mem['scene'] = self.scene_metadata()
    self.mem['task'] = self.task_context()
"""
    assert gate_policy(source, {})['ok']
    executor = AspireBlockExecutor(facade)
    result = executor.run(source)
    assert result.ok, result.error
    assert executor.information_methods == OFFLINE_READ_APIS
    assert facade.mem['facts']['actors']['parcel']['position'][0] == 1.0
    assert snapshots['world_fact']['actors']['parcel']['position'][0] == 1.0
    assert facade.mem['robot'] == snapshots['robot_observable']
    assert facade.mem['scene'] == snapshots['scene_metadata']
    assert facade.mem['task'] == snapshots['task_context']
    assert [row['method'] for row in facade.privileged_access] == [
        'world_fact', 'world_fact', 'scene_metadata', 'task_context']


def test_online_read_tools_are_not_registered_or_accepted():
    from fede_runtime.permissions import information_access

    source = "PROGRAM={'schema':'fede.program.v1'}\ndef block_01_read(self):\n self.mem['facts']=self.world_fact()\n"
    access = information_access(agent_profile='online_runtime')
    assert not gate_policy(source, {}, access=access)['ok']
    result = AspireBlockExecutor(Facade()).run(source)
    assert not result.ok and result.error.startswith('code_contract:')


def test_host_offline_profile_reaches_prompt_request_and_artifact(tmp_path):
    model, sessions = Model(), Sessions()
    executor = AspireRobotwinExecutor(configuration(tmp_path), output=tmp_path,
        provider=model, session_factory=sessions.factory)
    setup = {
        'world_fact': {'parcel_position': [0.53, 0.12, 0.91]},
        'robot_observable': {'joints': [0.2]},
        'scene_metadata': {'fixture': 'supply_trough'},
        'task_context': {'authored_controller': {'query': "self.task_context()['authored_controller']['source']"}},
        'prompt_privileged_access': [{'method': 'world_fact', 'privilege': 'P2'}],
    }
    candidate = asyncio.run(executor.generate(cell(), tmp_path / 'generation', setup=setup))
    prompt = model.requests[0].messages[0]['content']
    assert 'offline Data Engine' in prompt
    assert 'parcel_position' in prompt and 'supply_trough' in prompt
    assert 'self.world_fact()' in prompt and 'self.task_context()' in prompt
    assert '**FORBIDDEN**' not in prompt
    assert 'Never inspect expert programs' not in prompt
    assert candidate['agent_profile'] == 'offline_data_engine'
    assert candidate['prompt_privilege'] == 'P0+P1+P2'
    assert candidate['generation_input_manifest']['world_fact']['available']
    assert candidate['prompt_privileged_access'] == setup['prompt_privileged_access']
    result = asyncio.run(executor.execute_cell(cell(), tmp_path / 'episode'))
    request = next(call[2] for call in sessions.calls if call[1] == 'run')
    assert request['agent_profile'] == 'offline_data_engine'
    assert request['program_privilege'] == 'P2' and request['prompt_privilege'] == 'P0+P1+P2'
    assert result['information_access']['world_fact_read']
    assert result['attempts'][0]['agent_profile'] == 'offline_data_engine'


def test_explicit_online_profile_omits_truth_and_rejects_privileged_feedback(tmp_path):
    import pytest

    config = configuration(tmp_path)
    config['execution']['agent_profile'] = 'online_runtime'
    model = Model()
    executor = AspireRobotwinExecutor(config, output=tmp_path, provider=model)
    setup = {'world_fact': {'private_truth': 'DO_NOT_SEND'},
             'scene_metadata': {'private_scene': 'DO_NOT_SEND'},
             'task_context': {'private_controller': 'DO_NOT_SEND'}}
    candidate = asyncio.run(executor.generate(cell(), tmp_path / 'generation', setup=setup))
    prompt = model.requests[0].messages[0]['content']
    assert 'DO_NOT_SEND' not in prompt
    assert '**FORBIDDEN**' in prompt
    assert candidate['agent_profile'] == 'online_runtime'
    assert candidate['program_privilege'] == 'perceived'
    assert candidate['prompt_privilege'] == 'P0+P1'
    assert not candidate['information_access']['world_fact_read']
    with pytest.raises(ValueError, match='world-fact channel'):
        asyncio.run(executor.generate(cell(), tmp_path / 'feedback', setup=setup,
            feedback={'privileged_generation_context': {'world_fact': 'DO_NOT_SEND'}}))
    assert len(model.requests) == 1
