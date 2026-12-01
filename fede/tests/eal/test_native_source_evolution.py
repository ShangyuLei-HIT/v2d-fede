import json
import pytest
from tools.fede.focused_full_workflow import task_program
from tools.fede.full_workflow_native_actor import _program_key
from fede.eal.interactive_trial import compile_trial_program


def test_source_candidate_is_compiled_and_code_changes_control_diversity():
    value = dict(instructions=["read native observation"], source="def policy(api, memory, public_task):\n    api.observe()\n")
    assert task_program(value) == value
    key = _program_key(json.dumps(value))
    assert _program_key(json.dumps({**value, "source": value["source"] + "# comment\n"})) == key
    assert _program_key(json.dumps({**value, "source": value["source"].replace("observe", "get_robot_state")})) != key
    with pytest.raises(Exception): task_program({**value, "source": "import os\n"})


def test_adapted_official_constructors_and_top_level_tools_use_same_facade():
    calls = []
    class Api:
        def step(self, value): calls.append(value)
    program = compile_trial_program("def policy(api, memory, public_task):\n    step(RobotAction({'left': ArmCommand('joint_position', [0.0]*7, 1.0)}))\n",
                                    "adapted_skill.py", execution_mode="native_api_program", api=Api())
    program(Api(), {}, {})
    assert calls == [{"arms": {"left": {"mode": "joint_position", "target": [0.] * 7, "gripper_position": 1.}}}]


def test_known_bad_source_population_gets_static_repair_before_native_dispatch(tmp_path):
    from tools.fede.focused_full_workflow import WorkflowCampaign
    owner = WorkflowCampaign.__new__(WorkflowCampaign)
    owner.directory = tmp_path
    owner.configurations = {"cap": {"logistics_sorting/g1_dex3": {"initial_contract": {}}}}
    population = {"candidates": [{"program": {"instructions": ["observe"],
        "source": "def policy(api, memory, public_task):\n    api.observe()\n"}, "parent_ids": ["parent"]}]}
    responses, requests = iter([{"candidates": []}, population]), []
    def generate(path, prompt, **kwargs):
        requests.append(prompt)
        return next(responses)
    owner.generate = generate
    result = owner.propose_candidates(task={"task_id": "test", "task": "logistics_sorting", "robot": "g1_dex3",
        "agent": "cap", "agent_profile": "offline_data_engine"}, context={"round": 0, "k": 1,
        "top_candidates": [{"candidate_id": "parent", "program": "seed", "score": 0}]},
        seed_skill_context={}, library_snapshot=[])
    assert len(result) == 1 and len(requests) == 2
    assert "known_completed_invalid_proposal" in requests[1]
