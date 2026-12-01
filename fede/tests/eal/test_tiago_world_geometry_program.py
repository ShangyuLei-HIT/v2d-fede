"""CPU TaskProgram admission/dataflow only; no assertion certifies a physical grasp."""
import ast
from copy import deepcopy
import json
from pathlib import Path

import pytest

from fede.eal.interactive_trial import compile_trial_program
from tools.fede.focused_full_workflow import task_program


TESTDIR = Path(__file__).resolve().parent
SHADOW = TESTDIR.parent
ROOT = next((p for p in TESTDIR.parents if (p/'pyproject.toml').is_file() and (p/'src/fede').is_dir()),
            Path('/workspace/fede'))
PROGRAM = next((p/'tiago_sorting_v10.py' for p in TESTDIR.parents if (p/'tiago_sorting_v10.py').is_file()),
               ROOT/'tools/fede/functional_alignment_programs/tiago_sorting_v10.py')
HERE = SHADOW if (SHADOW/'generated_world_geometry_candidates_v2.json').is_file() else TESTDIR/'fixtures/tiago_world_geometry_prior'


def scope():
    return compile_trial_program(PROGRAM.read_text(), str(PROGRAM),
                                 execution_mode='native_api_program').__globals__


def test_real_host_accepts_v10_and_enforces_both_capacity_boundaries():
    source = PROGRAM.read_text()
    payload = {'instructions': ['Run the bounded native diagnostic.'], 'source': source}
    assert task_program(payload) == payload
    remaining = 64000-len(source.encode())
    exact = source+'#'+'x'*(remaining-2)+'\n'
    assert len(exact.encode()) == 64000
    assert task_program({**payload, 'source': exact})['source'] == exact
    with pytest.raises(ValueError, match='bounded complete UTF-8'):
        task_program({**payload, 'source': exact+'\n'})
    escaped = source+'#'+'"'*(remaining-2)+'\n'
    oversized = {'instructions': ['x'*1800]*16, 'hypothesis': 'x'*3000, 'source': escaped}
    assert len(escaped.encode()) == 64000 and len(json.dumps(oversized)) > 100000
    with pytest.raises(ValueError, match='bounded instructions'):
        task_program(oversized)


def test_v10_uses_the_explicit_initial_API_option_and_retains_separate_receipts():
    generated = json.loads((HERE/'generated_world_geometry_candidates_v2.json').read_text())
    world = generated['world_geometry']
    body = {'position': world['position'], 'quaternion_wxyz': world['quaternion_wxyz'],
            'corners': world['corners_world_m']}
    calls = []
    class API:
        def get_task_context(self): return {'target_id': 'parcel_target'}
        def observe(self): return {'world_fact': {'physics': {'objects': {'parcel_target': deepcopy(body)}}}}
        def segment_text(self, camera, target):
            return {'ok': True, 'labels': [target], 'masks': [{'fixture': 'actual-mask-receipt'}]}
        def generate_grasps(self, camera, mask, **kwargs):
            calls.append(deepcopy(kwargs))
            return deepcopy(generated)
        def get_robot_state(self): return {'timestamp_s': world['native_time_s']}
    memory = {}
    scope()['capture_pick_candidates'](API(), memory)
    assert calls == [{'arm': 'right', 'max_candidates': 32, 'backend': 'native_geometry',
                      'approach_tilt_deg': 70., 'geometry_source': 'world_fact_box_corners',
                      'object_id': 'parcel_target'}]
    assert memory['pickup_world_geometry'] == generated['world_geometry']
    assert memory['pickup_sensor_geometry_receipt'] == generated['sensor_geometry_receipt']
    assert memory['pickup_candidates'] == generated
    assert memory['pickup_candidate_poses_changed_in_program'] is False


def test_v10_does_not_recapture_and_preserves_original_accuracy_action_and_return_functions():
    old = (ROOT/'tools/fede/functional_alignment_programs/tiago_sorting_v8.py').read_text()
    new = PROGRAM.read_text()
    def functions(source):
        return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef)}
    before, after = functions(old), functions(new)
    assert {name for name in before if before[name] != after[name]} == {
        'contact_check', 'capture_pick_candidates', 'choose_pick_candidate'}
    assert 'recapture_pick_candidates_after_dock' not in after
    assert before['check_pick_target_stability'] == after['check_pick_target_stability']
    assert before['source_waypoint'] == after['source_waypoint']
    assert before['execute_selected_pick_candidate'] == after['execute_selected_pick_candidate']
    begin, end = "    memory['contact_release']", "    api.mark('unscored_contact_lift_place_closed')"
    assert old[old.index(begin):old.index(end)] == new[new.index(begin):new.index(end)]


def test_sealed_actual_API_replay_has_six_original_candidates_passing_unchanged_strict_ik():
    replay = json.loads((HERE/'sealed_CPU_replay_result_v2.json').read_text())
    assert replay['actual_initial_mask_and_default_API_complete_output_equal_sealed'] is True
    assert replay['postdock_actual_target_pixels'] == 0
    assert replay['strict_IK_eligible_indices'] == [1, 5, 13, 17, 25, 29]
    assert replay['selected_clearance']['accepted'] is True
    assert replay['selected_clearance']['object_center_offset_m'] == 0.
    assert replay['selected_clearance']['minimum_clearance_m'] > .008
    assert replay['native_actions'] == 0 and replay['physical_success_claimed'] is False
