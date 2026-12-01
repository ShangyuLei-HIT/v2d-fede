"""Meaningful CPU checks of diagnostic target/pose lineage and physical gates.

Local data doubles do not claim native execution; the expensive root remains
necessary. The source square-stance contract is compared to the actual helper.
"""
import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fede.eal.interactive_trial import compile_trial_program

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / 'tools/fede/functional_alignment_programs/g1_sorting_v4.py'


@pytest.fixture
def program():
    return compile_trial_program(PROGRAM.read_text(), str(PROGRAM),
        execution_mode='native_api_program').__globals__


def test_return_predicate_and_controller_remain_original(program):
    def functions(path):
        tree = ast.parse(path.read_text())
        return {node.name: ast.dump(node, include_attributes=False)
                for node in tree.body if isinstance(node, ast.FunctionDef)}
    before = functions(PROGRAM.with_name('g1_sorting_v3.py'))
    after = functions(PROGRAM)
    for name in ('check_stable_placement', 'measured_return_to_support', 'fixed_target_motor_reference'):
        assert after[name] == before[name]
    tree = ast.parse(PROGRAM.read_text())
    calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
             and node.func.value.id == 'api']
    assert 'set_gripper' in calls and 'set_grippers' in calls
    assert 'primitive' not in calls


def test_source_square_stance_matches_real_canonical_map_algorithm(program):
    from logistics_benchmark.runtime.helpers.navigation import square_stance, free_space
    from logistics_benchmark.runtime.primitives.observations import NavigationMap
    occupied = np.zeros((120, 120), dtype=bool)
    occupied[20:100, 20:60] = True
    transform = np.diag([.05, .05, 1.])
    nav = NavigationMap(occupied, transform, .05)
    data = {'occupied': occupied.tolist(), 'T_map_px': transform.tolist(),
            'resolution_m': .05, 'robot_radius_m': .2}
    facing, goal = np.array([2.95, 3.]), np.array([4., 3.])
    expected = square_stance(nav, facing, goal, .43, .15, .14, free_space(nav, .2))
    actual = program['source_square_stance'](None, data, facing, goal, .43, .15, .14)
    assert np.allclose(actual[0], expected[0], atol=1e-12, rtol=0.)
    assert actual[1] == pytest.approx(expected[1], abs=1e-12)


def test_visible_quantile_matches_actual_source_numpy_semantics(program):
    points = np.random.default_rng(17).normal(size=(91, 3))
    actual = program['visible_quantile_bounds'](points, [.02, .98])
    assert np.allclose(actual, np.quantile(points, [.02, .98], axis=0), atol=1e-14, rtol=0.)


def test_stance_uses_current_robot_state_without_sparse_visual_fields(program):
    class StateAPI:
        def __init__(self): self.pose = [.5, 0., .1]
        def get_robot_state(self):
            return {'world_from_torso': np.eye(4).tolist(),
                    'source_arm_shoulder_in_torso': {'right': [0., -.1, 1.1]}}
        def observe(self): raise AssertionError('planning must not depend on sparse visual body annotations')
        def get_base_pose(self): return self.pose
        def knowledge(self, name):
            return {'settings': {'grasp': {'shape_quantiles': [.02, .98], 'approach_height': .1, 'grasp_range': .36},
                    'motion': {'stance_clearance': .15, 'right_hand_offset': .14,'arrival_angle':.1}}, 'navigation': {},
                'calibration': {'jaw_samples': {'right': [{'palm_to_jaw': [[1.,0.,0.,.07],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]}]}}}[name]
        def plan_navigation(self, point): return {'route_exists': True, 'snap_distance_m': 0.}
        def base_pose_is_free(self, x, y): return True
        def navigate_to_pose(self, x, y, yaw, **options): self.pose=[x,y,yaw];return {'ok': True}
    program['target_capture'] = lambda *args: ({'labels': ['parcel_target']}, {}, {'points': [[1.,0.,1.]]*12})
    program['source_square_stance'] = lambda *args: (np.array([.5,0.]),0.)
    memory = {}
    program['prepare_shared_grasp_stance'](StateAPI(), memory, 'parcel_target')
    assert memory['shared_grasp_stance']['source_reach_m'] == pytest.approx(.43)
    assert memory['shared_grasp_stance']['requested_yaw_tolerance_rad']==.1
    assert 'sparse visual' in memory['shared_grasp_stance']['source_pose_provenance']


def test_target_motion_tracks_pose_and_refuses_stale_geometry(program):
    anchor = {'position': [1., 2., .5], 'quaternion_wxyz': [1., 0., 0., 0.]}
    pose = {'position': [1.1, 2., .6], 'quaternion_wxyz': [1., 0., 0., 0.], 'frame': 'world'}
    angle = .02
    current = {'position': [1.002, 2., .5],
               'quaternion_wxyz': [math.cos(angle/2), 0., 0., math.sin(angle/2)]}
    result = program['tracked_candidate_pose']({'pose': pose}, 'pose', anchor, current)
    assert result['position'] == pytest.approx([1.002+.1*math.cos(angle), 2.+.1*math.sin(angle), .6])
    assert result['quaternion_wxyz'] == pytest.approx(current['quaternion_wxyz'])
    stale = {**current, 'position': [1.016, 2., .5]}
    with pytest.raises(ValueError, match='retained same-root'):
        program['tracked_candidate_pose']({'pose': pose}, 'pose', anchor, stale)
    assert pose['position'] == [1.1, 2., .6]


class PickAPI:
    def __init__(self, *, stale_after_pre=False, bad_ik=False):
        self.time = 0.
        self.stale_after_pre = stale_after_pre
        self.bad_ik = bad_ik
        self.executed = []
        self.closed = 0
        self.goal = {'position': [0., 0., .8], 'quaternion_wxyz': [1., 0., 0., 0.], 'frame': 'world'}
        self.parcel = {'position': [0., 0., .7], 'quaternion_wxyz': [1., 0., 0., 0.],
            'hand_contacts': [], 'support_contacts': ['table'], 'angular_velocity': [0., 0., 0.],
            'contacts_valid': True, 'hand_link_force_evidence': {'valid': True, 'source': 'PhysX_contact_force_matrix'},
            'hand_link_force_n': {'right_hand': 0.}}
        self.selected_pose = {**copy.deepcopy(self.goal), 'position': [0., 0., .85]}
        self.pre_pose = {**copy.deepcopy(self.goal), 'position': [0., 0., .95]}
        self.candidate = {'pose': self.selected_pose, 'pregrasp_pose': self.pre_pose, 'score': 1.,
            'tcp_frame': 'right_hand_palm_link', 'arm': 'right', 'grasp_verified': False}
        self.mask = {'shape': [2, 2], 'runs': [[0, 4]], 'timestamp_s': 0., 'camera': 'ego'}

    def segment_text(self, camera, target):
        assert (camera, target) == ('head', 'parcel_target')
        return {'ok': True, 'labels': [target], 'masks': [self.mask]}

    def mask_to_point_cloud(self, mask, camera, frame):
        assert mask is self.mask and (camera, frame) == ('head', 'world')
        return {'points': [[0., 0., .7]] * 12, 'timestamp_s': 0.}

    def observe(self):
        return {'world_fact': {'physics': {'objects': {'parcel_target': copy.deepcopy(self.parcel)},
            'physics_valid': True, 'robot_upright': True}}}

    def generate_grasps(self, camera, mask, **options):
        assert mask is self.mask and camera == 'head'
        assert options == {'arm': 'right', 'max_candidates': 32}
        return {'ok': True, 'pose_contract': 'native_tcp', 'arm': 'right', 'grasps': [copy.deepcopy(self.candidate)]}

    def select_grasp(self, grasps, strategy):
        assert strategy == 'highest_score'
        return copy.deepcopy(grasps['grasps'][0]) if grasps['grasps'] else None

    def solve_ik(self, pose, **options):
        assert options['arm'] == 'right'
        return {'ok': True, 'quality': {'converged': True,
            'position_errors_m': {'right': .005 if self.bad_ik else .003},
            'rotation_errors_rad': {'right': .01}}, 'joint_positions': [0.] * 7}

    def plan_motion(self, pose, **options):
        return {'ok': True, 'collision_aware': True, 'trajectory': {'joint_positions': [[0.] * 7],
            'expected_start': [0.] * 7, 'joint_names': ['q'+str(i) for i in range(7)], 'arm': 'right',
            'dt_s': .04, 'planning_context': {'scene_hash': 'real-unit-data-double', 'attachments': []},
            'unit_pose': copy.deepcopy(pose)}}

    def open_gripper(self, **options):
        return {'ok': True}

    def set_gripper(self,position,**options):
        assert position==1. and options['arm']=='right' and options['max_steps']==50
        return {'ok':True,'status':'measured_target_reached','final_normalized_error':0.}

    def execute_trajectory(self, path):
        self.executed.append(copy.deepcopy(path['unit_pose']))
        self.goal = copy.deepcopy(path['unit_pose'])
        if self.stale_after_pre and len(self.executed) == 1:
            self.parcel['position'][0] += .02
        self.time += .04
        return {'ok': True, 'tracking_reference_offsets_rad': {'right': [0.] * 7}}

    def get_robot_state(self):
        return {'timestamp_s': self.time, 'joint_positions': {'q'+str(i): 0. for i in range(7)},
            'arms': {'right': {'joint_names': ['q'+str(i) for i in range(7)],
                'joint_positions': [0.] * 7, 'end_effector_pose': copy.deepcopy(self.goal)}}}

    def command(self, command):
        self.time += command['seconds']

    def close_gripper(self, **options):
        self.closed += 1
        self.parcel['hand_contacts'] = ['right']
        return {'ok': True}

    def knowledge(self, name):
        return {'calibration': {'arm_limits': {'right': [[-3.] * 7, [3.] * 7]}},
                'settings': {'grasp': {'lift_height': .18, 'approach_attempts': 2,'open_seconds':1.}},
                'action_contract': {'duration': {'quantum_seconds': .004,'maximum_seconds':1.}}}[name]


def test_shared_pick_consumes_target_native_pose_and_waits_for_stable_readback(program):
    program['prepare_shared_grasp_stance'] = lambda *args: None
    api, memory = PickAPI(), {}
    anchor = program['shared_calibrated_pick'](api, memory, 'parcel_target')
    assert api.executed[:2] == [api.pre_pose, api.selected_pose]
    assert memory['shared_pregrasp_1']['stable_frames'] == 3
    assert memory['shared_grasp_descent']['stable_frames'] == 3
    assert api.closed == 1
    assert api.executed[2]['position'][2] == pytest.approx(.85+.18)
    assert anchor['position'] == [0., 0., .7]


def test_stale_target_after_pre_never_descends_or_closes(program):
    program['prepare_shared_grasp_stance'] = lambda *args: None
    api = PickAPI(stale_after_pre=True)
    with pytest.raises(ValueError, match='retained same-root'):
        program['shared_calibrated_pick'](api, {}, 'parcel_target')
    assert len(api.executed) == 1
    assert api.closed == 0


def test_source_ik_success_with_insufficient_accuracy_issues_no_motion(program):
    program['prepare_shared_grasp_stance'] = lambda *args: None
    api = PickAPI(bad_ik=True)
    with pytest.raises(ValueError, match='no actual-target calibrated candidate'):
        program['shared_calibrated_pick'](api, {}, 'parcel_target')
    assert api.executed == [] and api.closed == 0


def test_oversized_native_path_refuses_before_execution(program):
    api = PickAPI()
    planned = api.plan_motion(api.pre_pose)
    planned['trajectory']['joint_positions'] = [[0.]*7]*5000
    planned['trajectory']['dt_s'] = 1.
    with pytest.raises(ValueError,match='finite servo scale'):
        program['guarded_plan_execution'](api,{},'pre',api.pre_pose,planned,'parcel_target',api.parcel,15.)
    with pytest.raises(ValueError,match='15s admission'):
        program['require_short_diagnostic_plan'](planned,'tool')
    assert api.executed == [] and api.time == 0.


@pytest.mark.parametrize('quantum',[.004,.01])
def test_open_admission_uses_real_gripper_period_and_remaining_absolute_budget(program,quantum):
    class PeriodAPI:
        def knowledge(self,name):return {'duration':{'quantum_seconds':quantum,'maximum_seconds':1.}}
        def get_robot_state(self):return {'timestamp_s':10.}
    api=PeriodAPI()
    assert program['gripper_control_period'](api)==pytest.approx(.02)
    admitted=program['pregrasp_open_admission'](api,12.,1.,1.)
    assert admitted['admitted'] is True and admitted['maximum_steps']==50
    assert admitted['maximum_open_seconds']==pytest.approx(1.)
    refused=program['pregrasp_open_admission'](api,11.99,1.,1.)
    assert refused['admitted'] is False
    default_open=program['pregrasp_open_admission'](api,30.,1.,24.)
    assert default_open['maximum_steps']==1200 and default_open['maximum_open_seconds']==24.
    assert default_open['admitted'] is False


def test_bounded_open_must_reach_measured_target_before_checked_path(program):
    class UnopenedAPI(PickAPI):
        def set_gripper(self,*args,**options):return {'ok':False,'status':'gripper_step_limit'}
    program['prepare_shared_grasp_stance']=lambda *args:None
    api=UnopenedAPI()
    with pytest.raises(ValueError,match='bounded source-duration open'):
        program['shared_calibrated_pick'](api,{},'parcel_target')
    assert api.executed==[] and api.closed==0


def test_fresh_body_ik_refusal_consumes_another_same_root_candidate_without_reset(program):
    class ReplanAPI(PickAPI):
        def __init__(self): super().__init__(); self.ik_calls=0
        def generate_grasps(self, camera, mask, **options):
            generated=super().generate_grasps(camera,mask,**options)
            second=copy.deepcopy(self.candidate)
            second['pose']['position'][0]=.01
            second['pregrasp_pose']['position'][0]=.01
            second['score']=.5
            generated['grasps'].append(second)
            return generated
        def solve_ik(self, pose, **options):
            self.ik_calls+=1
            result=super().solve_ik(pose,**options)
            if self.ik_calls==3: result['quality']['position_errors_m']['right']=.02
            return result
    program['prepare_shared_grasp_stance']=lambda *args:None
    api,memory=ReplanAPI(),{}
    program['shared_calibrated_pick'](api,memory,'parcel_target')
    assert memory['shared_grasp_capture']['physical_pre_attempts']==2
    assert memory['shared_grasp_capture']['screening'][0]['fresh_after_pre_refusal']['source_ik']['quality']['position_errors_m']['right']==.02
    assert len(api.executed)==4 and api.executed[1]['position'][0]==.01
    assert memory['selected_actual_grasp']['pose']['position'][0]==.01
    assert api.closed==1
