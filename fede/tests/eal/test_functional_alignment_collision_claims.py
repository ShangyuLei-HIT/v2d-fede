"""CPU gate controls only; these fixtures are not native/GPU acceptance evidence."""
import hashlib
import pytest
from fede.eal.functional_alignment_acceptance import _global_checks
from fede.eal.skill_seed import read_frozen_skill


class ReachedIndependentPlannerEvidence(Exception):
    pass


class IndependentPlannerReader:
    def read(self, reference):
        raise ReachedIndependentPlannerEvidence('native joint/pose checks accepted; separate GPU evidence follows')


def native_memory_bundle(single_collision, pose_collision):
    text = '# Prior\nMiddle guidance\nEnd\n'
    identity = 'sha256:'+hashlib.sha256(text.encode()).hexdigest()
    seed = {'skills':[{'skill_id':'prior','version':1,'skill_hash':identity,'frozen_content':text}]}
    memory = {'single_plan':{'ok':True}, 'single_execution':{'ok':True},
        'single_measured_displacement_rad':.02,'single_readback_error_rad':.002,
        'pose_plan':{'ok':True},'pose_execution':{'ok':True},
        'pose_readback_position_error_m':.001,'pose_readback_rotation_error_rad':.01,
        'unreachable_no_native_action':True,'unreachable_plan':{'ok':False,'error':{'type':'no_solution'}},
        'stale_no_native_action':True,'stale_execution':{'ok':False},
        'skill_read':read_frozen_skill(seed,'prior',start=2,end=2)}
    if single_collision is not None:
        memory['single_plan']['collision_aware'] = single_collision
    if pose_collision is not None:
        memory['pose_plan']['collision_aware'] = pose_collision
    return {'trial':{'final_memory':memory,'official_skill_seed':seed}}


@pytest.mark.parametrize('single_collision,pose_collision', [(False,True),(None,True),(True,False),(True,None)])
def test_joint_or_pose_interpolation_cannot_pass_collision_planning_check(single_collision,pose_collision):
    bundles = {'logistics_sorting/'+robot:native_memory_bundle(single_collision,pose_collision)
               for robot in ('g1_dex3','pal_tiago_dual')}
    with pytest.raises(ValueError,match='single joint/pose native readbacks are incomplete'):
        _global_checks(IndependentPlannerReader(), {}, bundles, {})


def test_collision_aware_joint_and_pose_control_reaches_independent_gpu_evidence():
    robots = ('g1_dex3','pal_tiago_dual')
    bundles = {'logistics_sorting/'+robot:native_memory_bundle(True,True) for robot in robots}
    checks = {'obstacle_detour':{'robot_reports':{robot:{} for robot in robots}}}
    with pytest.raises(ReachedIndependentPlannerEvidence):
        _global_checks(IndependentPlannerReader(), checks, bundles, {})
