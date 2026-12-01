"""CPU input regressions; these checks do not launch or validate physics."""
import copy
import json
import re

import pytest

from fede.eal.interactive_trial import compile_trial_program
from fede.eal.schema import sha256
from tools.fede import focused_full_workflow as workflow
from tools.fede import preflight_functional_workflow as driver


def test_diagnostic_strategy_reaches_prepared_contract_without_rewriting_formal_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(driver, 'ROOT', tmp_path)
    monkeypatch.setattr(workflow, 'ROOT', tmp_path)
    campaign=tmp_path/'formal'
    campaign.mkdir()
    original={'initial_strategy':{'strategy_version':'parcel020-dev-H0',
        'instructions':['Solve only parcel_020 using its old scene-specific approach.']},
        'episodes':[{'scene_id':'original_focus'}], 'source_config':'unchanged-source.json'}
    for name,value in [('focused_plan.json',original), ('source_plan.json',{'original_matrix':72}),
                       ('boundary_pin.json',{}), ('materialized_deployments.json',{})]:
        (campaign/name).write_text(json.dumps(value)+'\n')
    before={path.name:path.read_bytes() for path in campaign.iterdir()}
    output=driver.copied_inputs(campaign,tmp_path/'runs/test/diagnostic')
    focused=json.loads((output/'focused_plan.json').read_text())
    assert {key:value for key,value in focused.items() if key!='initial_strategy'} == {
        key:value for key,value in original.items() if key!='initial_strategy'}
    assert before == {path.name:path.read_bytes() for path in campaign.iterdir()}
    assert (output/'source_plan.json').read_bytes() == before['source_plan.json']
    provenance=json.loads((output/'diagnostic_strategy_provenance.json').read_text())
    assert provenance['source_focused_plan'] == driver.reference(campaign/'focused_plan.json')
    assert provenance['source_initial_strategy_hash'] == sha256(original['initial_strategy'])

    # Exercise the real round preparation and resource serialization. Only its
    # external attachment/source inventory are CPU fixtures; no planner runs.
    owner=workflow.WorkflowCampaign.__new__(workflow.WorkflowCampaign)
    owner.output,owner.focused=output,focused
    owner.agents,owner.focused_count,owner.formal_count=('cap',),2,72
    owner.source,owner.generation,owner.pin={'preparation':'cpu_fixture'}, {}, {}
    owner.plan,owner.provider_contract={'plan_hash':sha256('cpu_plan')},{}
    configuration={'cap':{'logistics_sorting/g1_dex3':{
        'initial_contract':{},'initial_memory':{},'strategy':{}}}}
    monkeypatch.setattr(workflow,'trial_configurations',lambda *args:copy.deepcopy(configuration))
    monkeypatch.setattr(workflow,'selected_sources',lambda pin:[])
    monkeypatch.setattr(workflow,'attach_agent',lambda *args,**kwargs:{'cpu_fixture_only':True})
    episode={'task':'logistics_sorting','robot':'g1_dex3','agent':'cap','episode_id':'current_case'}
    owner.prepare_round(0,[episode],unscored_development=True)
    resources=json.loads((owner.directory/'cap_base_resources.json').read_text())
    sent=resources['logistics_sorting/g1_dex3']['initial_contract']['agent_strategy']
    assert sent == focused['initial_strategy'] == driver.DIAGNOSTIC_STRATEGY
    assert provenance['diagnostic_initial_strategy_hash'] == sha256(sent)
    assert 'public_task/job_instruction' in ' '.join(sent['instructions'])
    assert 'api.get_task_context()' in ' '.join(sent['instructions'])
    assert not re.search(r'parcel_\w+|logistics_sorting_s\d+',json.dumps(sent))
    assert resources['logistics_sorting/g1_dex3']['initial_memory'] == {}
    assert owner.configurations['cap']['logistics_sorting/g1_dex3']['strategy']['max_repairs'] == 8


@pytest.mark.parametrize('target_id',['parcel_target','a_different_current_target'])
def test_known_argument_repair_keeps_target_bound_to_fresh_api_context(target_id):
    class ReadOnlyInputFixture:
        def __init__(self):
            self.base,self.clock,self.sorted=[0.,0.,0.],0.,[]
        def get_robot_state(self):
            return {'timestamp_s':self.clock}
        def get_base_pose(self):
            return self.base[:]
        def plan_navigation(self,goal):
            return {'route_exists':True,'snap_distance_m':0.}
        def navigate_to_pose(self,x,y,yaw,tolerance_m=None):
            if x==100.:
                return {'ok':False,'error':{'type':'blocked_goal'}}
            self.base,self.clock=[x,y,yaw],self.clock+.1
            return {'ok':True}
        def get_task_context(self):
            return {'target_id':target_id}
        def sort_all(self,ids):
            self.sorted.extend(ids)
    api=ReadOnlyInputFixture()
    bad=compile_trial_program(driver.INITIAL_SOURCE,'known_error.py',execution_mode='native_api_program',api=api)
    with pytest.raises(TypeError,match='arm'):
        bad(api,{}, {'job_instruction':{'target_id':target_id}})
    assert api.clock==0. and api.sorted==[]
    repaired=driver.INITIAL_SOURCE.replace("api.get_robot_state(arm='left')",'api.get_robot_state()')
    good=compile_trial_program(repaired,'cpu_argument_repair.py',execution_mode='native_api_program',api=api)
    memory={}
    good(api,memory,{'job_instruction':{'target_id':target_id}})
    assert api.sorted == [target_id]
    assert memory['navigation']['ok'] is True and memory['navigation_displacement_m'] >= .1
    assert memory['blocked_navigation_no_action'] is True


def _selected_plan(task='tote_exchange', robot='pal_tiago_dual', scene_id='tote_exchange_s01'):
    order={'target_count':1,'targets':[{'target_id':'original_target'}]}
    work_order_hash=sha256(order)
    return {'episodes':[{'task':task,'robot':robot,'scene_id':scene_id,'agent':'cap',
        'repetition':1,'horizon':'short','episode_id':'selected_native_episode',
        'work_order_hash':work_order_hash}],
        'scenes':[{'task':task,'scene_id':scene_id,'horizon':'short',
            'work_order_hash':work_order_hash,'work_order':order}]}


@pytest.mark.parametrize('selection',[
    ('logistics_sorting','g1_dex3','logistics_sorting_s04'),
    ('logistics_sorting','pal_tiago_dual','logistics_sorting_s01'),
    ('tote_exchange','g1_dex3','tote_exchange_s01'),
    ('tote_exchange','pal_tiago_dual','tote_exchange_s01'),
])
def test_selection_preserves_the_original_short_episode_and_work_order(selection):
    task,robot,scene_id=selection
    plan=_selected_plan(*selection)
    before=copy.deepcopy(plan)
    selected=driver.select_episode(plan,task=task,robot=robot,scene_id=scene_id)
    assert selected == plan['episodes'][0] and selected is not plan['episodes'][0]
    assert plan == before
    selected['work_order_hash']='changed_copy'
    assert plan == before


@pytest.mark.parametrize('mutation',[
    lambda p:p['episodes'][0].update(horizon='long'),
    lambda p:p['scenes'][0].update(horizon='long'),
    lambda p:p['scenes'][0]['work_order'].update(target_count=17),
    lambda p:p['scenes'][0]['work_order']['targets'][0].update(target_id='substituted'),
    lambda p:p['episodes'][0].update(work_order_hash='sha256:different_work_order'),
    lambda p:p['episodes'].append(copy.deepcopy(p['episodes'][0])),
])
def test_selection_rejects_long_subsets_changed_work_orders_and_ambiguous_episodes(mutation):
    plan=_selected_plan()
    mutation(plan)
    with pytest.raises(ValueError):
        driver.select_episode(plan,task='tote_exchange',robot='pal_tiago_dual',scene_id='tote_exchange_s01')


def test_unsupported_or_absent_selection_cannot_dispatch_another_task():
    with pytest.raises(ValueError,match='declared diagnostic'):
        driver.initial_source('logistics_sorting','unsupported_body')
    with pytest.raises(ValueError,match='exactly one'):
        driver.select_episode(_selected_plan(),task='tote_exchange',robot='pal_tiago_dual',scene_id='missing')


def test_tiago_sorting_workflow_uses_the_existing_target_bound_repair_source():
    source = driver.initial_source('logistics_sorting', 'pal_tiago_dual')
    assert source == driver.INITIAL_SOURCE
    assert "task = api.get_task_context()" in source
    assert "task['target_id']" in source
    assert 'parcel_020' not in source and 'parcel_target' not in source
    # This declares a diagnostic starting program. TIAGO still has to repair
    # the real unsupported G1 primitive and pass the unchanged native work
    # order; selecting this source supplies no successful trajectory.
    assert "api.sort_all([task['target_id']])" in source


def test_workflow_driver_rejects_the_old_g1_s04_scope_before_any_dispatch(tmp_path):
    with pytest.raises(ValueError, match='requires TIAGO Sorting s01'):
        driver.execute(tmp_path/'absent_campaign', tmp_path/'absent_output',
            robot='g1_dex3', scene_id='logistics_sorting_s04')
    assert not (tmp_path/'absent_output').exists()


@pytest.mark.parametrize('robot',['g1_dex3','pal_tiago_dual'])
def test_tote_argument_repair_keeps_the_whole_bound_goal_and_observation_command_loop(robot):
    goal={'task_id':'original_exchange','goal':{'targets':[{'old_bin_id':'old',
        'product_ids':['product_01','product_02'],'slot_id':'slot','destination_id':'destination'}]}}
    class ToteInputFixture:
        def __init__(self):
            self.clock,self.base,self.commands,self.status_reads=0.,[0.,0.,0.],[],0
        def get_robot_state(self):
            return {'timestamp_s':self.clock,'embodiment':robot}
        def get_base_pose(self):
            return self.base[:]
        def plan_navigation(self,xy):
            return {'route_exists':True,'snap_distance_m':0.}
        def navigate_to_pose(self,x,y,yaw,tolerance_m=None):
            if x==100.:
                return {'ok':False,'error':{'type':'blocked_goal'}}
            self.base,self.clock=[x,y,yaw],self.clock+.1
            return {'ok':True}
        def get_task_context(self):
            return copy.deepcopy(goal)
        def observe(self):
            return {'clock':self.clock,'sample':len(self.commands)}
        def controller_step(self,observation,public_task):
            assert public_task==goal
            assert observation=={'clock':self.clock,'sample':len(self.commands)}
            return {'hold_ticks':6,'joint_positions':{'native_fixture':len(self.commands)}} if len(self.commands)<2 else None
        def controller_status(self):
            self.status_reads+=1
            return {'task_success':None,'native_task_verdict_authoritative':True}
        def command(self,command):
            self.commands.append(copy.deepcopy(command));self.clock+=.05
    api=ToteInputFixture();source=driver.initial_source('tote_exchange',robot)
    bad=compile_trial_program(source,'tote_known_error.py',execution_mode='native_api_program',api=api)
    with pytest.raises(TypeError,match='arm'):
        bad(api,{},goal)
    assert api.clock==0. and not api.commands
    # This is a CPU check of the permitted argument edit, not a model repair or
    # any assertion of real physical/controller/task success.
    source=source.replace("api.get_robot_state(arm='left')",'api.get_robot_state()')
    good=compile_trial_program(source,'tote_cpu_argument_repair.py',execution_mode='native_api_program',api=api)
    memory={};good(api,memory,goal)
    assert len(api.commands)==2 and api.status_reads==3
    assert memory['navigation_displacement_m']>=.1 and memory['blocked_navigation_no_action'] is True
    assert memory['controller_status']['task_success'] is None
    assert goal['goal']['targets'][0]['product_ids']==['product_01','product_02']
