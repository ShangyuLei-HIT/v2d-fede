#!/usr/bin/env python3
"""Unscored native acceptance through the existing complete workflow.

Uses WorkflowCampaign, Coordinator, NativeWorkflowActor and SkillRegistry.
This driver never starts the focused 2 or the formal 72, edits a grader, or
replays an existing root. Independent verification retains its five seeds.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

from fede.eal.full_workflow import Coordinator,RobotExecutionEngine
from fede.eal.functional_alignment_acceptance import verify_workflow_report
from fede.eal.research_campaign import _materialized
from fede.eal.timing import configure_timing
from fede.eal.schema import sha256
from fede.rsi.round_archive import write_once
from tools.fede.focused_full_workflow import WorkflowCampaign,reference
from tools.fede.full_workflow_native_actor import NativeWorkflowActor
from tools.fede.focused_parcel_rsi import validate_strategy
from tools.fede.start_functional_diagnostic import validate_workflow_selection


DIAGNOSTIC_STRATEGY={
    'strategy_version':'functional-workflow-public-task-v1',
    'instructions':[
        'Solve the exact frozen work order in public_task/job_instruction. Read api.get_task_context() for the current target identity; do not substitute a target or approach from another scene.',
        'Inspect fresh robot state, task predicates, authorized geometry and the declared API contract before acting. Read world_fact and robot_observable as separate authorized channels.',
        'Preserve the supplied TaskProgram native navigation, measured readback and blocked-goal checks, then complete the current work order with declared guarded native primitives.',
        'Repair actual program errors using their recorded causal evidence. Preserve valid physical progress within a trial; explicitly classify whether a complete repaired source can start from fresh observations and empty memory in a new root.',
        'A returned command is an attempt. Check measured physical progress and the original native task predicate; never teleport, reset physical progress, change a grader or declare success from generated text.'
    ],
    'hypothesis':'A scene-independent strategy keeps local repair bound to the current frozen public task.',
    'evidence_refs':[],
    'expected_effect':'Evaluate repair and skill transfer without inheriting another task target or its specialized solution.'
}


NAVIGATION_SOURCE='''def policy(api, memory, public_task):
    state = api.get_robot_state(arm='left')
    base = api.get_base_pose()
    memory['navigation_initial_base'] = base
    goal = None
    for distance in [.25, .4]:
        for offset in [0., math.pi/2., -math.pi/2., math.pi]:
            candidate = [base[0]+distance*math.cos(base[2]+offset),
                         base[1]+distance*math.sin(base[2]+offset),base[2]]
            route = api.plan_navigation(candidate[:2])
            if route['route_exists'] and route['snap_distance_m'] <= .015:
                goal = candidate
                break
        if goal is not None:
            break
    if goal is None:
        raise ValueError('no exact source-map route for native navigation check')
    memory['navigation'] = api.navigate_to_pose(goal[0],goal[1],goal[2],tolerance_m=.1)
    actual = api.get_base_pose()
    memory['navigation_displacement_m'] = math.hypot(actual[0]-base[0],actual[1]-base[1])
    if memory['navigation']['ok'] is not True or memory['navigation_displacement_m'] < .1:
        raise ValueError('native navigation and measured stop have not passed')
    clock = api.get_robot_state()['timestamp_s']
    memory['blocked_navigation'] = api.navigate_to_pose(100.,100.,0.)
    memory['blocked_navigation_no_action'] = api.get_robot_state()['timestamp_s'] == clock
    task = api.get_task_context()
'''

INITIAL_SOURCE=NAVIGATION_SOURCE+'''\
    api.sort_all([task['target_id']])
'''

TOTE_INITIAL_SOURCE=NAVIGATION_SOURCE+'''\
    while True:
        observation = api.observe()
        command = api.controller_step(observation, task)
        memory['controller_status'] = api.controller_status()
        if command is None:
            break
        api.command(command)
'''


def initial_source(task, robot):
    if task == 'logistics_sorting' and robot in ('g1_dex3', 'pal_tiago_dual'):
        return INITIAL_SOURCE
    if task == 'tote_exchange' and robot in ('g1_dex3', 'pal_tiago_dual'):
        return TOTE_INITIAL_SOURCE
    raise ValueError('no declared diagnostic TaskProgram for this task/robot')


def select_episode(plan, *, task, robot, scene_id):
    """Select one unchanged short work order; never substitute a long target."""
    initial_source(task, robot)
    matches = [e for e in plan['episodes'] if e['task'] == task
        and e['robot'] == robot and e['scene_id'] == scene_id
        and e['agent'] == 'cap' and e['repetition'] == 1]
    if len(matches) != 1:
        raise ValueError('diagnostic selection must match exactly one existing CaP episode')
    episode = matches[0]
    scenes = [s for s in plan['scenes'] if s['task'] == task and s['scene_id'] == scene_id]
    if (len(scenes) != 1 or episode.get('horizon') != 'short'
            or scenes[0].get('horizon') != 'short'
            or scenes[0].get('work_order', {}).get('target_count') != 1
            or not episode.get('work_order_hash')
            or episode['work_order_hash'] != scenes[0].get('work_order_hash')
            or episode['work_order_hash'] != sha256(scenes[0]['work_order'])):
        raise ValueError('diagnostic requires one original short work order with its unchanged hash')
    return copy.deepcopy(episode)


def read(path):
    return json.loads(Path(path).read_text())


def new_directory(path):
    path=Path(path).absolute()
    if not path.resolve().is_relative_to((ROOT/'runs/test').resolve()):
        raise ValueError('native workflow diagnostics must remain under runs/test')
    path.mkdir(parents=True,exist_ok=False)
    return path


def copied_inputs(campaign,output):
    output=new_directory(output)
    original=read(Path(campaign)/'focused_plan.json')
    focused=copy.deepcopy(original)
    focused['initial_strategy']=validate_strategy(DIAGNOSTIC_STRATEGY)
    write_once(output/'focused_plan.json',focused)
    write_once(output/'diagnostic_strategy_provenance.json',{
        'schema':'fede.functional_alignment.diagnostic_strategy.v1',
        'source_focused_plan':reference(Path(campaign)/'focused_plan.json'),
        'source_initial_strategy_hash':sha256(original['initial_strategy']),
        'diagnostic_initial_strategy_hash':sha256(focused['initial_strategy']),
        'scope':'unscored workflow diagnostic only; original formal plans and strategies unchanged',
        'imports_prior_task_solution':False})
    for name in ('source_plan.json','boundary_pin.json','materialized_deployments.json'):
        shutil.copy2(Path(campaign)/name,output/name)
    return output


def execute(campaign,output,task='logistics_sorting',robot='pal_tiago_dual',scene_id='logistics_sorting_s01'):
    validate_workflow_selection(task=task, robot=robot, scene_id=scene_id)
    campaign=Path(campaign)
    manifest=read(campaign/'execution_tree.json')
    if Path(manifest['tree']).resolve()!=ROOT.resolve():
        raise ValueError('execute the copied driver inside its selected frozen tree')
    for name,expected in manifest['copied_files'].items():
        if reference(ROOT/name)['sha256']!=expected:
            raise ValueError('frozen diagnostic source changed: '+name)
    episode=select_episode(read(campaign/'source_plan.json'),task=task,robot=robot,scene_id=scene_id)
    source=initial_source(task,robot)
    output=new_directory(output)
    write_once(output/'intent.json',{'purpose':'functional_alignment_workflow_acceptance',
        'driver':reference(__file__),'campaign':str(campaign.resolve()),
        'source_of_initial_failure':'intentional invalid keyword on an existing read-only API',
        'initial_source':source,'task':task,'scene_id':scene_id,'robot':robot,
        'selected_episode':episode,'source_plan_ref':reference(campaign/'source_plan.json'),
        'diagnostic_initial_strategy':validate_strategy(DIAGNOSTIC_STRATEGY),
        'task_search_override':{'candidate_count':1,'search_rounds':1},
        'independent_verification_seeds':[51,52,53,54,55],
        'contributes_to_campaign_success':False,'automatic_replay':False})
    from tools.fede.run_eal_two_model_campaign import _install_pyarrow_overlay
    _install_pyarrow_overlay(output)
    recorder=configure_timing(output/'timing',context={'purpose':'functional_alignment_workflow_acceptance'})
    try:
        first=copied_inputs(campaign,output/'development')
        owner=WorkflowCampaign(first)
        if select_episode(owner.plan,task=task,robot=robot,scene_id=scene_id)!=episode:
            raise ValueError('copied diagnostic changed the selected source episode')
        owner.prepare_round(0,[episode],unscored_development=True)
        owner.materialized=_materialized(owner.plan,owner.source['materialization'])
        scope=episode['task']+'/'+episode['robot']
        initial={'instructions':['Read actual native task context and complete the entire original work order with declared native capabilities.',
            'The supplied source contains a known invalid argument to a read-only API; repair its actual source.',
            'Preserve the declared native navigation/readback checks and their memory evidence before the original work order.',
            'Classify source reuse explicitly. A fresh-root solution must start from fresh observations and empty memory.'],
            'hypothesis':'repair a runtime API argument error without changing motors or predicates','source':source}
        task={**episode,'task_id':episode['episode_id'],'episode_fields':list(episode),'split':'dev',
            'round_id':'H0000','seed_skill_context':owner.seed_contexts[scope],
            'library_snapshot':owner.scoped_libraries['cap'][scope],
            'initial_program':json.dumps(initial),'workflow':{'candidate_count':1,'search_rounds':1},
            'verification_seeds':[51,52,53,54,55]}
        frozen=copy.deepcopy(owner.scoped_libraries['cap'][scope])
        actor=NativeWorkflowActor(execute_candidate=owner.execute_candidate,
            propose_candidates=owner.propose_candidates,reconstruct_program=owner.reconstruct_program,
            extract_repair_skill=owner.extract_repair_skill,output=owner.directory/'cap')
        coordinator=Coordinator(owner.directory/'cap',library=owner.libraries['cap'],
            engine=RobotExecutionEngine(owner.directory/'cap/engine'),agent_profile='offline_data_engine')
        result=coordinator.run([task],actor=actor,verifier=actor.verify,retry_threshold=0.,defer_skill_admission=True)
        rows=result['tasks']
        primary=owner.directory/'primary_seal.json'
        write_once(primary,{'split':'dev','all_primary_evaluations_closed':True,'results':rows,
            'source':'unscored acceptance development case; independent fresh native evaluation'})
        if (len(rows)!=1 or rows[0].get('task_success') is not True
                or rows[0].get('valid_for_metrics') is not True
                or '.repair.' not in rows[0].get('selected_candidate_id','')
                or not rows[0].get('skill_proposals')):
            raise ValueError('native repair, fresh evaluation and skill proposal have not all passed')
        evaluated=read(Path(rows[0]['native_result_ref']['path']).parent/'agent_trial/report.json')
        measured=evaluated.get('final_memory',{})
        if (measured.get('navigation',{}).get('ok') is not True
                or measured.get('navigation_displacement_m',0.) < .1
                or measured.get('blocked_navigation_no_action') is not True
                or measured.get('blocked_navigation',{}).get('error',{}).get('type')!='blocked_goal'):
            raise ValueError('fresh native evaluation lacks declared navigation/stop/blocked-goal evidence')
        admissions=coordinator.admit_skill_proposals(rows,verifier=actor.verify)
        write_once(owner.directory/'skill_admissions.json',admissions)
        released=[row for row in admissions if row.get('status')=='released']
        if not released:
            raise ValueError('independent five-seed reconstruction did not release a skill')
        if owner.scoped_libraries['cap'][scope]!=frozen:
            raise ValueError('skill publication changed the current frozen round')
        seal=owner.directory/'round_seal.json'
        write_once(seal,{'primary_seal':reference(primary),'admissions':reference(owner.directory/'skill_admissions.json'),
            'split':'dev','all_primary_evaluations_closed':True})
        # A distinct frozen campaign context reads the same existing registry.
        # No trial memory, simulator state or physical prefix is transferred.
        second=copied_inputs(campaign,output/'next_frozen_round')
        (second/'libraries').symlink_to((first/'libraries').resolve(),target_is_directory=True)
        (second/'skill_archives').symlink_to((first/'skill_archives').resolve(),target_is_directory=True)
        next_owner=WorkflowCampaign(second)
        if select_episode(next_owner.plan,task=episode['task'],robot=episode['robot'],scene_id=episode['scene_id'])!=episode:
            raise ValueError('next frozen context changed the selected source episode')
        next_owner.prepare_round(0,[episode],unscored_development=True)
        next_owner.materialized=_materialized(next_owner.plan,next_owner.source['materialization'])
        next_skills=next_owner.scoped_libraries['cap'][scope]
        skill=next(s for s in next_skills if s['skill_id']==released[0]['skill_id'])
        source=("def policy(api, memory, public_task):\n"
            "    memory['skill'] = api.read_skill("+json.dumps(skill['skill_id'])+", version="+str(skill['version'])+
            ", skill_hash="+json.dumps(skill['skill_hash'])+")\n"
            "    state = api.get_robot_state()\n"
            "    api.step({'arms':{'left':{'mode':'joint_position','target':state['arms']['left']['joint_positions']}}})\n")
        retrieval=next_owner.execute_candidate(task=task,
            program={'instructions':['Read the released skill in this distinct frozen context.'],'source':source},
            candidate_id='next_frozen_skill_read',output=second/'retrieval_native',
            purpose='functional_alignment_skill_retrieval',seed=episode['execution_seed'],
            library_snapshot=next_skills,seed_skill_context=next_owner.seed_contexts[scope])
        trial=read(second/'retrieval_native/native/agent_trial/report.json')
        content=trial.get('final_memory',{}).get('skill',{})
        if (trial['provider_requests']!=0 or content.get('ok') is not True
                or content.get('skill_hash')!=skill['skill_hash'] or not content.get('content')):
            raise ValueError('new frozen native context did not read the complete released skill')
        report={'schema':'fede.functional_alignment.native_workflow_acceptance.v1','status':'passed',
            'development_round_seal':reference(seal),'repaired_fresh_evaluation':rows[0]['native_result_ref'],
            'repaired_fresh_root_seal':reference(Path(rows[0]['native_result_ref']['path']).parent.parent/'root_seal.json'),
            'selected_task_program_ref':rows[0]['selected_task_program_ref'],
            'evolution_result_ref':rows[0]['evolution_result_ref'],
            'verification_reports':[reference(path) for path in sorted(actor.output.glob('verification/*/v*/verification_report.json'))],
            'admissions':admissions,'next_frozen_round_manifest':reference(next_owner.directory/'round_manifest.json'),
            'next_native_read':retrieval['native_result_ref'],'released_skill_identity':{
                key:skill[key] for key in ('skill_id','version','skill_hash')},
            'next_native_read_root_seal':retrieval['root_seal_ref'],
            'diagnostic_episode':episode,
            'native_navigation':{key:measured[key] for key in ('navigation',
                'navigation_displacement_m','blocked_navigation','blocked_navigation_no_action')},
            'contributes_to_campaign_success':False,'memory_or_physical_prefix_imported':False}
        verify_workflow_report(report, ROOT, preserved=False)
        write_once(output/'summary.json',report)
        return report
    except BaseException as exc:
        if isinstance(exc,OSError) and exc.errno==122:
            raise
        write_once(output/'failure.json',{'status':'acceptance_incomplete','error_type':type(exc).__name__,
            'reason':str(exc),'automatic_replay':False,'contributes_to_campaign_success':False})
        raise
    finally:
        recorder.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--task',choices=('logistics_sorting','tote_exchange'),default='logistics_sorting')
    parser.add_argument('--robot',choices=('g1_dex3','pal_tiago_dual'),default='pal_tiago_dual')
    parser.add_argument('--scene-id',default='logistics_sorting_s01')
    parser.add_argument('--execute',action='store_true',required=True)
    args=parser.parse_args()
    result=execute(args.campaign,args.output,task=args.task,robot=args.robot,scene_id=args.scene_id)
    print(json.dumps({key:result[key] for key in ('status','released_skill_identity','contributes_to_campaign_success')}))


if __name__=='__main__':
    main()
