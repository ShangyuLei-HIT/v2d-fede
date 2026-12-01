#!/usr/bin/env python3
"""Unscored functional checks using the existing frozen native workflow.

Staging copies current implementation bytes and reuses the preserved physical
matrix/materializations. Each execution is a new native root, never a replay.
This tool cannot start the formal 2+72 campaign or publish a skill.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from tools.fede.focused_full_workflow import WorkflowCampaign, reference
from fede.eal.research_campaign import _materialized
from fede.eal.skill_seed import load_skill_context
from fede.rsi.round_archive import write_once


def read(path):
    return json.loads(Path(path).read_text())


def disposable(path):
    path = Path(path).absolute()
    if not path.resolve().is_relative_to((ROOT / 'runs/test').resolve()):
        raise ValueError('functional diagnostics must remain under runs/test')
    if path.exists():
        raise FileExistsError('diagnostic intent exists; preserve it and select a new version')
    return path


def stage(parent, output, visual_period_s=None):
    from fede.eal.aspire_trial import build_boundary_pin, public_robot_contract
    from tools.fede.focused_parcel_rsi import stage_execution_tree
    parent, output = Path(parent), disposable(output)
    output.mkdir(parents=True)
    source = read(parent / 'execution_source_config.json')
    source['logistics_planning'] = {'required':True}
    if visual_period_s is not None:
        from fede.eal.native_visual_capture import recording_profile
        recording_profile(visual_period_s)
        source['native_visual_capture'] = {'period_s':visual_period_s}
    for key in ('execution_base_registration', 'execution_overlay_root', 'execution_overlay_files'):
        source.pop(key, None)
    source['integrations']['aspire']['upstream_boundary'] = build_boundary_pin(
        public_robots={robot: public_robot_contract(robot) for robot in ('g1_dex3','pal_tiago_dual')})
    write_once(output / 'staging_source_config.json', source)
    registration = stage_execution_tree(output / 'staging_source_config.json', output)
    for name in ('source_plan.json', 'materialized_deployments.json'):
        shutil.copy2(parent / name, output / name)
    private = read(output / 'execution_source_config.json')
    write_once(output / 'boundary_pin.json', private['integrations']['aspire']['upstream_boundary'])
    focused = copy.deepcopy(read(parent / 'focused_plan.json'))
    focused.update(source_config=str((output / 'execution_source_config.json').resolve()),
                   source_config_sha256=reference(output / 'execution_source_config.json')['sha256'],
                   purpose='functional_alignment_diagnostic', contributes_to_campaign_success=False)
    write_once(output / 'focused_plan.json', focused)
    return registration


def execute(campaign, output, task, robot, program, scene_id=None):
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError('native diagnostic execution requires an explicit scene_id / --scene-id')
    campaign, output = Path(campaign), disposable(output)
    manifest = read(campaign / 'execution_tree.json')
    if Path(manifest['tree']).resolve() != ROOT.resolve():
        raise ValueError('execute the copied tool inside the selected frozen tree')
    for name, expected in manifest['copied_files'].items():
        if reference(ROOT / name)['sha256'] != expected:
            raise ValueError('frozen diagnostic implementation changed: ' + name)
    output.mkdir(parents=True)
    source = Path(program).read_text()
    write_once(output / 'intent.json', {'purpose':'functional_alignment_diagnostic',
        'task':task,'robot':robot,'scene_id':scene_id,
        'program_ref':reference(program),'source':source,
        'model_calls_permitted':0,'contributes_to_campaign_success':False,'automatic_replay':False})
    private = output / 'workflow'
    private.mkdir()
    for name in ('focused_plan.json','source_plan.json','boundary_pin.json','materialized_deployments.json'):
        shutil.copy2(campaign / name, private / name)
    from tools.fede.run_eal_two_model_campaign import _install_pyarrow_overlay
    from fede.eal.timing import configure_timing
    _install_pyarrow_overlay(output)
    recorder = configure_timing(output / 'timing',context={'purpose':'functional_alignment_diagnostic'})
    try:
        owner = WorkflowCampaign(private)
        owner.prepare_round(0,owner.focused['episodes'],disable_repairs_for_preflight=True)
        owner.materialized = _materialized(owner.plan,owner.source['materialization'])
        episode = next(e for e in owner.plan['episodes'] if e['task']==task and e['robot']==robot
                       and e['repetition']==1 and e['scene_id']==scene_id and e['agent']=='cap')
        selected = {**episode,'task_id':episode['episode_id'],'episode_fields':list(episode),'split':'dev'}
        result = owner.execute_candidate(task=selected,
            program={'instructions':['Run the declared unscored tool checks and preserve actual failures.'],'source':source},
            candidate_id='functional_alignment_diagnostic',output=output / 'case',
            purpose='functional_alignment_diagnostic',seed=episode['execution_seed'],library_snapshot=[],
            seed_skill_context=load_skill_context(task=task,robot=robot))
        report = read(output / 'case/native/agent_trial/report.json')
        if report['provider_requests'] != 0:
            raise ValueError('model-free diagnostic dispatched a provider request')
        summary = {'task':task,'robot':robot,'model_calls':0,
            'comparison_result':result['comparison_result'],'final_memory':report.get('final_memory'),
            'driver_report':reference(output / 'case/native/agent_trial/report.json'),
            'root_seal':reference(output / 'case/root_seal.json'),
            'contributes_to_campaign_success':False,'status':'closed'}
        write_once(output / 'summary.json',summary)
        return summary
    finally:
        recorder.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-from',type=Path)
    parser.add_argument('--campaign',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',choices=('logistics_sorting','tote_exchange'))
    parser.add_argument('--robot',choices=('g1_dex3','pal_tiago_dual'))
    parser.add_argument('--program',type=Path)
    parser.add_argument('--scene-id',help='An existing scene in the preserved matrix; no scene or work-order edits')
    parser.add_argument('--visual-period-s',type=float,help='Freeze optional sparse native visual readbacks when staging')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.stage_from:
        result=stage(args.stage_from,args.output,args.visual_period_s)
    elif args.execute and args.campaign and args.task and args.robot and args.program and args.scene_id:
        result=execute(args.campaign,args.output,args.task,args.robot,args.program,args.scene_id)
    else:
        parser.error('select staging or a native diagnostic execution with an explicit --scene-id')
    if args.stage_from:
        result = {key:result[key] for key in ('tree','source_config','copied_sources_hash')}
    else:
        result = {key:result[key] for key in ('task','robot','model_calls','status','driver_report','root_seal')}
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
