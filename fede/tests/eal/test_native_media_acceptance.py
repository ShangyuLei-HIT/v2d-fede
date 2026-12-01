"""CPU receipt/movie fixtures exercise rejection; they certify no GPU/physics."""
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from fede.eal.functional_alignment_acceptance import file_hash, verify_media_report
from fede.eal.native_media_acceptance import _decoded_frame
from fede.eal.native_video_export import prepare_native_video_source
from fede.eal.recorder import BundleRecorder
from test_sorting_streaming_history import seal
from test_native_video_export import visual


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {'path': str(path.resolve()), 'sha256': file_hash(path)}


def _movie(path, *, banner=True, width=160):
    from tools.render_recorded_native_capture_v3 import label_failed_frame
    pixels = []
    for index in range(3):
        value = np.indices((120, width)).sum(axis=0).astype(np.uint8)
        rgb = np.stack([value, np.full_like(value, 60 + 10*index), value//2], axis=2)
        pixels.append(label_failed_frame(rgb) if banner else rgb)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', str(width)+'x120', '-r', '25', '-i', '-', '-an', '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p', str(path)], input=b''.join(row.tobytes() for row in pixels), check=True)


def media_fixture(tmp_path, workspace=None):
    """A deliberately CPU-only source/receipt graph with actual tiny codecs."""
    from test_functional_alignment_acceptance import _root, _save
    from tools.render_recorded_native_capture_v3 import read_capture
    tmp_path.mkdir(parents=True, exist_ok=True)
    workspace = workspace or tmp_path/'workspace'
    implementation = workspace/'tools/render_recorded_native_capture_v3.py'
    if not implementation.exists():
        implementation.parent.mkdir(parents=True)
        implementation.write_text('# CPU fixture only; this is not a GPU renderer\n')
    scene = tmp_path/'scene'; scene.mkdir()
    stage = scene/'scene.usda'; stage.write_text('#usda 1.0\n')
    manifest = scene/'manifest.json'
    manifest.write_text(json.dumps({'stage_file':'scene.usda',
        'robot':{'rigid_body_prims':['/World/Robot/base']},
        'objects':{'parcel':{'rigid_body_prims':['/World/Parcels/p/core','/World/Parcels/p/flap']}}}))
    observations = [{'sample_id':str(index),'physics_tick':100+index,'sim_time':10.+.04*index,
        'world_fact':{'physics':visual(index)},'robot_observable':{}} for index in range(3)]
    raw = seal({'status':'valid','task_success':False,'observations':observations,
        'actions':[{},{}],'events':[],'native_edges':[],
        'capability':{'stage_sha256':file_hash(stage)}},tmp_path/'raw')
    episode = BundleRecorder(tmp_path/'episodes','physical_media_native')
    shutil.copytree(raw,episode.path/'native_attempt')
    episode.write_json('scene_manifest.json',{'files':{manifest.name:file_hash(manifest)}},validate=False)
    episode.write_json('scene_dependencies.json',{'root':str(scene),
        'files':{path.name:file_hash(path) for path in (stage,manifest)}},validate=False)
    episode.seal(); attempt = episode.final_path/'native_attempt'
    export = tmp_path/'export'; capture = export/'measured_source'; rendered = export/'rendered'
    rendered.mkdir(parents=True)
    adapter = prepare_native_video_source(attempt,manifest,capture,allow_failed_recording=True)
    source = json.loads((capture/'provenance.json').read_text())
    rows,stamps,renderer = read_capture(SimpleNamespace(capture=capture,fps=25,end=None,start=None,
        allow_failed_recording=True),source,False)
    snapshot = rendered/'renderer_source.py'; snapshot.write_bytes(implementation.read_bytes())
    renderer.update(schema='fede.recorded_native_body_presentation.v1',completed=True,
        render_and_encoder_finalization_completed=True,preview_only=False,
        source_incomplete_or_failed_preview=False,presentation_only=True,new_physical_execution=False,
        task_recertified=False,T1_certified=False,renderer='RayTracedLighting',limitations=[],
        source_capture=str(capture),source_task_success=False,failed_recording=True,
        source_provenance_sha256=file_hash(capture/'provenance.json'),
        source_result=str(capture/'result.json'),source_result_sha256=file_hash(capture/'result.json'),
        source_verdict_label='TASK FAILED / NOT COMPLETED',source_execution_status='valid',
        source_bundle_sha256=adapter['source_bundle_sha256'],source_usd=str(stage),
        source_usd_sha256=file_hash(stage),script_sha256=file_hash(snapshot),renderer_source_snapshot=str(snapshot),
        cameras={view:{'resolution':[160,120]} for view in ('first_person','third_person')})
    render_ref = _write(rendered/'provenance.json',renderer)
    timeline = rendered/'sampled_native_states.jsonl'
    timeline.write_text(''.join(json.dumps({'presentation_frame':i,'nominal_source_time':float(stamp),
        'actual_native_state':row})+'\n' for i,(stamp,row) in enumerate(zip(stamps,rows))))
    videos=[]
    for view in ('first_person','third_person'):
        path=rendered/(view+'.mp4');_movie(path)
        videos.append({'view':view,'path':str(path),'sha256':file_hash(path)})
    export_doc={'schema':'fede.eal.native_dual_view_export.v1','cpu_check_only':False,
        'preview_only':False,'new_native_physical_actions':0,'task_recertified':False,'adapter':adapter,
        'renderer_provenance':render_ref['path'],'renderer_provenance_sha256':render_ref['sha256'],
        'videos':videos}
    export_ref=_write(export/'export_manifest.json',export_doc)
    root_ref,root=_root(tmp_path,'media_native',memory={'contact_close':{'ok':True},
        'actual_object_lift_m':.1,'actual_held_execution':{'ok':True},'return_abort':{'reason':'CPU fixture'}},success=False)
    native=json.loads(Path(root['native_result_ref']['path']).read_text());native['levels']['V3']['measurements']['actions']=2
    root['native_result_ref']=_save(Path(root['native_result_ref']['path']),native)
    comparison=root['comparison_result'];comparison.update(native_execution_result_ref=str(attempt/'execution_result.json'),
        native_execution_result_sha256=file_hash(attempt/'execution_result.json'))
    root['comparison_result_ref']=_save(Path(root['comparison_result_ref']['path']),comparison)
    root_ref=_save(Path(root_ref['path']),root)
    causal=_write(tmp_path/'media_native/causal_fixture.json',{'kind':'CPU fixture only; not native evidence'})
    events={tag:{'frame_index':index,'evidence_refs':[causal]} for tag,index in
            [('contact',0),('lift',1),('held_path',2),('failure',2)]}
    event_ref=_write(tmp_path/'event_plan.json',{'events':events})
    qa={'schema':'fede.eal.native_dual_view_qa.v1','status':'passed','export_manifest_ref':export_ref,
        'source_root_seal_ref':root_ref,'sampled_native_states_ref':{'path':str(timeline),'sha256':file_hash(timeline)},
        'event_plan_ref':event_ref,'review_method':'decoded MP4 frames inspected with view_image','samples':[]}
    for view in ('first_person','third_person'):
        for index,tags in [(0,['start','contact']),(1,['middle','lift']),(2,['end','held_path','failure'])]:
            image=tmp_path/(view+'_'+str(index)+'.png')
            Image.frombytes('RGB',(160,120),_decoded_frame(rendered/(view+'.mp4'),index)).save(image)
            qa['samples'].append({'view':view,'frame_index':index,'tags':tags,
                'image_ref':{'path':str(image),'sha256':file_hash(image)},'visibility_passed':True,
                'failure_label_visible':True,'event_visible':True,
                'notes':'CPU fixture assertions only; no real GPU/visual pass'})
    qa_ref=_write(tmp_path/'qa.json',qa)
    return workspace,qa_ref,qa,{'tools/render_recorded_native_capture_v3.py':file_hash(implementation)}


def test_complete_cpu_receipt_graph_checks_actual_codec_and_source_values(tmp_path):
    workspace,_,qa,sources=media_fixture(tmp_path)
    assert verify_media_report(qa,workspace,accepted_sources=sources)==qa


def test_a_real_occlusion_is_disclosed_when_the_other_view_shows_the_event(tmp_path):
    workspace,_,qa,sources=media_fixture(tmp_path)
    for sample in qa['samples']:
        if sample['view']=='first_person':
            sample.update(event_visible=False,notes='CPU fixture: mounted view occluded; paired view shows event')
    assert verify_media_report(qa,workspace,accepted_sources=sources)==qa


@pytest.mark.parametrize('damage',['cpu','preview','verdict','frames','body','time','qa_pixels',
    'visibility','missing_view','missing_event','banner','both_views_occlude','unfinished_renderer'])
def test_media_rejects_semantic_tamper_even_when_json_refs_are_rebound(tmp_path,damage):
    workspace,_,qa,sources=media_fixture(tmp_path)
    export_path=Path(qa['export_manifest_ref']['path']);export=json.loads(export_path.read_text())
    renderer_path=Path(export['renderer_provenance']);renderer=json.loads(renderer_path.read_text())
    if damage=='cpu':export['cpu_check_only']=True
    elif damage=='preview':renderer['preview_only']=True
    elif damage=='unfinished_renderer':renderer['completed']=False
    elif damage=='verdict':renderer['source_task_success']=True
    elif damage=='frames':renderer['frames']+=1
    elif damage=='body':
        p=Path(renderer['source_capture'])/'physics.jsonl';rows=[json.loads(s) for s in p.read_text().splitlines()]
        rows[1]['robot_link_transforms_xyzw'][0][0]+=1
        p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        renderer['source_snapshot_bytes']=p.stat().st_size;renderer['source_physics_prefix_sha256']=file_hash(p)
    elif damage=='time':
        p=Path(qa['sampled_native_states_ref']['path']);rows=[json.loads(s) for s in p.read_text().splitlines()]
        rows[1]['nominal_source_time']+=.01;p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        qa['sampled_native_states_ref']['sha256']=file_hash(p)
    elif damage=='qa_pixels':qa['samples'][1]['image_ref']=qa['samples'][0]['image_ref']
    elif damage=='visibility':qa['samples'][0]['visibility_passed']=False
    elif damage=='missing_view':qa['samples']=[s for s in qa['samples'] if s['view']=='first_person']
    elif damage=='both_views_occlude':
        for sample in qa['samples']:sample['event_visible']=False
    elif damage=='missing_event':
        p=Path(qa['event_plan_ref']['path']);events=json.loads(p.read_text());events['events'].pop('lift')
        qa['event_plan_ref']=_write(p,events)
    elif damage=='banner':
        p=Path(export['videos'][0]['path']);_movie(p,banner=False);export['videos'][0]['sha256']=file_hash(p)
    export['renderer_provenance_sha256']=_write(renderer_path,renderer)['sha256']
    qa['export_manifest_ref']=_write(export_path,export)
    with pytest.raises(ValueError):verify_media_report(qa,workspace,accepted_sources=sources)


def test_acceptance_builder_requires_media_and_keeps_complete_inputs_unpublished(tmp_path):
    import importlib.util
    from test_functional_alignment_acceptance import _completed_report
    workspace,_,report,*_=_completed_report(tmp_path)
    source=Path(__file__).resolve().parents[2]/'runs/test/functional_alignment_20261030_v1/acceptance_report_builder_v1/build_acceptance_report.py'
    spec=importlib.util.spec_from_file_location('cpu_acceptance_builder',source)
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    # All files stay in this test's disposable directory. These overrides model
    # preserved locations without writing fake receipts into real formal runs.
    builder.ROOT=workspace;builder.PUBLIC=tmp_path;builder.DISPOSABLE=workspace/'runs/test'
    inputs={'schema':builder.INPUT_SCHEMA,'ready_for_verification':True,'native_cases':{},
        'gpu_reports':{},'cpu_contracts':{},'timing':{},'workflow_report_ref':
        report['checks']['native_workflow_release_and_retrieve']['workflow_report_ref'],
        'relocation_manifest_refs':[_write(tmp_path/'preserved_fixture.json',{'evidence_relocations':{}})]}
    for name,row in report['native_cases'].items():
        task,robot=name.split('/')
        inputs['native_cases'][name]={'root_seal_ref':row['root_seal_ref'],
            'agent_snapshot_ref':row['agent_snapshot_ref'],
            'summary_ref':_write(tmp_path/(task+'_'+robot+'_summary.json'),{'status':'closed',
                'task':task,'robot':robot,'root_seal':row['root_seal_ref'],'contributes_to_campaign_success':False})}
    for name in ('carried_geometry','dual_arm_cross_collision'):
        inputs['gpu_reports'][name]=report['checks'][name]['planner_report_ref']
    inputs['gpu_reports']['obstacle_detour']=report['checks']['obstacle_detour']['robot_reports']
    for name in ('contact_close_semantics','skill_version_lifecycle'):
        inputs['cpu_contracts'][name]={key:report['checks'][name][key]
            for key in ('junit_ref','source_binding_ref','test_source_refs')}
    inputs['timing']={key:report['checks']['timing'][key] for key in ('timing_report_ref','timing_event_refs')}
    path=tmp_path/'builder_inputs.json';_write(path,inputs)
    with pytest.raises(ValueError):builder.prepare_candidate(path)
    inputs['media_report_ref']=report['checks']['native_dual_view_media']['media_report_ref'];_write(path,inputs)
    candidate=builder.prepare_candidate(path)
    assert candidate['launchable'] is False and candidate['publication_status']=='unpublished'
    assert candidate['report']['checks']['native_dual_view_media']['media_report_ref']==inputs['media_report_ref']
    assert candidate['report']['remaining_required_work']==['real_gate_verification_pending']
