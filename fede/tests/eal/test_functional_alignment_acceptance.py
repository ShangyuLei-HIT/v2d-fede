"""CPU gate fixtures only; none of these files is real acceptance evidence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from fede.eal.functional_alignment_acceptance import verify,file_hash,verify_native_root,REQUIRED_SOURCES,REQUIRED_CHECKS,CASES,NATIVE_ACTION_SOURCES


def fixture_report(tmp_path):
    workspace=tmp_path/'workspace'
    sources={}
    for name in REQUIRED_SOURCES:
        source=workspace/name;source.parent.mkdir(parents=True,exist_ok=True)
        source.write_text('CPU gate fixture only: '+name+'\n')
        sources[name]=file_hash(source)
    evidence=tmp_path/'preserved_evidence.json';evidence.write_text('{"fixture":true}')
    row={'status':'passed','evidence_refs':[{'path':str(evidence),'sha256':file_hash(evidence)}]}
    report={'schema':'fede.eal.functional_alignment_acceptance.v1','status':'passed',
        'remaining_required_work':[],'implementation_sources':sources,
        'checks':{name:dict(row) for name in REQUIRED_CHECKS},'native_cases':{name:dict(row) for name in CASES}}
    path=tmp_path/'acceptance.json';path.write_text(json.dumps(report))
    return workspace,path,report,evidence


@pytest.mark.parametrize('damage',['source','evidence','remaining_work','missing_case','failed_check','missing_native_adapter'])
def test_unfinished_or_changed_acceptance_cannot_start_two_plus_72(tmp_path,damage):
    workspace,path,report,evidence=fixture_report(tmp_path)
    if damage=='source': (workspace/next(iter(REQUIRED_SOURCES))).write_text('changed implementation')
    elif damage=='evidence': evidence.write_text('changed evidence')
    elif damage=='remaining_work': report['remaining_required_work']=['native contact acceptance']
    elif damage=='missing_case': report['native_cases'].pop(next(iter(CASES)))
    elif damage=='missing_native_adapter': report['implementation_sources'].pop('src/fede/eal/offline_cap.py')
    else: report['checks'][next(iter(REQUIRED_CHECKS))]={'status':'pending','evidence_refs':[]}
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):verify({'path':str(path),'sha256':file_hash(path)},workspace)


def test_gate_refuses_missing_acceptance_without_starting_a_native_root(tmp_path):
    with pytest.raises(ValueError,match=r'2\+72 requires'):
        verify(None,tmp_path)


def test_recording_evidence_implementation_is_bound_for_every_native_case():
    from fede.eal.functional_alignment_acceptance import required_sources_for_case, native_action_sources_for_case
    sources = {'src/fede/eal/native_frame_spool.py','src/fede/eal/recorder.py','src/fede/eal/primitive_summary.py'}
    for case in CASES:
        assert sources <= required_sources_for_case(case)
        assert sources <= native_action_sources_for_case(case)


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {'path':str(path.resolve()), 'sha256':file_hash(path)}


@pytest.fixture(autouse=True)
def cpu_hardware_certification_boundary(monkeypatch):
    """Only receipt-graph fixtures bypass hardware certification, never sources.

    The zero-action SDK rejection tests retain the real certifier. All Agent,
    worker pins, SDK blobs, mode and Skill checks below use production code.
    """
    from fede.eal import comparison_campaign
    actual = comparison_campaign._verify_native_receipt

    def certify(native, result, record):
        request_path = native/'native_request.json'
        if request_path.is_file():
            request = json.loads(request_path.read_text())
            if request.get('test_only_hardware_certification_seam') is True:
                assert result['physical_episode_id'] == request['physical_episode_id']
                assert record == native/'execution_result.json'
                assert json.loads(record.read_text()) == {'CPU_source_layout_only':True}
                return request
        return actual(native, result, record)

    monkeypatch.setattr(comparison_campaign, '_verify_native_receipt', certify)


def _bind_case_sources(workspace, root, trial, sources, *, omit_snapshot_source=None):
    """Actual content-addressed source layouts; no native outcome is produced."""
    from fede.eal import native_source_acceptance as bindings
    from fede.eal.execution_engine import PrimitiveTrace
    from fede.eal.schema import sha256
    from fede.eal.scenes.contracts import canonical_hash
    from fede.rsi.round_archive import snapshot_agent

    native = Path(root['native_result_ref']['path']).parent
    episode = json.loads(Path(root['intent']['path']).read_text())['episode']
    names = set(sources)
    for name in bindings.G1_RUNTIME_SOURCES:
        source = workspace/name
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text('CPU SDK runtime source only: '+name+'\n')
    # Old Agent archives may omit vendor runtime keys; the SDK kind still
    # verifies all seven actual blobs and their current bytes independently.
    agent_names = names | set(bindings.G1_RUNTIME_SOURCES[:3])
    agent_names.discard(omit_snapshot_source)
    archive = native/'workflow/agent_archives/cap'
    made = snapshot_agent(archive, workspace, sorted(agent_names), {'CPU_source_layout_only':True})
    revision = made['agent_revision']
    snapshot_path = archive/'agent_revisions'/revision.removeprefix('sha256:')/'snapshot_manifest.json'
    snapshot_ref = {'path':str(snapshot_path), 'sha256':file_hash(snapshot_path)}
    intent_path = Path(root['intent']['path'])
    intent = json.loads(intent_path.read_text())
    intent['execution_binding']['agent_bundle_hash'] = revision
    root['intent'] = _save(intent_path, intent)
    trial['agent_revision_id'] = revision

    if episode['task'] == 'tote_exchange':
        guide = workspace/bindings.TOTE_GUIDE
        guide_hash = file_hash(guide)
        trial['official_skill_seed']['skills'].append({
            'skill_id':'fede.native.loaded_tote_tools', 'version':1,
            'skill_hash':guide_hash, 'source_sha256':guide_hash,
            'frozen_content':guide.read_text()})
        trial['execution_engine'] = {'traces':[PrimitiveTrace(
            trace_id='tote_exchange-'+root['physical_episode_id']+'-000000', call_index=0,
            primitive='cap.api.controller_step',
            inputs={'kwargs':{'protocol':'loaded_tote_tools_v1'}}, status='ok').as_dict()]}
    trial['official_skill_seed_sha256'] = sha256(trial['official_skill_seed'])
    resources_path = native.parent/'candidate_resources.json'
    resources = json.loads(resources_path.read_text()) if resources_path.exists() else {'configurations':{}}
    resources['configurations'][episode['task']+'/'+episode['robot']] = {
        'official_skill_seed':trial['official_skill_seed']}
    _save(resources_path, resources)

    sdk_files = {}
    members = {'eal_source_closure':{}, 'settings':{}, 'controller':{}}
    for name in sorted(names | set(bindings.G1_RUNTIME_SOURCES)):
        digest = file_hash(workspace/name)
        relative = 'files/'+digest[7:]
        blob = native/'runtime_dependencies'/relative
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes((workspace/name).read_bytes())
        logical = 'workspace/'+name
        sdk_files[logical] = {'sha256':digest, 'archive_path':relative}
        group = ('controller' if name in bindings.G1_RUNTIME_SOURCES else
                 'settings' if name in bindings.SETTINGS_SOURCES else 'eal_source_closure')
        members[group][logical] = digest
    groups = {name:{'files':files, 'metadata':{'CPU_source_layout_only':True}}
              for name,files in members.items()}
    versions = {name:canonical_hash(body) for name,body in groups.items()}
    process = {'pid':1, 'start_ticks':1, 'boot_id':'CPU_fixture_never_native_identity'}
    _save(native/'native_request.json', {
        'test_only_hardware_certification_seam':True, 'physical_episode_id':root['physical_episode_id'],
        'task':episode['task'], 'expected_versions':versions})
    _save(native/'worker_identity.json', {'process':process, 'versions':versions, 'groups':groups})
    _save(native/'runtime_dependencies/index.json', {'files':sdk_files, 'groups':groups, 'versions':versions})
    _save(native/'worker_execution_evidence.json', {'process':process, 'versions':versions,
        'evidence_files':{name:file_hash(native/name) for name in
            ('native_request.json','worker_identity.json','runtime_dependencies/index.json')}})
    _save(native/'source_manifest.json', {name:file_hash(workspace/name)[7:] for name in names})
    record = _save(native/'execution_result.json', {'CPU_source_layout_only':True})
    comparison = dict(root['comparison_result'], native_execution_result_ref=record['path'],
                      native_execution_result_sha256=record['sha256'])
    root['comparison_result'] = comparison
    root['comparison_result_ref'] = _save(Path(root['comparison_result_ref']['path']), comparison)
    _save(native/'agent_trial/report.json', trial)
    return snapshot_ref


def _root(tmp_path, name, *, task='logistics_sorting', robot='g1_dex3', seed=1, memory=None, success=True):
    directory = tmp_path/name
    source = 'def policy(api, memory, public_task):\n    return None\n'
    directory.mkdir(parents=True)
    program = directory/'program.py'; program.write_text(source)
    source_ref = {'path':str(program), 'sha256':file_hash(program)}
    identity = 'physical_'+name
    native = _save(directory/'native.json', {'physical_episode_id':identity,
        'native_execution_verification_status':'passed',
        'offline_task_outcome':{'status':'valid', 'task_success':success},
        'levels':{'V3':{'measurements':{'actions':10}}}})
    comparison = _save(directory/'comparison.json', {'physical_episode_id':identity,
        'status':'valid', 'valid_for_metrics':True, 'task_success':success})
    trial = _save(directory/'trial.json', {'physical_episode_id':identity,
        'final_memory':memory or {}, 'provider_requests':0, 'stopped_reason':None})
    intent = _save(directory/'intent.json', {'execution_binding':{'physical_episode_id':identity},
        'task_program':{'source':source}, 'episode':{'task':task, 'robot':robot,
        'agent':'cap', 'agent_profile':'offline_data_engine', 'execution_seed':seed}})
    root = {'schema':'fede.eal.full_workflow_root_seal.v1', 'physical_episode_id':identity,
        'intent':intent, 'native_result_ref':native, 'comparison_result_ref':comparison,
        'comparison_result':json.loads((directory/'comparison.json').read_text()), 'driver_report_ref':trial,
        'final_program':{'source':source, 'source_ref':source_ref, 'source_sha256':source_ref['sha256'],
            'physical_episode_id':identity, 'program_lineage_ref':trial,
            'memory_imported':False, 'physical_recovery_imported':False}}
    return _save(directory/'root_seal.json', root), root


@pytest.mark.parametrize('damage', ['unsealed', 'zero_actions', 'unknown_actions', 'truncated',
    'false_validity', 'identity', 'synthetic', 'halted', 'source', 'imported_memory'])
def test_native_gate_checks_receipt_semantics_after_hashes_are_rebound(tmp_path, damage):
    root_ref, root = _root(tmp_path, 'case')
    verify_native_root(root_ref, tmp_path)
    if damage in {'zero_actions', 'unknown_actions', 'truncated', 'synthetic', 'identity'}:
        native = json.loads((tmp_path/'case/native.json').read_text())
        if damage == 'zero_actions': native['levels']['V3']['measurements']['actions'] = 0
        elif damage == 'unknown_actions': native['levels']['V3']['measurements']['actions'] = None
        elif damage == 'truncated': native['truncated'] = True
        elif damage == 'synthetic': native['synthetic'] = True
        else: native['physical_episode_id'] = 'another_root'
        root['native_result_ref'] = _save(tmp_path/'case/native.json', native)
    elif damage == 'false_validity':
        root['comparison_result']['valid_for_metrics'] = False
        root['comparison_result_ref'] = _save(tmp_path/'case/comparison.json', root['comparison_result'])
    elif damage == 'halted':
        root['driver_report_ref'] = _save(tmp_path/'case/trial.json', {
            'physical_episode_id':root['physical_episode_id'], 'final_memory':{},
            'stopped_reason':'TrialProgramError: frozen policy forbids live continuation'})
        root['final_program']['program_lineage_ref'] = root['driver_report_ref']
    elif damage == 'unsealed': root['schema'] = 'partial_checkpoint'
    elif damage == 'imported_memory': root['final_program']['memory_imported'] = True
    else: root['final_program']['source'] = 'different source'
    root_ref = _save(tmp_path/'case/root_seal.json', root)
    with pytest.raises(ValueError):
        verify_native_root(root_ref, tmp_path)


def test_labels_and_arbitrary_hashed_json_are_not_native_acceptance(tmp_path):
    workspace,path,report,evidence = fixture_report(tmp_path)
    with pytest.raises(ValueError, match='hash-bound evidence reference'):
        verify({'path':str(path), 'sha256':file_hash(path)}, workspace)


def test_preserved_relocation_keeps_original_seal_bytes_and_hash(tmp_path):
    workspace = tmp_path/'workspace'
    disposable = workspace/'runs/test/diagnostic'
    original_ref, root = _root(disposable, 'case')
    relocations = {}
    destination = tmp_path/'preserved'
    destination.mkdir()
    for path in (disposable/'case').iterdir():
        selected = destination/path.name
        selected.write_bytes(path.read_bytes())
        relocations[str(path.resolve())] = {'path':str(selected), 'sha256':file_hash(selected)}
    verify_native_root(original_ref, workspace, evidence_relocations=relocations)
    with pytest.raises(ValueError, match='disposable'):
        verify_native_root(original_ref, workspace)
    relocations[str((disposable/'case/native.json').resolve())]['sha256'] = 'sha256:'+'0'*64
    with pytest.raises(ValueError, match='original hash'):
        verify_native_root(original_ref, workspace, evidence_relocations=relocations)


def _completed_report(tmp_path, *, omit_snapshot_source=None):
    workspace,path,report,_ = fixture_report(tmp_path)
    ok = {'ok':True}
    for name in CASES:
        task, robot = name.split('/')
        memory = {'single_plan':{'ok':True,'collision_aware':True}, 'single_execution':ok,
            'single_measured_displacement_rad':.02, 'single_readback_error_rad':.002,
            'pose_plan':{'ok':True,'collision_aware':True}, 'pose_execution':ok,
            'pose_readback_position_error_m':.001, 'pose_readback_rotation_error_rad':.01,
            'unreachable_no_native_action':True, 'unreachable_plan':{'ok':False,'error':{'type':'no_solution'}},
            'stale_no_native_action':True, 'stale_execution':{'ok':False},
            'actual_held_plan':{'ok':True,'collision_aware':True,'attachments':[
                {'object_id':'tote','arms':['left','right'],'sphere_count':8},
                {'object_id':'cargo','arms':['left','right'],'sphere_count':2,'contained_by':'tote'}]}, 'actual_held_execution':ok,
            'navigation':ok, 'base_displacement_m':.12,
            'blocked_navigation':{'ok':False,'error':{'type':'blocked_goal'}}, 'blocked_navigation_no_action':True,
            'contact_close':ok, 'actual_object_lift_m':.1, 'stable_place_observed':True,
            'combination_contact_close':ok, 'combination_actual_lift_m':.1, 'combination_stable_placement':True,
            'combination_public_task':{'goal':{'old_bin_id':'tote','product_ids':['cargo']}}}
        ref,root = _root(tmp_path,name.replace('/','_'),task=task,robot=robot,memory=memory,success=False)
        from fede.rsi.round_archive import digest
        trial_path = Path(root['driver_report_ref']['path']); trial = json.loads(trial_path.read_text())
        from fede.eal.skill_seed import read_frozen_skill
        body = '# Heading\nMiddle section\nLast line\n'
        body_hash = digest(body.encode())
        trial['official_skill_seed'] = {'skills':[{'skill_id':'prior','version':1,'skill_hash':body_hash,'frozen_content':body}]}
        trial['final_memory']['skill_read'] = read_frozen_skill(trial['official_skill_seed'],'prior',start=2,end=2)
        snapshot_ref = _bind_case_sources(workspace, root, trial, report['implementation_sources'],
                                          omit_snapshot_source=omit_snapshot_source)
        root['driver_report_ref'] = _save(trial_path,trial)
        root['final_program']['program_lineage_ref'] = root['driver_report_ref']
        ref = _save(Path(ref['path']),root)
        report['native_cases'][name] = {'status':'passed','evidence_refs':[ref],
            'root_seal_ref':ref,'agent_snapshot_ref':snapshot_ref}
    skill = {'skill_id':'repair', 'version':1, 'skill_hash':'sha256:skill', 'definition':{'implementation':'observe and act'}}
    identity = {key:skill[key] for key in ('skill_id','version','skill_hash')}
    evaluation_ref,evaluation = _root(tmp_path,'evaluation')
    read_memory = {'skill':{**identity,'ok':True,'start':1,
        'content':json.dumps(skill['definition'],ensure_ascii=False,sort_keys=True,indent=2)}}
    read_ref,_ = _root(tmp_path,'read',memory=read_memory)
    primary = _save(tmp_path/'primary.json', {'split':'dev','all_primary_evaluations_closed':True,
        'results':[{'native_result_ref':evaluation['native_result_ref'],'task_success':True,'valid_for_metrics':True}]})
    seal = _save(tmp_path/'seal.json', {'split':'dev','all_primary_evaluations_closed':True,'primary_seal':primary})
    outcomes = []
    for seed in range(51,56):
        ref,root = _root(tmp_path,'verify_'+str(seed),seed=seed)
        outcomes.append({key:root[key] for key in ('physical_episode_id','native_result_ref','comparison_result_ref')})
        outcomes[-1].update(root_seal_ref=ref, task_success=True)
    verifier = {**identity,'schema':'fede.eal.independent_skill_verification.v1',
        'verification_seeds':[51,52,53,54,55], 'independent_validation':True,
        'native_execution_verified':True,'passed':True,'proposer_program_provided':False,
        'outcomes':outcomes,'attempts_used':1,'passes':5}
    verifier_ref = _save(tmp_path/'verifier.json',verifier)
    manifest = _save(tmp_path/'manifest.json',{'frozen_libraries':{'cap':[skill]}})
    selected = _save(tmp_path/'selected.json',{'candidate_id':'initial.repair.fixed',
        'program':json.dumps({'source':evaluation['final_program']['source']}),
        'imports_memory':False,'imports_physical_prefix':False,'imports_simulator_state':False,
        'discovery_native_result_ref':evaluation['native_result_ref']})
    discovery_ref,discovery = _root(tmp_path,'discovery')
    event = _save(tmp_path/'error.json',{'kind':'program_error','error_type':'TypeError',
        'physical_episode_id':discovery['physical_episode_id']})
    event_row = {'event_ref':event}
    discovery['diagnostics'] = {'program_failure_evidence':[event_row]}
    discovery_ref = _save(tmp_path/'discovery/root_seal.json',discovery)
    evolution = _save(tmp_path/'evolution.json',{'history':[{'result':{'observed_program_failures':[event_row],
        'seed_results':[{'root_seal_ref':discovery_ref,'native_result_ref':discovery['native_result_ref']}]}}]})
    workflow = {'schema':'fede.functional_alignment.native_workflow_acceptance.v1','status':'passed',
        'memory_or_physical_prefix_imported':False,'repaired_fresh_root_seal':evaluation_ref,
        'next_native_read_root_seal':read_ref,'development_round_seal':seal,
        'released_skill_identity':identity, 'verification_reports':[verifier_ref],
        'admissions':[{**identity,'status':'released'}], 'next_frozen_round_manifest':manifest,
        'selected_task_program_ref':selected,'evolution_result_ref':evolution}
    workflow_ref = _save(tmp_path/'workflow.json',workflow)
    report['checks']['native_workflow_release_and_retrieve'] = {
        'status':'passed','evidence_refs':[workflow_ref],'workflow_report_ref':workflow_ref}
    _global_fixture(tmp_path, report)
    from test_native_media_acceptance import media_fixture
    _,media_ref,_,_ = media_fixture(tmp_path/'media',workspace)
    report['checks']['native_dual_view_media'] = {
        'status':'passed','evidence_refs':[media_ref],'media_report_ref':media_ref}
    _save(path,report)
    return workspace,path,report,workflow,verifier


def test_completed_receipt_graph_passes_and_missing_verifier_seed_does_not(tmp_path):
    workspace,path,report,workflow,verifier = _completed_report(tmp_path)
    assert verify({'path':str(path),'sha256':file_hash(path)},workspace)['status'] == 'passed'
    verifier['outcomes'] = verifier['outcomes'][:-1]
    workflow['verification_reports'] = [_save(tmp_path/'verifier.json',verifier)]
    workflow_ref = _save(tmp_path/'workflow.json',workflow)
    report['checks']['native_workflow_release_and_retrieve']['workflow_report_ref'] = workflow_ref
    report['checks']['native_workflow_release_and_retrieve']['evidence_refs'] = [workflow_ref]
    _save(path,report)
    with pytest.raises(ValueError,match='incomplete seed outcomes'):
        verify({'path':str(path),'sha256':file_hash(path)},workspace)


@pytest.mark.parametrize('damage', ['different_input_per_seed', 'trial_local_patch', 'reverted_patch'])
def test_acceptance_recomputes_one_verifier_program_per_five_seeds(tmp_path, damage):
    workspace,path,report,workflow,verifier = _completed_report(tmp_path)
    outcome = verifier['outcomes'][1]
    root_path = Path(outcome['root_seal_ref']['path'])
    root = json.loads(root_path.read_text())
    changed = 'def policy(api, memory, public_task):\n    api.observe()\n'
    if damage == 'different_input_per_seed':
        intent_path = Path(root['intent']['path'])
        intent = json.loads(intent_path.read_text())
        intent['task_program']['source'] = changed
        root['intent'] = _save(intent_path, intent)
    if damage in {'different_input_per_seed', 'trial_local_patch'}:
        program = Path(root['final_program']['source_ref']['path'])
        program.write_text(changed)
        root['final_program'].update(source=changed, source_ref={'path':str(program),'sha256':file_hash(program)},
            source_sha256=file_hash(program),reuse_scope='trial_local',reusable_from_fresh_root=False)
    else:
        trial_path = Path(root['driver_report_ref']['path'])
        trial = json.loads(trial_path.read_text())
        trial['repairs'] = 2
        root['driver_report_ref'] = _save(trial_path, trial)
        root['final_program']['program_lineage_ref'] = root['driver_report_ref']
    outcome['root_seal_ref'] = _save(root_path, root)
    workflow['verification_reports'] = [_save(tmp_path/'verifier.json',verifier)]
    workflow_ref = _save(tmp_path/'workflow.json',workflow)
    check = report['checks']['native_workflow_release_and_retrieve']
    check.update(workflow_report_ref=workflow_ref,evidence_refs=[workflow_ref])
    _save(path,report)
    with pytest.raises(ValueError,match='program between seeds|seed-local program repair'):
        verify({'path':str(path),'sha256':file_hash(path)},workspace)


@pytest.mark.parametrize('exporter',[
    'tools/export_eal_native_videos.py',
    'tools/render_recorded_native_capture_v3.py',
])
def test_export_implementation_is_bound_without_requalifying_native_action_sources(tmp_path,exporter):
    # This is a CPU receipt-graph fixture, never evidence that media rendered.
    workspace,path,report,*_ = _completed_report(tmp_path)
    assert exporter in REQUIRED_SOURCES and exporter not in NATIVE_ACTION_SOURCES
    accepted_ref={'path':str(path),'sha256':file_hash(path)}
    assert verify(accepted_ref,workspace) == report
    native_sources={name:report['implementation_sources'][name] for name in NATIVE_ACTION_SOURCES}
    native_refs={name:dict(row) for name,row in report['native_cases'].items()}

    old_hash=report['implementation_sources'].pop(exporter)
    ref=_save(path,report)
    with pytest.raises(ValueError,match='lacks implementation source bindings'):
        verify(ref,workspace)
    report['implementation_sources'][exporter]=old_hash
    ref=_save(path,report)
    (workspace/exporter).write_text('CPU fixture: revised postprocessing implementation')
    with pytest.raises(ValueError,match='implementation differs from accepted source: '+exporter):
        verify(ref,workspace)

    # Explicitly rebinding the new exporter bytes leaves physical receipts and
    # their archived Agent snapshots intact: only postprocessing changed.
    report['implementation_sources'][exporter]=file_hash(workspace/exporter)
    if exporter == 'tools/render_recorded_native_capture_v3.py':
        from test_native_media_acceptance import media_fixture
        _,media_ref,_,_ = media_fixture(tmp_path/'revalidated_media',workspace)
        report['checks']['native_dual_view_media'].update(
            evidence_refs=[media_ref],media_report_ref=media_ref)
    ref=_save(path,report)
    assert verify(ref,workspace) == report
    assert report['native_cases'] == native_refs
    assert {name:report['implementation_sources'][name] for name in NATIVE_ACTION_SOURCES} == native_sources


CALIBRATED_GRASP_DEPENDENCIES = [
    'src/fede/eal/g1_kinematics.py','src/fede/eal/logistics_providers.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/helpers/grasp.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/helpers/geometry.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/helpers/kinematics.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/session/config.py',
    'assets/real2sim/logistics_sorting_benchmark/assets/robot/calibration.json',
    'assets/robots/pal_tiago_dual/grasp_calibration.json',
]


@pytest.mark.parametrize('navigator',[
    'src/fede/eal/g1_navigation.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/scripted.py',
    'src/fede/eal/research_native_cap.py',
    'tools/run_eal_scene_native.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/skills/pick.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/motion/arm.py',
]+CALIBRATED_GRASP_DEPENDENCIES)
def test_native_controllers_are_required_and_old_action_snapshots_cannot_be_rebound(tmp_path,navigator):
    # CPU receipt-graph check only: a gate edit cannot promote old native
    # snapshots after changing a controller's physical commands.
    assert navigator in REQUIRED_SOURCES and navigator in NATIVE_ACTION_SOURCES
    workspace,path,report,*_=_completed_report(tmp_path)
    old_hash=report['implementation_sources'].pop(navigator)
    with pytest.raises(ValueError,match='lacks implementation source bindings'):
        verify(_save(path,report),workspace)
    report['implementation_sources'][navigator]=old_hash
    (workspace/navigator).write_text('CPU fixture: changed native controller commands')
    report['implementation_sources'][navigator]=file_hash(workspace/navigator)
    with pytest.raises(ValueError,match='actual case source/Agent/current bytes differ'):
        verify(_save(path,report),workspace)


@pytest.mark.parametrize('dependency',CALIBRATED_GRASP_DEPENDENCIES+['tools/run_eal_scene_native.py'])
def test_calibrated_grasp_dependencies_missing_from_snapshot_cannot_be_rebound(tmp_path,dependency):
    # A valid, fully archived Agent omits this source. Rebinding its manifest,
    # intent and RootSeal identities cannot supply a missing action dependency.
    workspace,path,report,*_ = _completed_report(tmp_path, omit_snapshot_source=dependency)
    with pytest.raises(ValueError, match='actual worker source differs from its Agent archive'):
        verify(_save(path,report), workspace)


def _global_fixture(tmp_path, report):
    """Shape fixtures only, exercising semantics without claiming GPU/native work."""
    checks = report['checks']
    detour = _save(tmp_path/'detour.json',{'native_actions':0,'cases':[{'ok':True,'waypoints':20,
        'linear_min_clearance_m':-.02,'returned_min_clearance_m':.01,'path_perpendicular_deviation_rad':.05}]})
    checks['obstacle_detour']['robot_reports'] = {robot:detour for robot in ('g1_dex3','pal_tiago_dual')}
    cross = [{'robot':robot,'case':kind,'ok':False,'error':{'type':'goal_collision'},'feasibility':[True,False],
        'constraints_goal':{'constraint:self_collision':{'maximum':2.}}}
        for robot in ('g1_dex3','pal_tiago_dual') for kind in ('crossed','coincident')]
    checks['dual_arm_cross_collision']['planner_report_ref'] = _save(tmp_path/'cross.json',{'native_actions':0,'cases':cross})
    carry = [{'robot':robot,'case':kind,'ok':kind!='cargo_with_obstacle','error':{'type':'start_collision'} if kind=='cargo_with_obstacle' else None}
        for robot in ('g1_dex3','pal_tiago_dual') for kind in ('cargo_free','bare_with_obstacle','cargo_with_obstacle')]
    checks['carried_geometry']['planner_report_ref'] = _save(tmp_path/'carry.json',{
        'native_actions':0,'native_grasp_verified':False,'cases':carry})
    names = ['test_gripper_normalization_and_no_grasp_success_claim',
        'test_gripper_completion_uses_source_normalized_stroke_and_reports_precision',
        *['test_gripper_stall_requires_valid_stable_object_contact['+mode+'-fixture]'
          for mode in ('object','environment','invalid','no_contact')],
        'test_maintenance_preserves_frozen_snapshot_and_retires_wrong_version',
        'test_useful_evidence_does_not_clone_skill_and_formal_evidence_is_refused',
        'test_existing_skill_revision_has_parent_and_only_verified_revisions_release']
    junit = tmp_path/'contracts.xml'
    junit.write_text('<testsuites><testsuite>'+''.join('<testcase name="'+name+'"/>' for name in names)+'</testsuite></testsuites>')
    junit_ref = {'path':str(junit),'sha256':file_hash(junit)}
    sources = {}
    source_hashes = dict(report['implementation_sources'])
    for file in ('tests/eal/test_logistics_skills.py','tests/eal/test_alignment_skill_maintenance.py'):
        sources[file] = _save(tmp_path/(Path(file).stem+'.json'),{'fixture':'CPU source fixture'})
        source_hashes[file] = sources[file]['sha256']
    binding = _save(tmp_path/'cpu_binding.json',{'source_hashes':source_hashes})
    for key in ('contact_close_semantics','skill_version_lifecycle'):
        checks[key].update(junit_ref=junit_ref,source_binding_ref=binding,test_source_refs=sources)
    _timing_fixture(tmp_path, report)


def _timing_fixture(tmp_path, report):
    """CPU timing graph only; named SDK phases do not certify real physics."""
    from fede.eal.timing import configure_timing
    from fede.eal.functional_alignment_acceptance import _Evidence,_native_root,_timing_bundles
    from fede.rsi.round_archive import native_fields
    from tools.fede.report_workflow_timing import summarize_timing
    reader=_Evidence(tmp_path)
    bundles={name:_native_root(reader,row['root_seal_ref']) for name,row in report['native_cases'].items()}
    selected,_=_timing_bundles(reader,report['checks'],bundles)
    events=[];seen=set()
    for bundle in selected:
        root=bundle['root'];identity=root['physical_episode_id'];actions=native_fields(bundle['native'])['native_action_count']
        if not actions or identity in seen:continue
        seen.add(identity)
        recorder=configure_timing(reader.path(root['native_result_ref']).parent/'timing',
            context={'physical_episode_id':identity})
        for _ in range(actions):
            with recorder.measure('native.physics.step'):pass
        for stage in ('native.state.boundary','native.recording.journal_write','native.finalization.archive'):
            with recorder.measure(stage):pass
        recorder.close();events.append(recorder.path)
    timing = summarize_timing(events)
    report['checks']['timing'].update(timing_report_ref=_save(tmp_path/'timing_report.json',timing),
        timing_event_refs=[{'path':str(path),'sha256':file_hash(path)} for path in events])


def test_workflow_launcher_cannot_opt_out_of_acceptance(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tools.fede import focused_full_workflow as workflow
    campaign = SimpleNamespace(source={'functional_alignment_required':False})
    monkeypatch.setattr(workflow, 'WorkflowCampaign', lambda output:campaign)
    with pytest.raises(ValueError,match=r'2\+72 requires'):
        workflow._run(tmp_path)
    assert not (tmp_path/'.native_full_workflow.lock').exists()


_CPU_SDK_REJECTION_WORKER = r'''
import json,sys
from pathlib import Path
from fede.eal.native_certification import capture_launcher_ancestry,process_identity,record_worker_execution
from fede.eal.recorder import BundleRecorder
from fede.eal.scenes.native import archive_execution_identity
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
root=Path(sys.argv[1]); config=json.loads(Path(sys.argv[2]).read_text())
root.mkdir(parents=True)
selected=root/'selected.py';selected.write_text('# CPU receipt contract fixture; no native simulation\n')
groups={'CPU_fixture':{'files':{'workspace/selected.py':file_sha256(selected)},'metadata':{'scope':'CPU only'}}}
identity={'groups':groups,'versions':{key:sha256(value) for key,value in groups.items()},
          'locators':{'workspace/selected.py':str(selected)},'process':process_identity(),
          'supervisor_ancestry':capture_launcher_ancestry(process_identity())}
archive_execution_identity(identity,root/'runtime_dependencies')
settings={'scope':'CPU fixture','values':{'test':1}};settings['sha256']=sha256(settings)
budget={'native_commands':100,'physics_ticks':100}
request={'task':'logistics_sorting','mode':'attempt','expected_versions':identity['versions'],
         'expected_runtime_settings':settings['sha256'],'budget_hash':sha256(budget),'effective_budget':budget,
         'episode_context':{'episode_id':config['identity'],'execution_seed':55},
         'execution_binding':{'physical_episode_id':config['identity']},'agent_profile':'offline_data_engine'}
world={'physics':{'physics_valid':config.get('damage')!='invalid_physics','fixture':'CPU only'}}
rejection={'schema':'fede.eal.policy_rejection.v1','kind':'policy_program_error',
           'stage':'before_native_execution','reason':'CPU fixture failed generation before a native command',
           'physics_tick':10000,'next_action_index':0,'attributable_to_agent':True}
enforcement={'schema':'fede.eal.native_budget_enforcement.v1','budget_hash':sha256(budget),'limits':budget,
             'used':{'native_commands':0,'physics_ticks':0},'unsettled_physics_ticks':0,
             'unsettled_provider_reservation':None}
if config.get('damage')=='unsettled_ticks':enforcement['unsettled_physics_ticks']=1
if config.get('damage')=='unsettled_provider':enforcement['unsettled_provider_reservation']={'active':None,'uncertain':[{'reason':'unknown dispatch'}]}
raw={'status':'invalid_vacuous','task_success':False,'execution_role':'agent',
     'native_execution':{'executed':False},'actions':[],
     'observations':[{'physics_tick':10000,'sim_time':10.,'world_fact':world}],
     'state_digest':sha256(world),'generation_failure':rejection,'native_budget_enforcement':enforcement,
     'uncertain_tail':False,'native_command_tail':None,'truncated':config.get('damage')=='raw_truncation'}
if config.get('damage')=='wrong_state_digest':raw['state_digest']='sha256:wrong'
if config.get('damage')=='two_observations':raw['observations'].append(raw['observations'][0])
if config.get('damage')=='unknown_clock':raw['observations'][0]['physics_tick']=rejection['physics_tick']=None
if config.get('damage')=='missing_sim_time':raw['observations'][0].pop('sim_time')
if config.get('damage')=='boolean_zero_counters':
    enforcement['unsettled_physics_ticks']=False
    enforcement['used'].update(native_commands=False,physics_ticks=False)
for name,value in {'native_request.json':request,'worker_identity.json':identity,
    'worker_identity_verification.json':{'unchanged':True,'versions':identity['versions']},
    'source_manifest.json':{},'source_verification.json':{'unchanged':True},
    'worker_runtime_settings.json':settings,'process.json':{'pid':identity['process']['pid'],'identity':identity['process']},
    'native_physics_properties.json':{'status':'passed','source':'active_native_physics_tensor_view',
        'state_mutation':False,'bodies':[{'prim_path':'/CPU_fixture_not_native'}],'body_count':1},
    'lifecycle.json':{'exit_code':0,'timed_out':False,'process_mode':'independent_process'}}.items():
    (root/name).write_text(json.dumps(value))
recorder=BundleRecorder(root,'bundle');recorder.write_json('execution_result.json',raw,validate=False);recorder.seal()
record_worker_execution(root,request,{'bundle':str(root/'bundle')})
'''


def _sdk_zero_rejection_root(tmp_path, name, *, damage=None):
    """Exercise the real SDK receipt auditor using a closed CPU worker fixture.

    Its process/archives/seal are real CPU operations. The physics document is
    explicitly a fixture and never supplies physical experiment evidence.
    """
    from fede.eal.native_certification import complete_worker_execution
    root_ref,root = _root(tmp_path,name,seed=55,success=False)
    directory = Path(root_ref['path']).parent
    config = directory/'cpu_fixture_config.json'
    config.write_text(json.dumps({'identity':root['physical_episode_id'],'damage':damage}))
    native_output = directory/'native'
    subprocess.run([sys.executable,'-c',_CPU_SDK_REJECTION_WORKER,str(native_output),str(config)],check=True)
    request = json.loads((native_output/'native_request.json').read_text())
    complete_worker_execution(native_output,expected_versions=request['expected_versions'])
    record = native_output/'bundle/execution_result.json'
    raw = json.loads(record.read_text())
    native = {'status':'invalid_vacuous','physical_episode_id':root['physical_episode_id'],
        'native_execution_verification_status':'passed','generation_failure':raw['generation_failure'],
        'offline_task_outcome':{'status':'invalid_vacuous','task_success':False,'truncated':False},
        'execution_binding':request['execution_binding'],
        'levels':{'V3':{'measurements':{'actions':0}}},'bundle':str(native_output/'bundle'),
        'lifecycle':json.loads((native_output/'lifecycle.json').read_text())}
    root['native_result_ref'] = _save(native_output/'result.json',native)
    comparison = {'schema':'fede.eal.comparison_target_result.v1','physical_episode_id':root['physical_episode_id'],
        'status':'generation_failure','valid_for_metrics':False,'task_success':False,
        'native_action_count':0,'physics_seconds':0.,'generation_failure':raw['generation_failure'],
        'native_execution_result_ref':str(record),'native_execution_result_sha256':file_hash(record),
        'native_supervisor_result_sha256':root['native_result_ref']['sha256'],
        'budget_usage':raw['native_budget_enforcement']}
    root['comparison_result'] = comparison
    root['comparison_result_ref'] = _save(directory/'comparison.json',comparison)
    trial = json.loads(Path(root['driver_report_ref']['path']).read_text())
    trial.update(stopped_reason='TrialProgramError: CPU generation rejected',program_revisions=[])
    root['driver_report_ref'] = _save(directory/'trial.json',trial)
    intent = json.loads(Path(root['intent']['path']).read_text())
    intent['purpose'] = 'skill_verification'
    root['intent'] = _save(directory/'intent.json',intent)
    root.update(final_program=None,purpose='skill_verification')
    return _save(directory/'root_seal.json',root),root


def _verifier_rejection(reader, ref):
    from fede.eal.functional_alignment_acceptance import _native_root
    return _native_root(reader,ref,require_program_complete=False,allow_zero_action_rejection=True)


def test_verified_zero_action_rejection_is_a_verifier_failure_and_never_a_native_trajectory(tmp_path):
    from fede.eal.functional_alignment_acceptance import _Evidence
    from fede.rsi.round_archive import native_fields
    ref,root = _sdk_zero_rejection_root(tmp_path,'rejected')
    checked = _verifier_rejection(_Evidence(tmp_path),ref)
    assert checked['evidence_kind'] == 'verified_zero_action_agent_rejection'
    assert checked['native_trajectory'] is False and checked['root']['final_program'] is None
    assert checked['comparison']['valid_for_metrics'] is False and checked['comparison']['task_success'] is False
    assert native_fields(checked['native'])['native_terminal_confirmed'] is False
    with pytest.raises(ValueError):
        verify_native_root(ref,tmp_path)
    with pytest.raises(ValueError):
        verify_native_root(ref,tmp_path,require_success=True)


@pytest.mark.parametrize('damage',['invalid_physics','wrong_state_digest','two_observations',
                                 'unsettled_ticks','unsettled_provider','raw_truncation',
                                 'unknown_clock','missing_sim_time','boolean_zero_counters'])
def test_closed_sdk_envelope_cannot_hide_an_invalid_empty_agent_boundary(tmp_path,damage):
    from fede.eal.functional_alignment_acceptance import _Evidence
    ref,_ = _sdk_zero_rejection_root(tmp_path,'rejected',damage=damage)
    with pytest.raises(ValueError):
        _verifier_rejection(_Evidence(tmp_path),ref)


@pytest.mark.parametrize('damage',['negative_actions','unknown_actions','provider_unknown','infra',
                                 'truncated','success_with_zero','not_agent','missing_sdk_completion','not_verifier'])
def test_zero_action_exception_does_not_accept_unknown_infra_success_or_unverified_roots(tmp_path,damage):
    from fede.eal.functional_alignment_acceptance import _Evidence
    ref,root = _sdk_zero_rejection_root(tmp_path,'rejected')
    output = Path(root['native_result_ref']['path']).parent
    native = json.loads((output/'result.json').read_text())
    comparison = root['comparison_result']
    if damage == 'negative_actions': native['levels']['V3']['measurements']['actions'] = -1
    elif damage == 'unknown_actions': native['levels']['V3']['measurements']['actions'] = None
    elif damage == 'provider_unknown': comparison['provider_outcome_unknown'] = True
    elif damage == 'infra': native['status'] = comparison['status'] = 'infra_error'
    elif damage == 'truncated': native['truncated'] = True
    elif damage == 'success_with_zero':
        native['offline_task_outcome']['task_success'] = comparison['task_success'] = True
    elif damage == 'not_agent': comparison['generation_failure']['attributable_to_agent'] = False
    elif damage == 'missing_sdk_completion':
        (output/'completed_execution.json').rename(output/'completed_execution.retained.json')
    else:
        intent = json.loads(Path(root['intent']['path']).read_text())
        intent['purpose'] = root['purpose'] = 'functional_alignment_diagnostic'
        root['intent'] = _save(Path(root['intent']['path']),intent)
    root['native_result_ref'] = _save(output/'result.json',native)
    comparison['native_supervisor_result_sha256'] = root['native_result_ref']['sha256']
    root['comparison_result_ref'] = _save(Path(root['comparison_result_ref']['path']),comparison)
    ref = _save(Path(ref['path']),root)
    with pytest.raises((ValueError,OSError)):
        _verifier_rejection(_Evidence(tmp_path),ref)


def test_preserved_sdk_zero_rejection_works_after_original_absolute_bundle_is_unavailable(tmp_path):
    from fede.eal.functional_alignment_acceptance import _Evidence
    workspace = tmp_path/'workspace'
    ref,root = _sdk_zero_rejection_root(workspace/'runs/test','rejected')
    source = Path(ref['path']).parent
    destination = tmp_path/'preserved'
    shutil.copytree(source,destination)
    relocations = {str(path.resolve()):{'path':str(destination/path.relative_to(source)),
        'sha256':file_hash(destination/path.relative_to(source))} for path in source.rglob('*') if path.is_file()}
    source.rename(source.with_name('rejected_original_retained'))
    assert not Path(root['comparison_result']['native_execution_result_ref']).exists()
    checked = _verifier_rejection(_Evidence(workspace,relocations),ref)
    assert checked['native_trajectory'] is False and checked['comparison']['valid_for_metrics'] is False


def test_original_four_of_five_accepts_one_verified_agent_rejection_without_promoting_it(tmp_path):
    workspace,path,report,workflow,verifier = _completed_report(tmp_path)
    ref,root = _sdk_zero_rejection_root(tmp_path,'verify_rejected')
    verifier['outcomes'][-1] = {key:root[key] for key in
        ('physical_episode_id','native_result_ref','comparison_result_ref')}
    verifier['outcomes'][-1].update(root_seal_ref=ref,task_success=False,valid_for_metrics=False,
                                  native_action_count=0,native_terminal_confirmed=False)
    verifier['passes'] = 4
    workflow['verification_reports'] = [_save(tmp_path/'verifier.json',verifier)]
    workflow_ref = _save(tmp_path/'workflow.json',workflow)
    report['checks']['native_workflow_release_and_retrieve'].update(
        workflow_report_ref=workflow_ref,evidence_refs=[workflow_ref])
    _timing_fixture(tmp_path, report)
    _save(path,report)
    assert verify({'path':str(path),'sha256':file_hash(path)},workspace)['status'] == 'passed'
    assert verifier['outcomes'][-1]['valid_for_metrics'] is False
    # Four successes remain mandatory; a second zero-action success claim
    # cannot be substituted for an actually executed successful trajectory.
    good = verifier['outcomes'][0]
    native_path = Path(good['native_result_ref']['path'])
    native = json.loads(native_path.read_text());native['levels']['V3']['measurements']['actions'] = 0
    good['native_result_ref'] = _save(native_path,native)
    sealed = json.loads(Path(good['root_seal_ref']['path']).read_text())
    sealed['native_result_ref'] = good['native_result_ref']
    good['root_seal_ref'] = _save(Path(good['root_seal_ref']['path']),sealed)
    workflow['verification_reports'] = [_save(tmp_path/'verifier.json',verifier)]
    workflow_ref = _save(tmp_path/'workflow.json',workflow)
    report['checks']['native_workflow_release_and_retrieve'].update(workflow_report_ref=workflow_ref,evidence_refs=[workflow_ref])
    _save(path,report)
    with pytest.raises(ValueError):
        verify({'path':str(path),'sha256':file_hash(path)},workspace)
