"""CPU provenance contracts only; these fixtures never certify real hardware."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import pytest
from fede.eal import native_source_acceptance as adapter
from fede.eal import native_source_acceptance as shared
from fede.eal.scenes.contracts import canonical_hash
from fede.eal.schema import sha256
from fede.eal.execution_engine import PrimitiveTrace
ROOT=Path(__file__).resolve().parents[2]
def reference(path):
    path = Path(path).resolve()
    return {'path':str(path), 'sha256':'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True)+'\n')


API = SimpleNamespace(read=read, ref=reference, RequiresReview=ValueError)
EPISODE = {'task':'tote_exchange', 'robot':'g1_dex3'}


def pin_execution(native, versions, process):
    write(native/'worker_execution_evidence.json', {
        'process':process, 'versions':versions,
        'evidence_files':{name:reference(native/name)['sha256'] for name in
                          ('native_request.json','worker_identity.json','runtime_dependencies/index.json')},
    })


@pytest.fixture
def runtime_data(tmp_path):
    workspace,native=tmp_path/'workspace',tmp_path/'native'
    files={}
    for index,name in enumerate(adapter.G1_RUNTIME_SOURCES):
        source=workspace/name
        source.parent.mkdir(parents=True,exist_ok=True)
        source.write_text('CPU_RUNTIME_SOURCE_ONLY = '+repr((index,name))+'\n')
        digest=reference(source)['sha256']
        blob=native/'runtime_dependencies/files'/digest[7:]
        blob.parent.mkdir(parents=True,exist_ok=True)
        blob.write_bytes(source.read_bytes())
        files['workspace/'+name]={'sha256':digest,'archive_path':'files/'+digest[7:]}
    group={'files':{name:row['sha256'] for name,row in files.items()},
           'metadata':{'CPU_fixture_only':True,'fixture_root':'first'}}
    groups={'controller':group}
    versions={'controller':canonical_hash(group)}
    process={'pid':1,'start_ticks':1,'boot_id':'CPU_fixture_only_never_native_identity'}
    write(native/'native_request.json',{'task':EPISODE['task'],'expected_versions':versions})
    write(native/'worker_identity.json',{'process':process,'groups':groups,'versions':versions})
    write(native/'runtime_dependencies/index.json',{'files':files,'groups':groups,'versions':versions})
    pin_execution(native,versions,process)
    return native,workspace,versions,process


def test_sdk_runtime_pin_accepts_real_bytes_without_inventing_Agent_vendor_keys(runtime_data):
    native,workspace,_,_=runtime_data
    proof=adapter.sdk_runtime_dependency_binding(native,EPISODE,workspace,API,{'files':{}})
    assert proof['binding_kind']=='sdk_runtime_dependency' and len(proof['sources'])==7
    assert not any(row['present_in_Agent_snapshot'] for row in proof['sources'].values())
    assert proof['source_only_no_native_success_inferred'] is True


@pytest.mark.parametrize('fault',['missing_entry','other_root_index','blob_changed','current_changed','escape'])
def test_runtime_dependencies_refuse_missing_mixed_or_changed_evidence(runtime_data,fault):
    native,workspace,versions,process=runtime_data
    name=adapter.G1_RUNTIME_SOURCES[-1]
    path=native/'runtime_dependencies/index.json'
    index=read(path)
    logical='workspace/'+name
    if fault=='missing_entry':
        index['files'].pop(logical)
        write(path,index)
        pin_execution(native,versions,process)
    elif fault=='other_root_index':
        # Same source bytes do not authorize a different root's index metadata.
        index['groups']['controller']['metadata']['fixture_root']='another_root'
        index['versions']['controller']=canonical_hash(index['groups']['controller'])
        write(path,index)
        pin_execution(native,versions,process)
    elif fault=='blob_changed':
        (native/'runtime_dependencies'/index['files'][logical]['archive_path']).write_text('CORRUPTED_CPU_BLOB')
    elif fault=='current_changed':
        (workspace/name).write_text('CHANGED_CURRENT_CPU_RUNTIME')
    else:
        index['files'][logical]['archive_path']='../outside.py'
        write(path,index)
        pin_execution(native,versions,process)
    with pytest.raises(ValueError):
        adapter.sdk_runtime_dependency_binding(native,EPISODE,workspace,API,{'files':{}})


def test_G1_runtime_sources_are_not_required_for_unrelated_Tiago_cell(tmp_path):
    result=adapter.sdk_runtime_dependency_binding(tmp_path,{'task':'logistics_sorting','robot':'pal_tiago_dual'},tmp_path,API)
    assert result['applicable'] is False and not result['sources']


@pytest.fixture
def skill_data(tmp_path):
    workspace,native=tmp_path/'workspace',tmp_path/'native'
    guide=workspace/adapter.TOTE_GUIDE
    guide.parent.mkdir(parents=True,exist_ok=True)
    guide.write_text('# CPU frozen guide\nExact full content, not a prompt excerpt.\n')
    digest=reference(guide)['sha256']
    snapshot_path=tmp_path/'Agent/snapshot_manifest.json'
    blob=snapshot_path.parent/'files'/digest[7:]
    blob.parent.mkdir(parents=True,exist_ok=True)
    blob.write_bytes(guide.read_bytes())
    snapshot={'files':{adapter.TOTE_GUIDE:{'sha256':digest,'blob':'files/'+digest[7:]}}}
    write(snapshot_path,snapshot)
    entry={'skill_id':'fede.native.loaded_tote_tools','source_sha256':digest,
           'skill_hash':digest,'version':1,'frozen_content':guide.read_text()}
    seed={'schema':'CPU_full_skill_seed','skills':[entry]}
    report={'official_skill_seed':seed,'official_skill_seed_sha256':sha256(seed)}
    write(native/'agent_trial/report.json',report)
    write(native.parent/'candidate_resources.json',{'configurations':{
        'tote_exchange/g1_dex3':{'official_skill_seed':seed}}})
    return native,snapshot,snapshot_path,workspace


def test_skill_guide_binds_Agent_full_text_to_actual_driver_and_resources(skill_data):
    native,snapshot,path,workspace=skill_data
    result=adapter.frozen_tote_skill_binding(native,snapshot,path,EPISODE,workspace,API)
    assert result['binding_kind']=='frozen_skill_input' and result['resource_seed_present'] is True
    assert result['SDK_Python_module_presence_not_claimed'] is True


@pytest.mark.parametrize('fault',['missing_Agent_guide','missing_full_text','changed_skill_content','changed_resource_seed','changed_current_guide'])
def test_missing_or_mismatched_skill_full_content_is_rejected(skill_data,fault):
    native,snapshot,path,workspace=skill_data
    report_path=native/'agent_trial/report.json'
    report=read(report_path)
    entry=report['official_skill_seed']['skills'][0]
    if fault=='missing_Agent_guide':
        snapshot['files'].pop(adapter.TOTE_GUIDE)
    elif fault=='missing_full_text':
        entry.pop('frozen_content')
    elif fault=='changed_skill_content':
        entry['frozen_content']='CPU wrong full text'
    elif fault=='changed_resource_seed':
        resources=read(native.parent/'candidate_resources.json')
        resources['configurations']['tote_exchange/g1_dex3']['official_skill_seed']['skills'][0]['frozen_content']='CPU changed resources'
        write(native.parent/'candidate_resources.json',resources)
    else:
        (workspace/adapter.TOTE_GUIDE).write_text('CPU changed current guide')
    report['official_skill_seed_sha256']=sha256(report['official_skill_seed'])
    write(report_path,report)
    with pytest.raises(ValueError):
        adapter.frozen_tote_skill_binding(native,snapshot,path,EPISODE,workspace,API)


def trace(mode=None,*,status='ok',identity='CPU_MODE_ROOT',index=0):
    return PrimitiveTrace(trace_id='tote_exchange-'+identity+f'-{index:06d}',call_index=index,
        primitive='cap.api.controller_step',inputs={'kwargs':{} if mode is None else {'protocol':mode}},
        status=status,error='CPU API refusal' if status!='ok' else None,
        error_type='ValueError' if status!='ok' else None).as_dict()


def protocol(rows,**other):
    return shared.protocol_from_sealed_driver_report({'execution_engine':{
        'traces':rows,'full_trace_count':len(rows)},**other},physical_episode_id='CPU_MODE_ROOT')


def test_accepted_host_trace_selects_loaded_without_using_memory():
    result=protocol([trace('loaded_tote_tools_v1')],final_memory={'protocol':'legacy'})
    assert result['protocol']=='loaded_tote_tools_v1'
    assert result['unanchored_external_trace_files_or_final_memory_used'] is False


@pytest.mark.parametrize('rows',[[],[trace('loaded_tote_tools_v1',status='error')],[trace()]])
def test_no_accepted_explicit_mode_keeps_conservative_full_scope(rows):
    assert protocol(rows,final_memory={'protocol':'loaded_tote_tools_v1'})['protocol']=='legacy'


def test_failed_mode_switch_cannot_change_accepted_host_mode():
    rows=[trace('loaded_tote_tools_v1'),trace('legacy',status='error',index=1)]
    assert protocol(rows)['protocol']=='loaded_tote_tools_v1'


@pytest.mark.parametrize('fault',['mixed_modes','other_root','contains_expected_root','trace_hash','index_mismatch'])
def test_mode_trace_hash_root_and_lock_are_strict(fault):
    rows=[trace('loaded_tote_tools_v1')]
    if fault=='mixed_modes':rows.append(trace('legacy',index=1))
    elif fault=='other_root':rows=[trace('loaded_tote_tools_v1',identity='OTHER_ROOT')]
    elif fault=='contains_expected_root':rows=[trace('loaded_tote_tools_v1',identity='NOT_CPU_MODE_ROOT')]
    elif fault=='index_mismatch':
        from fede.eal.schema import sha256
        rows[0]['call_index']=7
        rows[0]['trace_sha256']=sha256({k:v for k,v in rows[0].items()if k!='trace_sha256'})
    else:rows[0]['inputs']['kwargs']['protocol']='legacy'
    with pytest.raises(ValueError):protocol(rows)


def test_runtime_pin_rejects_conflicting_existing_Agent_source(runtime_data):
    native,workspace,_,_=runtime_data
    name=shared.G1_RUNTIME_SOURCES[0]
    snapshot={'files':{name:{'sha256':'sha256:'+'0'*64}}}
    with pytest.raises(ValueError,match='existing Agent source conflicts'):
        shared.sdk_runtime_dependency_binding(native,EPISODE,workspace,API,snapshot)


def test_missing_mode_requires_legacy_factory_sources_and_loaded_omits_only_suffixes():
    case='tote_exchange/pal_tiago_dual'
    loaded=shared.additional_action_sources(case,protocol='loaded_tote_tools_v1')
    full=shared.additional_action_sources(case)
    assert loaded < full
    assert set(shared.LEGACY_TIAGO_FACTORY_SOURCES) <= full-loaded
    assert 'src/fede/eal/tiago_deck_pose_hold.py' in loaded
    assert 'src/fede/eal/native_program_pump.py' in loaded


def test_passive_tote_force_dependency_is_required_for_both_robots_and_all_protocols_only():
    name = 'src/fede/eal/native_hand_contact.py'
    for case in ('tote_exchange/g1_dex3', 'tote_exchange/pal_tiago_dual'):
        for protocol in ('legacy', 'loaded_tote_tools_v1', 'native_rest_preparation_v1'):
            assert name in shared.native_action_sources_for_case(case, (), protocol=protocol)
            assert name in shared.required_sources_for_case(case, (), protocol=protocol)
    for case in ('logistics_sorting/g1_dex3', 'logistics_sorting/pal_tiago_dual'):
        assert name not in shared.additional_action_sources(case)


@pytest.mark.parametrize('fault', ['missing_archive', 'missing_worker', 'changed_worker'])
def test_tote_force_source_has_no_missing_or_old_source_exemption(fault):
    name = 'src/fede/eal/native_hand_contact.py'
    archived = '1' * 64
    snapshot = {'files': {name: {'sha256': 'sha256:' + archived}}}
    worker = {name: archived}
    if fault == 'missing_archive':
        snapshot['files'].pop(name)
    elif fault == 'missing_worker':
        worker.pop(name)
    else:
        worker[name] = '0' * 64
    with pytest.raises(ValueError, match='actual worker source differs'):
        shared.worker_source_contract(worker, snapshot, [name], API)


def test_case_gate_invokes_shared_binder_before_accepting_memory(monkeypatch):
    from fede.eal import functional_alignment_acceptance as gate
    from fede.rsi.round_archive import digest
    snapshot={'schema':'fede.agent_revision.v1','files':{},'configuration':{},
              'parent_agent_revision':None,'provenance':{}}
    revision=digest(snapshot)
    snapshot['agent_bundle_hash']=revision
    bundle={'intent':{'episode':{'task':'logistics_sorting','robot':'pal_tiago_dual',
        'agent':'cap','agent_profile':'offline_data_engine'},
        'execution_binding':{'agent_bundle_hash':revision}},
        'trial':{'agent_revision_id':revision,'final_memory':{}},'root':{}}
    reader=SimpleNamespace(read=lambda ref:snapshot,workspace=ROOT)
    monkeypatch.setattr(gate,'_native_root',lambda *args,**kwargs:bundle)
    observed=[]
    def refusal(*args,**kwargs):
        observed.append((args,kwargs))
        raise ValueError('CPU integration seam: missing actual SDK source record')
    monkeypatch.setattr(shared,'verify_case_sources',refusal)
    with pytest.raises(ValueError,match='missing actual SDK source record'):
        gate._case(reader,'logistics_sorting/pal_tiago_dual',{'root_seal_ref':{},'agent_snapshot_ref':{}},{})
    assert len(observed)==1 and observed[0][1]['workspace']==ROOT


@pytest.fixture
def relocated_source_packet(tmp_path,monkeypatch):
    """Real Agent/hash/SDK-source layouts; native certification is a CPU seam."""
    import hashlib,json
    from fede.rsi.round_archive import snapshot_agent
    from fede.eal.scenes.contracts import canonical_hash
    from fede.eal import comparison_campaign
    from fede.eal import functional_alignment_acceptance as gate
    workspace=tmp_path/'workspace';saved=tmp_path/'preserved';native=saved/'case/native'
    case='logistics_sorting/pal_tiago_dual'
    names=shared.native_action_sources_for_case(case,())
    for name in names:
        source=workspace/name;source.parent.mkdir(parents=True,exist_ok=True)
        source.write_text('# CPU source-binding fixture only: '+name+'\n')
    archive=saved/'workflow/agent_archives/cap'
    made=snapshot_agent(archive,workspace,list(names),{'CPU_source_fixture_only':True})
    revision=made['agent_revision']
    snapshot=archive/'agent_revisions'/revision.removeprefix('sha256:')/'snapshot_manifest.json'
    sdkfiles={};group_files={'eal_source_closure':{},'settings':{},'controller':{}}
    def file_ref(p):
        p=Path(p).resolve();return {'path':str(p),'sha256':'sha256:'+hashlib.sha256(p.read_bytes()).hexdigest()}
    def write(p,value):
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,sort_keys=True)+'\n')
    for name in names:
        digest=file_ref(workspace/name)['sha256'];relative='files/'+digest[7:]
        blob=native/'runtime_dependencies'/relative;blob.parent.mkdir(parents=True,exist_ok=True)
        blob.write_bytes((workspace/name).read_bytes())
        logical='workspace/'+name
        sdkfiles[logical]={'sha256':digest,'archive_path':relative}
        group='settings' if name in shared.SETTINGS_SOURCES else 'eal_source_closure'
        group_files[group][logical]=digest
    groups={name:{'files':files,'metadata':{'CPU_source_layout_only':True}}
            for name,files in group_files.items()}
    versions={name:canonical_hash(body)for name,body in groups.items()}
    process={'pid':1,'start_ticks':1,'boot_id':'CPU_fixture_identity_never_native'}
    request={'task':'logistics_sorting','expected_versions':versions}
    write(native/'native_request.json',request)
    write(native/'worker_identity.json',{'process':process,'versions':versions,'groups':groups})
    write(native/'runtime_dependencies/index.json',{'files':sdkfiles,'groups':groups,'versions':versions})
    write(native/'worker_execution_evidence.json',{'process':process,'versions':versions,
        'evidence_files':{name:file_ref(native/name)['sha256']for name in
            ('native_request.json','worker_identity.json','runtime_dependencies/index.json')}})
    write(native/'source_manifest.json',{name:file_ref(workspace/name)['sha256'][7:]for name in names})
    write(native/'result.json',{'CPU_source_layout_only':True,'bundle':'/old/unavailable/native/bundle'})
    record=native/'bundle/CPU_SOURCE_ONLY/native_attempt/execution_result.json'
    write(record,{'CPU_source_layout_only':True})
    # The original absolute refs deliberately do not exist. The production
    # Evidence reader must resolve their original hashes to the preserved bytes.
    aliases={}
    def old_ref(p,label):
        current=file_ref(p);original={'path':str((workspace/'runs/test/removed_original'/label).resolve()),
                                      'sha256':current['sha256']}
        assert not Path(original['path']).exists()
        aliases[original['path']]=current
        return original
    snapref=old_ref(snapshot,'snapshot_manifest.json')
    nativeref=old_ref(native/'result.json','native/result.json')
    recordref=old_ref(record,'native/execution_result.json')
    reader=gate._Evidence(workspace,aliases,preserved=True)
    bundle={'intent':{'episode':{'task':'logistics_sorting','robot':'pal_tiago_dual'},
              'execution_binding':{'agent_bundle_hash':revision}},
        'root':{'native_result_ref':nativeref,'physical_episode_id':'CPU_SOURCE_ONLY',
                'driver_report_ref':{'path':'/CPU_NOT_A_DRIVER','sha256':'not_a_native_receipt'}},
        'comparison':{'native_execution_result_ref':recordref['path'],
                      'native_execution_result_sha256':recordref['sha256']},
        'native':{'CPU_layout_only':True},'trial':{}}
    observed=[]
    def certification_seam(actual_native,raw_native,actual_record):
        assert actual_native==native and actual_record==record
        observed.append((actual_native,actual_record))
        return request
    monkeypatch.setattr(comparison_campaign,'_verify_native_receipt',certification_seam)
    accepted={name:file_ref(workspace/name)['sha256']for name in names}
    return reader,case,{'agent_snapshot_ref':snapref},bundle,accepted,workspace,native,observed,aliases


def test_shared_whole_source_packet_uses_preserved_Evidence_paths(relocated_source_packet):
    reader,case,row,bundle,accepted,workspace,native,observed,_=relocated_source_packet
    proof=shared.verify_case_sources(reader,case,row,bundle,accepted,(),workspace=workspace)
    assert len(observed)==1
    assert set(proof['native_action_sources'])==set(accepted)
    assert proof['SDK_runtime_dependencies']['applicable'] is False
    assert proof['frozen_skill_input']['applicable'] is False
    assert proof['verified_native_record_ref']['path'].startswith(str(native))


def test_preserved_relocation_cannot_change_original_hash(relocated_source_packet):
    reader,case,row,bundle,accepted,workspace,_,_,aliases=relocated_source_packet
    aliases[row['agent_snapshot_ref']['path']]['sha256']='sha256:'+'0'*64
    with pytest.raises(ValueError,match='retain its original hash'):
        shared.verify_case_sources(reader,case,row,bundle,accepted,(),workspace=workspace)


def test_whole_source_packet_current_diff_refuses_before_functional_acceptance(relocated_source_packet):
    reader,case,row,bundle,accepted,workspace,_,_,_=relocated_source_packet
    (workspace/next(iter(accepted))).write_text('CPU changed current source')
    with pytest.raises(ValueError,match='source/Agent/current bytes differ'):
        shared.verify_case_sources(reader,case,row,bundle,accepted,(),workspace=workspace)

