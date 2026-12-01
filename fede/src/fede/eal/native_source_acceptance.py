"""Case-scoped action provenance; SDK runtime and frozen Skills stay distinct.

Candidate production module. It imports no Test helper and performs no action.
The native receipt audit and sealed driver report precede any narrower mode.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

COLLISION_SOURCE = 'src/fede/eal/source_collision_geometry.py'

WORK_ORDER_SOURCE = 'src/fede/eal/tote_work_order.py'

G1_TOTE_SOURCES = (
    'src/fede/eal/g1_exchange_policy.py',
    'src/fede/eal/g1_clearance_rest_v2.py',
    'src/fede/eal/g1_tote_grasp_probe.py',
    'src/fede/eal/g1_finger_preload.py',
    'src/fede/eal/g1_scan_plan.py',
)

ENTRY_SOURCES = ('src/fede/eal/workflow_entrypoints.py', 'src/fede/eal/research_entrypoints.py')

SETTINGS_SOURCES = (
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/session/settings.py',
    'assets/real2sim/logistics_sorting_benchmark/configs/simulation.toml',
)

TOTE_SOURCES = ('src/fede/eal/trial_capabilities.py', 'src/fede/eal/loaded_tote_tools.py',
                'src/fede/eal/tasks/tote_exchange.py', 'src/fede/eal/native_hand_contact.py')

TIAGO_TOTE_SOURCES = ('src/fede/eal/tiago_exchange_program.py',
                     'src/fede/eal/tiago_procedural_reference.py',
                     'src/fede/eal/tiago_deck_pose_hold.py')

TOTE_GUIDE = 'configs/fede/skills/native_protocols/loaded_tote_tools_v1.md'

G1_RUNTIME_SOURCES = tuple('assets/real2sim/logistics_sorting_benchmark/' + name for name in (
    'src/logistics_benchmark/runtime/backends/isaac_controller.py',
    'src/logistics_benchmark/runtime/backends/isaac_hand_contacts.py',
    'src/logistics_benchmark/runtime/primitives/observations.py',
    'vendor/holosoma_inference/g1_control/config.py',
    'vendor/holosoma_inference/g1_control/contracts.py',
    'vendor/holosoma_inference/g1_control/runtime.py',
    'vendor/holosoma_inference/g1_control/amo.py',
))

SCOPED_ACTION_SOURCES = {
    'logistics_sorting/g1_dex3': (COLLISION_SOURCE, *ENTRY_SOURCES, *SETTINGS_SOURCES),
    'logistics_sorting/pal_tiago_dual': (COLLISION_SOURCE, *ENTRY_SOURCES, *SETTINGS_SOURCES),
    'tote_exchange/pal_tiago_dual': (COLLISION_SOURCE, WORK_ORDER_SOURCE, *ENTRY_SOURCES, *TOTE_SOURCES, *TIAGO_TOTE_SOURCES),
    'tote_exchange/g1_dex3': (COLLISION_SOURCE, WORK_ORDER_SOURCE, *ENTRY_SOURCES, *TOTE_SOURCES, *G1_TOTE_SOURCES, *SETTINGS_SOURCES),
}

def worker_source_contract(worker_sources, snapshot, names, api):
    for name in names:
        archived = snapshot['files'].get(name, {}).get('sha256')
        # Native archives use bare hex. JSON and Tote's canonical source
        # dependencies are additionally retained in the attached-Agent map.
        bare = archived.removeprefix('sha256:') if archived else None
        attached = 'attached_agent/'+str(bare)+Path(name).suffix
        observed = worker_sources.get(name) if name in worker_sources else worker_sources.get(attached)
        if not bare or observed != bare:
            raise api.RequiresReview('actual worker source differs from its Agent archive: '+name)

def sdk_source_index(native, api):
    """Use this root's actual worker-pinned SDK index, never an unbound index."""
    native = Path(native).resolve()
    runtime = native/'runtime_dependencies'
    request = api.read(native/'native_request.json')
    worker = api.read(native/'worker_identity.json')
    execution = api.read(native/'worker_execution_evidence.json')
    if (execution.get('process') != worker.get('process')
            or execution.get('versions') != worker.get('versions')):
        raise api.RequiresReview('SDK execution source identity differs from this worker')
    for relative in ('native_request.json', 'worker_identity.json', 'runtime_dependencies/index.json'):
        if execution.get('evidence_files', {}).get(relative) != api.ref(native/relative)['sha256']:
            raise api.RequiresReview('SDK worker did not pin this root source evidence: '+relative)
    index = api.read(runtime/'index.json')
    if (index.get('versions') != worker.get('versions')
            or request.get('expected_versions') != worker.get('versions')):
        raise api.RequiresReview('SDK source index mixes another request/worker version set')
    return runtime, request, worker, index

def sdk_group(index, worker, group, api):
    from fede.eal.scenes.contracts import canonical_hash
    body = index.get('groups', {}).get(group)
    if (not isinstance(body, dict) or canonical_hash(body) != index['versions'].get(group)
            or body != worker.get('groups', {}).get(group)):
        raise api.RequiresReview('SDK dependency group is not this pinned worker group: '+group)
    return body

def sdk_blob(runtime, index, worker, name, group, expected, api):
    logical = 'workspace/'+name
    member = sdk_group(index, worker, group, api).get('files', {}).get(logical)
    row = index.get('files', {}).get(logical, {})
    if member != expected or row.get('sha256') != expected:
        raise api.RequiresReview('SDK dependency entry differs or is missing: '+name)
    relative = Path(row.get('archive_path', ''))
    blob = (runtime/relative).resolve()
    if (relative.is_absolute() or not blob.is_relative_to(runtime.resolve())
            or not blob.is_file() or api.ref(blob)['sha256'] != expected):
        raise api.RequiresReview('SDK dependency blob changed or escaped archive: '+name)
    return api.ref(blob)

def sdk_runtime_dependency_binding(native, episode, workspace, api, snapshot=None):
    """The actual native writer may be SDK-pinned without an Agent source key."""
    if episode['robot'] != 'g1_dex3':
        return {'binding_kind':'sdk_runtime_dependency', 'sources':{}, 'applicable':False}
    runtime, request, worker, index = sdk_source_index(native, api)
    if request.get('task') != episode['task']:
        raise api.RequiresReview('SDK dependency request belongs to another task')
    result = {}
    for name in G1_RUNTIME_SOURCES:
        current = api.ref(Path(workspace)/name)
        if (snapshot is not None and name in snapshot.get('files',{})
                and snapshot['files'][name].get('sha256') != current['sha256']):
            raise api.RequiresReview('existing Agent source conflicts with SDK/current runtime dependency: '+name)
        copied = sdk_blob(runtime, index, worker, name, 'controller', current['sha256'], api)
        result[name] = {'current_ref':current, 'SDK_blob_ref':copied,
                        'present_in_Agent_snapshot':bool(snapshot and name in snapshot.get('files',{}))}
    return {'binding_kind':'sdk_runtime_dependency', 'applicable':True, 'sources':result,
            'actual_SDK_index_ref':api.ref(runtime/'index.json'),
            'actual_SDK_worker_identity_ref':api.ref(Path(native)/'worker_identity.json'),
            'request_expected_versions':request['expected_versions'],
            'Agent_presence_not_fabricated_or_required_for_this_binding_kind':True,
            'source_only_no_native_success_inferred':True}

def frozen_tote_skill_binding(native, snapshot, snapshot_path, episode, workspace, api, *, trial_report=None):
    if episode['task'] != 'tote_exchange':
        return {'binding_kind':'frozen_skill_input', 'applicable':False}
    expected = api.ref(Path(workspace)/TOTE_GUIDE)
    item = snapshot.get('files', {}).get(TOTE_GUIDE, {})
    agent = (Path(snapshot_path).parent/item.get('blob','')).resolve()
    if (item.get('sha256') != expected['sha256']
            or not agent.is_relative_to(Path(snapshot_path).parent.resolve())
            or not agent.is_file() or api.ref(agent)['sha256'] != expected['sha256']):
        raise api.RequiresReview('frozen Tote guide lacks matching real Agent bytes')
    report = trial_report if trial_report is not None else api.read(Path(native)/'agent_trial/report.json')
    from fede.eal.schema import sha256
    seed = report.get('official_skill_seed')
    if not isinstance(seed,dict) or report.get('official_skill_seed_sha256') != sha256(seed):
        raise api.RequiresReview('actual driver omitted the frozen full Skill seed')
    entries = [row for row in seed.get('skills',[]) if row.get('skill_id')=='fede.native.loaded_tote_tools']
    if len(entries) != 1:
        raise api.RequiresReview('actual full Skill guide absent or ambiguous')
    entry = entries[0]
    if (entry.get('frozen_content') != agent.read_text(encoding='utf-8')
            or entry.get('source_sha256') != expected['sha256']
            or entry.get('skill_hash') != expected['sha256'] or entry.get('version') != 1):
        raise api.RequiresReview('actual Skill full content/hash/version differs from frozen Agent guide')
    resources = api.read(Path(native).parent/'candidate_resources.json')
    configuration = resources.get('configurations',{}).get(episode['task']+'/'+episode['robot'],{})
    configured = configuration.get('official_skill_seed')
    if configured is not None and configured != seed:
        raise api.RequiresReview('actual driver Skill seed differs from frozen resources')
    return {'binding_kind':'frozen_skill_input', 'applicable':True,
            'current_guide_ref':expected, 'Agent_guide_blob_ref':api.ref(agent),
            'actual_driver_report_ref':api.ref(Path(native)/'agent_trial/report.json'),
            'official_skill_seed_sha256':sha256(seed),
            'resource_seed_present':configured is not None,
            'SDK_Python_module_presence_not_claimed':True}


# The pump is an actual command/call-stack executor for both body-specific
# native APIs. It is not merely a definitions-only import.
SCOPED_ACTION_SOURCES = {
    case:tuple(dict.fromkeys((*names, 'src/fede/eal/native_program_pump.py',
                             'src/fede/eal/execution_engine.py')))
    for case,names in SCOPED_ACTION_SOURCES.items()
}
LEGACY_TIAGO_FACTORY_SOURCES = (
    'src/fede/eal/tiago_scan_plan.py', 'src/fede/eal/tiago_scan_posture.py',
    'src/fede/eal/tiago_scan_route.py', 'src/fede/eal/tiago_camera.py',
    'src/fede/eal/tiago_lift_program.py', 'src/fede/eal/tiago_placement.py',
    'src/fede/eal/tiago_full_shelf_policy.py',
)
HELPER_SOURCE = 'src/fede/eal/native_source_acceptance.py'
SUPPORTED_PROTOCOLS = frozenset({'legacy','native_rest_preparation_v1','loaded_tote_tools_v1','loaded_tote_tools_clearance_v2'})


def additional_action_sources(case, *, protocol='legacy'):
    if case not in SCOPED_ACTION_SOURCES or protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError('unknown case or native controller protocol')
    if protocol == 'loaded_tote_tools_clearance_v2' and case != 'tote_exchange/g1_dex3':
        raise ValueError('clearance rest v2 requires the G1 Tote case')
    result = set(SCOPED_ACTION_SOURCES[case])
    # Missing authoritative mode evidence is deliberately the complete factory
    # scope. Definitions-only scans are excluded only for accepted loaded mode.
    if case == 'tote_exchange/pal_tiago_dual' and protocol != 'loaded_tote_tools_v1':
        result.update(LEGACY_TIAGO_FACTORY_SOURCES)
    return frozenset(result)


def native_action_sources_for_case(case, common_native, *, protocol='legacy'):
    return frozenset(common_native) | additional_action_sources(case,protocol=protocol)


def required_sources_for_case(case, common_required, *, protocol='legacy'):
    result = frozenset(common_required) | additional_action_sources(case,protocol=protocol) | {HELPER_SOURCE}
    if case.startswith('tote_exchange/'):
        result |= {TOTE_GUIDE}
    return result


def all_additional_action_sources():
    return frozenset().union(*(additional_action_sources(case) for case in SCOPED_ACTION_SOURCES))


def protocol_from_sealed_driver_report(trial, *, physical_episode_id):
    """Only host-generated accepted kwargs narrow scope; memory never does."""
    from .execution_engine import PrimitiveTrace
    engine = trial.get('execution_engine')
    if not isinstance(engine,dict) or not isinstance(engine.get('traces'),list):
        return {'protocol':'legacy','scope_basis':'no_sealed_host_trace_conservative_full','accepted_traces':[]}
    accepted=[]
    for row in engine['traces']:
        if not isinstance(row,dict) or row.get('primitive') != 'cap.api.controller_step':
            continue
        trace=PrimitiveTrace.from_dict(row)
        if (type(trace.call_index) is not int or trace.call_index < 0
                or trace.trace_id != f'tote_exchange-{physical_episode_id}-{trace.call_index:06d}'):
            raise ValueError('accepted mode trace belongs to another physical root')
        if trace.status != 'ok' or trace.error is not None or trace.error_type is not None:
            continue
        inputs=trace.inputs
        kwargs=inputs.get('kwargs',{}) if isinstance(inputs,dict) else {}
        mode=kwargs.get('protocol','legacy') if isinstance(kwargs,dict) else 'legacy'
        if not isinstance(mode,str) or mode not in SUPPORTED_PROTOCOLS:
            raise ValueError('host accepted an unsupported native controller protocol')
        accepted.append({'trace_id':trace.trace_id,'trace_sha256':row['trace_sha256'],'protocol':mode})
    if not accepted:
        return {'protocol':'legacy','scope_basis':'no_accepted_host_mode_trace_conservative_full','accepted_traces':[]}
    if len({item['protocol'] for item in accepted}) != 1:
        raise ValueError('accepted native mode changed within one locked physical root')
    full_count=engine.get('full_trace_count',len(engine['traces']))
    if type(full_count) is not int or full_count < len(engine['traces']):
        raise ValueError('sealed primitive trace window count is invalid')
    return {'protocol':accepted[0]['protocol'],
            'scope_basis':'accepted_host_kwargs_in_RootSeal_bound_driver_report_and_current_locked_controller_source',
            'accepted_traces':accepted,'reported_full_trace_count':engine.get('full_trace_count'),
            'sealed_report_trace_count':len(engine['traces']),
            'report_window_can_be_truncated':full_count>len(engine['traces']),
            'first_accepted_in_this_sealed_window':accepted[0]['trace_id'],
            'unanchored_external_trace_files_or_final_memory_used':False}


def _reference(path):
    path=Path(path).resolve()
    return {'path':str(path),'sha256':'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()}


def _read_object(path):
    value=json.loads(Path(path).read_text())
    if not isinstance(value,dict) or value.get('synthetic') is True or value.get('cpu_fixture_only') is True:
        raise ValueError('source acceptance requires a real JSON object')
    return value


def verify_case_sources(reader, case, row, bundle, accepted_sources, common_native, *, workspace):
    """Real receipt -> actual Agent -> scoped current source/SDK/Skill checks.

    The caller has already verified the nonvacuous, complete root/program. This
    function never creates a seal, action or outcome, and never trusts memory.
    """
    from .comparison_campaign import _verify_native_receipt
    from ..rsi.round_archive import verify_agent
    snapshot_path=reader.path(row['agent_snapshot_ref'])
    revision=bundle['intent']['execution_binding']['agent_bundle_hash']
    snapshot=verify_agent(snapshot_path.parent.parent.parent,revision)
    if snapshot != reader.read(row['agent_snapshot_ref']):
        raise ValueError('actual Agent verification differs from the selected snapshot')
    native=reader.path(bundle['root']['native_result_ref']).parent
    comparison=bundle['comparison']
    record=reader.path({'path':comparison['native_execution_result_ref'],
                        'sha256':comparison['native_execution_result_sha256']})
    request=_verify_native_receipt(native,bundle['native'],record)
    mode=(protocol_from_sealed_driver_report(bundle['trial'],physical_episode_id=bundle['root']['physical_episode_id'])
          if case.startswith('tote_exchange/') else {'protocol':'legacy','scope_basis':'sorting_no_Tote_mode'})
    names=native_action_sources_for_case(case,common_native,protocol=mode['protocol'])
    episode=bundle['intent']['episode']
    api=SimpleNamespace(read=_read_object,ref=_reference,RequiresReview=ValueError)
    runtime,_,worker,index=sdk_source_index(native,api)
    observed_worker=_read_object(native/'source_manifest.json')
    worker_source_contract(observed_worker,snapshot,names,api)
    source_rows={}
    for name in names:
        expected=accepted_sources.get(name)
        current=_reference(Path(workspace)/name)
        item=snapshot.get('files',{}).get(name,{})
        blob=(snapshot_path.parent/item.get('blob','')).resolve()
        if (not expected or current['sha256'] != expected or item.get('sha256') != expected
                or not blob.is_relative_to(snapshot_path.parent.resolve())
                or not blob.is_file() or _reference(blob)['sha256'] != expected):
            raise ValueError('actual case source/Agent/current bytes differ: '+name)
        # Common native sources are also checked against the certified worker
        # source map above. Extra authority modules receive the SDK group audit.
        if name in additional_action_sources(case,protocol=mode['protocol']):
            group='settings' if name in SETTINGS_SOURCES else 'eal_source_closure'
            sdk=sdk_blob(runtime,index,worker,name,group,expected,api)
        else:
            sdk=None
        source_rows[name]={'current_ref':current,'Agent_blob_ref':_reference(blob),'SDK_blob_ref':sdk}
    skill=frozen_tote_skill_binding(native,snapshot,snapshot_path,episode,workspace,api,trial_report=bundle['trial'])
    runtime_pins=sdk_runtime_dependency_binding(native,episode,workspace,api,snapshot)
    return {'case':case,'protocol_evidence':mode,'native_action_sources':source_rows,
            'SDK_runtime_dependencies':runtime_pins,'frozen_skill_input':skill,
            'actual_Agent_snapshot_ref':_reference(snapshot_path),
            'verified_native_record_ref':_reference(record),'actual_native_request_ref':_reference(native/'native_request.json'),
            'sealed_driver_report_ref':bundle['root']['driver_report_ref'],
            'actual_native_receipt_verified':True,'new_native_actions':0,
            '_verified_native_request':request}
