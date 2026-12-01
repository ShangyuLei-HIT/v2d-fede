"""Source/evidence binding for the user-directed implementation-before-2+72 gate.

This consumes the completed acceptance report. It never manufactures missing
physical evidence from CPU tests or from a provider's HTTP status.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

REQUIRED_CHECKS = frozenset({
    'single_joint_and_pose', 'obstacle_detour', 'unreachable_no_action',
    'dual_arm_cross_collision', 'stale_context_no_action', 'carried_geometry',
    'contact_close_semantics', 'frozen_full_skill_read', 'skill_version_lifecycle',
    'repaired_program_fresh_root', 'native_workflow_release_and_retrieve', 'timing',
    'native_dual_view_media',
})
CASES = frozenset(task+'/'+robot for task in ('logistics_sorting','tote_exchange')
                  for robot in ('g1_dex3','pal_tiago_dual'))
REQUIRED_SOURCES = frozenset({
    'src/fede/eal/logistics_planning_models.py','src/fede/eal/logistics_planning_service.py',
    'src/fede/eal/logistics_planning_scene.py','src/fede/eal/logistics_planning_costs.py',
    'src/fede/eal/logistics_motion.py','src/fede/eal/logistics_navigation.py',
    'src/fede/eal/g1_navigation.py',
    'src/fede/eal/logistics_skills.py','src/fede/eal/skill_seed.py',
    'src/fede/eal/offline_cap.py','src/fede/eal/tote_native_api.py',
    'src/fede/eal/research_native_cap.py',
    'src/fede/eal/tiago_kinematics.py',
    'src/fede/eal/g1_kinematics.py','src/fede/eal/logistics_providers.py',
    'src/fede/eal/tiago_exchange_policy.py',
    'src/fede/eal/backends/isaac_sorting.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/scripted.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/skills/pick.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/motion/arm.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/helpers/grasp.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/helpers/geometry.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/helpers/kinematics.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/session/config.py',
    'assets/real2sim/logistics_sorting_benchmark/assets/robot/calibration.json',
    'assets/robots/pal_tiago_dual/grasp_calibration.json',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/backends/isaac.py',
    'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/backends/isaac_tiago_controller.py',
    'src/fede/eal/logistics_carry.py',
    'src/fede/eal/skill_maintenance.py','src/fede/eal/interactive_trial.py',
    'src/fede/eal/full_workflow.py','tools/fede/full_workflow_native_actor.py',
    'tools/fede/focused_full_workflow.py',
    'src/fede/eal/functional_alignment_acceptance.py',
    'tools/fede/preflight_functional_workflow.py',
    'src/fede/eal/scenes/native.py',
    'tools/run_eal_scene_native.py',
    'src/fede/eal/native_visual_capture.py',
    'src/fede/eal/native_frame_spool.py', 'src/fede/eal/recorder.py',
    'src/fede/eal/primitive_summary.py',
    'src/fede/eal/native_video_export.py',
    'src/fede/eal/backends/isaac_tote.py',
    'tools/export_eal_native_video_source.py',
    'tools/export_eal_native_videos.py',
    'tools/render_recorded_native_capture_v3.py',
    'src/fede/eal/native_media_acceptance.py',
    'src/fede/eal/native_timing_acceptance.py',
    'src/fede/eal/timing.py', 'tools/fede/report_workflow_timing.py',
})
# Evidence gathered before gate/report improvements remains reusable when its
# actual action, observation and planning implementation is unchanged.
NATIVE_ACTION_SOURCES = REQUIRED_SOURCES - {
    'src/fede/eal/functional_alignment_acceptance.py',
    'src/fede/eal/full_workflow.py', 'src/fede/eal/skill_maintenance.py',
    'tools/fede/focused_full_workflow.py', 'tools/fede/full_workflow_native_actor.py',
    'tools/fede/preflight_functional_workflow.py',
    'src/fede/eal/native_video_export.py', 'tools/export_eal_native_video_source.py',
    'tools/export_eal_native_videos.py', 'tools/render_recorded_native_capture_v3.py',
    'src/fede/eal/native_media_acceptance.py',
    'src/fede/eal/native_timing_acceptance.py',
    'src/fede/eal/timing.py', 'tools/fede/report_workflow_timing.py',
}


def file_hash(path):
    return 'sha256:'+hashlib.sha256(Path(path).read_bytes()).hexdigest()


from . import native_source_acceptance as _source_acceptance
COMMON_REQUIRED_SOURCES = REQUIRED_SOURCES
COMMON_NATIVE_ACTION_SOURCES = NATIVE_ACTION_SOURCES
REQUIRED_SOURCES = REQUIRED_SOURCES | _source_acceptance.all_additional_action_sources() | {
    _source_acceptance.HELPER_SOURCE, _source_acceptance.TOTE_GUIDE}
NATIVE_ACTION_SOURCES = NATIVE_ACTION_SOURCES | _source_acceptance.all_additional_action_sources()


def required_sources_for_case(name, *, protocol='legacy'):
    return _source_acceptance.required_sources_for_case(name, COMMON_REQUIRED_SOURCES, protocol=protocol)


def native_action_sources_for_case(name, *, protocol='legacy'):
    return _source_acceptance.native_action_sources_for_case(name, COMMON_NATIVE_ACTION_SOURCES, protocol=protocol)


class _Evidence:
    """Read the original sealed bytes, optionally from preserved copies.

    Relocations keep references inside old seals unchanged. A relocation must
    retain the original digest and cannot point back into disposable storage.
    """
    def __init__(self, workspace, relocations=None, *, preserved=True):
        self.workspace = Path(workspace).resolve()
        self.disposable = (self.workspace / 'runs/test').resolve()
        self.relocations = relocations or {}
        self.preserved = preserved

    def path(self, ref):
        if (not isinstance(ref, dict) or set(ref) != {'path', 'sha256'}
                or not isinstance(ref['path'], str) or not Path(ref['path']).is_absolute()):
            raise ValueError('acceptance requires an absolute hash-bound evidence reference')
        original = str(Path(ref['path']).resolve())
        selected = self.relocations.get(original, ref)
        if (not isinstance(selected, dict) or set(selected) != {'path', 'sha256'}
                or selected.get('sha256') != ref['sha256']):
            raise ValueError('preserved evidence must retain its original hash')
        path = Path(selected['path']).resolve()
        if self.preserved and path.is_relative_to(self.disposable):
            raise ValueError('selected acceptance evidence must be preserved outside disposable runs/test')
        if file_hash(path) != ref['sha256']:
            raise ValueError('acceptance evidence changed: ' + str(path))
        return path

    def read(self, ref):
        value = json.loads(self.path(ref).read_text())
        if not isinstance(value, dict) or value.get('synthetic') is True or value.get('cpu_fixture_only') is True:
            raise ValueError('acceptance requires a nonsynthetic JSON receipt')
        return value


def _zero_action_agent_rejection(reader, native_ref, native, comparison, *, identity):
    """Verify an accounted Agent failure, never a valid native trajectory.

    Only the verifier's unsuccessful seed path may call this. Reuse the SDK
    receipt audit and history loader against the preserved native directory;
    the original absolute ``bundle`` string may point into removed test data.
    """
    from .comparison_campaign import _verify_native_receipt, load_native_execution
    from .native_history_stream import is_history_rows
    from .schema import sha256
    rejection = comparison.get('generation_failure', {})
    if (comparison.get('schema') != 'fede.eal.comparison_target_result.v1'
            or comparison.get('status') != 'generation_failure'
            or comparison.get('valid_for_metrics') is not False
            or comparison.get('task_success') is not False
            or type(comparison.get('native_action_count')) is not int
            or comparison['native_action_count'] != 0
            or not _number(comparison.get('physics_seconds'), minimum=0., maximum=0.)
            or native.get('status') != 'invalid_vacuous'
            or native.get('offline_task_outcome', {}).get('status') != 'invalid_vacuous'
            or rejection.get('schema') != 'fede.eal.policy_rejection.v1'
            or rejection.get('attributable_to_agent') is not True
            or rejection.get('kind') not in {'invalid_policy_action', 'policy_program_error', 'policy_no_action', 'budget_exhausted'}
            or not rejection.get('reason') or type(rejection.get('next_action_index')) is not int
            or rejection['next_action_index'] != 0
            or type(rejection.get('physics_tick')) is not int or rejection['physics_tick'] < 0
            or native.get('generation_failure') != rejection
            or comparison.get('native_supervisor_result_sha256') != native_ref['sha256']):
        raise ValueError('zero-action verifier failure lacks a verified attributable Agent rejection')
    record = reader.path({'path':comparison.get('native_execution_result_ref'),
                          'sha256':comparison.get('native_execution_result_sha256')})
    output = reader.path(native_ref).parent
    if not record.is_relative_to(output):
        raise ValueError('zero-action native record leaves its preserved SDK output')
    request = _verify_native_receipt(output, native, record)
    if (request.get('mode') != 'attempt'
            or request.get('episode_context', {}).get('episode_id') != identity
            or request.get('execution_binding', {}).get('physical_episode_id') != identity
            or native.get('execution_binding') != request.get('execution_binding')):
        raise ValueError('zero-action rejection is not the dispatched independent verifier attempt')
    actual = load_native_execution(request['task'], record)
    observations, actions = actual.get('observations'), actual.get('actions')
    if (actual.get('status') != 'invalid_vacuous' or actual.get('task_success') is not False
            or actual.get('execution_role') == 'engineering_reference'
            or actual.get('native_execution', {}).get('executed') is not False
            or actual.get('generation_failure') != rejection
            or not is_history_rows(actions) or len(actions) != 0
            or not is_history_rows(observations) or len(observations) != 1
            or actual.get('truncated') or actual.get('uncertain_tail') or actual.get('native_command_tail')):
        raise ValueError('Agent rejection lacks its complete measured empty native boundary')
    world = observations[0].get('world_fact', {})
    physical = world.get('physics', {}) if request['task'] == 'logistics_sorting' else world
    enforcement = actual.get('native_budget_enforcement', {})
    reserved = enforcement.get('unsettled_provider_reservation') or {}
    counters = (enforcement.get('unsettled_physics_ticks'), enforcement.get('used', {}).get('physics_ticks'),
                enforcement.get('used', {}).get('native_commands'))
    if (physical.get('physics_valid') is not True
            or actual.get('state_digest') != sha256(world)
            or type(observations[0].get('physics_tick')) is not int
            or not _number(observations[0].get('sim_time'), minimum=0.)
            or rejection.get('physics_tick') != observations[0].get('physics_tick')
            or enforcement.get('schema') != 'fede.eal.native_budget_enforcement.v1'
            or enforcement.get('budget_hash') != request.get('budget_hash')
            or enforcement.get('limits') != request.get('effective_budget')
            or any(type(value) is not int or value != 0 for value in counters)
            or reserved.get('active') is not None or reserved.get('uncertain')
            or comparison.get('budget_usage') != enforcement):
        raise ValueError('Agent rejection has an invalid clock, observer, or unsettled native/provider boundary')


def _native_outcome(reader, native_ref, comparison_ref, *, identity, require_success=False,
                    allow_zero_action_rejection=False):
    from fede.rsi.round_archive import native_fields
    native, comparison = reader.read(native_ref), reader.read(comparison_ref)
    fields = native_fields(native)
    if (not identity or native.get('physical_episode_id') != identity
            or comparison.get('physical_episode_id') != identity
            or comparison.get('status') == 'infra_error'
            or comparison.get('provider_outcome_unknown') is True
            or fields['infrastructure_failure'] or fields['truncated']
            or type(fields['native_action_count']) is not int or fields['native_action_count'] < 0
            or comparison.get('task_success') is not fields['task_success']):
        raise ValueError('acceptance lacks a valid, closed native physical outcome')
    if (allow_zero_action_rejection and not require_success and fields['native_action_count'] == 0
            and fields['task_success'] is False):
        _zero_action_agent_rejection(reader, native_ref, native, comparison, identity=identity)
        return native, comparison
    if (comparison.get('valid_for_metrics') is not True or fields['native_terminal_confirmed'] is not True
            or fields['native_action_count'] <= 0 or (require_success and fields['task_success'] is not True)):
        raise ValueError('acceptance lacks a valid, closed native physical outcome')
    return native, comparison


def _native_root(reader, root_ref, *, require_success=False, require_program_complete=True,
                 allow_zero_action_rejection=False):
    root = reader.read(root_ref)
    if root.get('schema') != 'fede.eal.full_workflow_root_seal.v1':
        raise ValueError('acceptance requires the complete native root seal')
    intent = reader.read(root.get('intent'))
    identity = root.get('physical_episode_id')
    if intent.get('execution_binding', {}).get('physical_episode_id') != identity:
        raise ValueError('acceptance root identity differs from its dispatch intent')
    native, comparison = _native_outcome(reader, root.get('native_result_ref'),
        root.get('comparison_result_ref'), identity=identity, require_success=require_success,
        allow_zero_action_rejection=allow_zero_action_rejection)
    empty_rejection = comparison.get('status') == 'generation_failure'
    if empty_rejection and (root.get('purpose') != 'skill_verification'
                            or intent.get('purpose') != 'skill_verification'):
        raise ValueError('zero-action Agent rejection is allowed only as a verifier seed failure')
    if root.get('comparison_result') != comparison:
        raise ValueError('root seal differs from its comparison receipt')
    trial = reader.read(root.get('driver_report_ref'))
    if (trial.get('physical_episode_id') != identity
            or (require_program_complete and (trial.get('failure') or trial.get('stopped_reason') is not None))
            or not isinstance(trial.get('final_memory'), dict)):
        raise ValueError('acceptance driver did not finish its declared program')
    final = root.get('final_program')
    bundle = {'root':root, 'intent':intent, 'native':native, 'comparison':comparison, 'trial':trial,
              'evidence_kind':'verified_zero_action_agent_rejection' if empty_rejection else 'native_trajectory',
              'native_trajectory':not empty_rejection}
    if final is None and empty_rejection:
        # A rejected generation may never yield an executable source. Its
        # sealed intent/driver/SDK rejection remain failure provenance; do not
        # manufacture an executed program or a physical trajectory.
        return bundle
    if not isinstance(final, dict):
        raise ValueError('acceptance root lacks its actual executed TaskProgram')
    source = reader.path(final.get('source_ref')).read_text()
    if ('sha256:' + hashlib.sha256(source.encode()).hexdigest() != final.get('source_sha256')
            or source != final.get('source') or final.get('physical_episode_id') != identity
            or final.get('program_lineage_ref') != root.get('driver_report_ref')
            or final.get('memory_imported') is not False or final.get('physical_recovery_imported') is not False):
        raise ValueError('acceptance TaskProgram lost its executed source or physical lineage')
    return bundle


def verify_native_root(root_ref, workspace, *, require_success=False, preserved=True, evidence_relocations=None):
    """Shared receipt validation for diagnostic drivers and the formal gate."""
    return _native_root(_Evidence(workspace, evidence_relocations, preserved=preserved),
                        root_ref, require_success=require_success)


def _number(value, *, minimum=None, maximum=None):
    return (type(value) in (int, float) and math.isfinite(value)
            and (minimum is None or value >= minimum) and (maximum is None or value <= maximum))


def _case(reader, name, row, accepted_sources):
    bundle = _native_root(reader, row.get('root_seal_ref'))
    task, robot = name.split('/')
    episode = bundle['intent'].get('episode', {})
    if (episode.get('task') != task or episode.get('robot') != robot
            or episode.get('agent') != 'cap' or episode.get('agent_profile') != 'offline_data_engine'):
        raise ValueError('native case does not match its task, robot and offline information boundary')
    from fede.rsi.round_archive import digest
    snapshot = reader.read(row.get('agent_snapshot_ref'))
    identity = {key:snapshot.get(key) for key in (
        'schema', 'files', 'configuration', 'parent_agent_revision', 'provenance')}
    revision = digest(identity)
    if (snapshot.get('schema') != 'fede.agent_revision.v1'
            or snapshot.get('agent_bundle_hash') != revision
            or bundle['intent'].get('execution_binding', {}).get('agent_bundle_hash') != revision
            or bundle['trial'].get('agent_revision_id') != revision):
        raise ValueError('native case is not bound to its actual frozen Agent snapshot')
    bundle['source_binding_proof'] = _source_acceptance.verify_case_sources(
        reader, name, row, bundle, accepted_sources, COMMON_NATIVE_ACTION_SOURCES,
        workspace=reader.workspace)
    memory = bundle['trial']['final_memory']
    # Each short combination needs a real planned motion. The global checks
    # cover joint/pose/dual-arm variants and GPU negative cases; they need not
    # all be repeated in each expensive physical root.
    if not any(memory.get(kind+'_plan', {}).get('ok') is True
               and memory[kind+'_plan'].get('collision_aware') is True
               and memory.get(kind+'_execution', {}).get('ok') is True
               for kind in ('single', 'dual', 'pose')):
        raise ValueError('native case lacks a successful collision-aware plan and execution')
    if (memory.get('actual_held_plan', {}).get('ok') is not True
            or memory['actual_held_plan'].get('collision_aware') is not True):
        raise ValueError('native case lacks actual carried-geometry planning')
    attachments = memory['actual_held_plan'].get('attachments', [])
    if not attachments or any(not item.get('object_id') or not item.get('arms')
                              or not _number(item.get('sphere_count'), minimum=1) for item in attachments):
        raise ValueError('native carried planning omitted the actual nonzero cargo geometry')
    for key in ('actual_held_execution', 'navigation'):
        if memory.get(key, {}).get('ok') is not True:
            raise ValueError('native case lacks a successful actual tool result: ' + key)
    if not _number(memory.get('base_displacement_m'), minimum=.01):
        raise ValueError('native case lacks finite nonzero measured navigation')
    blocked = memory.get('blocked_navigation', {})
    if (blocked.get('ok') is not False or blocked.get('error', {}).get('type') != 'blocked_goal'
            or memory.get('blocked_navigation_no_action') is not True):
        raise ValueError('native case lacks blocked-navigation no-action evidence')
    if task == 'logistics_sorting':
        close, lift, placed = memory.get('contact_close', {}), memory.get('actual_object_lift_m'), memory.get('stable_place_observed')
    else:
        close, lift, placed = memory.get('combination_contact_close', {}), memory.get('combination_actual_lift_m'), memory.get('combination_stable_placement')
        goal = memory.get('combination_public_task', {}).get('goal', {})
        target = (goal.get('targets') or [goal])[0]
        tote_id, products = target.get('old_bin_id'), target.get('product_ids', [])
        tote = next((item for item in attachments if item.get('object_id') == tote_id), {})
        contained = {item['object_id'] for item in attachments if item.get('contained_by') == tote_id}
        if (not tote_id or set(tote.get('arms', [])) != {'left', 'right'}
                or not products or not set(products) <= contained):
            raise ValueError('native loaded-tote plan omitted bilateral carrying or expected contained goods')
    if close.get('ok') is not True or not _number(lift, minimum=.06) or placed is not True:
        raise ValueError('native case lacks contact, actual lift and stable release evidence')
    return bundle


def _workflow(reader, row, *, report=None):
    report = reader.read(row.get('workflow_report_ref')) if report is None else report
    if (report.get('schema') != 'fede.functional_alignment.native_workflow_acceptance.v1'
            or report.get('status') != 'passed' or report.get('memory_or_physical_prefix_imported') is not False):
        raise ValueError('acceptance requires the completed independent native workflow')
    evaluation = _native_root(reader, report.get('repaired_fresh_root_seal'), require_success=True)
    retrieval = _native_root(reader, report.get('next_native_read_root_seal'))
    if evaluation['root']['physical_episode_id'] == retrieval['root']['physical_episode_id']:
        raise ValueError('new frozen context reused the evaluation physical root')
    seal = reader.read(report.get('development_round_seal'))
    primary = reader.read(seal.get('primary_seal'))
    if (seal.get('split') != 'dev' or seal.get('all_primary_evaluations_closed') is not True
            or primary.get('split') != 'dev' or primary.get('all_primary_evaluations_closed') is not True):
        raise ValueError('workflow skill release lacks a sealed development parent')
    if not any(item.get('native_result_ref') == evaluation['root']['native_result_ref']
               and item.get('task_success') is True and item.get('valid_for_metrics') is True
               for item in primary.get('results', [])):
        raise ValueError('repaired evaluation is absent from the closed development seal')
    identity = report.get('released_skill_identity', {})
    verification_reports = report.get('verification_reports', [])
    if not verification_reports:
        raise ValueError('workflow lacks the independent verifier reports')
    roots = {evaluation['root']['physical_episode_id'], retrieval['root']['physical_episode_id']}
    matching = False
    for ref in verification_reports:
        verifier = reader.read(ref)
        if (verifier.get('schema') != 'fede.eal.independent_skill_verification.v1'
                or verifier.get('verification_seeds') != [51, 52, 53, 54, 55]
                or verifier.get('independent_validation') is not True
                or verifier.get('native_execution_verified') is not True
                or verifier.get('passed') is not True or verifier.get('proposer_program_provided') is not False):
            raise ValueError('workflow verifier did not independently reconstruct the five frozen seeds')
        outcomes = verifier.get('outcomes', [])
        attempts = verifier.get('attempts_used')
        if type(attempts) is not int or attempts not in (1, 2) or len(outcomes) != attempts * 5:
            raise ValueError('workflow verifier has incomplete seed outcomes')
        passes = 0
        attempt_source = None
        for index, outcome in enumerate(outcomes):
            declared = reader.read(outcome.get('comparison_result_ref'))
            checked = _native_root(reader, outcome.get('root_seal_ref'),
                                   require_program_complete=declared.get('task_success') is True,
                                   allow_zero_action_rejection=True)
            native, comparison = checked['native'], checked['comparison']
            physical_id = outcome['physical_episode_id']
            if physical_id in roots or checked['root']['physical_episode_id'] != physical_id:
                raise ValueError('workflow verification reused a physical root')
            roots.add(physical_id)
            if (checked['intent'].get('episode', {}).get('execution_seed') != [51,52,53,54,55][index % 5]
                    or checked['root']['native_result_ref'] != outcome['native_result_ref']
                    or checked['root']['comparison_result_ref'] != outcome['comparison_result_ref']):
                raise ValueError('workflow verifier seed differs from its native dispatch')
            # Recompute from sealed dispatch/actual source, rather than trusting
            # a verifier's numerical pass count or a fresh-root reuse flag.
            # A trial-local patch is still another program and cannot silently
            # turn five seed runs into five independent rediscovery attempts.
            source = checked['intent'].get('task_program', {}).get('source')
            if not isinstance(source, str) or not source:
                raise ValueError('workflow verifier lacks its reconstructed input source')
            if index % 5 == 0:
                attempt_source = source
            if source != attempt_source:
                raise ValueError('workflow verifier changed its program between seeds')
            final = checked['root'].get('final_program')
            if ((final is not None and final.get('source') != source)
                    or checked['trial'].get('repair_count', 0) != 0
                    or checked['trial'].get('preaction_repairs', 0) != 0
                    or checked['trial'].get('repairs', 0) != 0
                    or checked['trial'].get('pre_action_repairs', 0) != 0):
                raise ValueError('workflow verifier performed a seed-local program repair')
            if index >= len(outcomes) - 5:
                passes += comparison.get('task_success') is True
        if passes < 4 or verifier.get('passes') != passes:
            raise ValueError('workflow verifier did not achieve the frozen 4/5 criterion')
        if all(verifier.get(key) == identity.get(key) for key in ('skill_id', 'version', 'skill_hash')):
            matching = True
    if not matching or not any(all(item.get(key) == identity.get(key) for key in identity)
            and item.get('status') == 'released' for item in report.get('admissions', [])):
        raise ValueError('retrieved skill differs from the independently released version')
    manifest = reader.read(report.get('next_frozen_round_manifest'))
    skills = manifest.get('frozen_libraries', {}).get('cap', [])
    skill = next((item for item in skills if all(item.get(key) == identity.get(key)
                  for key in ('skill_id','version','skill_hash'))), None)
    content = retrieval['trial']['final_memory'].get('skill', {})
    if (skill is None or retrieval['trial'].get('provider_requests') != 0
            or content.get('ok') is not True or content.get('start') != 1
            or any(content.get(key) != identity.get(key) for key in ('skill_id', 'version', 'skill_hash'))
            or content.get('content') != json.dumps(skill['definition'], ensure_ascii=False, sort_keys=True, indent=2)):
        raise ValueError('new frozen native context did not read the complete released skill')
    selected = reader.read(report.get('selected_task_program_ref'))
    if ('.repair.' not in selected.get('candidate_id', '')
            or selected.get('imports_memory') is not False or selected.get('imports_physical_prefix') is not False
            or selected.get('imports_simulator_state') is not False
            or selected.get('discovery_native_result_ref') != evaluation['root']['native_result_ref']):
        raise ValueError('workflow lacks the derived repaired TaskProgram lineage')
    program = json.loads(selected.get('program', '{}'))
    if (program.get('source') != evaluation['intent'].get('task_program', {}).get('source')
            or program.get('source') != evaluation['root']['final_program'].get('source')):
        raise ValueError('fresh evaluation did not start with the actual repaired source')
    evolution = reader.read(report.get('evolution_result_ref'))
    initial = evolution.get('history', [{}])[0].get('result', {})
    failures = initial.get('observed_program_failures', [])
    if not failures:
        raise ValueError('workflow lacks the observed initial program error')
    discovery_roots = {}
    for outcome in initial.get('seed_results', []):
        discovery = _native_root(reader, outcome.get('root_seal_ref'), require_program_complete=False)
        physical_id = discovery['root']['physical_episode_id']
        if physical_id in roots or discovery['root']['native_result_ref'] != outcome.get('native_result_ref'):
            raise ValueError('initial error evidence reused a workflow physical root')
        roots.add(physical_id)
        discovery_roots[physical_id] = discovery
    if not discovery_roots:
        raise ValueError('initial program error lacks its independent discovery root')
    for event in failures:
        original = reader.read(event.get('event_ref'))
        discovery = discovery_roots.get(original.get('physical_episode_id'))
        if (original.get('kind') != 'program_error' or not original.get('error_type') or discovery is None
                or event not in discovery['root'].get('diagnostics', {}).get('program_failure_evidence', [])):
            raise ValueError('workflow initial error lacks its recorded execution event')


def verify_workflow_report(report, workspace, *, preserved=True, evidence_relocations=None):
    """Validate a constructed workflow report before publishing its pass status."""
    _workflow(_Evidence(workspace, evidence_relocations, preserved=preserved), {}, report=report)
    return report


def verify_media_report(report, workspace, *, preserved=True, evidence_relocations=None,
                        accepted_sources=None):
    """Verify real completed movies, including valid failed native sources."""
    from .native_media_acceptance import verify_native_media
    reader = _Evidence(workspace, evidence_relocations, preserved=preserved)
    source = _native_root(reader, report.get('source_root_seal_ref'), require_program_complete=False)
    sources = accepted_sources or {name:file_hash(Path(workspace)/name) for name in REQUIRED_SOURCES}
    try:
        return verify_native_media(reader, report, source, sources)
    except (KeyError, TypeError, IndexError, StopIteration) as error:
        raise ValueError('native media acceptance: required evidence is incomplete or malformed') from error


def _pytest_contracts(reader, row, *, test_file, test_names, modules, accepted_sources):
    """CPU contracts supplement physical evidence; skipped cases cannot pass."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(reader.path(row.get('junit_ref')))
    cases = list(tree.iter('testcase'))
    for name in test_names:
        selected = [item for item in cases if item.get('name', '').split('[')[0] == name]
        if not selected or any(any(child.tag in {'failure', 'error', 'skipped'} for child in item) for item in selected):
            raise ValueError('required CPU contract did not run and pass: ' + name)
    binding = reader.read(row.get('source_binding_ref'))
    hashes = binding.get('source_hashes', {})
    for module in modules:
        if hashes.get(module) != accepted_sources.get(module):
            raise ValueError('CPU contract was tested against different implementation bytes: ' + module)
    source_ref = row.get('test_source_refs', {}).get(test_file)
    if source_ref is None or hashes.get(test_file) != file_hash(reader.path(source_ref)):
        raise ValueError('CPU contract lacks its tested source binding')
    return cases


def _timing_bundles(reader, checks, bundles):
    result = list(bundles.values())
    workflow_ref = checks['native_workflow_release_and_retrieve']['workflow_report_ref']
    workflow = reader.read(workflow_ref)
    refs = [workflow['repaired_fresh_root_seal'], workflow['next_native_read_root_seal']]
    evolution = reader.read(workflow['evolution_result_ref'])
    refs += [row['root_seal_ref'] for row in evolution['history'][0]['result'].get('seed_results', [])]
    for verifier_ref in workflow['verification_reports']:
        refs += [row['root_seal_ref'] for row in reader.read(verifier_ref)['outcomes']]
    for ref in refs:
        result.append(_native_root(reader,ref,require_program_complete=False,allow_zero_action_rejection=True))
    outer = {reader.path(bundle['root']['intent']).parent.parent/'timing' for bundle in result}
    outer.add(reader.path(workflow_ref).parent/'timing')
    return result, outer


def _global_checks(reader, checks, bundles, accepted_sources):
    robots = ('g1_dex3', 'pal_tiago_dual')
    memories = {robot:[bundle['trial']['final_memory'] for name,bundle in bundles.items()
                       if name.endswith('/'+robot)] for robot in robots}
    for robot in robots:
        if not any(m.get('single_plan', {}).get('ok') is True
                   and m['single_plan'].get('collision_aware') is True
                   and m.get('single_execution', {}).get('ok') is True
                   and _number(m.get('single_measured_displacement_rad'), minimum=.005)
                   and _number(m.get('single_readback_error_rad'), minimum=0., maximum=.01)
                   and m.get('pose_plan', {}).get('ok') is True
                   and m['pose_plan'].get('collision_aware') is True
                   and m.get('pose_execution', {}).get('ok') is True
                   and _number(m.get('pose_readback_position_error_m'), minimum=0., maximum=.02)
                   and _number(m.get('pose_readback_rotation_error_rad'), minimum=0., maximum=.05)
                   for m in memories[robot]):
            raise ValueError('single joint/pose native readbacks are incomplete for ' + robot)
        if not any(m.get('unreachable_no_native_action') is True
                   and m.get('unreachable_plan', {}).get('ok') is False
                   and m['unreachable_plan'].get('error', {}).get('type') in {'no_solution', 'goal_collision'}
                   for m in memories[robot]):
            raise ValueError('unreachable rejection lacks no-action evidence for ' + robot)
        if not any(m.get('stale_no_native_action') is True
                   and m.get('stale_execution', {}).get('ok') is False for m in memories[robot]):
            raise ValueError('stale-context rejection lacks no-action evidence for ' + robot)
        from fede.eal.skill_seed import read_frozen_skill
        valid_read = False
        for name,bundle in bundles.items():
            if not name.endswith('/'+robot):
                continue
            observed = bundle['trial']['final_memory'].get('skill_read', {})
            if observed.get('ok') is not True or not _number(observed.get('start'), minimum=2):
                continue
            expected = read_frozen_skill(bundle['trial'].get('official_skill_seed', {}),
                observed.get('skill_id'), version=observed.get('version'), skill_hash=observed.get('skill_hash'),
                start=observed.get('start'), end=observed.get('end'))
            valid_read |= observed == expected and bool(expected['content'])
        if not valid_read:
            raise ValueError('frozen middle skill section was not actually read for ' + robot)
    reports = checks['obstacle_detour'].get('robot_reports', {})
    if set(reports) != set(robots):
        raise ValueError('obstacle detour requires both robot models')
    for robot, ref in reports.items():
        report = reader.read(ref)
        if report.get('native_actions') != 0 or not any(
                item.get('ok') is True and _number(item.get('waypoints'), minimum=2)
                and _number(item.get('linear_min_clearance_m'), maximum=-1e-6)
                and _number(item.get('returned_min_clearance_m'), minimum=0.)
                and _number(item.get('path_perpendicular_deviation_rad'), minimum=.001)
                for item in report.get('cases', [])):
            raise ValueError('no verified whole-path obstacle detour for ' + robot)
    crossing = reader.read(checks['dual_arm_cross_collision'].get('planner_report_ref'))
    if crossing.get('native_actions') != 0:
        raise ValueError('cross-collision rejection must not execute native actions')
    for robot in robots:
        for kind in ('crossed', 'coincident'):
            item = next((item for item in crossing.get('cases', [])
                         if item.get('robot') == robot and item.get('case') == kind), {})
            if (item.get('ok') is not False or item.get('error', {}).get('type') != 'goal_collision'
                    or item.get('feasibility') != [True, False]
                    or not _number(item.get('constraints_goal', {}).get('constraint:self_collision', {}).get('maximum'), minimum=1e-6)):
                raise ValueError('dual-arm collision was not rejected for ' + robot+'/'+kind)
    carry = reader.read(checks['carried_geometry'].get('planner_report_ref'))
    if carry.get('native_actions') != 0 or carry.get('native_grasp_verified') is not False:
        raise ValueError('carried-model control must preserve its nonphysical provenance')
    for robot in robots:
        control = {item['case']:item for item in carry.get('cases', []) if item.get('robot') == robot}
        if (control.get('cargo_free', {}).get('ok') is not True
                or control.get('bare_with_obstacle', {}).get('ok') is not True
                or control.get('cargo_with_obstacle', {}).get('ok') is not False
                or control['cargo_with_obstacle'].get('error', {}).get('type') != 'start_collision'):
            raise ValueError('carried geometry lacks the free/bare/obstacle control for ' + robot)
    contact_cases = _pytest_contracts(reader, checks['contact_close_semantics'],
        test_file='tests/eal/test_logistics_skills.py',
        test_names={'test_gripper_normalization_and_no_grasp_success_claim',
                    'test_gripper_completion_uses_source_normalized_stroke_and_reports_precision',
                    'test_gripper_stall_requires_valid_stable_object_contact'},
        modules={'src/fede/eal/logistics_skills.py'}, accepted_sources=accepted_sources)
    stall_cases = [case.get('name', '') for case in contact_cases
                   if case.get('name', '').startswith('test_gripper_stall_requires_valid_stable_object_contact[')]
    if not all(any('['+mode+'-' in name for name in stall_cases)
               for mode in ('object', 'environment', 'invalid', 'no_contact')):
        raise ValueError('contact closure omitted a required failure/target branch')
    _pytest_contracts(reader, checks['skill_version_lifecycle'],
        test_file='tests/eal/test_alignment_skill_maintenance.py',
        test_names={'test_maintenance_preserves_frozen_snapshot_and_retires_wrong_version',
                    'test_useful_evidence_does_not_clone_skill_and_formal_evidence_is_refused',
                    'test_existing_skill_revision_has_parent_and_only_verified_revisions_release'},
        modules={'src/fede/eal/skill_maintenance.py','src/fede/eal/full_workflow.py'}, accepted_sources=accepted_sources)
    timing = reader.read(checks['timing'].get('timing_report_ref'))
    refs = checks['timing'].get('timing_event_refs', [])
    if not refs or {str(Path(ref['path']).resolve()) for ref in refs} != {str(Path(path).resolve()) for path in timing.get('files', [])}:
        raise ValueError('timing report lacks its exact recorded event sources')
    from tools.fede.report_workflow_timing import summarize_timing
    recomputed = summarize_timing([reader.path(ref) for ref in refs])
    if (timing.get('schema') != 'fede.workflow_timing_report.v1'
            or timing.get('coverage_status') != 'complete_for_observed_recorders'
            or timing.get('event_count', 0) <= 0 or timing.get('incomplete_span_count') != 0
            or any(timing.get(key) != recomputed.get(key) for key in
                   ('event_count', 'accounting', 'coverage_status', 'throughput'))):
        raise ValueError('timing result is incomplete or differs from its recorded intervals')
    from .native_timing_acceptance import verify_timing_coverage
    timed_bundles, outer = _timing_bundles(reader, checks, bundles)
    verify_timing_coverage(reader,refs,timed_bundles,outer_directories=outer)


def verify(reference, workspace):
    workspace = Path(workspace).resolve()
    if not isinstance(reference,dict) or set(reference) != {'path','sha256'}:
        raise ValueError('2+72 requires the completed, hash-bound functional acceptance report')
    report = _Evidence(workspace).read(reference)
    if (report.get('schema') != 'fede.eal.functional_alignment_acceptance.v1'
            or report.get('status') != 'passed' or report.get('remaining_required_work') != []):
        raise ValueError('functional implementation/acceptance is incomplete; 2+72 stays stopped')
    sources = report.get('implementation_sources',{})
    if not REQUIRED_SOURCES <= set(sources):
        raise ValueError('functional acceptance lacks implementation source bindings')
    for name, expected in sources.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or file_hash(workspace / relative) != expected:
            raise ValueError('implementation differs from accepted source: '+name)
    checks = report.get('checks',{})
    if not REQUIRED_CHECKS <= set(checks):
        raise ValueError('functional acceptance lacks a required check')
    cases = report.get('native_cases',{})
    if set(cases) != CASES:
        raise ValueError('functional acceptance requires all four native task/robot cases')
    reader = _Evidence(workspace, report.get('evidence_relocations'))
    for name,row in list(checks.items()) + list(cases.items()):
        if row.get('status') != 'passed' or not row.get('evidence_refs'):
            raise ValueError('required acceptance check has not passed: '+name)
        for ref in row['evidence_refs']:
            reader.path(ref)
    bundles = {name:_case(reader, name, row, sources) for name, row in cases.items()}
    physical_roots = [bundle['root']['physical_episode_id'] for bundle in bundles.values()]
    if len(set(physical_roots)) != len(CASES):
        raise ValueError('four native cases must have distinct physical roots')
    _workflow(reader, checks['native_workflow_release_and_retrieve'])
    media = reader.read(checks['native_dual_view_media'].get('media_report_ref'))
    verify_media_report(media, workspace, evidence_relocations=report.get('evidence_relocations'),
                        accepted_sources=sources)
    _global_checks(reader, checks, bundles, sources)
    return report
