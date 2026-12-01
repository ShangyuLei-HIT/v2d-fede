"""CPU integration checks; fake receipts never count as physical evidence."""
import base64
import copy
import io
import json
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fede.eal.aspire_trial import build_boundary_pin
from fede.eal.comparison import budget_for
from fede.eal.comparison_campaign import integration_revision, load_attached_policy
from fede.eal.native_budget import NativeBudgetGuard, activate_native_budget_guard
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.providers.base import GenerationResponse, Provider, ProviderError
from fede.rsi.round_archive import snapshot_agent
from tools.fede import focused_full_workflow as workflow


class CpuProvider(Provider):
    native_output_limit_enforced = True
    native_provider_kind = "external_native"
    native_output_limit_parameter = "max_output_tokens"

    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return GenerationResponse(model_id=request.model,
            text='```python\ndef policy(observation, memory, public_task):\n    return {"seconds": 0.1}\n```',
            usage={"input_tokens": 100, "output_tokens": 40}, raw={"usage_is_exact": True})


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    actor = workflow.WorkflowCampaign.__new__(workflow.WorkflowCampaign)
    actor.output = tmp_path / "campaign"
    actor.output.mkdir()
    actor.directory = actor.output / "H0000"
    actor.phase, actor.round_index = "development", 0
    actor.native_lock, actor.status_lock = threading.Lock(), threading.Lock()
    actor.active, actor.focused = {}, {"provider_controls": {}}
    actor.source = {}
    actor.generation = {"model": "gpt-6.1-sol"}
    actor.provider = None
    config = json.loads((workflow.ROOT / "configs/eal/aspire_cap_comparison_v1.json").read_text())
    budget = budget_for(config, "logistics_sorting", 1, 1000)
    order = {"horizon": "short", "target_count": 1,
             "targets": [{"target_id": "parcel_020", "entity_id": "parcel_020"}]}
    scene = {"scene_id": "scene", "task": "logistics_sorting", "work_order": {
        "horizon": "short", "target_count": 2, "targets": order["targets"] + [
            {"target_id": "parcel_other", "entity_id": "parcel_other"}]}}
    deployment = {"deployment_id": "body", "scene_id": "scene", "robot": "g1_dex3",
                  "budget": budget, "work_order": order}
    actor.plan = {"plan_hash": sha256("cpu_plan"), "scenes": [scene], "deployments": [deployment]}
    actor.scenes, actor.deployments = {"scene": scene}, {"body": deployment}
    manifest = tmp_path / "scene_manifest.json"
    manifest.write_text(json.dumps({"embodiment": {"id": "g1_dex3"},
        "scene_spec_hash": sha256("cpu_spec"), "scene_content_hash": sha256("cpu_content"),
        "task": {"id": "logistics_sorting"}}))
    actor.materialized = {"body": {"scene_manifest": str(manifest)}}
    source = workflow.ROOT / "src/fede/eal/workflow_entrypoints.py"
    snapshot = snapshot_agent(tmp_path / "archive", workflow.ROOT,
        [str(source.relative_to(workflow.ROOT))], {"cpu_fixture_only": True})
    actor.snapshots = {agent: {"archive": str(tmp_path / "archive"), "revision": snapshot["agent_revision"]}
                       for agent in ("cap", "aspire")}
    provider_contract = {"provider_kind": "external_native", "model_id": "gpt-6.1-sol",
        "context_window_tokens": 1000000, "model_max_output_tokens": 65536,
        "provider_timeout_seconds": 600, "output_limit_parameter": "max_output_tokens",
        "limits_source": "CPU provider fixture"}
    actor.integrations = {}
    for agent, profile in (("cap", "offline_data_engine"), ("aspire", "aspire_reference")):
        integration = {"agent": agent, "agent_profile": profile, "plan_hash": actor.plan["plan_hash"],
            "entrypoints": {"logistics_sorting": "fede.eal.workflow_entrypoints:" + agent + "_sorting",
                            "tote_exchange": "fede.eal.workflow_entrypoints:tote"},
            "source_files": {str(source): file_sha256(source)}, "provider_contract": provider_contract}
        integration["revision_sha256"] = integration_revision(integration)
        actor.integrations[agent] = integration
    actor.configurations = {"aspire": {"logistics_sorting/g1_dex3": {
        "task": "logistics_sorting", "robot": "g1_dex3", "model": "gpt-6.1-sol",
        "max_output_tokens": 1024, "boundary_pin": build_boundary_pin(),
        "initial_memory": {}, "initial_contract": {}, "generation_config": {"model": "gpt-6.1-sol"}}}}
    actor.configurations["cap"] = copy.deepcopy(actor.configurations["aspire"])
    monkeypatch.setattr("fede.eal.scenes.generator.load_scene", lambda path: json.loads(Path(path).read_text()))
    monkeypatch.setattr(workflow, "native_episode_result", lambda plan, episode, native, output: {
        "episode_id": episode["episode_id"], "status": "valid", "task_success": False,
        "valid_for_metrics": True, "cpu_fixture_only": True})
    return actor


def task(agent="aspire"):
    value = {"episode_id": "case", "task": "logistics_sorting", "robot": "g1_dex3",
        "agent": agent, "agent_profile": "aspire_reference" if agent == "aspire" else "offline_data_engine",
        "scene_id": "scene", "deployment_id": "body", "budget_hash": sha256("budget"), "repetition": 1,
        "execution_seed": 51, "agent_seed": 51}
    return {**value, "task_id": "case", "episode_fields": list(value)}


def test_unscored_development_override_cannot_change_a_formal_campaign(campaign):
    campaign.output=workflow.ROOT/'runs'/'formal_acceptance_guard_cpu_fixture'
    with pytest.raises(ValueError,match='disposable acceptance'):
        campaign.prepare_round(0,[task('cap')],unscored_development=True)


def execute(campaign, output, *, agent="aspire"):
    return campaign.execute_candidate(task=task(agent), program={"instructions": ["Observe then act"]},
        candidate_id="candidate", output=output, purpose="search", seed=51,
        library_snapshot=[{"name": "released_fixture", "guidance": "Use observed targets"}],
        seed_skill_context={"status": "working_imported_unverified", "skills": []})


def test_candidate_resources_native_loader_rgb_and_feedback_share_one_frozen_root(campaign, monkeypatch):
    provider = CpuProvider()
    monkeypatch.setattr("tools.fede.run_cap_continuous._generation_backend", lambda *args, **kwargs: provider)
    pixels = np.full((4, 5, 3), [30, 110, 200], dtype=np.uint8)
    observed = []

    def native(scene_path, output, **kwargs):
        output = Path(output)
        output.mkdir()
        request = {**kwargs, "scene_manifest": str(scene_path)}
        (output / "native_request.json").write_text(json.dumps(request))
        monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(output / "provider_usage"))
        monkeypatch.setenv("FEDE_EAL_SCENE_MANIFEST", str(scene_path))
        bundle = json.loads((output.parent / "candidate_resources.json").read_text())
        assert bundle["agent"] == kwargs["agent_integration"]["agent"] == "aspire"
        assert sha256(bundle["configurations"]) == kwargs["execution_binding"]["program_bundle_hash"]
        assert kwargs["work_order"]["target_count"] == 1  # selected deployment, not scene's two
        policy = load_attached_policy(request, "logistics_sorting")
        assert callable(policy.record_native_feedback)
        assert not hasattr(policy, "run_sorting_program")
        guard = NativeBudgetGuard(kwargs["effective_budget"])
        sensors = {"sample_id": "cpu_sensor", "joint_positions": [0.], "rgb": pixels,
            "job_instruction": {"task_id": "physical_sorting_single_v2", "target_id": "parcel_020"}}
        with activate_native_budget_guard(guard):
            observed.append(policy(sensors))
            policy.record_native_feedback({"command_applied": False, "physics_advanced": False,
                                           "error": "CPU rejection fixture"})
        report = json.loads((output / "agent_trial/report.json").read_text())
        assert report["resources_sha256"] == kwargs["execution_binding"]["program_bundle_hash"]
        assert report["physical_episode_id"] == kwargs["episode_context"]["episode_id"]
        value = {"status": "valid", "physical_episode_id": kwargs["episode_context"]["episode_id"],
                 "cpu_fixture_only": True}
        (output / "result.json").write_text(json.dumps(value))
        return value

    campaign.native_runner = native
    result = execute(campaign, campaign.output / "candidate")
    assert observed == [{"seconds": .1}] and result["comparison_result"]["task_success"] is False
    parts = [part for message in provider.requests[0].messages if isinstance(message["content"], list)
             for part in message["content"]]
    url = next(part["image_url"]["url"] for part in parts if part["type"] == "image_url")
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))), pixels)
    assert "Observe then act" in provider.requests[0].prompt
    assert "released_fixture" in provider.requests[0].prompt
    intent = json.loads((campaign.output / "candidate/intent.json").read_text())
    assert intent["contributes_to_campaign_success"] is False and intent["automatic_replay"] is False


def test_native_exception_leaves_intent_and_same_candidate_cannot_replay(campaign):
    calls = []
    def unknown(*args, **kwargs):
        calls.append(kwargs)
        raise ProviderError("unknown dispatched request")
    campaign.native_runner = unknown
    output = campaign.output / "unknown"
    with pytest.raises(ProviderError, match="unknown dispatched"):
        execute(campaign, output)
    assert (output / "intent.json").is_file() and not (output / "root_seal.json").exists()
    with pytest.raises(RuntimeError, match="never replay"):
        execute(campaign, output)
    assert len(calls) == 1


@pytest.mark.parametrize("purpose", ["search", "evaluation", "skill_verification"])
def test_verifier_selects_frozen_no_patch_strategy_without_changing_round(campaign, purpose):
    source = "def policy(api, memory, public_task):\n    api.observe()\n"
    base = campaign.configurations["cap"]["logistics_sorting/g1_dex3"]
    base["execution_mode"] = "native_api_program"
    base["strategy"] = {"max_repairs": 8, "allow_program_patch": True,
                        "allow_replan": True, "allow_live_continue": True}
    base["skill_verification_strategy"] = {**base["strategy"], **workflow.SKILL_VERIFICATION_STRATEGY}
    before = copy.deepcopy(base)
    observed = []
    def native(scene_path, output, **kwargs):
        output = Path(output)
        output.mkdir()
        bundle = json.loads((output.parent / "candidate_resources.json").read_text())
        observed.append(bundle["configurations"]["logistics_sorting/g1_dex3"])
        value = {"status": "valid", "physical_episode_id": kwargs["episode_context"]["episode_id"]}
        (output / "result.json").write_text(json.dumps(value))
        return value
    campaign.native_runner = native
    campaign.execute_candidate(task=task("cap"), program={"instructions": ["observe"], "source": source},
        candidate_id="independent_program", output=campaign.output / purpose, purpose=purpose, seed=51,
        library_snapshot=[], seed_skill_context={})
    expected = base["skill_verification_strategy"] if purpose == "skill_verification" else base["strategy"]
    assert observed[0]["strategy"] == expected
    assert observed[0]["strategy"]["allow_live_continue"] is True
    assert base == before


def test_verifier_cannot_dispatch_without_its_frozen_execution_strategy(campaign):
    campaign.native_runner = lambda *args, **kwargs: pytest.fail("must reject before native dispatch")
    with pytest.raises(ValueError, match="frozen no-patch strategy"):
        campaign.execute_candidate(task=task("cap"), program={"instructions": ["observe"]},
            candidate_id="independent_program", output=campaign.output / "unfrozen_verifier",
            purpose="skill_verification", seed=51, library_snapshot=[], seed_skill_context={})


def test_cap_native_program_hook_receives_authorized_fact_channels_and_host_facade(campaign, monkeypatch):
    from fede.eal.interactive_trial import POLICY_SCHEMA, source_sha256
    from fede.eal.native_task_context import bind_callback_context
    from fede.eal.research_native_cap import native_sorting_program_callback
    source = ("def policy(api, memory, public_task):\n"
              "    value = observe()\n"
              "    memory['seen'] = [value['world_fact']['fixture'], value['robot_observable']['fixture']]\n"
              "    api.mark(public_task['target_id'])\n"
              "    return None\n")
    campaign.configurations["cap"] = {"logistics_sorting/g1_dex3": {
        "schema": POLICY_SCHEMA, "task": "logistics_sorting", "agent_profile": "offline_data_engine",
        "execution_mode": "native_api_program", "agent_revision_id": "filled_by_worker",
        "harness_sha256": sha256("CPU native API harness"), "initial_memory": {}, "skill_manifest": {},
        "initial_contract": {"robot": "g1_dex3"}, "generation_config": {"model": "gpt-6.1-sol"},
        "initial_program": {"source": source, "source_sha256": source_sha256(source), "revision_id": "seed"}}}
    marks = []

    def native(scene_path, output, **kwargs):
        output = Path(output)
        output.mkdir()
        request = {**kwargs, "scene_manifest": str(scene_path)}
        (output / "native_request.json").write_text(json.dumps(request))
        monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(output / "provider_usage"))
        monkeypatch.setenv("FEDE_EAL_SCENE_MANIFEST", str(scene_path))
        callback = native_sorting_program_callback(load_attached_policy(request, "logistics_sorting"), request)
        assert callable(callback)
        job = {"task_id": "physical_sorting_single_v2", "target_id": "parcel_020"}
        observation = {"world_fact": {"fixture": "authorized_fact"},
                       "robot_observable": {"fixture": "sensor", "job_instruction": job}}
        class Api:
            def observe(self):
                return copy.deepcopy(observation)
            def mark(self, value):
                marks.append(value)
        guard = NativeBudgetGuard(kwargs["effective_budget"])
        bind_callback_context(guard, request, "logistics_sorting", (observation,), kwargs["agent_integration"])
        with activate_native_budget_guard(guard):
            assert callback(Api(), job) is None
        report = json.loads((output / "agent_trial/report.json").read_text())
        assert report["final_memory"]["seen"] == ["authorized_fact", "sensor"]
        assert report["resources_sha256"] == kwargs["execution_binding"]["program_bundle_hash"]
        assert report["provider_requests"] == 0 and report["task_success"] is None
        primitive_calls = [row["primitive"] for row in report["execution_engine"]["traces"]]
        assert "cap.api.observe" in primitive_calls and "cap.api.mark" in primitive_calls
        value = {"status": "valid", "physical_episode_id": kwargs["episode_context"]["episode_id"],
                 "cpu_fixture_only": True}
        (output / "result.json").write_text(json.dumps(value))
        return value

    campaign.native_runner = native
    result = execute(campaign, campaign.output / "native_api", agent="cap")
    assert marks == ["parcel_020"] and result["comparison_result"]["task_success"] is False


@pytest.mark.parametrize("value", [
    {"instructions": []}, {"instructions": ["x"] * 17}, {"instructions": ["x" * 1801]},
    {"instructions": [False]}, {"instructions": ["ok"], "python": "print('not a plan')"},
])
def test_task_program_rejects_unbounded_or_executable_fields(value):
    with pytest.raises(ValueError, match="TaskProgram"):
        workflow.task_program(value)


def test_proposer_context_excludes_native_hidden_records(campaign):
    contexts = []
    def generate(directory, context, *, role):
        contexts.append(context)
        return {"candidates": [{"candidate_id": str(i), "parent_ids": ["initial"],
            "program": {"instructions": ["distinct observed repair " + str(i)]}} for i in range(2)]}
    campaign.generate = generate
    context = {"round": 1, "k": 2, "top_candidates": [{"candidate_id": "initial",
        "program": '{"instructions":["look"]}', "score": 0,
        "result": {"world_fact": {"secret_fixture_pose": [999, 999]},
            "seed_results": [{"native_grader": "secret_fixture_verdict", "diagnostics": {"status": "stopped"}}]}}]}
    candidates = campaign.propose_candidates(task=task(), context=context,
        seed_skill_context={"skills": []}, library_snapshot=[])
    encoded = json.dumps(contexts)
    assert "secret_fixture_pose" not in encoded and "secret_fixture_verdict" not in encoded
    assert "stopped" in encoded and len(candidates) == 2


def test_proposer_receives_failure_retrieved_skills_and_bounded_real_trace_context(campaign):
    contexts = []
    relevant = {'skill_id':'matching_failure','version':1,'skill_hash':'sha256:cpu_fixture'}
    campaign.generate = lambda directory, context, **kwargs: contexts.append(context) or {
        'candidates':[{'parent_ids':['initial'],'program':{'instructions':['repair']}}]}
    campaign.propose_candidates(task=task(),context={'round':0,'k':1,'skills':[relevant],
        'top_candidates':[{'candidate_id':'initial','program':'{}','score':0,
            'result':{'seed_results':[{'diagnostics':{'agent_failure_trace_context':[{
                'primitive':'cap.api.close_gripper','status':'error','error':'no contact',
                'visual_evidence':{'before_rgb':{'ref':'actual_native_rgb.npy'}}}]}}]}}]},
        library_snapshot=[{'skill_id':'different_failure','version':1,'skill_hash':'sha256:cpu_other'},relevant],
        seed_skill_context={})
    assert contexts[0]['released_skills'] == [relevant]
    assert len(contexts[0]['frozen_library_index']) == 2
    trace = contexts[0]['parents'][0]['agent_diagnostics'][0]['agent_failure_trace_context'][0]
    assert trace['error'] == 'no contact' and trace['visual_evidence']['before_rgb']['ref'] == 'actual_native_rgb.npy'


def test_candidate_collects_persisted_earlier_failure_instead_of_only_trace_tail(campaign):
    from fede.eal.execution_engine import PrimitiveTrace
    def native(scene_path, output, **kwargs):
        output = Path(output)
        output.mkdir()
        traces = []
        for index in range(20):
            trace = PrimitiveTrace(trace_id='fixture-'+str(index),call_index=index,
                primitive='cap.api.close_gripper' if index == 1 else 'cap.api.observe',
                status='error' if index == 1 else 'ok',
                visual_evidence={'before_rgb':{'ref':'CPU_fixture_only.npy'}}).as_dict()
            path = output/'agent_trial/execution_engine/traces'/f"{index:06d}_fixture-{index}.json"
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(trace))
            traces.append(trace)
        (output/'agent_trial/report.json').write_text(json.dumps({'execution_engine':{'traces':traces},
            'repairs':2,'pre_action_repairs':1}))
        value = {'status':'valid','physical_episode_id':kwargs['episode_context']['episode_id']}
        (output/'result.json').write_text(json.dumps(value))
        return value
    campaign.native_runner = native
    result = execute(campaign,campaign.output/'recorded_failure')
    assert all(trace['call_index'] > 1 for trace in result['diagnostics']['agent_trace_tail'])
    context = result['diagnostics']['agent_failure_trace_context']
    assert [trace['call_index'] for trace in context] == [0,1,2]
    assert result['primitive_trace_refs'] == [trace['trace_ref'] for trace in context]
    for ref in result['primitive_trace_refs']:
        assert workflow.reference(ref['path']) == ref
    assert result['diagnostics']['repairs'] == 2


def recorded_rgb_fixture(campaign, layout='sorting'):
    """Real PNG/hash/trace files, with explicit CPU-only receipt contents."""
    from fede.eal.recorder import bundle_digest
    native = campaign.output/'selected/native'
    bundle = native/'bundle'
    attempt = bundle/'CPU_fixture_only/native_attempt'
    files, payloads, evidence = {}, [], []
    for index in range(3):
        relative = (f'media/ego_{10002+index:09d}.png' if layout == 'sorting'
                    else f'media/ego/native_attempt_s{index:07d}.png')
        path = attempt/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(np.full((4,5,3),[30+index,110,200],dtype=np.uint8)).save(path)
        files[path.relative_to(bundle).as_posix()] = {'bytes':path.stat().st_size,'sha256':file_sha256(path)}
        payloads.append(path.read_bytes())
    digest = bundle_digest(files)
    (bundle/'file_manifest.json').write_text(json.dumps({'files':files,'bundle_sha256':digest}))
    (bundle/'FINALIZED').write_text(json.dumps({'manifest_sha256':digest}))
    (native/'result.json').write_text(json.dumps({'physical_episode_id':'CPU_fixture_only','bundle':str(bundle)}))
    for index in range(3):
        relative = (f'media/ego_{10002+index:09d}.png' if layout == 'sorting'
                    else f'media/ego/native_attempt_s{index:07d}.png')
        path = native/'agent_trial/execution_engine/traces'/f'{index:06d}_failure.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps({'trace_id':f'CPU_failure_{index}','status':'error',
            'visual_evidence':{'before_rgb':{'ref_base':'native_attempt_bundle',
                'ref':relative,'sample_id':f'CPU_sample_{index}','attempt_id':'native_attempt'}}}))
        evidence.append({'trace_ref':workflow.reference(path),
            'native_result_ref':workflow.reference(native/'result.json'),'physical_episode_id':'CPU_fixture_only'})
    return evidence,payloads,native


@pytest.mark.parametrize('layout',['sorting','tote'])
def test_proposal_generation_attaches_two_actual_recorded_rgb_images(campaign,layout):
    evidence,payloads,_ = recorded_rgb_fixture(campaign,layout)
    class JsonProvider(Provider):
        def generate(self,request):
            self.request = request
            return GenerationResponse(model_id=request.model,text='{"ok":true}',
                usage={'input_tokens':10,'output_tokens':5},raw={})
    provider = JsonProvider()
    campaign.provider = provider
    assert campaign.generate(campaign.output/'image_request',
        {'failure_visual_evidence':evidence},role='CPU proposer fixture') == {'ok':True}
    content = provider.request.messages[1]['content']
    images = [part['image_url']['url'] for part in content if part['type']=='image_url']
    assert len(images) == 2
    assert [base64.b64decode(url.split(',',1)[1]) for url in images] == payloads[:2]
    labels = [part['text'] for part in content if part['type']=='text']
    assert 'source_ref' in labels[1] and 'manifest_ref' in labels[1] and 'CPU_sample_0' in labels[1]
    assert 'CPU_fixture_only/native_attempt/media/' in labels[1]
    assert not any('CPU_sample_2' in label for label in labels[1:])


@pytest.mark.parametrize('damage',['relative_escape','absolute_path','pixel_hash','trace_hash',
                                  'physical_identity','symlink_escape','seal_symlink','attempt_escape',
                                  'wrong_attempt','missing_attempt'])
def test_recorded_failure_rgb_rejects_unbound_or_escaping_paths(campaign,damage,tmp_path):
    evidence,_,native = recorded_rgb_fixture(campaign)
    ref = evidence[0]['trace_ref']
    path = Path(ref['path'])
    trace = json.loads(path.read_text())
    pixel_path = native/'bundle/CPU_fixture_only/native_attempt/media/ego_000010002.png'
    if damage in {'relative_escape','absolute_path'}:
        trace['visual_evidence']['before_rgb']['ref'] = '../outside.png' if damage=='relative_escape' else '/etc/passwd'
        path.write_text(json.dumps(trace))
        evidence[0]['trace_ref'] = workflow.reference(path)
    elif damage=='pixel_hash':
        pixel_path.write_bytes(b'changed PNG bytes')
    elif damage=='trace_hash':
        path.write_text(json.dumps({**trace,'changed_after_seal':True}))
    elif damage=='physical_identity':
        evidence[0]['physical_episode_id'] = 'another_episode'
    elif damage in {'attempt_escape','wrong_attempt','missing_attempt'}:
        media = trace['visual_evidence']['before_rgb']
        if damage == 'missing_attempt':
            media.pop('attempt_id')
        else:
            media['attempt_id'] = '../outside' if damage == 'attempt_escape' else 'another_attempt'
        path.write_text(json.dumps(trace))
        evidence[0]['trace_ref'] = workflow.reference(path)
    else:
        outside = tmp_path/'outside'
        outside.write_text('must never be read through bundle symlink')
        target = native/'bundle/file_manifest.json' if damage=='seal_symlink' else pixel_path
        target.unlink()
        target.symlink_to(outside)
    with pytest.raises(ValueError,match='failure RGB'):
        workflow._recorded_failure_rgb(evidence,campaign.output)


@pytest.mark.parametrize("damage", ["agent", "profile", "hash"])
def test_entrypoint_rejects_changed_bundle_agent_profile_or_program_hash(tmp_path, monkeypatch, damage):
    from fede.eal import workflow_entrypoints as entry
    monkeypatch.setattr(entry, "_agent", None)
    native = tmp_path / "root/native"
    native.mkdir(parents=True)
    configurations = {"logistics_sorting/g1_dex3": {"fixture": True}}
    bundle = {"agent": "aspire", "configurations": configurations}
    request = {"agent_profile": "aspire_reference", "agent_integration": {
        "agent": "aspire", "agent_profile": "aspire_reference"},
        "execution_binding": {"program_bundle_hash": sha256(configurations)}}
    if damage == "agent": bundle["agent"] = "cap"
    elif damage == "profile": request["agent_profile"] = "offline_data_engine"
    else: bundle["configurations"]["logistics_sorting/g1_dex3"]["fixture"] = False
    (native / "native_request.json").write_text(json.dumps(request))
    (native.parent / "candidate_resources.json").write_text(json.dumps(bundle))
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(native / "provider_usage"))
    with pytest.raises(ValueError, match="differs from|differ from"):
        entry._load()
    assert entry._agent is None
