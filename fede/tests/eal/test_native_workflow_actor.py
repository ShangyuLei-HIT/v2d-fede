"""CPU contract tests; receipt fixtures are not physical experiment evidence."""
import json
from pathlib import Path

import pytest

from fede.eal.full_workflow import Candidate, Coordinator, RobotExecutionEngine, SharedSkillLibrary
from fede.rsi.round_archive import write_once
from tools.fede.full_workflow_native_actor import NativeInfrastructureError, NativeWorkflowActor, file_ref, _FrozenLibrary


def task():
    return {"task_id": "case", "task": "logistics_sorting", "robot": "g1_dex3", "agent": "cap",
            "agent_profile": "offline_data_engine", "split": "dev", "execution_seed": 51,
            "verification_seeds": [51, 52, 53, 54, 55],
            "workflow": {"candidate_count": 2, "search_rounds": 1},
            "initial_program": json.dumps({"instructions": ["baseline"]})}


def fixture_executor(calls, *, evaluate_success=False, verify_pattern=None, infra=False):
    def execute(**kwargs):
        calls.append(kwargs)
        output = Path(kwargs["output"])
        identity = str(output.resolve())
        purpose = kwargs["purpose"]
        success = (kwargs["candidate_id"] == "candidate_1" if purpose == "search" else evaluate_success)
        if purpose == "skill_verification" and verify_pattern:
            success = verify_pattern(kwargs)
        comparison = {"physical_episode_id": identity, "task_success": success, "valid_for_metrics": True,
                      "status": "infra_error" if infra else "valid", "failure_class": None if success else "grasp_failed"}
        native = {"physical_episode_id": identity, "status": "infra_error" if infra else "valid",
                  "native_execution_verification_status": "passed",
                  "offline_task_outcome": {"status": "valid", "task_success": success},
                  "levels": {"V3": {"measurements": {"actions": 10}}}}
        write_once(output / "native.json", native)
        write_once(output / "comparison.json", comparison)
        result = {"comparison_result": comparison, "comparison_result_ref": file_ref(output / "comparison.json"),
                "native_result_ref": file_ref(output / "native.json"), "physical_episode_id": identity}
        if purpose == "skill_verification":
            import hashlib
            source = json.loads(kwargs["program"])["source"]
            path = output / "program.py"
            path.write_text(source)
            result["final_program"] = {"source_ref": file_ref(path), "source": source,
                "source_sha256": "sha256:" + hashlib.sha256(source.encode()).hexdigest(),
                "physical_episode_id": identity}
        return result
    return execute


def propose(**kwargs):
    assert kwargs["context"]["top_candidates"][0]["candidate_id"] == "initial"
    return [Candidate(f"candidate_{i}", json.dumps({"instructions": [f"repair {i}"]}), ("initial",))
            for i in range(2)]


def run_actor(tmp_path, *, executor, reconstruct=None, proposer=propose):
    actor = NativeWorkflowActor(execute_candidate=executor, propose_candidates=proposer,
                                reconstruct_program=reconstruct, output=tmp_path)
    library = SharedSkillLibrary(tmp_path / "library", archive=tmp_path / "archive")
    engine = RobotExecutionEngine(tmp_path / "engine")
    result = actor(task=task(), engine=engine, agent_profile="offline_data_engine",
                   actor_dir=tmp_path / "actor", library=library.read_only())
    return actor, library, engine, result


def test_search_winner_does_not_manufacture_final_success(tmp_path):
    calls = []
    actor, library, engine, result = run_actor(tmp_path, executor=fixture_executor(calls))
    assert len(calls) == 4  # initial + two real candidate callbacks + separate evaluation
    assert [call["purpose"] for call in calls] == ["search"] * 3 + ["evaluation"]
    assert result["selected_candidate_id"] == "candidate_1"
    assert result["score"] == 0 and result["task_success"] is False
    assert result["skill_proposals"] == []
    evolution = json.loads(Path(result['evolution_result_ref']['path']).read_text())
    assert all(row['result']['trace_refs'] for row in evolution['history'])
    iteration = json.loads((tmp_path/'actor/evolution/iteration_0000.json').read_text())
    assert len(iteration['trace_refs']) == 2


def test_infrastructure_stops_before_any_proposals(tmp_path):
    calls = []
    def forbidden(**kwargs):
        pytest.fail("infrastructure failure must stop model candidate requests")
    with pytest.raises(NativeInfrastructureError):
        run_actor(tmp_path, executor=fixture_executor(calls, infra=True), proposer=forbidden)
    assert len(calls) == 1


def test_renamed_identical_program_is_rejected(tmp_path):
    def duplicate(**kwargs):
        return [Candidate("c1", json.dumps({"version": "changed", "instructions": ["baseline"]}))]
    with pytest.raises(ValueError, match="unchanged instructions"):
        run_actor(tmp_path, executor=fixture_executor([]), proposer=duplicate)


def test_verifier_reconstructs_without_solution_and_passes_four_of_five(tmp_path):
    calls, reconstructions = [], []
    def reconstruct(**kwargs):
        reconstructions.append(kwargs)
        assert "initial_program" not in kwargs["task"]
        assert "top_candidates" not in kwargs
        assert "repair_strategy" not in kwargs["skill_definition"]  # typed native registry contract
        return json.dumps({"instructions": ["independent solution"],
                           "source": "def policy(api, memory, public_task):\n    api.observe()\n"})
    actor, library, engine, result = run_actor(tmp_path,
        executor=fixture_executor(calls, evaluate_success=True, verify_pattern=lambda k: k["seed"] != 55),
        reconstruct=reconstruct)
    coordinator = Coordinator(tmp_path / "coordinator", library=library, engine=engine,
                              agent_profile="offline_data_engine")
    admissions = coordinator.admit_skill_proposals([result], verifier=actor.verify)
    assert admissions[0]["status"] == "released"
    assert len(reconstructions) == 1
    report = json.loads((tmp_path / "verification" / admissions[0]["skill_id"] / "v1/verification_report.json").read_text())
    assert report["program_attempts"][0]["passes"] == 4
    assert all(row["program_unchanged"] for row in report["program_attempts"][0]["seed_results"])
    assert len([call for call in calls if call["purpose"] == "skill_verification"]) == 5
    assert len(library.retrieve(task_id="logistics_sorting", robot="g1_dex3")) == 1
    assert library.retrieve(task_id="logistics_sorting", robot="pal_tiago_dual") == []


def test_verifier_does_not_union_partial_successes_across_programs(tmp_path):
    calls = []
    def pattern(k):
        return k["seed"] < 54 if "verify_a0_" in k["candidate_id"] else k["seed"] > 52
    actor, library, engine, result = run_actor(tmp_path,
        executor=fixture_executor(calls, evaluate_success=True, verify_pattern=pattern),
        reconstruct=lambda **k: json.dumps({"instructions": [f"attempt {k['attempt']}"],
            "source": "def policy(api, memory, public_task):\n    api.observe()\n"}))
    coordinator = Coordinator(tmp_path / "coordinator", library=library, engine=engine,
                              agent_profile="offline_data_engine")
    admissions = coordinator.admit_skill_proposals([result], verifier=actor.verify)
    assert admissions[0]["status"] == "rejected"
    assert len([call for call in calls if call["purpose"] == "skill_verification"]) == 10
    assert library.retrieve(task_id="logistics_sorting", robot="g1_dex3") == []


@pytest.mark.parametrize("mutation", ["trial_local_patch", "missing_final_source", "reverted_patch"])
def test_verifier_rejects_seed_local_repairs_without_rewriting_native_success(tmp_path, mutation):
    import hashlib
    calls = []
    original = fixture_executor(calls, evaluate_success=True, verify_pattern=lambda k: True)
    def executor(**kwargs):
        result = original(**kwargs)
        if kwargs["purpose"] != "skill_verification":
            return result
        if mutation == "missing_final_source":
            result.pop("final_program")
        elif mutation == "reverted_patch":
            result["diagnostics"] = {"repairs": 2}
        else:
            final = result["final_program"]
            final["source"] = "def policy(api, memory, public_task):\n    api.get_robot_state()\n"
            path = Path(final["source_ref"]["path"])
            path.write_text(final["source"])
            final.update(source_ref=file_ref(path),
                source_sha256="sha256:" + hashlib.sha256(final["source"].encode()).hexdigest(),
                reuse_scope="trial_local", reusable_from_fresh_root=False)
        return result
    actor, library, engine, result = run_actor(tmp_path, executor=executor,
        reconstruct=lambda **k: json.dumps({"instructions": ["independent source"],
            "source": "def policy(api, memory, public_task):\n    api.observe()\n"}))
    coordinator = Coordinator(tmp_path / "coordinator", library=library, engine=engine,
                              agent_profile="offline_data_engine")
    admissions = coordinator.admit_skill_proposals([result], verifier=actor.verify)
    assert admissions[0]["status"] == "rejected"
    report = json.loads(next((tmp_path / "verification").glob("*/v1/verification_report.json")).read_text())
    assert report["passes"] == 0 and report["attempts_used"] == 2
    assert all(row["task_success"] is True for row in report["outcomes"])
    assert all(row["verification_program_unchanged"] is False for row in report["outcomes"])
    assert all(json.loads(Path(row["native_result_ref"]["path"]).read_text())[
        "offline_task_outcome"]["task_success"] is True for row in report["outcomes"])
    assert library.retrieve(task_id="logistics_sorting", robot="g1_dex3") == []


def test_deferred_admission_preserves_frozen_library(tmp_path):
    library = SharedSkillLibrary(tmp_path / "library")
    coordinator = Coordinator(tmp_path / "coordinator", library=library,
                              engine=RobotExecutionEngine(tmp_path / "engine"), agent_profile="offline_data_engine")
    with pytest.raises(ValueError, match="deferred backward transfer"):
        coordinator.run([task()], actor=lambda **k: {}, defer_skill_admission=True)
    result = coordinator.run([task()], actor=lambda **k: {"task_id": "case", "score": 0},
                             defer_skill_admission=True, retry_threshold=0)
    assert result["admissions_deferred"] and not result["backward_transfer"] and not result["skill_admissions"]


def test_coordinator_uses_frozen_seed_and_library_context(tmp_path, monkeypatch):
    import fede.eal.skill_seed
    def forbidden(**kwargs):
        pytest.fail("a frozen round must not reload the editable working library")
    monkeypatch.setattr(fede.eal.skill_seed, "load_skill_context", forbidden)
    frozen = {"official_seed": "frozen bytes"}
    seen = []
    row = {**task(), "seed_skill_context": frozen, "library_snapshot": [{"skill_id": "frozen"}]}
    coordinator = Coordinator(tmp_path / "coordinator", library=SharedSkillLibrary(tmp_path / "library"),
                              engine=RobotExecutionEngine(tmp_path / "engine"), agent_profile="offline_data_engine")
    def actor(**kwargs):
        seen.append(kwargs)
        return {"task_id": "case", "score": 1}
    coordinator.run([row], actor=actor, retry_threshold=0, defer_skill_admission=True)
    assert seen[0]["seed_skill_context"] == frozen
    assert seen[0]["library_snapshot"] == [{"skill_id": "frozen"}]


@pytest.mark.parametrize("mutation", ["hash", "identity"])
def test_receipt_tampering_cannot_supply_search_scores(tmp_path, mutation):
    original = fixture_executor([])
    def tampered(**kwargs):
        result = original(**kwargs)
        if mutation == "hash":
            result["native_result_ref"]["sha256"] = "sha256:" + "0" * 64
        else:
            path = Path(result["native_result_ref"]["path"])
            value = json.loads(path.read_text())
            value["physical_episode_id"] = "different_root"
            path.write_text(json.dumps(value))
            result["native_result_ref"] = file_ref(path)
        return result
    with pytest.raises(ValueError, match="hash mismatch|physical root"):
        run_actor(tmp_path, executor=tampered)


def test_skill_usage_feedback_keeps_its_search_root_instead_of_fresh_evaluation_root(tmp_path):
    original=fixture_executor([],evaluate_success=True)
    def execute(**kwargs):
        raw=original(**kwargs)
        raw['skill_usage_reports']=[{'skill_id':'stance','version':1,'skill_hash':'sha256:fixture',
                                    'rating':'useful','evidence':['CPU fixture']}]
        return raw
    actor,library,engine,result=run_actor(tmp_path,executor=execute)
    reports=result['skill_usage_reports']
    assert len(reports)==4
    assert reports[0]['usage_physical_episode_id']!=reports[-1]['usage_physical_episode_id']
    assert reports[0]['usage_native_result_ref']['path'].endswith('/search_native/initial/seed_51/native.json')
    assert reports[-1]['usage_native_result_ref']==result['native_result_ref']


def test_frozen_skill_retrieval_filters_scopes_and_ranks_actual_failure_text():
    rows = [{'skill_id':name,'version':1,'skill_hash':'sha256:cpu_fixture',
             'definition':{'scope':scope,'preconditions':text}}
            for name,scope,text in [
                ('a_unrelated',{'task':['logistics_sorting'],'robot':['g1_dex3']},'navigation'),
                ('z_relevant',{'task':['logistics_sorting'],'robot':['g1_dex3']},'grasp_failed'),
                ('other_robot',{'task':['logistics_sorting'],'robot':['pal_tiago_dual']},'grasp_failed'),
                ('other_task',{'task':['tote_exchange']},'grasp_failed')]]
    library = _FrozenLibrary(rows,task='logistics_sorting',robot='g1_dex3')
    selected = library.retrieve(task_id='generated_episode_id',failure_signatures=['grasp_failed'],limit=1)
    assert [row['skill_id'] for row in selected] == ['z_relevant']
    assert selected[0]['retrieval_score'] == 1
    selected[0]['definition']['preconditions'] = 'mutated by caller'
    assert rows[1]['definition']['preconditions'] == 'grasp_failed'
