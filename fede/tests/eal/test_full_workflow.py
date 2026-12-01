from __future__ import annotations

from pathlib import Path

from fede.eal.full_workflow import (
    Candidate,
    Coordinator,
    EvolutionarySearch,
    PrimitiveTrace,
    RobotExecutionEngine,
    SharedSkillLibrary,
    _skill_hash,
)


def test_trace_store_and_skill_admission(tmp_path: Path):
    engine = RobotExecutionEngine(tmp_path / "engine")
    ref = engine.record(PrimitiveTrace(
        actor_id="cap-actor", task_id="parcel_020", candidate_id="c0",
        primitive_id="p0", api="plan_navigation", inputs={"goal": [1, 2]},
        outputs={"status": "PLANNING_ERROR"}, status="error",
        failure_signature="planner_boundary", multimodal_refs=({"kind": "rgb", "path": "rgb/0.png"},)))
    assert Path(ref).is_file()

    library = SharedSkillLibrary(tmp_path / "library")
    proposal = library.propose(
        "multi_angle_approach",
        {"failure_signature": "planner_boundary", "when_to_apply": "planner fails near obstacle",
         "repair_strategy": "sample alternative approach angles", "scope": "parcel_020"},
        evidence_refs=[{"path": ref, "sha256": "sha256:trace"}],
        source_task="parcel_020", source_candidate="c0")
    report = {"skill_hash": proposal["skill_hash"], "independent_validation": True,
              "native_execution_verified": True, "synthetic": False, "passed": True}
    library.verify("multi_angle_approach", 1, report)
    library.release("multi_angle_approach", 1, reason="independent native verifier reproduced repair")
    retrieved = library.retrieve(task_id="parcel_020", failure_signatures=["planner_boundary"])
    assert retrieved[0]["skill_id"] == "multi_angle_approach"


def test_curriculum_uses_sealed_prior_rates_instead_of_an_infeasible_uniform_floor(tmp_path):
    library = SharedSkillLibrary(tmp_path / "library")
    coordinator = Coordinator(tmp_path / "workflow", library=library,
        engine=RobotExecutionEngine(tmp_path / "engine"), agent_profile="offline_data_engine", actor_parallelism=1)
    order = []
    def actor(**kwargs):
        task = kwargs["task"]; order.append(task["task_id"])
        return {"task_id": task["task_id"], "score": .5}
    result = coordinator.run([{"task_id": "aaa_mastered", "prior_success_rate": 1.},
        {"task_id": "zzz_learnable", "prior_success_rate": .5}], actor=actor, retry_threshold=0.)
    assert order == ["zzz_learnable", "aaa_mastered"]
    assert result["curriculum_order"] == order


def test_evolutionary_search_conditions_candidates_on_residual_traces(tmp_path: Path):
    engine = RobotExecutionEngine(tmp_path / "engine")
    library = SharedSkillLibrary(tmp_path / "library")
    observed_context = []

    def runner(**kwargs):
        candidate = kwargs["candidate_id"]
        score = 1.0 if candidate.endswith("2") else 0.25
        return {"score": score, "residual_failures": [] if score == 1.0 else ["planner_boundary"],
                "traces": [PrimitiveTrace(kwargs["actor_id"], kwargs["task_id"], candidate,
                                           "nav", "plan_navigation", status="ok" if score == 1.0 else "error",
                                           failure_signature=None if score == 1.0 else "planner_boundary")]}

    def propose(context):
        observed_context.append(context)
        return [Candidate(f"c{i}", f"program-{i}", ("c0",)) for i in range(1, 4)]

    search = EvolutionarySearch(engine, library, tmp_path / "search", k=3, rounds=1, threshold=1.0)
    result = search.search(actor_id="cap-actor", task_id="parcel_020", seeds=[51],
                           initial=Candidate("c0", "program-0"), propose=propose, runner=runner)
    assert result["best"]["candidate_id"] == "c2"
    assert observed_context[0]["residual_failure_traces"]
    assert (tmp_path / "search" / "iteration_0000.json").is_file()


def test_initial_physical_success_does_not_force_eight_more_candidates(tmp_path):
    library=SharedSkillLibrary(tmp_path/"library")
    engine=RobotExecutionEngine(tmp_path/"engine")
    executed=[]
    def runner(**kwargs):
        executed.append(kwargs["candidate_id"])
        return {"score":1.,"task_success":True,"residual_failures":[]}
    def propose(context):
        raise AssertionError("an already-converged physical candidate must not trigger more model/native work")
    search=EvolutionarySearch(engine,library,tmp_path/"search",k=8,rounds=4)
    result=search.search(actor_id="cap",task_id="fixture",seeds=[51],
        initial=Candidate("initial","fixture code"),propose=propose,runner=runner)
    assert executed == ["initial"] and len(result["history"]) == 1
    assert result["best"]["candidate_id"] == "initial"


def test_coordinator_preserves_offline_profile_and_runs_backward_transfer(tmp_path: Path):
    engine = RobotExecutionEngine(tmp_path / "engine")
    library = SharedSkillLibrary(tmp_path / "library")
    calls = []

    def actor(**kwargs):
        calls.append(kwargs)
        return {"task_id": kwargs["task"]["task_id"], "score": 0.0}

    result = Coordinator(tmp_path / "workflow", library=library, engine=engine,
                         agent_profile="offline_data_engine").run(
                             [{"task_id": "parcel_020"}, {"task_id": "parcel_021"}], actor=actor)
    assert result["agent_profile"] == "offline_data_engine"
    assert len(result["tasks"]) == 2
    assert len(result["backward_transfer"]) == 2
    assert all(call["agent_profile"] == "offline_data_engine" for call in calls)


def test_coordinator_admits_only_verified_skill_proposals(tmp_path: Path):
    engine = RobotExecutionEngine(tmp_path / "engine")
    library = SharedSkillLibrary(tmp_path / "library")

    def actor(**kwargs):
        return {
            "task_id": kwargs["task"]["task_id"],
            "score": 1.0,
            "skill_proposals": [{
                "skill_id": "planner_recovery",
                "definition": {
                    "failure_signature": "planner_boundary",
                    "when_to_apply": "planner reports a blocked goal",
                    "repair_strategy": "sample alternate approach angles",
                    "scope": {},
                },
                "evidence_refs": [{"path": "trace.json", "sha256": "sha256:test"}],
                "source_task": "parcel_020",
                "source_candidate": "c0",
                "verification": {
                    "skill_hash": None,
                    "independent_validation": True,
                    "native_execution_verified": True,
                    "synthetic": False,
                    "passed": True,
                },
            }],
        }

    # The verification report must bind to the immutable proposed revision.
    def bound_actor(**kwargs):
        result = actor(**kwargs)
        proposal = result["skill_proposals"][0]
        proposal["verification"]["skill_hash"] = _skill_hash({
            "schema": "fede.eal.skill_revision.v1", "skill_id": "planner_recovery",
            "version": 1, "status": "under_test", "source_task": "parcel_020",
            "source_candidate": "c0", "definition": proposal["definition"],
            "evidence_refs": proposal["evidence_refs"],
        })
        return result

    result = Coordinator(tmp_path / "workflow", library=library, engine=engine,
                         agent_profile="offline_data_engine").run(
                             [{"task_id": "parcel_020"}], actor=bound_actor)
    assert result["skill_admissions"][0]["status"] == "released"
    assert library.retrieve(task_id="parcel_020")[0]["skill_id"] == "planner_recovery"


def test_search_preserves_input_and_creates_repaired_source_candidate(tmp_path):
    engine=RobotExecutionEngine(tmp_path/'engine')
    library=SharedSkillLibrary(tmp_path/'library')
    original='{"instructions":["observe and act"]}'
    repaired='{"instructions":["observe and act"],"source":"def policy(api, memory, public_task):\\n    api.observe()\\n"}'
    def runner(**kwargs):
        assert kwargs['program']==original
        return {'score':1.,'task_success':True,'derived_program':repaired,'residual_failures':[]}
    def propose(_): raise AssertionError('repaired success should proceed to fresh evaluation')
    result=EvolutionarySearch(engine,library,tmp_path/'search',k=8,rounds=4).search(
        actor_id='cap',task_id='task',seeds=[1],initial=Candidate('initial',original),propose=propose,runner=runner)
    assert result['history'][0]['program']==original
    assert result['best']['program']==repaired
    assert result['best']['candidate_id'].startswith('initial.repair.')
    assert result['best']['parent_ids']==('initial',)
    assert result['best']['result']['derived_from_same_physical_root'] is True


def test_next_population_and_extraction_receive_actual_repair_without_stale_parent(tmp_path):
    engine=RobotExecutionEngine(tmp_path/'engine')
    library=SharedSkillLibrary(tmp_path/'library')
    def runner(**kwargs):
        return {'score':.5,'task_success':False,**({'derived_program':'repaired source'} if kwargs['program']=='broken source' else {})}
    contexts=[]
    def propose(context):
        contexts.append(context)
        return [Candidate('next','next source')]
    extracted=[]
    result=EvolutionarySearch(engine,library,tmp_path/'search',k=1,rounds=1).search(
        actor_id='cap',task_id='task',seeds=[1],initial=Candidate('initial','broken source'),
        propose=propose,runner=runner,extract_skills=lambda rows:extracted.extend(rows) or [])
    assert contexts[0]['top_candidates'][0]['program']=='repaired source'
    assert all(c.program!='broken source' for c in extracted)
    assert result['history'][0]['program']=='broken source'
