"""Runner boundary tests with synthetic receipts, never benchmark evidence."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession
from tools.fede.run_aspire_task_debug import (
    Pilot,
    apply_verified_edit_proposal,
    check_required_public_tools,
    configure_verified_edits,
    image_content,
    parse_proposal,
    public_images,
    read_json,
    sha,
    write_json,
)


def edit_prompt():
    source = "# synthetic program only\nfirst = 1\nsecond = 2\nprint(first, second)\n"
    target = {"program": source, "source_sha256": sha(source)}
    return {"repair_targets": [target], "current_repair_target": {"source_sha256": sha(source)},
            "required_output": {"program": "complete source"}, "instructions": "Use public observations."}


def test_edit_proposal_cannot_fall_back_to_full_program_or_another_base():
    prompt = edit_prompt()
    configure_verified_edits(prompt, {"enabled": True})
    assert "program" not in prompt["required_output"]
    proposal = {"base_source_sha256": prompt["current_repair_target"]["source_sha256"],
                "edits": [{"old": "second = 2", "new": "second = 3"}]}
    parsed = parse_proposal(json.dumps(proposal), verified_edits=True)
    result, receipt = apply_verified_edit_proposal(parsed, prompt)
    assert result["program"] + "\n" == prompt["repair_targets"][0]["program"].replace("second = 2", "second = 3")
    assert receipt["program"] == result["program"]
    for text in ('{"program":"print(1)"}', '```python\nprint(1)\n```'):
        with pytest.raises(ValueError, match="full-program fallback"):
            parse_proposal(text, verified_edits=True)
    with pytest.raises(ValueError, match="full program"):
        apply_verified_edit_proposal({**proposal, "program": "print(1)"}, prompt)
    with pytest.raises(ValueError, match="base hash"):
        apply_verified_edit_proposal({**proposal, "base_source_sha256": sha("other")}, prompt)


def test_edit_configuration_fails_before_dispatch_without_verified_current_source():
    for change in ("missing", "wrong_hash", "second_target", "changed_source"):
        prompt = edit_prompt()
        if change == "missing":
            prompt["repair_targets"] = []
        elif change == "wrong_hash":
            prompt["current_repair_target"]["source_sha256"] = sha("other")
        elif change == "second_target":
            prompt["repair_targets"] *= 2
        else:
            prompt["repair_targets"][0]["program"] += "print('changed')\n"
        with pytest.raises(ValueError, match="complete, verified current"):
            configure_verified_edits(prompt, {"enabled": True})


def test_edit_mode_keeps_explicit_decline_and_default_program_parsing():
    decline = {"implementation_status": "needs_new_plan", "hypothesis": "insufficient public evidence"}
    assert parse_proposal(json.dumps(decline), verified_edits=True) == decline
    assert parse_proposal('{"program":"print(1)"}')["program"] == "print(1)"
    prompt = edit_prompt()
    configure_verified_edits(prompt, {})
    assert "verified_edit_contract" not in prompt and "program" in prompt["required_output"]


def test_indented_edit_fallback_requires_registered_opt_in_and_reaches_application():
    source = "# synthetic indentation regression\nif ready:\n    value = 1\n    use(value)\n"
    target = {"program": source, "source_sha256": sha(source)}
    def prompt():
        return {"repair_targets": [target], "current_repair_target": {"source_sha256": sha(source)},
                "required_output": {"program": "source"}, "instructions": "Synthetic."}
    proposal = {"base_source_sha256": sha(source),
                "edits": [{"old": "value = 1\nuse(value)", "new": "value = 2\nuse(value)"}]}
    strict = prompt()
    configure_verified_edits(strict, {"enabled": True})
    with pytest.raises(ValueError, match="exactly once"):
        apply_verified_edit_proposal(proposal, strict)
    enabled = prompt()
    configure_verified_edits(enabled, {"enabled": True, "allow_indented_blocks": True})
    assert enabled["verified_edit_contract"]["allow_indented_blocks"] is True
    assert "uniform positive or negative" in enabled["verified_edit_contract"]["matching"]
    assert "same baseline indentation" in enabled["verified_edit_contract"]["matching"]
    result, receipt = apply_verified_edit_proposal(proposal, enabled)
    assert result["program"] + "\n" == source.replace("value = 1", "value = 2")
    assert receipt["edits"][0]["match_mode"] == "uniform_indent"
    with pytest.raises(ValueError, match="invalid verified-edit limits"):
        configure_verified_edits(prompt(), {"enabled": True, "allow_indented_blocks": "true"})


def test_edit_output_size_cannot_outgrow_next_round_repair_source_capacity():
    prompt = edit_prompt()
    source = prompt["repair_targets"][0]["program"]
    configure_verified_edits(prompt, {"enabled": True}, max_source_chars=len(source))
    proposal = {"base_source_sha256": sha(source), "edits": [{"old": "second = 2", "new": "second = 200"}]}
    with pytest.raises(ValueError, match="max_program_chars"):
        apply_verified_edit_proposal(proposal, prompt)
    prompt = edit_prompt()
    configure_verified_edits(prompt, {"enabled": True}, max_source_chars=len(source) + 2)
    result, application = apply_verified_edit_proposal(proposal, prompt)
    assert application["artifact_chars"] == len(source) + 2 == len(result["program"]) + 1
    with pytest.raises(ValueError, match="invalid verified-edit limits"):
        configure_verified_edits(edit_prompt(), {"enabled": True, "max_program_chars": 100}, max_source_chars=99)


@pytest.mark.parametrize("options", [
    {"enabled": True, "required_changed_functions": None},
    {"enabled": True, "preserved_functions": ["_private"]},
    {"enabled": True, "required_changed_functions": ["choose", "choose"]},
    {"enabled": True, "required_changed_functions": ["choose"], "preserved_functions": ["choose"]},
    {"enabled": False, "required_changed_functions": ["choose"]},
])
def test_invalid_function_config_is_rejected_before_runtime_setup(pilot, monkeypatch, options):
    pilot.config["repair_edits"] = options
    with pytest.raises(ValueError):
        Pilot._runtime_integrity(pilot)
    assert not (pilot.root / "runtime_manifest.json").exists()
    with pytest.raises(ValueError):
        configure_verified_edits(edit_prompt(), options)
    monkeypatch.setattr(pilot, "_runtime_integrity", lambda: Pilot._runtime_integrity(pilot))
    monkeypatch.setattr(pilot, "_service_preflight", lambda: pytest.fail("bad config before service setup"))
    monkeypatch.setattr(pilot, "probe", lambda: pytest.fail("bad config before native probe"))
    monkeypatch.setattr(pilot, "_call", lambda *a, **k: pytest.fail("bad config before provider"))
    with pytest.raises(ValueError):
        pilot.generate()
    assert pilot.session.budget["provider_calls"] == pilot.session.budget["episodes"] == 0


def test_empty_function_lists_leave_existing_prompt_and_receipt_identical():
    default, empty = edit_prompt(), edit_prompt()
    configure_verified_edits(default, {"enabled": True})
    configure_verified_edits(empty, {"enabled": True, "required_changed_functions": [], "preserved_functions": []})
    assert default == empty
    proposal = {"base_source_sha256": default["current_repair_target"]["source_sha256"],
                "edits": [{"old": "first = 1", "new": "first = 3"}]}
    assert apply_verified_edit_proposal(proposal, default) == apply_verified_edit_proposal(proposal, empty)


@pytest.mark.parametrize("outcome", ["changed", "unchanged", "preserved_changed", "base_missing"])
def test_function_contract_crosses_real_roles_and_rejects_before_revision_without_waiving_costs(
        pilot, monkeypatch, outcome):
    from fede.providers.base import GenerationResponse
    from tools.fede import aspire_repair_context
    from tools.fede import run_aspire_task_debug as runner

    source = ('# synthetic source only\nmarker = 0\n'
              'def choose(value):\n    """Original documentation."""\n    return value + 1\n'
              'def retain(value):\n    return value > 0\n')
    target = {"program": source, "source_sha256": sha(source), "campaign": str(pilot.root),
              "revision_id": "fixture", "evidence_ids": [], "selection_reasons": ["latest_revision_first_seed"]}
    edit = {"old": "value + 1", "new": "value + 2"}
    if outcome == "unchanged":
        edit = {"old": "Original documentation.", "new": "Only a documentation change."}
    edits = [edit]
    if outcome == "preserved_changed":
        edits.append({"old": "value > 0", "new": "value >= 0"})
    proposal = {"base_source_sha256": sha(source), "hypothesis": "synthetic edit coverage", "edits": edits,
                # Actor-supplied contract overrides are ignored; only the runner's bound rules apply.
                "required_changed_functions": [], "preserved_functions": []}
    submitted = []

    class Provider:
        def generate(self, request):
            submitted.append(json.loads(request.messages[1]["content"][0]["text"]))
            content = ({"hypothesis": "synthetic plan", "source_repairs": [{"source_sha256": sha(source)}]}
                       if request.metadata["role"] == "public_evidence_planner" else proposal)
            return GenerationResponse(text=json.dumps(content), model_id="fixture",
                usage={"input_tokens": 13, "output_tokens": 7}, latency_s=0.1,
                raw={"usage": {"prompt_tokens": 13, "completion_tokens": 7}, "choices": [{"finish_reason": "stop"}]})

    api = pilot.root / "public_api.txt"
    api.write_text("Synthetic public interface only.")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config.update(repair_edits={"enabled": True,
        "required_changed_functions": ["missing" if outcome == "base_missing" else "choose"],
        "preserved_functions": ["retain"]}, feedback={"repair_source": True},
        planning={"enabled": True, "include_repair_source": True, "current_revision_only": True})
    pilot.config["generation"] = {"max_output_tokens": 100, "provider_timeout_s": 1,
        "thinking_type": "disabled", "model": "fixture", "temperature": 0.2}
    pilot.provider = Provider()
    write_json(pilot.root / "initial_observation/result.json", {"execution_complete": True})
    monkeypatch.setattr(pilot, "_service_preflight", lambda: None)
    monkeypatch.setattr(pilot, "_public_evidence", lambda: ({"image_paths": [], "evidence": []}, []))
    monkeypatch.setattr(aspire_repair_context, "build_repair_targets", lambda *a, **k: [target])
    monkeypatch.setattr(runner, "ensure_key", lambda: None)
    monkeypatch.setattr(pilot, "_worker", lambda *a, **k: pytest.fail("no native execution by edit coverage"))
    directory = pilot.root / "generation/call_000"
    if outcome == "changed":
        identity = pilot.generate()
        application = read_json(directory / "edit_application.json")
        artifact = pilot.root / "revisions" / identity / "program.py"
        coverage = application["function_change_validation"]
        assert coverage["new_source_sha256"] == sha(artifact.read_bytes())
        assert [(row["name"], row["changed"]) for row in coverage["functions"]] == [("choose", True), ("retain", False)]
        assert pilot.session.budget["revisions"] == 1
        # The existing registered-source gate still protects direct evaluation.
        artifact.write_text(artifact.read_text().replace("value + 2", "value + 3"))
        with pytest.raises(ValueError, match="changed after registration"):
            pilot.evaluate(identity, "train", [101])
    else:
        expected = "missing" if outcome == "base_missing" else "retain" if outcome == "preserved_changed" else "choose"
        with pytest.raises(ValueError, match=expected):
            pilot.generate()
        assert pilot.session.budget["revisions"] == 0
        assert not (pilot.root / "revisions").exists()
        assert not (directory / "edit_application.json").exists()
        if outcome != "base_missing":
            error = read_json(directory / "generation_error.json")
            assert error["all_usage_charged"] and not error["robot_policy_execution_started"]
            assert expected in error["error"]
            assert read_json(directory / "model_proposal.json") == proposal
    calls = 0 if outcome == "base_missing" else 2
    assert pilot.session.budget["provider_calls"] == len(submitted) == calls
    assert pilot.session.budget["input_tokens"] == 13 * calls
    assert pilot.session.budget["output_tokens"] == 7 * calls
    assert pilot.session.budget["episodes"] == 0
    if calls:
        planner, actor = [prompt["verified_edit_contract"] for prompt in submitted]
        assert planner == actor
        assert planner["required_changed_functions"] == ["choose"] and planner["preserved_functions"] == ["retain"]
        assert planner["function_change_contract"]["base_source_sha256"] == sha(source)


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("review_enabled", [False, True])
def test_generate_charges_real_call_path_and_preserves_model_edits_before_validation(pilot, monkeypatch, valid, review_enabled):
    from fede.providers.base import GenerationResponse
    from tools.fede import aspire_repair_context
    from tools.fede import run_aspire_task_debug as runner

    source = "# synthetic only\nvalue = 1\nprint(value)\n"
    target = {"program": source, "source_sha256": sha(source), "campaign": str(pilot.root),
              "revision_id": "fixture", "evidence_ids": [], "selection_reasons": ["latest_revision_first_seed"]}
    proposal = {"base_source_sha256": sha(source), "hypothesis": "synthetic repair",
                "edits": [{"old": "value = 1" if valid else "not present", "new": "value = 2"}]}

    class Provider:
        def generate(self, request):
            return GenerationResponse(text=json.dumps(proposal), model_id="fixture",
                usage={"input_tokens": 13, "output_tokens": 7}, latency_s=0.1,
                raw={"usage": {"prompt_tokens": 13, "completion_tokens": 7}, "choices": [{"finish_reason": "stop"}]})

    api = pilot.root / "public_api.txt"
    api.write_text("Synthetic public interface only.")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config.update(repair_edits={"enabled": True}, feedback={"repair_source": True},
                        planning={"current_revision_only": True})
    if review_enabled:
        from tools.fede import aspire_public_review

        pilot.config["feedback"].update(public_review_path="fixture-review", public_review_sha256="fixture-hash")
        def load_review(path, digest, **kwargs):
            assert (path, digest) == ("fixture-review", "fixture-hash")
            assert kwargs["repair_targets"][0]["source_sha256"] == target["source_sha256"]
            return ({"evidence_id": "external-review:fixture", "review": {"inference": "synthetic"}},
                    {"review_sha256": "fixture-hash", "physical_validation": False})
        monkeypatch.setattr(aspire_public_review, "load_public_review", load_review)
    pilot.config["generation"] = {"max_output_tokens": 100, "provider_timeout_s": 1,
        "thinking_type": "disabled", "model": "fixture", "temperature": 0.2}
    pilot.provider = Provider()
    write_json(pilot.root / "initial_observation/result.json", {"execution_complete": True})
    monkeypatch.setattr(pilot, "_service_preflight", lambda: None)
    monkeypatch.setattr(pilot, "_public_evidence", lambda: ({"image_paths": [], "evidence": []}, []))
    monkeypatch.setattr(aspire_repair_context, "build_repair_targets", lambda *a, **k: [target])
    monkeypatch.setattr(runner, "ensure_key", lambda: None)
    if valid:
        identity = pilot.generate()
        assert (pilot.root / "revisions" / identity / "program.py").read_text() == source.replace("value = 1", "value = 2")
        assert pilot.session.budget["revisions"] == 1
    else:
        with pytest.raises(ValueError):
            pilot.generate()
        assert pilot.session.budget["revisions"] == 0
        assert (pilot.root / "generation/call_000/generation_error.json").exists()
    assert pilot.session.budget["provider_calls"] == 1
    assert pilot.session.budget["input_tokens"] == 13
    assert pilot.session.budget["output_tokens"] == 7
    assert pilot.session.budget["episodes"] == 0
    assert json.loads((pilot.root / "generation/call_000/model_proposal.json").read_text()) == proposal
    review_receipt = pilot.root / "generation/call_000/public_review_receipt.json"
    assert review_receipt.exists() is review_enabled
    request = json.loads((pilot.root / "generation/call_000/request.json").read_text())
    submitted = json.loads(request["messages"][1]["content"][0]["text"])
    assert ("external_public_review" in submitted) is review_enabled


def test_review_runtime_pin_requires_paired_config_and_unchanged_bytes(pilot):
    api = pilot.root / "api.txt"
    api.write_text("synthetic public API")
    pilot.config["backend"]["public_api_document"] = str(api)
    review = pilot.root / "review.json"
    review.write_text('{"synthetic":true}')
    pilot.config["feedback"] = {"public_review_path": str(review)}
    with pytest.raises(ValueError, match="explicit path and SHA256"):
        Pilot._runtime_integrity(pilot)
    pilot.config["feedback"]["public_review_sha256"] = sha(review.read_bytes())
    Pilot._runtime_integrity(pilot)
    manifest = json.loads((pilot.root / "runtime_manifest.json").read_text())
    assert manifest[str(review)] == sha(review.read_bytes())
    assert any(path.endswith("aspire_public_review.py") for path in manifest)
    review.write_text('{"synthetic":"modified"}')
    with pytest.raises(ValueError, match="content hash differs"):
        Pilot._runtime_integrity(pilot)


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    # Exercise the real learner ledger without starting the simulator or provider.
    run = Pilot.__new__(Pilot)
    run.root = tmp_path
    run.protocol = TaskDebugProtocol("two_arm_handover")
    run.session = TaskDebugSession(tmp_path / "learning", run.protocol)
    run.config = {"execution": {"max_steps": 5000}, "backend": {"timeout_s": 1},
                  "generation": {}, "pilot": {"task": "two_arm_handover"}}
    run.provider = None
    monkeypatch.setattr(run, "_runtime_integrity", lambda: None)
    return run


def revision(pilot, source="print('fixture')"):
    candidate = pilot.session.add_revision(source, "unit-test fixture only")
    directory = pilot.root / "revisions" / candidate.revision_id
    directory.mkdir(parents=True)
    (directory / "program.py").write_text(source + "\n")
    return candidate.revision_id


def record_all(pilot, identity, selection_success=25):
    for seed in range(101, 126):
        path = pilot.root / "revisions" / identity / "train" / f"seed_{seed:03d}"
        path.mkdir(parents=True)
        write_json(path / "result.json", {"native_success": True, "execution_complete": True})
        pilot.session.record_episode(identity, seed, success=True,
                                     initial_state_hash=f"train-{seed}",
                                     evidence={"path": str(path),
                                               "result_sha256": sha((path / "result.json").read_bytes())})
    pilot.session.consider_revision(identity)
    for seed in range(126, 151):
        path = pilot.root / "revisions" / identity / "selection" / f"seed_{seed:03d}"
        path.mkdir(parents=True)
        write_json(path / "result.json", {"native_success": seed < 126 + selection_success,
                                          "execution_complete": True})
        pilot.session.record_episode(identity, seed, "selection",
                                     success=seed < 126 + selection_success,
                                     initial_state_hash=f"selection-{seed}",
                                     evidence={"path": str(path),
                                               "result_sha256": sha((path / "result.json").read_bytes())})
    pilot.session.select_revision(identity)
    summary = {"revision_id": identity, "partition": "selection", "total": 25,
               "successes": selection_success, "success_rate": selection_success / 25,
               "execution_complete": 25}
    write_json(pilot.root / "revisions" / identity / "selection_summary.json", summary)


def synthetic_worker(request, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    result = {"native_success": True, "execution_complete": True,
              "initial_state_hash": f"state-{request['seed']}", "steps_executed": 7,
              "wall_duration_s": 0.5, "infrastructure_failure": False}
    write_json(directory / "launch_request.json", request)
    write_json(directory / "result.json", result)
    return result


def test_long_debug_trace_prioritizes_terminal_frames_and_labels_images(tmp_path):
    frames = {"before": "before.png", **{f"call-{i}": f"call-{i}.png" for i in range(20)},
              "after": "after.png"}
    for value in frames.values():
        (tmp_path / value).write_bytes(value.encode())
    paths = public_images({"images": frames}, tmp_path)
    parts, receipt = image_content(paths, max_images=3)
    assert [Path(row["path"]).name for row in receipt] == ["after.png", "before.png", "call-19.png"]
    assert [part["type"] for part in parts] == ["text", "image_url"] * 3
    assert "after.png" in parts[0]["text"]


def test_saved_provider_usage_recovers_once_even_after_holdout_seal(pilot):
    response = pilot.root / "generation/call_000/response.json"
    write_json(response, {"usage": {"input_tokens": 17, "output_tokens": 5}, "latency_s": 0.3})
    pilot._recover_costs()
    pilot._recover_costs()
    assert pilot.session.budget["input_tokens"] == 17
    assert pilot.session.budget["output_tokens"] == 5
    identity = revision(pilot)
    record_all(pilot, identity)
    pilot.freeze(identity)
    pilot._recover_costs()
    assert pilot.session.budget["input_tokens"] == 17


def test_planning_and_implementation_usage_both_recover_exactly_once(pilot):
    for relative, tokens in (("generation/call_000/planning/response.json", 11),
                             ("generation/call_000/response.json", 7)):
        write_json(pilot.root / relative, {"usage": {"input_tokens": tokens, "output_tokens": 3},
                                           "latency_s": 0.2})
    pilot._recover_costs()
    pilot._recover_costs()
    assert pilot.session.budget["input_tokens"] == 18
    assert pilot.session.budget["output_tokens"] == 6


def test_planning_failure_recovers_conservative_cost_without_retry(pilot):
    write_json(pilot.root / "generation/call_000/planning/provider_error.json", {
        "conservative_budget_charge": {"input_tokens": 23, "output_tokens": 51, "wall_seconds": 1}})
    pilot._recover_costs()
    pilot._recover_costs()
    assert pilot.session.budget["output_tokens"] == 51


def test_duplicate_gate_compares_ast_and_requires_measured_completed_trial(pilot):
    identity = revision(pilot, "value = 1\nprint(value)")
    assert pilot._duplicate_policy("value=1;print(value)") is None
    result_path = pilot.root / "revisions" / identity / "train/seed_101/result.json"
    write_json(result_path, {"execution_complete": False, "native_success": False})
    assert pilot._duplicate_policy("# formatting only\nvalue=1;print(value)") is None
    write_json(result_path, {"execution_complete": True, "native_success": False})
    pilot.session.record_episode(identity, 101, success=False, initial_state_hash="fixture",
        evidence={"path": str(result_path.parent), "result_sha256": sha(result_path.read_bytes())})
    duplicate = pilot._duplicate_policy("# formatting only\nvalue=1;print(value)")
    assert duplicate["type"] == "DuplicateMeasuredPolicy"
    assert duplicate["physical_execution_started"] is False
    assert pilot._duplicate_policy("value=2;print(value)") is None


def test_duplicate_gate_does_not_reject_new_perception_experiment(pilot, tmp_path):
    old = tmp_path / "old_perception"
    old.mkdir()
    (old / "config.toml").write_text('[perception]\nbackend="old"\n')
    session = TaskDebugSession(old / "learning", TaskDebugProtocol("two_arm_handover"))
    registered = session.add_revision("print('same program')", "synthetic fixture")
    program = old / "revisions" / registered.revision_id / "program.py"
    program.parent.mkdir(parents=True)
    program.write_text(registered.source + "\n")
    result_path = program.parent / "train/seed_101/result.json"
    write_json(result_path, {"execution_complete": True})
    session.record_episode(registered.revision_id, 101, success=False, initial_state_hash="fixture",
        evidence={"path": str(result_path.parent), "result_sha256": sha(result_path.read_bytes())})
    pilot.previous_roots = [old]
    pilot.config["perception"] = {"backend": "new"}
    assert pilot._duplicate_policy(program.read_text()) is None
    pilot.config["perception"] = {"backend": "old"}
    assert pilot._duplicate_policy(program.read_text())["previous_program"] == str(program)
    pilot.config["pointing"] = {"enabled": True, "model_revision": "new"}
    assert pilot._duplicate_policy(program.read_text()) is None
    del pilot.config["pointing"]
    program.write_text("print('unregistered edit')\n")
    with pytest.raises(RuntimeError, match="training ledger"):
        pilot._duplicate_policy("print('same program')")


def test_duplicate_gate_ignores_safe_unused_function_edits_but_not_action_changes(pilot):
    pilot.config["feedback"] = {"conservative_fingerprint": True}
    source = "def unused():\n    return 99\ndef active(value):\n    return value + 1\nprint(active(2))"
    identity = revision(pilot, source)
    result_path = pilot.root / "revisions" / identity / "train/seed_101/result.json"
    write_json(result_path, {"execution_complete": True, "native_success": False})
    pilot.session.record_episode(identity, 101, success=False, initial_state_hash="fixture",
        evidence={"path": str(result_path.parent), "result_sha256": sha(result_path.read_bytes())})
    cleaned = "def active(value):\n    return value + 1\nprint(active(2))"
    result = pilot._duplicate_policy(cleaned)
    assert result["type"] == "DuplicateMeasuredPolicy"
    assert result["comparison"] == "conservative_python_ast_normalization"
    assert result["physical_execution_started"] is False
    assert pilot._duplicate_policy(cleaned.replace("active(2)", "active(3)")) is None


def test_new_perception_requires_declaration_and_preserves_all_costs(tmp_path, monkeypatch):
    import tools.fede.run_aspire_task_debug as module

    old = tmp_path / "old"
    old.mkdir()
    (old / "config.toml").write_text('[backend]\naspire_commit="same"\nrobosuite_commit="same"\n'
                                   '[perception]\nbackend="old"\n')
    costs = {"input_tokens": 1000, "output_tokens": 50, "provider_calls": 3, "episodes": 7}
    monkeypatch.setattr(module, "validate_output", lambda output, **kw: Path(output))
    monkeypatch.setattr(module, "load_previous_development", lambda *a: (
        {"previous_root": str(old), "all_previous_costs": costs}, [old], {"task": "two_arm_handover"}))
    text = ('[pilot]\ntask="two_arm_handover"\nmax_revisions=32\nmax_episodes=450\n'
            '[backend]\naspire_commit="same"\nrobosuite_commit="same"\n'
            '[generation]\nmodel="fixture"\n[budget]\nmax_llm_calls=48\n'
            'max_input_tokens=2000000\nmax_output_tokens=500000\n'
            '[perception]\nbackend="new"\n[development]\nprevious_campaign=' + json.dumps(str(old)) + '\n')
    config = tmp_path / "candidate.toml"
    config.write_text(text)
    with pytest.raises(ValueError, match="perception change"):
        Pilot(tmp_path / "undeclared", config)
    config.write_text(text + 'perception_change_reason="Explicit license-compatible replacement"\n')
    run = Pilot(tmp_path / "declared", config)
    assert run.protocol.max_input_tokens == 2_000_000
    assert run.protocol.max_output_tokens == 500_000
    assert run.session.budget["input_tokens"] == 1000
    assert run.session.budget["episodes"] == 7
    again = Pilot(run.root)
    assert again.session.budget == run.session.budget
    transition = json.loads((run.root / "perception_transition.json").read_text())
    assert transition["previous_costs_retained"] and not transition["previous_scores_pooled_with_current"]


def test_temporal_detail_roots_require_matching_registered_perception(pilot, tmp_path, monkeypatch):
    import tools.fede.aspire_temporal_evidence as module

    old, same = tmp_path / "other_backend", tmp_path / "same_backend"
    for path, backend in ((old, "old"), (same, "current")):
        path.mkdir()
        (path / "config.toml").write_text(f'[perception]\nbackend="{backend}"\n')
    pilot.previous_roots = [old, same]
    pilot.config.update(perception={"backend": "current"}, feedback={"temporal": True})
    seen = {}

    def build(roots, *, max_chars, temporal_campaign_roots):
        seen.update(roots=roots, detailed=temporal_campaign_roots, max_chars=max_chars)
        return {"image_paths": [], "evidence": []}

    monkeypatch.setattr(module, "build_debug_evidence", build)
    pilot._public_evidence()
    assert seen["roots"] == [old, same, pilot.root]
    assert seen["detailed"] == [same, pilot.root]
    assert seen["max_chars"] == 60000
    pilot.config["feedback"]["max_chars"] = 80000
    pilot._public_evidence()
    assert seen["max_chars"] == 80000
    pilot.config["feedback"]["max_chars"] = True
    with pytest.raises(ValueError, match="positive integer"):
        pilot._public_evidence()


def test_projection_compaction_flag_reaches_only_temporal_builder_when_explicit(pilot, monkeypatch):
    from tools.fede import aspire_temporal_evidence

    seen = []
    def build(roots, **options):
        seen.append(options)
        return {"image_paths": [], "evidence": []}
    monkeypatch.setattr(aspire_temporal_evidence, "build_debug_evidence", build)
    pilot.config["feedback"] = {"temporal": True}
    pilot._public_evidence()
    assert "compact_projection_rows" not in seen[-1]
    for value in (True, False):
        pilot.config["feedback"]["compact_projection_rows"] = value
        pilot._public_evidence()
        assert seen[-1]["compact_projection_rows"] is value


@pytest.mark.parametrize("feedback", [
    {"temporal": True, "compact_projection_rows": "true"},
    {"temporal": True, "compact_projection_rows": 1},
    {"temporal": True, "compact_projection_rows": None},
    {"compact_projection_rows": True},
    {"temporal": False, "compact_projection_rows": True},
    {"temporal": 1, "compact_projection_rows": True},
])
def test_projection_bad_config_rejected_before_provider_probe_or_service(pilot, monkeypatch, feedback):
    api = pilot.root / "public_api.txt"
    api.write_text("Synthetic API.")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config["feedback"] = feedback
    monkeypatch.setattr(pilot, "_runtime_integrity", lambda: Pilot._runtime_integrity(pilot))
    monkeypatch.setattr(pilot, "probe", lambda: pytest.fail("invalid config before native probe"))
    monkeypatch.setattr(pilot, "_service_preflight", lambda: pytest.fail("invalid config before service"))
    monkeypatch.setattr(pilot, "_call", lambda *a, **k: pytest.fail("invalid config before provider"))
    with pytest.raises(ValueError, match="compact_projection_rows"):
        pilot.generate()
    assert pilot.session.budget["provider_calls"] == pilot.session.budget["episodes"] == 0


def test_optional_pointing_tool_changes_capability_without_enabling_graspnet(pilot):
    assert "point_prompt_molmo" in pilot._service_capabilities()["unavailable_functions"]
    pilot.config["pointing"] = {"enabled": True, "variant": "MolmoPoint-8B"}
    capability = pilot._service_capabilities()
    assert capability["unavailable_functions"] == ["plan_grasp"]
    assert capability["pointing_backend"] == "MolmoPoint-8B"
    assert "model estimate" in capability["instruction"]


def test_requested_method_cannot_silently_require_an_unavailable_tool(pilot):
    assert pilot._method_requirements() is None
    pilot.config["method"] = {"name": "fresh grounding", "requirements": ["Use a fresh image"],
                              "required_public_tools": ["point_prompt_molmo"]}
    with pytest.raises(ValueError, match="unavailable tools"):
        pilot._method_requirements()
    pilot.config["pointing"] = {"enabled": True, "variant": "MolmoPoint-8B"}
    method = pilot._method_requirements()
    assert method["required_public_tools"] == ["point_prompt_molmo"]
    assert "not validated" in method["status"]
    pilot.config["method"]["required_public_tools"] = ["get_hidden_object_pose"]
    with pytest.raises(ValueError, match="public functions"):
        pilot._method_requirements()


def test_retention_contract_full_schema_reaches_both_roles_and_default_is_unchanged(pilot):
    from tools.fede.aspire_retention_contract import contract_spec
    from tools.fede.aspire_staged_generation import (
        build_implementation_prompt,
        build_planner_prompt,
    )

    pilot.config["method"] = {"name": "retention fixture", "requirements": ["Check retention"],
                              "required_public_tools": ["get_observation"]}
    assert "retention_contract" not in pilot._method_requirements()
    pilot.config["method"]["retention_contract"] = {"enabled": True}
    prompt = {"method_requirements": pilot._method_requirements()}
    planner = build_planner_prompt(prompt)
    actor = build_implementation_prompt(prompt, json.dumps({"hypothesis": "synthetic", "method_alignment": [
        {"public_api": "get_observation", "stage": "fresh observation", "planned_check": "read measurement"}]}),
        plan_id="synthetic")
    for stage in (planner, actor):
        assert stage["method_requirements"]["retention_contract"] == contract_spec()
    pilot.config["method"]["retention_contract"] = {"enabled": False}
    assert "retention_contract" not in pilot._method_requirements()


def configure_retention_generation_fixture(pilot, monkeypatch, programs):
    from fede.providers.base import GenerationResponse
    from tools.fede import run_aspire_task_debug as runner

    pending = iter(programs)
    class Provider:
        def generate(self, request):
            value = next(pending)
            proposal = value if isinstance(value, dict) else {"program": value, "hypothesis": "synthetic only"}
            return GenerationResponse(text=json.dumps(proposal),
                model_id="fixture", usage={"input_tokens": 13, "output_tokens": 7}, latency_s=0.1,
                raw={"usage": {"prompt_tokens": 13, "completion_tokens": 7},
                     "choices": [{"finish_reason": "stop"}]})
    api = pilot.root / "public_api.txt"
    api.write_text("Synthetic public interface only.")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config["generation"] = {"max_output_tokens": 100, "provider_timeout_s": 1,
        "thinking_type": "disabled", "model": "fixture", "temperature": 0.2}
    pilot.config["method"] = {"name": "retention fixture", "requirements": ["Check retention"],
        "required_public_tools": ["get_observation"], "retention_contract": {"enabled": True}}
    pilot.provider = Provider()
    write_json(pilot.root / "initial_observation/result.json", {"execution_complete": True})
    monkeypatch.setattr(pilot, "_service_preflight", lambda: None)
    monkeypatch.setattr(pilot, "_public_evidence", lambda: ({"image_paths": [], "evidence": []}, []))
    monkeypatch.setattr(runner, "ensure_key", lambda: None)


RETENTION_REJECTED_SOURCE = '''def classify_retention(evidence):
    return "held"
def main():
    observation = get_observation()
    return classify_retention(observation)
main()
'''

RETENTION_PASSING_SOURCE = '''def classify_retention(evidence):
    if not all(evidence.get(k) is True for k in
               ("baseline_valid", "localization_valid", "identity_consistent", "fresh")):
        return "uncertain"
    before = evidence["object_before"]
    after = evidence["object_after"]
    motion = [sum((b - a) ** 2 for a, b in zip(x, y)) ** .5 for x, y in zip(before, after)]
    hand0 = evidence["gripper_before"]["position"]
    hand1 = evidence["gripper_after"]["position"]
    hand_motion = sum((b - a) ** 2 for a, b in zip(hand0, hand1)) ** .5
    return "held" if hand_motion > 0 and min(motion) > .8 * hand_motion else "lost"
def main():
    observation = get_observation()
    return classify_retention(observation)
main()
'''


def test_retention_rejection_is_registered_charged_and_never_dispatched(pilot, monkeypatch):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_REJECTED_SOURCE])
    def forbidden(*args, **kwargs):
        pytest.fail("retention-rejected controller reached native dispatch")
    monkeypatch.setattr(pilot, "evaluate", forbidden)
    result = pilot.learn_train_screen(max_rounds=1, seeds=[101])
    identity = pilot.session.latest_revision_id
    generated = pilot.root / "generation/call_000"
    revision_path = pilot.root / "revisions" / identity
    assert (generated / "retention_contract_receipt.json").read_bytes() == (
        revision_path / "retention_contract_receipt.json").read_bytes()
    error = read_json(revision_path / "static_error.json")
    assert error["type"] == "RetentionContractRejected"
    assert "empty_jaws_stationary_object" in error["failed_cases"]
    assert error["receipt_sha256"] == sha((generated / "retention_contract_receipt.json").read_bytes())
    assert error["case_results"][0]["returned"] == "held"
    assert pilot.session.budget["provider_calls"] == pilot.session.budget["revisions"] == 1
    assert pilot.session.budget["input_tokens"] == 13 and pilot.session.budget["output_tokens"] == 7
    assert pilot.session.budget["episodes"] == 0
    assert result["rounds"][0]["status"] == "static_screen_failed"


def test_disabled_retention_does_not_call_validator_or_write_receipt(pilot, monkeypatch):
    from tools.fede import aspire_retention_contract

    configure_retention_generation_fixture(pilot, monkeypatch, ["get_observation()"])
    pilot.config["method"]["retention_contract"]["enabled"] = False
    monkeypatch.setattr(aspire_retention_contract, "validate_retention_contract",
                        lambda *a: pytest.fail("disabled contract executed"))
    identity = pilot.generate()
    assert not (pilot.root / "revisions" / identity / "retention_contract_receipt.json").exists()
    assert read_json(pilot.root / "revisions" / identity / "proposal.json")["static_validation"]["passed"]


def test_direct_evaluate_cannot_bypass_failed_contract(pilot, monkeypatch):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_REJECTED_SOURCE])
    identity = pilot.generate()
    monkeypatch.setattr(pilot, "_worker", lambda *a, **k: pytest.fail("rejected source reached native worker"))
    with pytest.raises(ValueError, match="retention contract has not passed"):
        pilot.evaluate(identity, "train", [101])
    assert pilot.session.budget["episodes"] == 0


def test_passed_contract_is_hash_bound_before_direct_evaluate(pilot, monkeypatch):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_PASSING_SOURCE])
    identity = pilot.generate()
    record = pilot.session.get_revision(identity)
    receipt_path = pilot.root / "revisions" / identity / "retention_contract_receipt.json"
    assert record.hypothesis["retention_contract_validation"]["receipt_sha256"] == sha(receipt_path.read_bytes())
    monkeypatch.setattr(pilot, "_worker", synthetic_worker)
    summary = pilot.evaluate(identity, "train", [101])
    assert summary["successes"] == 1  # Synthetic worker outcome, never benchmark evidence.
    receipt = read_json(receipt_path)
    receipt["cases"][0]["result"]["returned"] = "held"
    write_json(receipt_path, receipt)
    monkeypatch.setattr(pilot, "_worker", lambda *a, **k: pytest.fail("tampered receipt reached worker"))
    with pytest.raises(ValueError, match="retention receipt differs"):
        pilot.evaluate(identity, "train", [102])


def test_enabled_contract_module_is_runtime_pinned(pilot):
    api = pilot.root / "public_api.txt"
    api.write_text("synthetic API")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config["method"] = {"retention_contract": {"enabled": True}}
    Pilot._runtime_integrity(pilot)
    manifest = read_json(pilot.root / "runtime_manifest.json")
    assert any(path.endswith("aspire_retention_contract.py") for path in manifest)
    pilot.config["method"]["retention_contract"]["enabled"] = False
    with pytest.raises(ValueError, match="runtime changed"):
        Pilot._runtime_integrity(pilot)


@pytest.mark.parametrize("passing", [False, True])
def test_retention_and_static_repair_allow_existing_campaign_storage_alias(pilot, monkeypatch, passing):
    program = RETENTION_PASSING_SOURCE if passing else RETENTION_REJECTED_SOURCE
    configure_retention_generation_fixture(pilot, monkeypatch, [program])
    alias = pilot.root.parent / (pilot.root.name + "_storage_alias")
    alias.symlink_to(pilot.root, target_is_directory=True)
    pilot.root = alias
    identity = pilot.generate()
    if passing:
        assert pilot._revision_source(identity) == program + "\n"
    else:
        target = pilot._static_failure_repair_target(30000)
        assert target["revision_id"] == identity
        assert target["static_error_path"].endswith("generation/call_000/static_error.json")
        assert target["program"] == program + "\n"


def test_retention_receipt_redirect_below_campaign_root_is_rejected(pilot, monkeypatch):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_PASSING_SOURCE])
    identity = pilot.generate()
    path = pilot.root / "revisions" / identity / "retention_contract_receipt.json"
    moved = pilot.root / "redirected_receipt.json"
    path.rename(moved)
    path.symlink_to(moved)
    with pytest.raises(ValueError, match="missing or redirected"):
        pilot._revision_source(identity)


def test_static_repair_uses_current_exact_generation_and_supplies_failure_next_round(pilot, monkeypatch):
    from tools.fede import aspire_repair_context

    configure_retention_generation_fixture(pilot, monkeypatch,
        [RETENTION_REJECTED_SOURCE, RETENTION_REJECTED_SOURCE.replace('"held"', '"uncertain"')])
    # An older occupied generation folder must never become this revision's validator source.
    write_json(pilot.root / "generation/call_000/static_error.json", {"error": "UNRELATED OLD ERROR"})
    first = pilot.generate()
    pilot.config.update(feedback={"repair_source": True, "allow_static_failure_repair": True},
                        planning={"current_revision_only": True})
    target = pilot._static_failure_repair_target(30000)
    assert target["revision_id"] == first
    assert target["static_error_path"].endswith("generation/call_001/static_error.json")
    monkeypatch.setattr(aspire_repair_context, "build_repair_targets", lambda *a, **k:
                        pytest.fail("native targets replaced a current rejected source"))
    second = pilot.generate()
    assert second != first
    submitted = json.loads(read_json(pilot.root / "generation/call_002/request.json")["messages"][1]["content"][0]["text"])
    assert submitted["current_repair_target"]["revision_id"] == first
    assert submitted["repair_targets"][0]["program"] == RETENTION_REJECTED_SOURCE + "\n"
    validation = submitted["history"]["revisions"][-1]["static_validation"]
    assert validation["error"]["failed_cases"]
    assert pilot.session.budget["episodes"] == 0


def test_contract_rejected_source_can_be_repaired_by_real_verified_edit_path(pilot, monkeypatch):
    from tools.fede import aspire_repair_context

    edits = {"base_source_sha256": sha(RETENTION_REJECTED_SOURCE + "\n"),
             "edits": [{"old": 'return "held"', "new": 'return "uncertain"'}],
             "hypothesis": "synthetic semantic edit"}
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_REJECTED_SOURCE, edits])
    first = pilot.generate()
    pilot.config.update(feedback={"repair_source": True, "allow_static_failure_repair": True},
                        planning={"current_revision_only": True}, repair_edits={"enabled": True})
    monkeypatch.setattr(aspire_repair_context, "build_repair_targets", lambda *a, **k:
                        pytest.fail("static source lost in verified edit repair"))
    second = pilot.generate()
    assert read_json(pilot.root / "generation/call_001/model_proposal.json")["edits"] == edits["edits"]
    application = read_json(pilot.root / "generation/call_001/edit_application.json")
    assert application["base_source_sha256"] == sha((pilot.root / "revisions" / first / "program.py").read_bytes())
    error = read_json(pilot.root / "revisions" / second / "static_error.json")
    assert error["failed_cases"] == ["boundary_qpos_positive_comotion", "short_probe_positive_comotion"]
    assert pilot.session.budget["provider_calls"] == pilot.session.budget["revisions"] == 2
    assert pilot.session.budget["episodes"] == 0


@pytest.mark.parametrize("corruption", ["provenance", "source", "error", "receipt", "episode"])
def test_static_repair_rejects_mismatched_source_error_and_receipt(pilot, monkeypatch, corruption):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_REJECTED_SOURCE])
    identity = pilot.generate()
    directory = pilot.root / "revisions" / identity
    if corruption == "provenance":
        value = read_json(directory / "provenance.json")
        value["generation"] = str(pilot.root / "generation/call_999")
        write_json(directory / "provenance.json", value)
    elif corruption == "source":
        (directory / "program.py").write_text("other")
    elif corruption == "error":
        write_json(directory / "static_error.json", {"error": "other"})
    elif corruption == "receipt":
        write_json(directory / "retention_contract_receipt.json", {"passed": True})
    else:
        write_json(directory / "train/seed_101/result.json", {"native_success": False})
    with pytest.raises(ValueError):
        pilot._static_failure_repair_target(30000)


def test_latest_nonstatic_source_does_not_inherit_older_static_error(pilot, monkeypatch):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_REJECTED_SOURCE, "get_observation()"])
    first = pilot.generate()
    pilot.config["method"]["retention_contract"]["enabled"] = False
    second = pilot.generate()
    assert first != second
    assert pilot._static_failure_repair_target(30000) is None


def test_closed_parent_latest_native_source_falls_through_instead_of_call_zero_error(pilot, monkeypatch, tmp_path):
    configure_retention_generation_fixture(pilot, monkeypatch, [RETENTION_REJECTED_SOURCE, "get_observation()"])
    pilot.generate()
    pilot.config["method"]["retention_contract"]["enabled"] = False
    pilot.generate()
    parent = pilot.root
    write_json(parent / "stage1_snapshot.json", {"status": "closed_synthetic", "selection_or_test_started": False})
    pilot.root = tmp_path / "next_campaign"
    pilot.session = TaskDebugSession(pilot.root / "learning", pilot.protocol)
    pilot.config["development"] = {"previous_campaign": str(parent)}
    monkeypatch.setattr(pilot, "_repair_compatible_roots", lambda: [parent, pilot.root])
    assert pilot._static_failure_repair_target(30000) is None


def test_tool_mentions_and_definitions_do_not_satisfy_requested_call_syntax():
    required = ["point_prompt_molmo"]
    for source in ["print('point_prompt_molmo(image, query)')", "def point_prompt_molmo():\n    pass"]:
        with pytest.raises(ValueError, match="lacks a direct public-tool call"):
            check_required_public_tools(source, required)
    check_required_public_tools("point_prompt_molmo(image, query)", required)
    # This check deliberately does not claim reachability or successful execution.
    check_required_public_tools("def localize(image):\n    return point_prompt_molmo(image, 'object')", required)


def test_optional_tool_stage_configuration_is_validated_and_copied(pilot):
    pilot.config["method"] = {"name": "staged public observations", "requirements": ["Inspect public returns"],
                              "required_public_tools": ["get_observation"],
                              "required_public_tool_stages": {"get_observation": ["before_action", "after_action"]}}
    method = pilot._method_requirements()
    assert method["required_public_tool_stages"] == {"get_observation": ["before_action", "after_action"]}
    method["required_public_tool_stages"]["get_observation"].clear()
    assert pilot.config["method"]["required_public_tool_stages"]["get_observation"] == ["before_action", "after_action"]


@pytest.mark.parametrize("stages", [None, [], "wrong", {"plan_grasp": ["before_action"]},
                                    {"get_observation": []}, {"get_observation": ["before_action"] * 2},
                                    {"get_observation": [""]}, {"get_observation": ["Before_Action"]},
                                    {"get_observation": ["_before"]}, {"get_observation": ["before_"]},
                                    {"get_observation": ["before action"]}, {"get_observation": [True]}])
def test_invalid_tool_stage_configuration_is_rejected_before_planning(pilot, stages):
    pilot.config["method"] = {"name": "staged public observations", "requirements": ["Inspect public returns"],
                              "required_public_tools": ["get_observation"], "required_public_tool_stages": stages}
    with pytest.raises(ValueError, match="required_public_tool_stages"):
        pilot._method_requirements()


def test_missing_receiver_stage_blocks_actor_message_dispatch(pilot, monkeypatch):
    pilot.config["planning"] = {"enabled": True}
    prompt = {"task": "synthetic stage coverage only", "required_output": {"program": "complete source"},
              "method_requirements": {"name": "two stage method", "requirements": ["inspect candidates"],
                  "required_public_tools": ["plan_grasp"],
                  "required_public_tool_stages": {"plan_grasp": ["giver_target_selection", "receiver_target_selection"]}}}
    calls = []

    def fake_call(messages, directory, *, role, generation_overrides):
        calls.append(role)
        assert role == "public_evidence_planner"
        write_json(directory / "response.json", {"raw": {"choices": [{"finish_reason": "stop"}]}})
        return json.dumps({"hypothesis": "synthetic public test", "method_alignment": [{
            "public_api": "plan_grasp", "stage_id": "giver_target_selection", "required_if_stage_reached": True,
            "stage": "when giver selection is reached", "planned_check": "inspect candidates"}]})

    monkeypatch.setattr(pilot, "_call", fake_call)
    directory = pilot.root / "generation/stage-coverage"
    with pytest.raises(ValueError, match="no code generation dispatched"):
        pilot._staged_messages(prompt, [], "synthetic public API", directory)
    assert calls == ["public_evidence_planner"]
    assert not (directory / "implementation_prompt.json").exists()
    error = json.loads((directory / "generation_error.json").read_text())
    assert error["type"] == "UnusablePublicPlan" and error["robot_policy_execution_started"] is False
    assert "receiver_target_selection" in error["error"]


def test_pointing_identity_requires_loaded_pinned_adapter_and_cannot_change(pilot, monkeypatch):
    import tools.fede.run_aspire_task_debug as module

    script = pilot.root / "pointing_service.py"
    script.write_text("# synthetic adapter fixture\n")
    expected = {"enabled": True, "backend": "molmopoint", "variant": "fixture",
                "model_repository": "fixture/repo", "model_revision": "pinned",
                "checkpoint_sha256": "a" * 64, "service_script": str(script)}
    pilot.config["pointing"] = expected
    actual = {key: value for key, value in expected.items() if key not in {"enabled", "service_script"}}
    actual.update(fully_loaded=True, adapter_sha256=sha(script.read_bytes())[7:],
                  inference={"dtype": "float32"})

    class Opener:
        def open(self, url, timeout):
            assert url == "http://127.0.0.1:8122/metadata"
            return io.BytesIO(json.dumps(actual).encode())

    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *a: Opener())
    pilot._verify_pointing_identity()
    pilot._verify_pointing_identity()
    actual["inference"] = {"dtype": "changed"}
    with pytest.raises(ValueError, match="changed during"):
        pilot._verify_pointing_identity()
    actual["fully_loaded"] = False
    with pytest.raises(ValueError, match="complete verified weights"):
        pilot._verify_pointing_identity()
    actual["fully_loaded"] = True
    actual["adapter_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="adapter differs"):
        pilot._verify_pointing_identity()
    actual["model_revision"] = "unregistered"
    with pytest.raises(ValueError, match="model_revision"):
        pilot._verify_pointing_identity()


def test_pointing_identity_checked_without_segmentation_override(pilot, monkeypatch):
    import tools.fede.run_aspire_task_debug as module

    pilot.config["pointing"] = {"enabled": True}

    class Opener:
        def open(self, url, timeout):
            return io.BytesIO(json.dumps({"paths": {
                "/ik": {}, "/segment": {}, "/v1/chat/completions": {}}}).encode())

    def reject():
        raise ValueError("pointing fixture identity rejected")

    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *a: Opener())
    monkeypatch.setattr(pilot, "_verify_pointing_identity", reject)
    with pytest.raises(ValueError, match="pointing fixture identity rejected"):
        pilot._service_preflight()
    attempt = pilot.root / "new_attempt"
    with pytest.raises(ValueError, match="pointing fixture identity rejected"):
        pilot._worker({"probe": False}, attempt)
    assert not attempt.exists()


def test_failed_provider_usage_is_unknown_charged_once_and_preserved(pilot, monkeypatch):
    import tools.fede.run_aspire_task_debug as module

    calls = []

    class FailedProvider:
        def generate(self, request):
            calls.append(request)
            raise ConnectionError("transport unavailable")

    pilot.provider = FailedProvider()
    pilot.config["generation"] = {"max_output_tokens": 100, "provider_timeout_s": 1,
                                  "thinking_type": "disabled", "model": "test-only",
                                  "temperature": 0.2}
    monkeypatch.setattr(module, "ensure_key", lambda: None)
    directory = pilot.root / "generation/call_000"
    messages = [{"role": "user", "content": "synthetic fixture"}]
    with pytest.raises(ConnectionError, match="transport unavailable"):
        pilot._call(messages, directory, role="actor")
    error = json.loads((directory / "provider_error.json").read_text())
    assert error["token_usage"] == "unknown: no provider receipt"
    assert pilot.session.budget["provider_calls"] == 1
    assert pilot.session.budget["input_tokens"] > 4096
    assert pilot.session.budget["output_tokens"] == 100
    before = pilot.session.budget
    pilot._recover_costs()
    assert pilot.session.budget == before
    with pytest.raises(ValueError, match="immutable"):
        pilot._call(messages, directory, role="actor")
    assert len(calls) == 1
    assert json.loads((directory / "provider_error.json").read_text()) == error


def test_saved_observation_probe_is_charged_once_and_has_a_physical_root(pilot):
    directory = pilot.root / "initial_observation"
    synthetic_worker({"seed": 101}, directory)
    pilot._recover_costs()
    original = read_record = json.loads((directory / "physical_episode.json").read_text())
    pilot._recover_costs()
    assert json.loads((directory / "physical_episode.json").read_text()) == original
    assert read_record["parent_attempt_id"] is None
    assert not read_record["included_in_policy_success_denominator"]
    assert pilot.session.budget["episodes"] == 1
    assert pilot.session.budget["sim_steps"] == 7


def test_evaluation_resume_does_not_repeat_or_double_charge(pilot, monkeypatch):
    identity = revision(pilot)
    calls = []

    def worker(request, directory):
        if (Path(directory) / "result.json").exists():
            return json.loads((Path(directory) / "result.json").read_text())
        calls.append(request["seed"])
        return synthetic_worker(request, directory)

    monkeypatch.setattr(pilot, "_worker", worker)
    first = pilot.evaluate(identity, "train", [101])
    budget = pilot.session.budget
    second = pilot.evaluate(identity, "train", [101])
    assert calls == [101] and first == second
    assert pilot.session.budget == budget
    assert budget["episodes"] == 1 and budget["sim_steps"] == 7


def test_modified_program_cannot_be_evaluated_as_old_revision(pilot, monkeypatch):
    identity = revision(pilot)
    (pilot.root / "revisions" / identity / "program.py").write_text("print('different')\n")
    calls = []
    monkeypatch.setattr(pilot, "_worker", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="(?i)(program|source|revision|modified|hash|identity)"):
        pilot.evaluate(identity, "train", [101])
    assert not calls


def test_modified_program_cannot_be_frozen_with_old_success_receipts(pilot):
    identity = revision(pilot)
    record_all(pilot, identity)
    (pilot.root / "revisions" / identity / "program.py").write_text("print('unvalidated')\n")
    with pytest.raises(ValueError, match="(?i)(program|source|revision|modified|hash|identity)"):
        pilot.freeze(identity)
    assert not (pilot.root / "sealed_test.json").exists()


def test_training_prompt_evidence_does_not_scan_selection_or_holdout(pilot):
    identity = revision(pilot)
    for partition, text in (("train", "TRAIN_PUBLIC"), ("selection", "PRIVATE_SELECTION")):
        directory = pilot.root / "revisions" / identity / partition / "seed_101"
        directory.mkdir(parents=True)
        write_json(directory / "public_feedback.json", {"stdout": text})
        write_json(directory / "result.json", {"native_success": False})
    held = pilot.root / "sealed_evaluation" / "seed_001"
    held.mkdir(parents=True)
    write_json(held / "public_feedback.json", {"stdout": "PRIVATE_TEST"})
    write_json(held / "result.json", {"native_success": False})
    evidence, _ = pilot._public_evidence()
    serialized = json.dumps(evidence)
    assert "TRAIN_PUBLIC" in serialized
    assert "PRIVATE_SELECTION" not in serialized and "PRIVATE_TEST" not in serialized


def test_selection_tie_cannot_report_unselected_revision_ready(pilot, monkeypatch):
    incumbent = revision(pilot, "print('incumbent')")
    record_all(pilot, incumbent, selection_success=24)
    candidate = revision(pilot, "print('candidate')")
    record_all(pilot, candidate, selection_success=24)
    assert pilot.session.selection_revision_id == incumbent
    monkeypatch.setattr(pilot, "generate", lambda: candidate)
    monkeypatch.setattr(pilot, "evaluate", lambda identity, partition, seeds=None: {
        "successes": 3 if seeds else 25 if partition == "train" else 24,
        "total": len(seeds) if seeds else 25,
        "success_rate": 1 if partition == "train" else 0.96,
        "execution_complete": len(seeds) if seeds else 25})
    result = pilot.learn(1)
    assert result.get("revision_id") != candidate


def test_static_failure_is_retained_without_three_physical_attempts(pilot, monkeypatch):
    candidate = revision(pilot, "import os")
    write_json(pilot.root / "revisions" / candidate / "static_error.json",
               {"type": "ValueError", "error": "unsupported import", "physical_execution_started": False})
    monkeypatch.setattr(pilot, "generate", lambda: candidate)
    monkeypatch.setattr(pilot, "evaluate", lambda *args: pytest.fail("static failure launched a simulator"))
    result = pilot.learn(1)
    assert result["status"] == "round_budget_reached"
    assert pilot.session.budget["episodes"] == 0


def test_first_seed_execution_error_does_not_repeat_the_same_screen(pilot, monkeypatch):
    candidate = revision(pilot)
    calls = []
    monkeypatch.setattr(pilot, "generate", lambda: candidate)

    def failed_evaluation(identity, partition, seeds=None):
        calls.append(seeds)
        write_json(pilot.root / "revisions" / identity / "train/seed_101/result.json",
                   {"error": {"type": "AttributeError", "message": "synthetic runtime capability error"}})
        return {"successes": 0, "total": 1}

    monkeypatch.setattr(pilot, "evaluate", failed_evaluation)
    pilot.learn(1)
    assert calls == [[101]]


@pytest.mark.parametrize("invalid_kind", ["incomplete", "initial_state_collision", "missing_state_hash",
                                          "duplicate_test_state"])
def test_invalid_holdout_cannot_claim_exceeding_paper(pilot, monkeypatch, invalid_kind):
    identity = revision(pilot)
    record_all(pilot, identity)
    pilot.freeze(identity)

    def worker(request, directory):
        result = synthetic_worker(request, directory)
        if request["seed"] == 1:
            if invalid_kind == "incomplete":
                result["execution_complete"] = False
            elif invalid_kind == "initial_state_collision":
                result["initial_state_hash"] = "train-101"
            elif invalid_kind == "duplicate_test_state":
                result["initial_state_hash"] = "state-2"
            else:
                result["initial_state_hash"] = None
        write_json(Path(directory) / "result.json", result)
        return result

    monkeypatch.setattr(pilot, "_worker", worker)
    result = pilot.test()
    assert result["planned_denominator"] == 100
    assert result["numerically_above_paper"] is False


def test_incomplete_holdout_preserves_planned_denominator(pilot, monkeypatch):
    identity = revision(pilot)
    record_all(pilot, identity)
    pilot.freeze(identity)
    def failed_worker(request, directory):
        result = {"native_success": False, "execution_complete": False,
                  "infrastructure_failure": True, "initial_state_hash": None}
        write_json(Path(directory) / "result.json", result)
        return result

    monkeypatch.setattr(pilot, "_worker", failed_worker)
    result = pilot.test()
    assert result["planned_denominator"] == 100
    assert result["observed"] == 1 and result["success_rate_planned"] == 0
    assert result["numerically_above_paper"] is False


def test_changed_test_result_cannot_be_used_on_resume(pilot, monkeypatch):
    identity = revision(pilot)
    record_all(pilot, identity)
    pilot.freeze(identity)
    monkeypatch.setattr(pilot, "_worker", synthetic_worker)
    assert pilot.test()["numerically_above_paper"] is True
    path = pilot.root / "sealed_evaluation/seed_001/result.json"
    result = json.loads(path.read_text())
    result["native_success"] = False
    write_json(path, result)
    with pytest.raises(ValueError, match="sealed test result"):
        pilot.test()


def test_perception_identity_is_pinned_and_cannot_drift(pilot, monkeypatch):
    from types import SimpleNamespace

    import tools.fede.run_aspire_task_debug as module

    expected = {"backend": "sam3-litetext", "variant": "LiteText-L-16",
                "model_repository": "fixture/model", "model_revision": "fixture-revision",
                "model_filename": "fixture.pt", "source_commit": "fixture-commit"}
    pilot.config["perception"] = expected
    actual = {**expected, "checkpoint_sha256": "a" * 64, "fully_loaded": True}
    monkeypatch.setattr(module.urllib.request, "build_opener", lambda *args: SimpleNamespace(
        open=lambda *args, **kwargs: io.BytesIO(json.dumps(actual).encode())))
    pilot._verify_perception_identity()
    pilot._verify_perception_identity()
    actual["checkpoint_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="checkpoint changed"):
        pilot._verify_perception_identity()
    actual["checkpoint_sha256"] = "a" * 64
    actual["fully_loaded"] = False
    with pytest.raises(ValueError, match="complete verified weights"):
        pilot._verify_perception_identity()


def test_parent_log_is_sealed_after_write_and_checked_on_resume(pilot):
    from fede_runtime.permissions import campaign_information_access
    from tools.fede.aspire_service_protocol import worker_tool_settings

    directory = pilot.root / "attempt"
    access = campaign_information_access(pilot.config)
    request = {"seed": 101, "tool_services": worker_tool_settings(pilot.config),
        **{k: access[k] for k in ("agent_profile", "program_privilege", "prompt_privilege")}}
    synthetic_worker(request, directory)
    (directory / "launcher.log").write_text("completed child output\n")
    pilot._seal_launcher(directory)
    assert pilot._worker(request, directory)["native_success"]
    (directory / "launcher.log").write_text("changed after sealing\n")
    with pytest.raises(ValueError, match="parent-owned launch evidence"):
        pilot._worker(request, directory)


@pytest.mark.parametrize("crash_at", ["marker", "state_write"])
def test_crash_between_record_and_costs_resumes_exactly_once(pilot, monkeypatch, crash_at):
    import tools.fede.run_aspire_task_debug as module

    identity = revision(pilot)

    def worker(request, directory):
        path = Path(directory) / "result.json"
        return json.loads(path.read_text()) if path.exists() else synthetic_worker(request, directory)

    monkeypatch.setattr(pilot, "_worker", worker)
    original_write = module.write_json
    original_save = pilot.session._save
    crashed = False

    def interrupted_write(path, value):
        nonlocal crashed
        if crash_at == "marker" and Path(path).name == "session_record.json" and not crashed:
            crashed = True
            raise RuntimeError("injected interruption after immutable episode record")
        return original_write(path, value)

    def interrupted_save():
        nonlocal crashed
        if crash_at == "state_write" and pilot.session.budget["episodes"] > 0 and not crashed:
            crashed = True
            raise RuntimeError("injected interruption before atomic state persistence")
        return original_save()

    monkeypatch.setattr(module, "write_json", interrupted_write)
    monkeypatch.setattr(pilot.session, "_save", interrupted_save)
    with pytest.raises(RuntimeError, match="injected interruption"):
        pilot.evaluate(identity, "train", [101])
    pilot.evaluate(identity, "train", [101])
    assert pilot.session.budget["episodes"] == 1
    assert pilot.session.budget["sim_steps"] == 7
    assert len(pilot.session.episodes) == 1


def test_sealed_test_seed_manifest_cannot_be_changed_to_repeat_easy_seed(pilot, monkeypatch):
    identity = revision(pilot)
    record_all(pilot, identity)
    pilot.freeze(identity)
    path = pilot.root / "sealed_test.json"
    manifest = json.loads(path.read_text())
    manifest["test_seeds"] = [1] * 100
    path.write_text(json.dumps(manifest))
    calls = []
    monkeypatch.setattr(pilot, "_worker", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="(?i)(seed|manifest|seal|identity|changed)"):
        pilot.test()
    assert not calls


def test_identity_paths_with_key_like_substrings_are_not_scrubbed(tmp_path, monkeypatch):
    run = Pilot.__new__(Pilot)
    run.root = tmp_path / "task-debug-runner-audit"
    run.root.mkdir()
    run.protocol = TaskDebugProtocol("two_arm_handover")
    run.session = TaskDebugSession(run.root / "learning", run.protocol)
    run.config = {"execution": {"max_steps": 5000}, "backend": {"timeout_s": 1}}
    monkeypatch.setattr(run, "_runtime_integrity", lambda: None)
    identity = revision(run)

    def worker(request, directory):
        path = Path(directory) / "result.json"
        return json.loads(path.read_text()) if path.exists() else synthetic_worker(request, directory)

    monkeypatch.setattr(run, "_worker", worker)
    run.evaluate(identity, "train", [101])
    run.evaluate(identity, "train", [101])
    assert run.session.budget["episodes"] == 1


def test_generate_omits_valid_old_review_on_second_source_and_preserves_call_costs(pilot, monkeypatch):
    from fede.providers.base import GenerationResponse
    from tools.fede import aspire_repair_context
    from tools.fede import run_aspire_task_debug as runner
    from tools.fede.aspire_public_review import SOURCE_SCHEMA

    source = "value = 1\nprint(value)\n"
    initial = pilot.root / "revisions/r007_0123456789ab/program.py"
    initial.parent.mkdir(parents=True)
    initial.write_text(source)
    attempt = initial.parent / "train/seed_101"
    write_json(attempt / "public_feedback.json", {"calls": [{"outputs": 7}]})
    write_json(attempt / "result.json", {"execution_complete": True, "native_success": False})
    ref = lambda path: {"path": str(path), "sha256": sha(path.read_bytes())}
    review_path = pilot.root / "review.json"
    write_json(review_path, {"schema": SOURCE_SCHEMA, "scope": "synthetic public evidence",
        "revision_id": initial.parent.name, "seed": 101, "source": ref(initial),
        "public_feedback": ref(attempt / "public_feedback.json"), "result": ref(attempt / "result.json"),
        "public_returns": [{"pointer": "/calls/0/outputs", "role": "public", "value": 7}],
        "reconstruction": {"claim": "OLD_REVIEW_CLAIM"}, "retention_context": {},
        "secondary_state_issue": {}, "limitations": []})
    target = {"program": source, "source_path": str(initial), "source_sha256": sha(initial.read_bytes()),
              "campaign": str(pilot.root), "revision_id": initial.parent.name, "evidence_ids": [],
              "selection_reasons": ["latest_revision_first_seed"]}
    calls = []

    class Provider:
        def generate(self, request):
            calls.append(request)
            number = len(calls)
            proposal = {"base_source_sha256": target["source_sha256"], "hypothesis": "synthetic repair",
                        "edits": [{"old": f"value = {number}", "new": f"value = {number + 1}"}]}
            return GenerationResponse(text=json.dumps(proposal), model_id="fixture",
                usage={"input_tokens": 13, "output_tokens": 7}, latency_s=0.1,
                raw={"usage": {"prompt_tokens": 13, "completion_tokens": 7}, "choices": [{"finish_reason": "stop"}]})

    api = pilot.root / "public_api.txt"
    api.write_text("Synthetic public interface only.")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config.update(repair_edits={"enabled": True},
        feedback={"repair_source": True, "public_review_path": str(review_path),
                  "public_review_sha256": sha(review_path.read_bytes()), "public_review_policy": "matching_source_only"},
        planning={"current_revision_only": True})
    pilot.config["generation"] = {"max_output_tokens": 100, "provider_timeout_s": 1,
        "thinking_type": "disabled", "model": "fixture", "temperature": 0.2}
    pilot.provider = Provider()
    write_json(pilot.root / "initial_observation/result.json", {"execution_complete": True})
    monkeypatch.setattr(pilot, "_service_preflight", lambda: None)
    monkeypatch.setattr(pilot, "_public_evidence", lambda: ({"image_paths": [], "evidence": []}, []))
    monkeypatch.setattr(aspire_repair_context, "build_repair_targets", lambda *a, **k: [target])
    monkeypatch.setattr(runner, "ensure_key", lambda: None)
    first = pilot.generate()
    current = pilot.root / "revisions" / first / "program.py"
    target.update(program=current.read_text(), source_path=str(current), source_sha256=sha(current.read_bytes()),
                  revision_id=first)
    pilot.generate()
    for index, expected in enumerate((True, False)):
        directory = pilot.root / "generation" / f"call_{index:03d}"
        submitted = json.loads(read_json(directory / "request.json")["messages"][1]["content"][0]["text"])
        receipt = read_json(directory / "public_review_receipt.json")
        assert ("external_public_review" in submitted) is expected
        assert receipt["injected"] is expected
        assert receipt["status"] == ("applied" if expected else "skipped_source_mismatch")
    assert pilot.session.budget["provider_calls"] == len(calls) == 2
    assert pilot.session.budget["input_tokens"] == 26 and pilot.session.budget["output_tokens"] == 14
    assert pilot.session.budget["revisions"] == 2 and pilot.session.budget["episodes"] == 0


@pytest.mark.parametrize("max_rounds,seeds", [(0, [101]), (4, [101]), (True, [101]), (1, None),
                                            (1, []), (1, [101, 102]), (1, [100]), (1, [126]), (1, [True])])
def test_train_screen_rejects_implicit_or_expanded_scope_before_work(pilot, monkeypatch, max_rounds, seeds):
    monkeypatch.setattr(pilot, "generate", lambda: pytest.fail("must reject before generation"))
    with pytest.raises(ValueError, match="learn-screen requires"):
        pilot.learn_train_screen(max_rounds, seeds)


@pytest.mark.parametrize("seed", [101, 125])
def test_train_screen_iterates_only_requested_seed_and_stops_on_native_success(pilot, monkeypatch, seed):
    generated, evaluated = [], []

    def generate():
        identity = revision(pilot, f"print({len(generated)})")
        generated.append(identity)
        return identity

    def evaluate(identity, partition, seeds):
        evaluated.append((identity, partition, seeds))
        success = len(evaluated) == 2
        write_json(pilot.root / "revisions" / identity / "train" / f"seed_{seed:03d}/result.json",
                   {"execution_complete": True, "infrastructure_failure": False, "native_success": success})
        return {"successes": int(success), "execution_complete": 1}

    monkeypatch.setattr(pilot, "generate", generate)
    monkeypatch.setattr(pilot, "evaluate", evaluate)
    result = pilot.learn_train_screen(3, [seed])
    assert result["status"] == "train_screen_success"
    assert len(generated) == len(evaluated) == 2
    assert all(partition == "train" and seeds == [seed] for _, partition, seeds in evaluated)
    assert result["selection_or_test_started"] is False
    state = read_json(pilot.root / "learning/state.json")
    assert not state["selection_decisions"] and state["holdout_seal"] is None


def test_train_screen_static_and_native_failures_consume_rounds_without_expansion(pilot, monkeypatch):
    generated, evaluated = [], []

    def generate():
        identity = revision(pilot, f"print({len(generated)})")
        generated.append(identity)
        if len(generated) == 1:
            write_json(pilot.root / "revisions" / identity / "static_error.json", {"error": "synthetic"})
        return identity

    def evaluate(identity, partition, seeds):
        evaluated.append((partition, seeds))
        write_json(pilot.root / "revisions" / identity / "train/seed_101/result.json",
                   {"execution_complete": True, "infrastructure_failure": False, "native_success": False,
                    "error": {"message": "policy guard failed"}})
        return {"successes": 0, "execution_complete": 1}

    monkeypatch.setattr(pilot, "generate", generate)
    monkeypatch.setattr(pilot, "evaluate", evaluate)
    result = pilot.learn_train_screen(3, [101])
    assert result["status"] == "train_screen_round_budget_reached" and len(generated) == 3
    assert evaluated == [("train", [101]), ("train", [101])]
    assert len(result["rounds"]) == 3


@pytest.mark.parametrize("failure", [ValueError("malformed generation"), RuntimeError("integrity"),
                                    TimeoutError("network timeout")])
def test_train_screen_never_catches_generation_failures(pilot, monkeypatch, failure):
    def generate():
        raise failure
    monkeypatch.setattr(pilot, "generate", generate)
    monkeypatch.setattr(pilot, "evaluate", lambda *a: pytest.fail("no evaluation after generation failure"))
    with pytest.raises(type(failure), match=str(failure)):
        pilot.learn_train_screen(3, [101])


@pytest.mark.parametrize("complete,infrastructure", [(False, True), (False, False), (True, True)])
def test_train_screen_stops_on_infrastructure_or_incomplete_result(pilot, monkeypatch, complete, infrastructure):
    calls = []
    def generate():
        calls.append(1)
        return revision(pilot)
    def evaluate(identity, partition, seeds):
        write_json(pilot.root / "revisions" / identity / "train/seed_101/result.json",
                   {"execution_complete": complete, "infrastructure_failure": infrastructure, "native_success": False})
        return {"successes": 0}
    monkeypatch.setattr(pilot, "generate", generate)
    monkeypatch.setattr(pilot, "evaluate", evaluate)
    with pytest.raises(RuntimeError, match="infrastructure or incomplete"):
        pilot.learn_train_screen(3, [101])
    assert len(calls) == 1


@pytest.mark.parametrize("arguments", [[], ["--seeds", "101,102"], ["--seeds", "126"],
    ["--seeds", "1"], ["--seeds", "bad"], ["--seeds", "101", "--partition", "selection"],
    ["--seeds", "101", "--max-rounds", "4"]])
def test_learn_screen_cli_rejects_invalid_scope_before_initialization(tmp_path, monkeypatch, arguments):
    import tools.fede.run_aspire_task_debug as runner
    monkeypatch.setattr(runner.sys, "argv", ["runner", "learn-screen", "--output", str(tmp_path / "unused"),
                                           "--max-rounds", "3", *arguments])
    monkeypatch.setattr(runner, "Pilot", lambda *a, **k: pytest.fail("invalid CLI must not initialize"))
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert not (tmp_path / "unused").exists()


def test_learn_screen_cli_uses_dedicated_single_seed_driver(tmp_path, monkeypatch, capsys):
    import tools.fede.run_aspire_task_debug as runner
    calls = []
    class ScreenOnly:
        def learn_train_screen(self, rounds, seeds):
            calls.append((rounds, seeds))
            return {"status": "synthetic_screen"}
        def learn(self, *args):
            pytest.fail("screen must not call expanding learner")
    monkeypatch.setattr(runner.sys, "argv", ["runner", "learn-screen", "--output", str(tmp_path),
                                           "--seeds", "125", "--max-rounds", "3"])
    monkeypatch.setattr(runner, "validate_output", lambda output, **kw: output)
    monkeypatch.setattr(runner, "Pilot", lambda *a, **k: ScreenOnly())
    runner.main()
    assert calls == [(3, [125])]
    assert json.loads(capsys.readouterr().out)["status"] == "synthetic_screen"


@pytest.fixture
def experiment_material(tmp_path):
    root = tmp_path / "project"
    campaign = root / "runs/formal"
    common = [{"tool": "open_gripper_arm0", "inputs": {"args": [], "kwargs": {}}},
              {"tool": "move_to_joints_both", "inputs": {"args": [[1.0, 2.0], [3.0, 4.0]]}}]
    attempts, paths = [], []
    for index, actions in enumerate([common + [{"tool": "close_gripper_arm0", "inputs": {"args": []}}], common]):
        identity = f"r{index + 1:03d}_{index:012x}"
        revision = campaign / "revisions" / identity
        revision.mkdir(parents=True)
        source = revision / "program.py"
        source.write_text(f"# synthetic public source {index}\n")
        directory = revision / "train/seed_101"
        feedback, result = directory / "public_feedback.json", directory / "result.json"
        write_json(feedback, {"calls": [actions[0], {"tool": "get_observation", "inputs": {}}, *actions[1:]]})
        write_json(result, {"schema": "fede.aspire.paper-attempt.v1", "task": "two_arm_handover", "seed": 101,
            "probe": False, "program_hash": sha(source.read_bytes()), "execution_complete": True,
            "infrastructure_failure": False, "native_success": False, "error": {"message": "synthetic guard"}})
        ref = lambda p: {"path": str(p), "sha256": sha(p.read_bytes())}
        attempts.append({"campaign": str(campaign), "revision_id": identity, "seed": 101,
                         "source": ref(source), "result": ref(result), "public_feedback": ref(feedback)})
        paths.append({"source": source, "result": result, "public_feedback": feedback})
    path = root / "memory.json"
    return {"root": root, "campaign": campaign, "path": path, "paths": paths,
            "manifest": {"schema": "fede.aspire.experiment_memory_manifest.v1", "attempts": attempts}}


def memory_run(material):
    from tools.fede.run_aspire_task_debug import load_experiment_memory
    write_json(material["path"], material["manifest"])
    return load_experiment_memory(material["path"], sha(material["path"].read_bytes()),
        project_root=material["root"], campaign_roots=[material["campaign"]], task="two_arm_handover")


def test_experiment_memory_derives_short_prefix_without_promoting_hypotheses(experiment_material):
    body, receipt = memory_run(experiment_material)
    assert receipt["attempt_count"] == 2 and receipt["private_or_heldout_read"] is False
    older, newer = body["attempts"]
    assert older["recorded_action_count"] == 3 and newer["recorded_action_count"] == 2
    comparison = newer["comparison_to_previous_manifest_attempt"]
    assert comparison["exact_common_prefix_actions"] == 2
    assert comparison["status"] == "same_prefix_stopped_earlier"
    assert comparison["changed_or_additional_command_observed"] is False
    assert comparison["later_intervention_status"] == "not_observed_in_recorded_prefix"
    assert newer["hypothesis_verdict"] == "not_inferred_from_commands_or_native_failure"
    assert "not current-source facts" in body["scope"]
    assert "program" not in newer and "actions" not in newer


@pytest.mark.parametrize("mode,expected", [("change", "changed_command_recorded"),
    ("bool_change", "changed_command_recorded"), ("extend", "same_prefix_then_additional_commands"),
    ("equal", "same_recorded_commands"), ("none", "no_physical_command_recorded")])
def test_experiment_memory_distinguishes_changed_and_unexecuted_commands(experiment_material, mode, expected):
    paths = experiment_material["paths"]
    old = read_json(paths[0]["public_feedback"])["calls"]
    new = read_json(paths[1]["public_feedback"])["calls"]
    if mode in ("change", "bool_change"):
        new[-1]["inputs"]["args"][0][0] = True if mode == "bool_change" else 99.0
    elif mode == "extend":
        new = old + [{"tool": "open_gripper_arm1", "inputs": {"args": []}}]
    elif mode == "equal":
        new = old
    else:
        new = [{"tool": "get_observation", "inputs": {}}]
    write_json(paths[1]["public_feedback"], {"calls": new})
    experiment_material["manifest"]["attempts"][1]["public_feedback"]["sha256"] = sha(paths[1]["public_feedback"].read_bytes())
    body, _ = memory_run(experiment_material)
    assert body["attempts"][1]["comparison_to_previous_manifest_attempt"]["status"] == expected


@pytest.mark.parametrize("field", ["source", "result", "public_feedback"])
def test_experiment_memory_rejects_referenced_file_tampering(experiment_material, field):
    path = experiment_material["paths"][0][field]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="file hash mismatch"):
        memory_run(experiment_material)


@pytest.mark.parametrize("partition", ["selection", "heldout", "host"])
def test_experiment_memory_rejects_forbidden_paths_before_open(experiment_material, monkeypatch, partition):
    record = experiment_material["manifest"]["attempts"][0]
    forbidden = Path(record["campaign"]) / "revisions" / record["revision_id"] / partition / "public_feedback.json"
    record["public_feedback"]["path"] = str(forbidden)
    original = Path.read_bytes
    def guarded(path):
        assert path != forbidden
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", guarded)
    with pytest.raises(ValueError, match="allowed public train artifact"):
        memory_run(experiment_material)


@pytest.mark.parametrize("field,value", [("native_success", 1), ("execution_complete", False),
    ("infrastructure_failure", True), ("probe", True), ("seed", 102), ("task", "other"),
    ("program_hash", "sha256:" + "0" * 64)])
def test_experiment_memory_requires_bound_complete_native_result(experiment_material, field, value):
    path = experiment_material["paths"][0]["result"]
    result = read_json(path)
    result[field] = value
    write_json(path, result)
    experiment_material["manifest"]["attempts"][0]["result"]["sha256"] = sha(path.read_bytes())
    with pytest.raises(ValueError, match="result identity or completed"):
        memory_run(experiment_material)


def test_experiment_memory_rejects_manifest_corruption_duplicates_and_expansion(experiment_material):
    from tools.fede.run_aspire_task_debug import load_experiment_memory
    memory_run(experiment_material)
    with pytest.raises(ValueError, match="manifest size or hash mismatch"):
        load_experiment_memory(experiment_material["path"], "0" * 64,
            project_root=experiment_material["root"], campaign_roots=[experiment_material["campaign"]], task="two_arm_handover")
    attempts = experiment_material["manifest"]["attempts"]
    attempts.append(attempts[0])
    with pytest.raises(ValueError, match="duplicate experiment-memory attempt"):
        memory_run(experiment_material)
    attempts.append(attempts[0])
    with pytest.raises(ValueError, match="one to three"):
        memory_run(experiment_material)


def test_experiment_memory_runtime_pin_requires_pair_and_frozen_bytes(pilot):
    path = pilot.root / "memory.json"
    path.write_text('{"synthetic":true}')
    api = pilot.root / "api.txt"
    api.write_text("synthetic interface")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config["feedback"] = {"experiment_memory_path": str(path)}
    with pytest.raises(ValueError, match="experiment memory requires an explicit path and SHA256"):
        Pilot._runtime_integrity(pilot)
    pilot.config["feedback"]["experiment_memory_sha256"] = sha(path.read_bytes())
    Pilot._runtime_integrity(pilot)
    assert read_json(pilot.root / "runtime_manifest.json")[str(path)] == sha(path.read_bytes())
    path.write_text('{"synthetic":"modified"}')
    with pytest.raises(ValueError, match="content hash differs"):
        Pilot._runtime_integrity(pilot)


def test_compact_perception_history_is_lossless_and_deduplicates_identity():
    from tools.fede.run_aspire_task_debug import compact_perception_history
    history = [{"campaign": f"campaign-{i}", "perception": {"backend": "same"},
                "pointing": {"enabled": True}, "grasping": {"model": "same"}} for i in range(4)]
    history[-1]["grasping"] = {"model": "different"}
    compact = compact_perception_history(history)
    assert len(compact["identities"]) == 2 and len(compact["campaigns"]) == 4
    restored = [{"campaign": row["campaign"], **compact["identities"][row["identity_ref"]]}
                for row in compact["campaigns"]]
    assert restored == history
    assert "not current-tool performance evidence" in compact["scope"]


@pytest.mark.parametrize("option,value", [("compact_perception_history", "yes"),
    ("experiment_memory_include_current", 1), ("experiment_memory_include_current", True)])
def test_optional_context_modes_require_explicit_valid_configuration(pilot, option, value):
    api = pilot.root / "api.txt"
    api.write_text("synthetic interface")
    pilot.config["backend"]["public_api_document"] = str(api)
    pilot.config["feedback"] = {option: value}
    with pytest.raises(ValueError, match="boolean|bootstrap manifest"):
        Pilot._runtime_integrity(pilot)


def configure_current_memory(pilot, material):
    memory_run(material)
    pilot.previous_roots = [material["campaign"]]
    pilot.config["feedback"] = {"experiment_memory_path": str(material["path"]),
        "experiment_memory_sha256": sha(material["path"].read_bytes()), "experiment_memory_include_current": True}


def record_current_memory_attempt(pilot, number, *, partition="train", complete=True, infrastructure=False,
                                  missing_feedback_hash=False, purpose="evaluation"):
    identity = revision(pilot, f"print({number})")
    seed = 101 if partition == "train" else 126
    directory = pilot.root / "revisions" / identity / partition / f"seed_{seed:03d}"
    source = directory.parent.parent / "program.py"
    write_json(directory / "public_feedback.json", {"calls": [
        {"tool": "open_gripper_arm0", "inputs": {"args": [], "kwargs": {}}},
        {"tool": "move_to_joints_both", "inputs": {"args": [[number], [0.0]]}}]})
    write_json(directory / "result.json", {"schema": "fede.aspire.paper-attempt.v1",
        "task": "two_arm_handover", "seed": seed, "probe": False, "program_hash": sha(source.read_bytes()),
        "execution_complete": complete, "native_success": False, "infrastructure_failure": infrastructure})
    evidence = {"path": str(directory), "result_sha256": sha((directory / "result.json").read_bytes())}
    if not missing_feedback_hash:
        evidence["public_feedback_sha256"] = sha((directory / "public_feedback.json").read_bytes())
    row = pilot.session.record_episode(identity, seed, partition, success=False, execution_complete=complete,
        evidence=evidence, initial_state_hash=f"synthetic-{partition}-{number}", purpose=purpose)
    return row, directory


def test_dynamic_memory_refreshes_each_generation_without_mutating_bootstrap_or_costs(pilot, experiment_material):
    configure_current_memory(pilot, experiment_material)
    bootstrap_bytes = experiment_material["path"].read_bytes()
    first, receipt = pilot._experiment_memory(pilot.root / "generation/call_000")
    assert len(first["attempts"]) == 2 and receipt["current_attempt_count"] == 0
    added = []
    for number in range(1, 5):
        row, _ = record_current_memory_attempt(pilot, number)
        added.append(row["revision_id"])
        costs = pilot.session.budget
        body, receipt = pilot._experiment_memory(pilot.root / f"generation/call_{number:03d}")
        assert len(body["attempts"]) == 3
        assert [attempt["revision_id"] for attempt in body["attempts"]][-min(number, 3):] == added[-3:]
        assert receipt["current_attempt_count"] == min(number, 3)
        assert receipt["current_completed_attempts_seen"] == number
        assert len(receipt["current_episode_records"]) == min(number, 3)
        assert pilot.session.budget == costs
        assert body["attempts"][-1]["comparison_to_previous_manifest_attempt"]["changed_or_additional_command_observed"]
    assert experiment_material["path"].read_bytes() == bootstrap_bytes
    assert receipt["bootstrap_manifest_sha256"] == sha(bootstrap_bytes)
    assert receipt["manifest_path"].endswith("generation/call_004/experiment_memory_manifest.json")
    assert receipt["manifest_sha256"] == sha(Path(receipt["manifest_path"]).read_bytes())
    # The first dispatched memory stays immutable when later attempts are added.
    original = read_json(pilot.root / "generation/call_000/experiment_memory_manifest.json")
    assert original == experiment_material["manifest"]


def test_static_memory_remains_default_and_does_not_open_current_episodes(pilot, experiment_material, monkeypatch):
    configure_current_memory(pilot, experiment_material)
    pilot.config["feedback"].pop("experiment_memory_include_current")
    monkeypatch.setattr(pilot, "_check_episode_evidence", lambda row: pytest.fail("static mode read current ledger"))
    body, receipt = pilot._experiment_memory(pilot.root / "unused")
    assert len(body["attempts"]) == 2
    assert receipt["manifest_path"] == str(experiment_material["path"])
    assert "include_current" not in receipt and not (pilot.root / "unused").exists()


@pytest.mark.parametrize("kind", ["selection", "incomplete", "probe", "infrastructure"])
def test_dynamic_memory_excludes_other_or_incomplete_attempts(pilot, experiment_material, monkeypatch, kind):
    configure_current_memory(pilot, experiment_material)
    _, directory = record_current_memory_attempt(pilot, 1, partition="selection" if kind == "selection" else "train",
        complete=kind != "incomplete", infrastructure=kind == "infrastructure", purpose="probe" if kind == "probe" else "evaluation")
    original = Path.read_bytes
    def guarded(path):
        if path.is_relative_to(directory):
            assert kind == "infrastructure" and path.name == "result.json"
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", guarded)
    body, receipt = pilot._experiment_memory(pilot.root / "generation/call_000")
    assert len(body["attempts"]) == 2 and receipt["current_attempt_count"] == 0


@pytest.mark.parametrize("field", ["source", "result", "public_feedback", "missing_feedback_hash"])
def test_dynamic_memory_rejects_current_artifact_tampering(pilot, experiment_material, field):
    configure_current_memory(pilot, experiment_material)
    _, directory = record_current_memory_attempt(pilot, 1, missing_feedback_hash=field == "missing_feedback_hash")
    if field != "missing_feedback_hash":
        path = directory.parent.parent / "program.py" if field == "source" else directory / f"{field}.json"
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed|differs|missing"):
        pilot._experiment_memory(pilot.root / "generation/call_000")
    assert not (pilot.root / "generation/call_000/experiment_memory_manifest.json").exists()


@pytest.mark.parametrize("change", ["path", "seed", "revision_hash", "result_identity", "symlink"])
def test_dynamic_memory_rejects_identity_and_path_escapes_before_dispatch(pilot, experiment_material, change):
    configure_current_memory(pilot, experiment_material)
    _, directory = record_current_memory_attempt(pilot, 1)
    changed = pilot.session._state["episodes"][-1]
    if change == "path":
        changed["evidence"]["path"] = str(directory.parent.parent / "host")
    elif change == "seed":
        changed["seed"] = 126
    elif change == "revision_hash":
        changed["revision_hash"] = "sha256:" + "0" * 64
    elif change == "result_identity":
        result = read_json(directory / "result.json")
        result["seed"] = 102
        write_json(directory / "result.json", result)
        changed["evidence"]["result_sha256"] = sha((directory / "result.json").read_bytes())
    else:
        source = directory.parent.parent / "program.py"
        moved = pilot.root / "escaped_source.py"
        source.rename(moved)
        source.symlink_to(moved)
    with pytest.raises(ValueError, match="train|registered|symlinks"):
        pilot._experiment_memory(pilot.root / "generation/call_000")


def test_evaluate_binds_public_feedback_before_ledger_settlement(pilot, monkeypatch):
    identity = revision(pilot)
    def worker(request, directory):
        result = synthetic_worker(request, directory)
        write_json(directory / "public_feedback.json", {"calls": []})
        return result
    monkeypatch.setattr(pilot, "_worker", worker)
    pilot.evaluate(identity, "train", [101])
    row = pilot.session.episodes[-1]
    assert row["evidence"]["public_feedback_sha256"] == sha(
        (Path(row["evidence"]["path"]) / "public_feedback.json").read_bytes())
    assert read_json(Path(row["evidence"]["path"]) / "session_record.json") == row


def test_dynamic_memory_deduplicates_current_attempt_already_in_bootstrap(pilot, experiment_material):
    configure_current_memory(pilot, experiment_material)
    row, directory = record_current_memory_attempt(pilot, 1)
    manifest = experiment_material["manifest"]
    source = directory.parent.parent / "program.py"
    manifest["attempts"].append({"campaign": str(pilot.root), "revision_id": row["revision_id"], "seed": 101,
        **{name: {"path": str(path), "sha256": sha(path.read_bytes())} for name, path in {
            "source": source, "result": directory / "result.json", "public_feedback": directory / "public_feedback.json"}.items()}})
    write_json(experiment_material["path"], manifest)
    pilot.config["feedback"]["experiment_memory_sha256"] = sha(experiment_material["path"].read_bytes())
    body, receipt = pilot._experiment_memory(pilot.root / "generation/call_000")
    assert len(body["attempts"]) == 3 and receipt["current_attempt_count"] == 1
    assert [attempt["revision_id"] for attempt in body["attempts"]].count(row["revision_id"]) == 1


def test_compact_history_and_dynamic_memory_survive_both_staged_roles(pilot, experiment_material):
    from tools.fede.aspire_staged_generation import (
        build_implementation_prompt,
        build_planner_prompt,
    )
    from tools.fede.run_aspire_task_debug import compact_perception_history
    configure_current_memory(pilot, experiment_material)
    record_current_memory_attempt(pilot, 1)
    memory, _ = pilot._experiment_memory(pilot.root / "generation/call_000")
    history = compact_perception_history([{"campaign": "fixture", "perception": {"backend": "synthetic"}}])
    actor = {"task": "synthetic", "perception_history": history, "experiment_memory": memory}
    plan = json.dumps({"hypothesis": "test", "observed_facts": []})
    planner = build_planner_prompt(actor)
    implementer = build_implementation_prompt(actor, plan, plan_id="synthetic-plan")
    for prompt in (planner, implementer):
        assert prompt["perception_history"] == history
        assert prompt["experiment_memory"] == memory
