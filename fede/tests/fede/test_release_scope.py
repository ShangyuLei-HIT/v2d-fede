"""Synthetic scope/qualification fixtures; no native experiment is claimed."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from fede import collection
from fede.release_scope import (
    authorize_release_case,
    bind_release_scope,
    qualify_release_scope,
    register_scope_plan,
    validate_collection_case,
)
from fede.rsi.program import ProgramSession, digest, load, write_new


@pytest.fixture
def scoped(tmp_path):
    dependency = tmp_path / "controller.py"
    dependency.write_text("VERSION = 'unit-fixture'\n")
    config = {"backend": "aspire_robosuite", "task": "two_arm_handover", "evidence_mode": "native",
        "agent_bundle_hash": digest("unit-fixture-agent"),
        "dependencies": {"controller.py": str(dependency)}, "release_min_successes": 2,
        "contracts": {name: {"version": "unit-fixture"} for name in (
            "action_contract", "information_contract", "grader", "runtime", "harness", "budget")},
        "cases": [{"case_id": f"dev-{seed}", "task": "two_arm_handover", "scene_seed": seed, "execution_seed": seed,
                   "scene_manifest_hash": digest("unit-fixture-config"), "asset_family": "unit-fixture-hammer", "condition": "offline"}
                  for seed in (101, 102)]}
    archive = tmp_path / "archive"
    plan = register_scope_plan(archive, "plan-0", config, qualification_seeds=[501, 502, 503],
                               production_seeds=[1001, 1002, 1003, 1004], minimum_qualification_successes=2)
    config["applicability_scope_plan_hash"] = plan["plan_hash"]
    session = ProgramSession(tmp_path / "session", config)
    bundle = session.add_revision(program='print("unit-fixture")\n')
    for case in session.config["cases"]:
        raw = native_receipt(session, bundle, case, "program_validation")
        path = archive / (case["case_id"] + ".json")
        write_new(path, raw)
        session.record(bundle["revision_id"], case["case_id"], 0, path,
                       task_success=True, execution_complete=True, native_action_count=7)
    session.consider(bundle["revision_id"])
    release = session.freeze(bundle["revision_id"])
    scope = bind_release_scope(archive, "plan-0", release, session.config)
    scope_path = archive / "release_scopes/plan-0/binding.json"
    return archive, session, bundle, release, scope, scope_path


def native_receipt(session, bundle, case, role, *, success=True, complete=True):
    return {"schema": "fede.aspire.paper-attempt.v1", "unit_test_fixture": True,
        "task": session.config["task"], "seed": case["execution_seed"],
        "agent_bundle_hash": bundle["agent_bundle_hash"], "program_bundle_hash": bundle["bundle_hash"],
        "case_hash": case["case_hash"], "protocol_hash": session.protocol_hash,
        "budget_hash": session.config["contract_hashes"]["budget"], "program_hash": bundle["program_bytes_sha256"],
        "execution_role": role, "physical_episode_id": "fixture-root-" + case["case_id"],
        "initial_state_hash": digest("fixture-initial-" + case["case_id"]),
        "native_success": success, "execution_complete": complete, "program_ok": True,
        "steps_executed": 7, "infrastructure_failure": not complete}


def qualification_rows(scoped, *, failures=(), unresolved=()):
    archive, session, bundle, _, scope, _ = scoped
    rows = []
    for case in scope["plan"]["qualification_cases"]:
        path = archive / (case["case_id"] + ".json")
        raw = native_receipt(session, bundle, case, "program_validation", success=case["execution_seed"] not in failures,
                             complete=case["execution_seed"] not in unresolved)
        write_new(path, raw)
        rows.append({"case_id": case["case_id"], "raw_receipt_path": str(path),
                     "raw_receipt_sha256": digest(path.read_bytes())})
    return rows


def test_new_seed_production_waits_for_complete_independent_qualification(scoped):
    _, session, _, release, scope, path = scoped
    assert len(scope["plan"]["qualification_cases"]) == 3 and len(scope["plan"]["production_cases"]) == 4
    case = scope["plan"]["production_cases"][0]
    assert case not in session.config["cases"]
    with pytest.raises(ValueError, match="independent qualification"):
        authorize_release_case(path, release, session.config, case, execution_role="production_collection")
    certificate = qualify_release_scope(path, release, session.config, qualification_rows(scoped, failures={503}))
    assert certificate["accepted"] and certificate["successes"] == 2 and certificate["planned"] == 3
    assert authorize_release_case(path, release, session.config, case, execution_role="production_collection")["scope_hash"] == scope["scope_hash"]
    altered = {**case, "execution_seed": 1005}
    with pytest.raises(ValueError, match="outside"):
        authorize_release_case(path, release, session.config, altered, execution_role="production_collection")
    with pytest.raises(ValueError, match="only sealed"):
        authorize_release_case(path, release, session.config, case, execution_role="challenge_collection")


def test_missing_duplicate_unknown_and_changed_native_bindings_cannot_qualify(scoped):
    _, session, _, release, _, path = scoped
    rows = qualification_rows(scoped)
    with pytest.raises(ValueError, match="every preregistered"):
        qualify_release_scope(path, release, session.config, rows[:-1])
    with pytest.raises(ValueError, match="every preregistered"):
        qualify_release_scope(path, release, session.config, [rows[0], rows[0], rows[2]])
    wrong = load(Path(rows[0]["raw_receipt_path"]))
    wrong["budget_hash"] = digest("another-budget")
    Path(rows[0]["raw_receipt_path"]).write_text(__import__("json").dumps(wrong))
    rows[0]["raw_receipt_sha256"] = digest(Path(rows[0]["raw_receipt_path"]).read_bytes())
    with pytest.raises(ValueError, match="native identity"):
        qualify_release_scope(path, release, session.config, rows)


def test_unresolved_case_remains_in_qualification_denominator_and_blocks_collection(scoped):
    _, session, _, release, scope, path = scoped
    result = qualify_release_scope(path, release, session.config, qualification_rows(scoped, unresolved={503}))
    assert not result["accepted"] and result["planned"] == 3 and result["successes"] == 2
    assert len(result["invalid_or_unresolved_cases"]) == 1
    with pytest.raises(ValueError, match="not authorized"):
        authorize_release_case(path, release, session.config, scope["plan"]["production_cases"][0], execution_role="production_collection")


def test_queried_panel_cannot_be_renamed_as_unseen_for_another_release(scoped):
    archive, session, _, release, scope, path = scoped
    authorize_release_case(path, release, session.config, scope["plan"]["qualification_cases"][0], execution_role="program_validation")
    with pytest.raises(ValueError, match="already queried"):
        register_scope_plan(archive, "renamed-panel", session.config, qualification_seeds=[501, 504, 505],
                            production_seeds=[2001, 2002], minimum_qualification_successes=2)
    assert register_scope_plan(archive, "fresh-panel", session.config, qualification_seeds=[601, 602, 603],
                               production_seeds=[2001, 2002], minimum_qualification_successes=2)


def test_contract_drift_or_legacy_release_cannot_expand_scope_and_eal_stays_strict(scoped):
    archive, session, _, release, scope, path = scoped
    changed = copy.deepcopy(session.config)
    changed["contracts"]["grader"] = {"version": "changed"}
    with pytest.raises(ValueError, match="pins differ"):
        bind_release_scope(archive, "plan-0", release, changed)
    changed = copy.deepcopy(session.config)
    changed["cases"][0]["asset_family"] = "another-asset-family"
    with pytest.raises(ValueError, match="pins differ"):
        bind_release_scope(archive, "plan-0", release, changed)
    changed = copy.deepcopy(session.config)
    changed.pop("applicability_scope_plan_hash")
    with pytest.raises(ValueError, match="declared"):
        bind_release_scope(archive, "plan-0", release, changed)
    with pytest.raises(ValueError, match="frozen release manifest"):
        validate_collection_case(release, {**session.config, "backend": "eal"}, scope["plan"]["production_cases"][0],
                                  execution_role="production_collection", scope_path=path)
    changed = copy.deepcopy(session.config)
    changed["backend"] = "eal"
    with pytest.raises(ValueError, match="manifest-strict"):
        register_scope_plan(archive, "eal", changed, qualification_seeds=[701], production_seeds=[3001], minimum_qualification_successes=1)


def test_scoped_collection_preregisters_distinct_cases_but_blocks_capacity_unknown_dispatch(scoped, tmp_path, monkeypatch):
    _, session, bundle, release, _, path = scoped
    output = tmp_path / "collection"
    manifest = collection.preregister_collection(session.root, bundle["revision_id"], output,
                                                 roots=4, release_scope_path=path)
    assert len({row["case"]["execution_seed"] for row in manifest["slots"]}) == 4
    assert {row["case"]["execution_seed"] for row in manifest["slots"]} == {1001, 1002, 1003, 1004}
    assert all(row["repetition"] == 0 for row in manifest["slots"])
    assert collection.collect(output, max_jobs=0)["started"] == 0
    qualify_release_scope(path, release, session.config, qualification_rows(scoped))
    monkeypatch.setattr("fede.rsi.program.run_frozen_case", lambda *args, **kwargs: pytest.fail("capacity unknown cannot dispatch"))
    with pytest.raises(ValueError, match="quota remains unverified"):
        collection.collect(output)
    capacity = tmp_path / "capacity.json"
    write_new(capacity, {"collection_hash": manifest["collection_hash"], "verified": True,
                        "source_type": "filesystem_df", "available_bytes": 10000, "reserved_required_bytes": 1000})
    with pytest.raises(ValueError, match="df is not quota"):
        collection.collect(output, capacity_receipt=capacity)
    assert collection.collection_status(output)["started"] == 0


def test_scope_seed_pools_are_disjoint_and_duplicate_seeds_rejected(scoped):
    archive, session, _, _, _, _ = scoped
    with pytest.raises(ValueError, match="disjoint"):
        register_scope_plan(archive, "overlap", session.config, qualification_seeds=[101, 501],
                            production_seeds=[2001], minimum_qualification_successes=1)
    with pytest.raises(ValueError, match="unique"):
        register_scope_plan(archive, "duplicates", session.config, qualification_seeds=[501, 501],
                            production_seeds=[2001], minimum_qualification_successes=1)


def test_scope_registers_new_100_seed_cohort_without_repeating_development_cases(scoped):
    archive, session, _, _, _, _ = scoped
    plan = register_scope_plan(archive, "production-100", session.config,
        qualification_seeds=range(501, 526), production_seeds=range(1001, 1101),
        minimum_qualification_successes=24, reserved_seeds=[*range(1, 101), *range(126, 151)])
    assert len(plan["qualification_cases"]) == 25 and len(plan["production_cases"]) == 100
    assert len({case["case_hash"] for case in plan["production_cases"]}) == 100
    assert {case["scene_seed"] for case in plan["production_cases"]} == set(range(1001, 1101))


def test_scoped_frozen_program_and_collection_dispatch_only_after_native_qualification_and_capacity(scoped, tmp_path, monkeypatch):
    from fede.rsi import program as programs
    _, session, bundle, release, _, scope_path = scoped
    qualify_release_scope(scope_path, release, session.config, qualification_rows(scoped))
    output = tmp_path / "qualified-collection"
    manifest = collection.preregister_collection(session.root, bundle["revision_id"], output,
                                                 roots=4, release_scope_path=scope_path)
    capacity = tmp_path / "actual-quota-fixture.json"
    write_new(capacity, {"collection_hash": manifest["collection_hash"], "verified": True,
        "source_type": "platform_quota_api", "available_bytes": 10000, "reserved_required_bytes": 1000})
    calls = []

    def run(_session, case, program_path, native, registration, *, runtime=None, respect_learning_budget=True):
        calls.append(case["execution_seed"])
        native.mkdir(parents=True)
        write_new(native / "process.json", {"identity": {"pid": 2147483647, "start_ticks": 0,
            "boot_id": "synthetic-never-live"}, "owned_process_group": 2147483647})
        raw = native_receipt(_session, bundle, case, "production_collection")
        raw["physical_episode_id"] = registration["physical_episode_id"]
        write_new(native / "result.json", raw)

    monkeypatch.setattr(programs, "_run_case", run)
    result = collection.collect(output, max_jobs=1, capacity_receipt=capacity)
    assert result["finalized"] == result["successes"] == 1 and calls == [1001]
    assert result["ledger"][0]["receipt"]["release_scope_hash"] == manifest["release_scope_hash"]


def test_execution_from_an_unbound_workspace_is_rejected_before_native_launch(scoped, tmp_path):
    _, session, _, _, _, _ = scoped
    configuration = copy.deepcopy(session.config)
    wrong_source = tmp_path / "another-program-module.py"
    wrong_source.write_text("UNRELATED = True\n")
    configuration["dependencies"]["workspace/src/fede/rsi/program.py"] = str(wrong_source)
    other = ProgramSession(tmp_path / "unbound-source", configuration)
    with pytest.raises(ValueError, match="executing workspace differs"):
        other.verify_execution_source()


def test_sealed_qualification_driver_uses_one_frozen_pool_without_repair_or_replay(scoped, tmp_path, monkeypatch):
    from tools.fede import run_cap_release_validation as driver

    _, session, bundle, _, scope, path = scoped
    output = tmp_path / "qualification-run"
    calls = []

    def run(_session, revision, case, native, *, physical_episode_id, execution_runtime, **kwargs):
        assert revision == bundle["revision_id"] and execution_runtime.remaining() <= 1000.
        assert kwargs["execution_role"] == "program_validation"
        calls.append(case["execution_seed"])
        raw = native_receipt(_session, bundle, case, "program_validation", success=case["execution_seed"] != 503)
        raw["physical_episode_id"] = physical_episode_id
        write_new(native / "result.json", raw)

    monkeypatch.setattr(driver, "run_frozen_case", run)
    monkeypatch.setattr(driver, "stream_quality", lambda native: {"checks": {"synthetic": True}})
    assert driver.run_qualification(session.root, bundle["revision_id"], path, output, max_jobs=0)["status"] == "preregistered"
    assert not (output / "runtime").exists()
    first = driver.run_qualification(session.root, bundle["revision_id"], path, output, max_jobs=1)
    assert first["finalized"] == 1 and not first["accepted"]
    final = driver.run_qualification(session.root, bundle["revision_id"], path, output)
    assert final["accepted"] and final["planned"] == 3 and final["successes"] == 2
    assert calls == [501, 502, 503]
    again = driver.run_qualification(session.root, bundle["revision_id"], path, output)
    assert again["qualification_hash"] == final["qualification_hash"] and calls == [501, 502, 503]
    assert len(scope["plan"]["qualification_cases"]) == final["planned"]


def test_sealed_qualification_driver_does_not_replay_ambiguous_registration(scoped, tmp_path, monkeypatch):
    from tools.fede import run_cap_release_validation as driver

    _, session, bundle, _, _, path = scoped
    output = tmp_path / "qualification-interrupted"
    driver.run_qualification(session.root, bundle["revision_id"], path, output, max_jobs=0)
    manifest = load(output / "preregistration.json")
    slot = manifest["slots"][0]
    write_new(output / "cases" / slot["case"]["case_id"] / "registration.json",
              {**slot, "campaign_hash": manifest["campaign_hash"], "scope_hash": manifest["scope_hash"]})
    calls = []

    def run(_session, revision, case, native, *, physical_episode_id, **kwargs):
        assert case["execution_seed"] != 501, "ambiguous reset replayed"
        calls.append(case["execution_seed"])
        raw = native_receipt(_session, bundle, case, "program_validation")
        raw["physical_episode_id"] = physical_episode_id
        write_new(native / "result.json", raw)

    monkeypatch.setattr(driver, "run_frozen_case", run)
    monkeypatch.setattr(driver, "stream_quality", lambda native: {"checks": {"synthetic": True}})
    report = driver.run_qualification(session.root, bundle["revision_id"], path, output, max_jobs=1)
    assert report["accepted"] is False and report["finalized"] == 1 and calls == [502]
    assert (output / "cases" / slot["case"]["case_id"] / "unresolved.json").is_file()


def test_self_consistent_certificate_without_raw_qualification_cannot_authorize_production(scoped, tmp_path):
    _, session, _, release, scope, path = scoped
    identity = {"schema": "fede.release_scope.qualification.v1", "scope_hash": scope["scope_hash"],
        "release_hash": release["release_hash"], "planned": 3, "physical_roots": 3, "successes": 3,
        "invalid_or_unresolved_cases": [], "accepted": True, "evidence": []}
    forged = tmp_path / "metadata-only-certificate.json"
    write_new(forged, {**identity, "qualification_hash": digest(identity)})
    with pytest.raises(ValueError, match="not authorized"):
        authorize_release_case(path, release, session.config, scope["plan"]["production_cases"][0],
                                execution_role="production_collection", qualification_path=forged)
