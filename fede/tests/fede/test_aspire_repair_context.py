"""Read-only repair-context boundaries using synthetic records, never a provider or robot."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tools.fede.aspire_debug_evidence import _sha as evidence_sha
from tools.fede.aspire_repair_context import build_repair_targets
from tools.fede.aspire_staged_generation import build_planner_prompt

PERCEPTION = {"backend": "fixture", "model": "fixture-v1"}
LATEST = "latest_revision_first_seed"
LAST = "latest_revision_last_seed"
RICH = "most_observation_rich_revision_seed_extreme"
SOURCE = "# SYNTHETIC_FAILED_SOURCE_MARKER\nlabel = 'entire source, including its tail'\n\n"


def digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


class FixtureCampaign:
    def __init__(self, root: Path, *, perception=None):
        self.root = root.resolve()
        self.root.mkdir(parents=True)
        self.perception = dict(PERCEPTION if perception is None else perception)
        self.task = "synthetic_task"
        self.next_episode = 1
        (self.root / "config.toml").write_text(
            '[pilot]\ntask = "synthetic_task"\n[perception]\n'
            + "".join(f"{key} = {json.dumps(value)}\n" for key, value in self.perception.items())
        )

    def revision(self, version=1, *, source=SOURCE):
        revision_hash = digest(f"synthetic revision {version}".encode())
        revision_id = f"r{version:03d}_{revision_hash[7:19]}"
        registered = {
            "revision_id": revision_id, "version": version, "task": self.task,
            "source": source, "source_hash": digest(source.encode()),
            "revision_hash": revision_hash, "parent_revision_id": None,
            "hypothesis": {"claim": "NEVER_COPY_HYPOTHESIS", "reasoning_content": "PRIVATE_SENTINEL"},
        }
        write_json(self.root / "learning/revisions" / f"{revision_id}.json", registered)
        directory = self.root / "revisions" / revision_id
        directory.mkdir(parents=True)
        program = source + "\n"
        (directory / "program.py").write_text(program)
        write_json(directory / "provenance.json", {
            "generation": str(self.root / "generation/call_000"),
            "source_sha256": digest(program.encode()),
        })
        return {"revision_id": revision_id, "registered": registered,
                "directory": directory, "program": program}

    def episode(self, revision, seed=101, *, success=False, complete=True,
                evaluated=True, reason=LATEST, temporal=True, purpose="evaluation"):
        directory = revision["directory"] / "train" / f"seed_{seed:03d}"
        directory.mkdir(parents=True)
        result = {
            "schema": "fede.aspire.paper-attempt.v1", "task": self.task, "seed": seed,
            "program_hash": digest(revision["program"].encode()), "probe": False,
            "native_success": success, "program_ok": True, "execution_complete": complete,
            "infrastructure_failure": not complete, "steps_executed": 0,
            "error": None if complete else "synthetic infrastructure interruption",
        }
        write_json(directory / "result.json", result)
        write_json(directory / "public_feedback.json", {"calls": [], "stdout": "public fixture", "error": None})
        episode_id = f"td_0000000000000000_ep{self.next_episode:05d}"
        self.next_episode += 1
        ledger_path = self.root / "learning/episodes" / f"{episode_id}.json"
        ledger = {
            "episode_id": episode_id,
            "physical_episode_id": "native_" + digest(str(directory.resolve()).encode())[7:31],
            "attempt_id": episode_id + "_initial", "parent_attempt_id": None,
            "attempt_kind": "initial", "session_id": "td_0000000000000000", "task": self.task,
            "revision_id": revision["revision_id"], "revision_hash": revision["registered"]["revision_hash"],
            "seed": seed, "partition": "train", "success": success, "execution_complete": complete,
            "outcome": ("first_success" if success else "complete_fail") if complete else "infrastructure_incomplete",
            "error": result["error"], "evidence": {
                "path": str(directory), "result_sha256": digest((directory / "result.json").read_bytes())},
            "initial_state_hash": None, "purpose": purpose, "costs": {"sim_steps": 0, "wall_seconds": 0.0},
            "initial_state_collision": False, "colliding_episode_ids": [],
        }
        if evaluated:
            write_json(ledger_path, ledger)
            write_json(directory / "session_record.json", ledger)
        evidence = {
            "evidence_id": evidence_sha(str(directory))[7:23], "partition": "train",
            "campaign": str(self.root), "revision_id": revision["revision_id"], "seed": seed,
            "source_path": str(directory / "public_feedback.json"),
            "source_hashes": {str(directory / name): digest((directory / name).read_bytes())
                              for name in ("public_feedback.json", "result.json")},
            "selection_reasons": [reason], "temporal_detail": temporal,
            "outcome": {key: result[key] for key in ("native_success", "execution_complete", "program_ok")},
        }
        return {"directory": directory, "ledger_path": ledger_path, "ledger": ledger,
                "result": result, "evidence": evidence}


@pytest.fixture
def campaign(tmp_path):
    return FixtureCampaign(tmp_path / "campaign")


def pack(*episodes):
    return {"schema": "fede.aspire.temporal_debug_evidence.v1", "partition": "train",
            "evidence": [copy.deepcopy(episode["evidence"]) for episode in episodes]}


def targets(campaign, evidence, **kwargs):
    return build_repair_targets([campaign.root], evidence, PERCEPTION, **kwargs)


def rewrite_result(episode, updates):
    """Keep receipt hashes coherent so semantic mismatch tests reach the intended check."""
    result = read_json(episode["directory"] / "result.json")
    result.update(updates)
    write_json(episode["directory"] / "result.json", result)
    result_hash = digest((episode["directory"] / "result.json").read_bytes())
    ledger = read_json(episode["ledger_path"])
    ledger["evidence"]["result_sha256"] = result_hash
    write_json(episode["ledger_path"], ledger)
    write_json(episode["directory"] / "session_record.json", ledger)
    episode["evidence"]["source_hashes"][str(episode["directory"] / "result.json")] = result_hash


def test_full_failed_source_is_preserved_with_provenance_and_no_skill_claim(campaign):
    revision = campaign.revision()
    episode = campaign.episode(revision)
    evidence = pack(episode)
    before = copy.deepcopy(evidence)
    result = targets(campaign, evidence)
    assert len(result) == 1
    target = result[0]
    assert target["program"] == revision["program"]
    assert target["source_sha256"] == digest(revision["program"].encode())
    assert target["revision_id"] == revision["revision_id"]
    assert target["campaign"] == str(campaign.root)
    assert target["evidence_ids"] == [episode["evidence"]["evidence_id"]]
    assert target["selection_reasons"] == [LATEST]
    assert target["status"] == "failed_program_for_repair_not_validated_skill"
    assert {key: target["training_summary"][key] for key in (
        "completed_train_attempts", "completed_train_successes", "incomplete_train_attempts")} == {
        "completed_train_attempts": 1, "completed_train_successes": 0, "incomplete_train_attempts": 0}
    assert "NEVER_COPY_HYPOTHESIS" not in json.dumps(result)
    assert "PRIVATE_SENTINEL" not in json.dumps(result)
    assert evidence == before


def test_latest_then_rich_representatives_are_deduplicated_and_capped(campaign):
    rich = campaign.revision(1)
    rich_episode = campaign.episode(rich, reason=RICH)
    extra = campaign.revision(2)
    extra_episode = campaign.episode(extra, reason=RICH)
    latest = campaign.revision(3)
    first = campaign.episode(latest, seed=101)
    last = campaign.episode(latest, seed=103, reason=LAST)
    result = targets(campaign, pack(rich_episode, first, last, first, extra_episode))
    assert len(result) == 2
    assert result[0]["revision_id"] == latest["revision_id"]
    assert len({(row["campaign"], row["revision_id"]) for row in result}) == 2
    assert set(result[0]["evidence_ids"]) == {first["evidence"]["evidence_id"], last["evidence"]["evidence_id"]}
    assert set(result[0]["selection_reasons"]) == {LATEST, LAST}


def test_previous_representatives_follow_latest_and_precede_rich_with_optional_single_target(campaign):
    rich = campaign.episode(campaign.revision(1), reason=RICH)
    previous = campaign.revision(2)
    prev_first = campaign.episode(previous, seed=101, reason="previous_revision_first_seed")
    prev_last = campaign.episode(previous, seed=103, reason="previous_revision_last_seed")
    latest = campaign.revision(3)
    first = campaign.episode(latest, seed=101)
    last = campaign.episode(latest, seed=103, reason=LAST)
    evidence = pack(rich, prev_last, first, prev_first, last, prev_first)
    result = targets(campaign, evidence)
    assert [row["revision_id"] for row in result] == [latest["revision_id"], previous["revision_id"]]
    assert set(result[1]["selection_reasons"]) == {"previous_revision_first_seed", "previous_revision_last_seed"}
    assert len(result[1]["evidence_ids"]) == 2
    assert targets(campaign, evidence, max_targets=1) == result[:1]


@pytest.mark.parametrize("maximum", [0, 3, -1, True, 1.0, "1", None])
def test_invalid_max_targets_is_rejected(campaign, maximum):
    with pytest.raises(ValueError, match="max_targets"):
        targets(campaign, pack(), max_targets=maximum)


@pytest.mark.parametrize("kwargs", [{"evaluated": False}, {"complete": False}, {"success": True}])
def test_previous_source_still_requires_registered_complete_zero_success_revision(campaign, kwargs):
    episode = campaign.episode(campaign.revision(), reason="previous_revision_first_seed", **kwargs)
    assert targets(campaign, pack(episode)) == []


@pytest.mark.parametrize("kwargs", [{"evaluated": False}, {"complete": False}, {"success": True}])
def test_single_limit_does_not_relabel_previous_when_latest_is_ineligible(campaign, kwargs):
    previous = campaign.episode(campaign.revision(1), reason="previous_revision_first_seed")
    latest = campaign.episode(campaign.revision(2), reason=LATEST, **kwargs)
    result = targets(campaign, pack(latest, previous), max_targets=1)
    assert len(result) == 1
    assert result[0]["revision_id"] == previous["evidence"]["revision_id"]
    assert result[0]["selection_reasons"] == ["previous_revision_first_seed"]


@pytest.mark.parametrize("change", [
    {"temporal_detail": False}, {"selection_reasons": ["historical_failure"]},
])
def test_only_named_training_temporal_representatives_are_candidates(campaign, change):
    episode = campaign.episode(campaign.revision())
    episode["evidence"].update(change)
    assert targets(campaign, pack(episode)) == []


@pytest.mark.parametrize("kwargs", [
    {"evaluated": False}, {"complete": False},
])
def test_nonevaluated_and_incomplete_attempts_are_not_repair_targets(campaign, kwargs):
    episode = campaign.episode(campaign.revision(), **kwargs)
    assert targets(campaign, pack(episode)) == []


def test_incomplete_attempts_are_counted_but_do_not_establish_failure(campaign):
    revision = campaign.revision()
    completed = campaign.episode(revision)
    campaign.episode(revision, seed=102, complete=False)
    summary = targets(campaign, pack(completed))[0]["training_summary"]
    assert summary["completed_train_attempts"] == 1
    assert summary["completed_train_successes"] == 0
    assert summary["incomplete_train_attempts"] == 1


def test_launcher_fallback_receipt_is_counted_as_incomplete_without_worker_identity(campaign):
    revision = campaign.revision()
    completed = campaign.episode(revision)
    interrupted = campaign.episode(revision, seed=102, complete=False)
    # run_aspire_task_debug._worker can write this minimal receipt when the worker
    # exits or times out before writing its normal result schema and identity.
    write_json(interrupted["directory"] / "result.json", {
        "native_success": False, "program_ok": False, "execution_complete": False,
        "error": interrupted["result"]["error"], "wall_duration_s": 0.0,
        "infrastructure_failure": True,
    })
    rewrite_result(interrupted, {})
    result = targets(campaign, pack(completed))
    assert len(result) == 1
    assert result[0]["training_summary"]["completed_train_attempts"] == 1
    assert result[0]["training_summary"]["incomplete_train_attempts"] == 1


def test_incomplete_present_contradictory_program_hash_is_rejected(campaign):
    interrupted = campaign.episode(campaign.revision(), complete=False)
    rewrite_result(interrupted, {"program_hash": "sha256:" + "0" * 64})
    with pytest.raises(ValueError):
        targets(campaign, pack(interrupted))


@pytest.mark.parametrize("partition", ["selection", "test"])
def test_heldout_temporal_evidence_is_rejected(campaign, partition):
    episode = campaign.episode(campaign.revision())
    episode["evidence"]["partition"] = partition
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


@pytest.mark.parametrize("purpose", ["probe", "skill_verification"])
def test_representative_must_have_an_evaluation_ledger_record(campaign, purpose):
    episode = campaign.episode(campaign.revision(), purpose=purpose)
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


def test_success_at_a_nonrepresentative_middle_seed_is_preserved_as_repair_constraint(campaign):
    revision = campaign.revision()
    first = campaign.episode(revision, seed=101)
    campaign.episode(revision, seed=102, success=True)
    last = campaign.episode(revision, seed=103, reason=LAST)
    result = targets(campaign, pack(first, last))
    assert len(result) == 1
    assert result[0]["preserve_successful_seeds"] == [102]
    assert result[0]["training_summary"]["completed_train_successes"] == 1
    assert result[0]["status"] == "partially_successful_program_for_repair_not_validated_skill"


def test_other_perception_is_skipped_without_reading_its_source(tmp_path, monkeypatch):
    other = FixtureCampaign(tmp_path / "other", perception={"backend": "fixture", "model": "different"})
    revision = other.revision()
    episode = other.episode(revision)
    original = Path.read_bytes
    original_text = Path.read_text

    def check(path):
        assert path.name not in {"program.py", "provenance.json", revision["revision_id"] + ".json"}

    def guarded_bytes(path, *args, **kwargs):
        check(path)
        return original(path, *args, **kwargs)

    def guarded_text(path, *args, **kwargs):
        check(path)
        return original_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", guarded_bytes)
    monkeypatch.setattr(Path, "read_text", guarded_text)
    assert targets(other, pack(episode)) == []


def test_repair_source_does_not_enter_independent_planner_context(campaign):
    episode = campaign.episode(campaign.revision())
    actor = {"task": campaign.task, "debug_evidence": pack(episode),
             "repair_targets": targets(campaign, pack(episode))}
    planner = build_planner_prompt(actor)
    assert "SYNTHETIC_FAILED_SOURCE_MARKER" not in json.dumps(planner)
    assert "repair_targets" not in planner


@pytest.mark.parametrize("which", ["program", "registered_source_hash", "provenance", "ledger", "result", "feedback"])
def test_registered_source_and_public_receipt_corruption_is_not_silently_skipped(campaign, which):
    revision = campaign.revision()
    episode = campaign.episode(revision)
    if which == "program":
        (revision["directory"] / "program.py").write_text("modified source\n")
    elif which == "registered_source_hash":
        registered = copy.deepcopy(revision["registered"])
        registered["source_hash"] = digest(b"wrong")
        write_json(campaign.root / "learning/revisions" / f"{revision['revision_id']}.json", registered)
    elif which == "provenance":
        write_json(revision["directory"] / "provenance.json", {"source_sha256": digest(b"wrong")})
    elif which == "ledger":
        ledger = read_json(episode["ledger_path"])
        ledger["success"] = True
        write_json(episode["ledger_path"], ledger)
    elif which == "result":
        write_json(episode["directory"] / "result.json", {**episode["result"], "native_success": True})
    else:
        write_json(episode["directory"] / "public_feedback.json", {"stdout": "changed public evidence"})
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


@pytest.mark.parametrize("updates", [
    {"program_hash": "sha256:" + "0" * 64}, {"task": "different_task"}, {"seed": 102},
    {"native_success": True}, {"execution_complete": False}, {"probe": True},
])
def test_self_consistent_result_hash_cannot_hide_a_wrong_execution_binding(campaign, updates):
    episode = campaign.episode(campaign.revision())
    rewrite_result(episode, updates)
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


@pytest.mark.parametrize("field,value", [
    ("revision_hash", "sha256:" + "f" * 64), ("revision_id", "r999_000000000000"),
    ("task", "different_task"), ("seed", 102), ("execution_complete", "true"),
    ("success", "false"),
])
def test_coherently_modified_marker_and_ledger_still_require_identity_and_native_types(campaign, field, value):
    episode = campaign.episode(campaign.revision())
    ledger = read_json(episode["ledger_path"])
    ledger[field] = value
    write_json(episode["ledger_path"], ledger)
    write_json(episode["directory"] / "session_record.json", ledger)
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


@pytest.mark.parametrize("which", ["source_path", "ledger_evidence_path", "revision_id"])
def test_paths_are_derived_from_explicit_scope_and_cannot_escape(campaign, tmp_path, which):
    episode = campaign.episode(campaign.revision())
    external = tmp_path / "outside/public_feedback.json"
    write_json(external, {"stdout": "outside scope"})
    if which == "source_path":
        episode["evidence"]["source_path"] = str(external)
    elif which == "revision_id":
        episode["evidence"]["revision_id"] = "../../outside"
    else:
        ledger = read_json(episode["ledger_path"])
        ledger["evidence"]["path"] = str(external.parent)
        write_json(episode["ledger_path"], ledger)
        write_json(episode["directory"] / "session_record.json", ledger)
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


@pytest.mark.parametrize("relative", ["train", "learning/revisions"])
def test_intermediate_symlinks_are_rejected_even_when_the_destination_stays_in_scope(campaign, relative):
    revision = campaign.revision()
    episode = campaign.episode(revision)
    path = revision["directory"] / "train" if relative == "train" else campaign.root / relative
    moved = path.with_name(path.name + "_actual")
    path.rename(moved)
    path.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError):
        targets(campaign, pack(episode))


def test_source_limit_raises_instead_of_returning_an_excerpt(campaign):
    episode = campaign.episode(campaign.revision())
    with pytest.raises(ValueError):
        targets(campaign, pack(episode), max_source_chars=20)


def test_forbidden_artifacts_are_not_read_and_hypothesis_is_not_propagated(campaign, monkeypatch):
    revision = campaign.revision()
    episode = campaign.episode(revision)
    for relative in ("learning/state.json", "learning/holdout_seal.json", "hidden/oracle.json",
                     f"revisions/{revision['revision_id']}/proposal.json",
                     f"revisions/{revision['revision_id']}/selection/seed_126/result.json",
                     f"revisions/{revision['revision_id']}/test/seed_001/result.json"):
        write_json(campaign.root / relative, {"do_not_read": "FORBIDDEN_ARTIFACT"})
    original = Path.read_bytes
    original_text = Path.read_text

    def check(path):
        relative = path.relative_to(campaign.root)
        assert not {"selection", "test", "hidden"}.intersection(relative.parts)
        assert path.name not in {"state.json", "holdout_seal.json", "proposal.json"}

    def guarded_bytes(path, *args, **kwargs):
        check(path)
        return original(path, *args, **kwargs)

    def guarded_text(path, *args, **kwargs):
        check(path)
        return original_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", guarded_bytes)
    monkeypatch.setattr(Path, "read_text", guarded_text)
    result = targets(campaign, pack(episode))
    assert result[0]["program"] == revision["program"]
    assert "FORBIDDEN_ARTIFACT" not in json.dumps(result)
    assert "NEVER_COPY_HYPOTHESIS" not in json.dumps(result)
