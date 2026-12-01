"""Continuation bookkeeping uses synthetic evidence, never benchmark outcomes."""
from __future__ import annotations

import json

import pytest

from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession
from tools.fede.aspire_development_history import digest, load_previous_development


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def previous(tmp_path):
    root = tmp_path / "previous"
    session = TaskDebugSession(root / "learning", TaskDebugProtocol("two_arm_handover"))
    candidate = session.add_revision("print('fixture')", "synthetic prior hypothesis")
    session.record_episode(candidate.revision_id, 101, success=False,
                           initial_state_hash="prior-fixture-state")
    session.charge_budget("provider_calls", 1)
    session.settle_costs("synthetic-receipt", {"input_tokens": 125, "output_tokens": 10})
    (root / "config.toml").write_text('schema = "unit-test-only"\n')
    source = root / "runtime_sources/frozen.py"
    source.parent.mkdir()
    source.write_text("# synthetic source snapshot\n")
    write(root / "runtime_manifest.json", {"/synthetic/runtime.py": digest(source)})
    write(root / "runtime_sources/index.json", [{"source": "/synthetic/runtime.py",
          "archived": str(source), "sha256": digest(source)}])
    write(root / "stage1_snapshot.json", {"state_sha256": digest(root / "learning/state.json")})
    return root, session


def test_prior_costs_remain_counted_once_without_importing_prior_attempts(previous, tmp_path):
    root, old_session = previous
    record, roots, context = load_previous_development(tmp_path / "new", root)
    new_session = TaskDebugSession(tmp_path / "new/learning", TaskDebugProtocol("two_arm_handover"))
    for _ in range(2):
        new_session.settle_costs("previous-development", record["all_previous_costs"])
    assert new_session.budget == old_session.budget
    assert len(new_session.episodes) == 0
    assert roots == [root.resolve()]
    assert len(context["episodes"]) == 1 and context["episodes"][0]["partition"] == "train"


def test_changed_prior_state_or_runtime_archive_cannot_be_inherited(previous, tmp_path):
    root, session = previous
    session.charge_budget("input_tokens", 1)
    with pytest.raises(ValueError, match="snapshot"):
        load_previous_development(tmp_path / "new", root)
    write(root / "stage1_snapshot.json", {"state_sha256": digest(root / "learning/state.json")})
    (root / "runtime_sources/frozen.py").write_text("# changed\n")
    with pytest.raises(ValueError, match="archive changed"):
        load_previous_development(tmp_path / "new", root)


def test_prior_holdout_use_requires_new_split_protocol(previous, tmp_path):
    root, _ = previous
    (root / "sealed_evaluation").mkdir()
    with pytest.raises(ValueError, match="holdout"):
        load_previous_development(tmp_path / "new", root)


def test_multistage_continuation_preserves_ancestor_feedback_without_double_costs(previous, tmp_path):
    first, _ = previous
    second = tmp_path / "second"
    prior, _, _ = load_previous_development(second, first)
    session = TaskDebugSession(second / "learning", TaskDebugProtocol("two_arm_handover"))
    session.settle_costs("prior", prior["all_previous_costs"])
    session.charge_budget("provider_calls", 1)
    session.settle_costs("local-truncated-response", {"input_tokens": 31, "output_tokens": 17})
    (second / "config.toml").write_text('schema = "unit-test-only"\n')
    source = second / "runtime_sources/frozen.py"
    source.parent.mkdir(); source.write_text("# second harness snapshot\n")
    write(second / "runtime_manifest.json", {"/synthetic/runtime.py": digest(source)})
    write(second / "runtime_sources/index.json", [{"source": "/synthetic/runtime.py",
          "archived": str(source), "sha256": digest(source)}])
    write(second / "previous_development.json", prior)
    write(second / "stage1_snapshot.json", {"state_sha256": digest(second / "learning/state.json")})
    record, roots, context = load_previous_development(tmp_path / "third", second)
    assert roots == [first.resolve(), second.resolve()]
    assert record["all_previous_costs"]["provider_calls"] == 2
    assert record["all_previous_costs"]["input_tokens"] == 156
    assert len(context["revisions"]) == 1 and len(context["episodes"]) == 1
