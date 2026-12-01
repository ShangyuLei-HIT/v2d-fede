"""Agent updates derive only from sealed development receipts, never held-out tests."""
import json
from pathlib import Path
import pytest
from tools.fede.focused_full_workflow import WorkflowCampaign, reference


@pytest.fixture
def owner(tmp_path):
    o = WorkflowCampaign.__new__(WorkflowCampaign)
    o.directory, o.phase, o.round_index = tmp_path, "development", 0
    o.focused = {"initial_strategy": {"strategy_version": "old", "instructions": ["read measured contacts"]}}
    return o


def seal(owner, results):
    p = owner.directory
    (p / "primary_seal.json").write_text(json.dumps({"results": results}))
    (p / "summary.json").write_text(json.dumps({"status": "complete"}))
    (p / "round_seal.json").write_text(json.dumps({"summary": reference(p / "summary.json"),
        "primary_seal": reference(p / "primary_seal.json")}))


def test_no_outer_request_before_seal_or_from_formal_evidence(owner):
    owner.generate = lambda *args, **kwargs: pytest.fail("unexpected model dispatch")
    with pytest.raises(ValueError, match="seal"): owner.evolve_agent([])
    owner.phase = "formal_72"
    with pytest.raises(ValueError, match="formal"): owner.evolve_agent([])


def test_substantive_seal_bound_strategy_is_published_separately_from_program(owner):
    rows = [{"task_id": "fixture", "score": 0, "selected_program": "fixture code, not physical evidence"}]
    seal(owner, rows)
    requests = []
    def generate(path, context, **kwargs):
        requests.append(context)
        return {"strategy_version": "new", "instructions": ["inspect measured contact and correct approach before retrying"],
                "evidence_refs": [str((owner.directory / "round_seal.json").resolve())]}
    owner.generate = generate
    result = owner.evolve_agent(rows)
    assert result["strategy_version"] == "new" and len(requests) == 1
    update = json.loads((owner.directory / "agent_update.json").read_text())
    assert update["allowed_evidence_split"] == "dev"
    assert update["next_strategy"] == reference(owner.directory / "next_strategy.json")
    assert owner.focused["initial_strategy"]["strategy_version"] == "old"  # current frozen Agent unchanged


def test_caller_cannot_substitute_other_evidence_after_seal(owner):
    rows = [{"task_id": "fixture", "score": 0}]; seal(owner, rows)
    owner.generate = lambda *args, **kwargs: pytest.fail("unsealed evidence dispatched")
    with pytest.raises(ValueError, match="exact sealed"):
        owner.evolve_agent([{**rows[0], "score": 1}])
