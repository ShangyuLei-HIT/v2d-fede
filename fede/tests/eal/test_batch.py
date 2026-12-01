from __future__ import annotations

from pathlib import Path

import pytest

from fede.eal.batch import ResumeLedger, derive_seed, plan_matrix


def test_matrix_identity_is_independent_of_worker_order():
    kwargs = {
        "namespace": "ns",
        "config_sha256": "sha256:cfg",
        "tasks": ["task"],
        "scenes": ["scene"],
        "scene_seeds": [0, 1],
        "embodiments": ["fake"],
        "initial_states": ["authored", "perturbed"],
        "repetitions": 2,
    }
    left = plan_matrix(**kwargs)
    right = plan_matrix(**{**kwargs, "scene_seeds": [1, 0]})
    assert [row["episode_key"] for row in left] == [row["episode_key"] for row in right]
    assert derive_seed("ns", task="task", scene="scene", split="dev", embodiment="fake", initial_state="authored", repetition=0) == derive_seed("ns", task="task", scene="scene", split="dev", embodiment="fake", initial_state="authored", repetition=0)


def test_resume_ledger_is_append_only(tmp_path: Path):
    ledger = ResumeLedger(tmp_path / "ledger.jsonl")
    assert ledger.complete("ep", {"outcome": "complete_fail"})
    assert not ledger.complete("ep", {"episode_key": "ep", "outcome": "complete_fail"})
    with pytest.raises(ValueError):
        ledger.complete("ep", {"outcome": "first_success"})
    assert ledger.pending([{"episode_key": "ep"}, {"episode_key": "new"}]) == [{"episode_key": "new"}]
