"""Lifecycle boundaries are tested without claiming native qualification."""
import argparse
import copy
import json
from types import SimpleNamespace

import pytest

from fede.eal.cli import build_parser, main
from fede.eal.scenes.cli import _check_modes
from fede.eal.scenes.generator import write_new_json


def test_manifest_mode_rejects_random_overrides_before_any_output(tmp_path, capsys):
    out = tmp_path / "not_created"
    assert main(["run", "--task", "tote_exchange", "--scene-manifest", "missing.json",
                 "--seed", "4", "--output", str(out)]) == 2
    assert not out.exists()
    assert "manifest mode cannot receive" in capsys.readouterr().out


@pytest.mark.parametrize("flag,value", [("--scene-mode", "procedural"), ("--randomization-profile", "clean"),
                                        ("--source-root", "somewhere"), ("--scene", "somewhere")])
def test_manifest_input_is_exclusive(flag, value, tmp_path):
    args = build_parser().parse_args(["run", "--task", "tote_exchange", "--scene-manifest", "scene.json",
                                     flag, value, "--output", str(tmp_path / "run")])
    with pytest.raises(ValueError, match="manifest mode"):
        _check_modes(args)


def test_standard_defaults_are_randomized_certified_and_do_not_choose_a_policy(tmp_path):
    args = build_parser().parse_args(["run", "--task", "tote_exchange", "--output", str(tmp_path)])
    assert _check_modes(args) == "procedural"
    assert args.qualification == "certified"
    assert args.seed is None and args.policy is None and args.actions is None and not args.reference


def test_build_cannot_silently_become_policy_execution(tmp_path):
    args = build_parser().parse_args(["scene-build", "--task", "tote_exchange", "--reference", "--output", str(tmp_path)])
    with pytest.raises(ValueError, match="cannot execute"):
        _check_modes(args)


def test_atomic_receipts_do_not_overwrite_or_destroy_interrupted_evidence(tmp_path):
    target = tmp_path / "receipt.json"
    write_new_json(target, {"seed": 42})
    with pytest.raises(FileExistsError):
        write_new_json(target, {"seed": 43})
    assert json.loads(target.read_text()) == {"seed": 42}
    # Even an interrupted publication is evidence, and may not be reused.
    interrupted = tmp_path / "other.json.partial"
    interrupted.write_text('{"uncertain":')
    with pytest.raises(FileExistsError):
        write_new_json(tmp_path / "other.json", {"seed": 99})
    assert interrupted.read_text() == '{"uncertain":'


def test_episode_identity_and_seed_do_not_depend_on_action_outcome(tmp_path):
    from fede.eal.adapters.fake import FakeAdapter
    from tools.run_tote_exchange_eal import save_episode
    adapter = FakeAdapter(seed=1)
    adapter.start_episode({"episode_id": "ep"})
    result = adapter.run_attempt({"attempt_id": "attempt_000"})
    result["judgement"] = {"task_success": False, "conditions": {}, "evidence_errors": []}
    result["native_execution"] = {"executed": False, "scope": "serialization_fixture"}
    backend = SimpleNamespace(episode={"episode_id": "ep"}, spec={},
        manifest={"variant": "base", "seed": 123}, stage_hash="0"*64, frames=[],
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    profile = {"id": "fixture", "usd_sha256": "0"*64}
    save_episode(tmp_path / "one", backend, result, profile, diagnostic=True)
    changed = copy.deepcopy(result)
    changed["action_digest"] = "sha256:" + "b"*64
    save_episode(tmp_path / "two", backend, changed, profile, diagnostic=True)
    a, b = [json.loads(next((tmp_path / name).rglob("episode.json")).read_text()) for name in ("one", "two")]
    assert a["episode_key"] == b["episode_key"]
    assert json.loads(next((tmp_path / "one").rglob("attempt.json")).read_text())["scene_seed"] == 123
