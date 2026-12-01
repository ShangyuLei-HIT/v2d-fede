"""Read-only prior-archive verification and mock preparation; no dispatch."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.rsi.round_archive import snapshot_agent, write_once
from tools.fede import prepare_eal_agent_research as preparation


@pytest.fixture
def prior_factory(tmp_path):
    def create(*, supervisor_sealed=True, missing_round=False):
        root = tmp_path / "prior"
        workspace = tmp_path / "old_workspace"
        workspace.mkdir()
        (workspace / "agent.py").write_text("def policy(observation):\n    return None\n")
        configs, models, snapshots = {}, [], {}
        plan_hash = sha256("same sealed matrix")
        for model, tag in (("gpt-6.1-sol", "gpt"), ("deepseek-v4.1-flash", "deepseek")):
            directory = root / "models" / tag
            config = {"agent_snapshots": {}, "round_ids": {},
                "physical_episode_namespace": "prior_" + tag,
                "initial_memory": {"must_not_import": "OLD_MEMORY_PAYLOAD"},
                "task_program": "OLD_TASK_PROGRAM_PAYLOAD"}
            for agent in ("cap", "aspire"):
                archive = directory / (agent + "_archive")
                snapshot = snapshot_agent(archive, workspace, ["agent.py"], {"model": model, "agent": agent})
                config["agent_snapshots"][agent] = {"archive_root": agent + "_archive",
                    "agent_revision": snapshot["agent_revision"]}
                config["round_ids"][agent] = "prior_round_" + agent
                snapshots[model, agent] = (archive, snapshot)
                if tag == "gpt":
                    round_root = archive / "rounds" / config["round_ids"][agent]
                    write_once(round_root / "synthetic_metrics.json", {"synthetic_only": True})
                    if not (missing_round and agent == "aspire"):
                        write_once(round_root / "round_seal.json", {"status": "aborted", "files": {
                            "synthetic_metrics.json": file_sha256(round_root / "synthetic_metrics.json")}})
            config_path = directory / "research_config.json"
            write_once(config_path, config)
            if tag == "gpt":
                write_once(directory / "campaign/campaign.json", {"synthetic_started": True})
            models.append({"model": model, "config": str(config_path.relative_to(root)),
                "campaign_output": str((directory / "campaign").relative_to(root))})
            configs[model] = config
        manifest = {"plan_hash": plan_hash, "models": models}
        path = root / "manifest.json"
        write_once(path, manifest)
        status = root / "supervisor/status.json"
        write_once(status, {"status": "stopped", "synthetic_only": True})
        lifecycle = root / "supervisor/lifecycle.jsonl"
        lifecycle.write_text('{"event":"synthetic_sealed"}\n')
        if supervisor_sealed:
            write_once(root / "supervisor/supervisor_seal.json", {"status": "stopped",
                "status_sha256": file_sha256(status), "lifecycle_sha256": file_sha256(lifecycle)})
        return SimpleNamespace(root=root, path=path, plan_hash=plan_hash, manifest=manifest,
            configs=configs, snapshots=snapshots, workspace=workspace)
    return create


def test_prior_without_supervisor_seal_cannot_authorize_new_execution(prior_factory):
    prior = prior_factory(supervisor_sealed=False)
    with pytest.raises(ValueError, match="seal the previous execution"):
        preparation.verified_prior_execution(prior.path, prior.plan_hash)


@pytest.mark.parametrize("name", ["status.json", "lifecycle.jsonl"])
def test_tampered_supervisor_evidence_rejects_compatibility_parent(prior_factory, name):
    prior = prior_factory()
    (prior.root / "supervisor" / name).write_text('{"tampered":true}\n')
    with pytest.raises(ValueError, match="seal or its evidence changed"):
        preparation.verified_prior_execution(prior.path, prior.plan_hash)


def test_started_model_requires_both_agent_rounds_sealed(prior_factory):
    prior = prior_factory(missing_round=True)
    with pytest.raises(FileNotFoundError, match="round_seal.json"):
        preparation.verified_prior_execution(prior.path, prior.plan_hash)


def test_relative_prior_paths_verify_archived_bytes_despite_live_source_correction(prior_factory, tmp_path, monkeypatch):
    prior = prior_factory()
    (prior.workspace / "agent.py").write_text("def corrected_policy(observation):\n    return None\n")
    unrelated = tmp_path / "unrelated_cwd"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    assert preparation.verified_prior_execution(prior.path, prior.plan_hash) == prior.manifest
    archive, snapshot = prior.snapshots["gpt-6.1-sol", "cap"]
    entry = next(iter(snapshot["files"].values()))
    (archive / "agent_revisions" / snapshot["agent_revision"][7:] / entry["blob"]).write_bytes(b"tampered archive")
    with pytest.raises(ValueError, match="snapshot blob changed"):
        preparation.verified_prior_execution(prior.path, prior.plan_hash)


def test_compatibility_preparation_binds_new_namespace_failure_policy_and_parent_provenance(
        prior_factory, tmp_path, monkeypatch):
    prior = prior_factory()
    workspace = tmp_path / "new_workspace"
    workspace.mkdir()
    monkeypatch.setattr(preparation, "ROOT", workspace)
    inputs = workspace / "inputs"
    plan = {"plan_hash": prior.plan_hash, "deployments": [{"deployment_id": "synthetic_body"}],
        "config": {"robots": ["synthetic_robot"], "shared_budget": {
            "provider_timeout_seconds": 500, "max_output_tokens_per_call": 20480}},
        "comparison_claim": {"same_upstream_benchmark": False}}
    write_once(inputs / "plan.json", plan)
    material = {"plan_hash": prior.plan_hash, "deployments": {"synthetic_body": "synthetic_manifest.json"}}
    material_path = workspace / "materialization.json"
    write_once(material_path, material)
    monkeypatch.setattr(preparation, "validate_plan", lambda value: value)
    monkeypatch.setattr(preparation, "public_robot_contract", lambda robot: {"robot": robot})
    monkeypatch.setattr(preparation, "build_boundary_pin", lambda **kwargs: {"source_files": {}})
    monkeypatch.setattr(preparation, "selected_sources", lambda pin: [])
    def preserve(value, original, output):
        target = output / "materialization.json"
        write_once(target, value)
        return target.resolve()
    monkeypatch.setattr(preparation, "preserve_materialization", preserve)
    monkeypatch.setattr(preparation, "trial_configurations", lambda *args: {
        agent: {"synthetic/task": {"initial_memory": {}, "resources": "fresh"}}
        for agent in ("cap", "aspire")})
    def attach(prepared, output, **kwargs):
        return {"revision_sha256": sha256(kwargs["entrypoints"]), "synthetic_only": True}
    monkeypatch.setattr(preparation, "attach_agent", attach)
    captured, validated = [], []
    def snapshot(archive, root, files, config, *, parent_agent_revision=None, provenance=None):
        captured.append((copy.deepcopy(config), parent_agent_revision, copy.deepcopy(provenance)))
        return {"agent_revision": sha256({"config": config, "parent": parent_agent_revision})}
    monkeypatch.setattr(preparation, "snapshot_agent", snapshot)
    monkeypatch.setattr("fede.eal.research_campaign.validate_research_config",
                        lambda config: validated.append(copy.deepcopy(config)))
    output = workspace / "runs" / "fresh_compat_v2"
    result = preparation.prepare(inputs, material_path, output, prior_manifest=prior.path)
    assert len(validated) == len(result["models"]) == 2 and len(captured) == 4
    assert result["prior_campaign"]["same_experimental_round"] is False
    assert result["prior_campaign"]["previous_results_preserved"] is True
    assert result["prior_campaign"]["engineering_diagnostics_from_previous_run_observed"] is True
    for config in validated:
        assert config["provider_failure_policy"] == "record_trial_and_continue"
        assert config["physical_episode_namespace"].startswith("fresh_compat_v2_")
        assert config["research_protocol"]["test_feedback_to_outer_rsi"] is False
    for config, parent, provenance in captured:
        assert config["initial_memory"] == {}
        assert parent in {record["agent_revision"] for old in prior.configs.values()
                          for record in old["agent_snapshots"].values()}
        assert provenance["prior_task_programs_imported"] is False
        assert provenance["prior_trial_memory_imported"] is False
        assert provenance["prior_scores_used_for_selection"] is False
        assert provenance["prior_execution_diagnostics_observed"] is True
        assert provenance["performance_improvement_claimed"] is False
        assert provenance["prior_manifest_sha256"] == file_sha256(prior.path)
    assert not any("OLD_MEMORY_PAYLOAD" in path.read_text() or "OLD_TASK_PROGRAM_PAYLOAD" in path.read_text()
                   for path in output.rglob("*.json"))
