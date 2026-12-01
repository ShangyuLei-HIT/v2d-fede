import argparse
import json

from fede.eal import cli


def test_native_bundle_cannot_be_replayed_by_fake_adapter(tmp_path, monkeypatch, capsys):
    (tmp_path / "run_manifest.json").write_text(json.dumps({"engine": {"name": "isaac_sim_physx"}}))

    def forbidden():
        raise AssertionError("native actions reached fake simulation")

    monkeypatch.setattr(cli, "FakeAdapter", forbidden)
    assert cli.cmd_replay(argparse.Namespace(run=str(tmp_path))) == 2
    assert "native backend replay is not qualified" in capsys.readouterr().out


def test_bundle_validation_checks_nested_robot_observations(tmp_path, monkeypatch, capsys):
    (tmp_path / "action_edges.jsonl").write_text("")
    (tmp_path / "observations.jsonl").write_text(json.dumps({"sample_id": "leak",
        "robot_observable": {"camera": {"world_fact": {"private_truth": 1}}}}) + "\n")
    monkeypatch.setattr(cli, "read_finalized", lambda _: {})
    monkeypatch.setattr(cli, "validate_manifest", lambda _: {})
    monkeypatch.setattr(cli, "validate_jsonl", lambda _: {})
    assert cli.cmd_validate(argparse.Namespace(path=str(tmp_path), run=None)) == 2
    assert "privileged data leaked" in capsys.readouterr().out
