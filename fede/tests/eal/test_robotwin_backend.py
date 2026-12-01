from __future__ import annotations

import json
import subprocess

from fede.eal.backends.robotwin import RoboTwinBackend


def test_robotwin_hello_uses_worker_interpreter_dependency_probe(tmp_path, monkeypatch):
    for name in ("envs", "scripts", "assets"):
        (tmp_path / name).mkdir()
    (tmp_path / "README.md").write_text("root", encoding="utf-8")

    def fake_run(command, **kwargs):
        assert command[0] == "worker-python"
        return subprocess.CompletedProcess(command, 0, json.dumps({name: True for name in ("sapien", "mplib", "curobo", "pytorch3d")}), "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    receipt = RoboTwinBackend(tmp_path, python="worker-python").hello()
    assert receipt["status"] == "available"
    assert receipt["missing"] == []
    assert receipt["capability_receipt"]["dependency_probe"]["missing"] == []
