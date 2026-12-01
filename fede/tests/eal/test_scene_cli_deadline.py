"""The public CLI deadline owns the whole request and its nested sessions."""
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from fede.eal.cli import build_parser
from fede.eal.scenes import cli


def _args(output, timeout):
    return build_parser().parse_args([
        "scene-build", "--task", "tote_exchange", "--seed", "5",
        "--wall-timeout", str(timeout), "--output", str(output),
    ])


def _alive(pid):
    stat = Path(f"/proc/{pid}/stat")
    return stat.exists() and stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"


def test_whole_request_deadline_kills_nested_sessions_only(tmp_path, monkeypatch, capsys):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/run_eal_scene.py").write_text('''
import json, os, signal, subprocess, sys, time
from pathlib import Path
request = json.loads(sys.argv[2])
output = Path(request["output"])
output.mkdir()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c",
    "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"],
    start_new_session=True)
(output / "pids.json").write_text(json.dumps([os.getpid(), child.pid]))
time.sleep(60)
''')
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace())
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
    output = tmp_path / "request"
    started = time.monotonic()
    try:
        assert cli.dispatch(_args(output, 1.5)) == 124
        assert time.monotonic() - started < 2.5
        assert unrelated.poll() is None
        assert all(not _alive(pid) for pid in json.loads((output / "pids.json").read_text()))
        receipt = json.loads((output / "request_supervision.json").read_text())
        assert receipt["timed_out"] and receipt["scope"] == "entire_CLI_request"
        assert json.loads(capsys.readouterr().out)["failure_class"] == "budget_exhausted"
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=2)


def test_existing_output_is_not_modified_by_supervisor(tmp_path, monkeypatch):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/run_eal_scene.py").write_text("raise SystemExit(42)\n")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace())
    output = tmp_path / "existing"
    output.mkdir()
    (output / "evidence").write_bytes(b"preserve exact original evidence")
    assert cli.dispatch(_args(output, 2)) == 42
    assert sorted(path.name for path in output.iterdir()) == ["evidence"]
    assert (output / "evidence").read_bytes() == b"preserve exact original evidence"
