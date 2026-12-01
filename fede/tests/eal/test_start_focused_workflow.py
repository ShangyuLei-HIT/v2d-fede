"""The launcher detaches once and never retries an ambiguous physical intent."""
import json
import os
from pathlib import Path
import sys
import time

import pytest

from tools.fede import start_focused_workflow as launcher


def test_non_public_output_rejected(tmp_path):
    with pytest.raises(ValueError, match="Public"):
        launcher.validate(Path("/tmp/fede_non_public_fixture"))


def test_detached_stdio_session_and_one_launch_intent(tmp_path, monkeypatch):
    tree = tmp_path / "execution_tree"
    (tree / ".venv/bin").mkdir(parents=True)
    (tree / ".venv/bin/python").symlink_to(sys.executable)
    tools = tree / "tools/fede"
    tools.mkdir(parents=True)
    (tools / "watch_workflow_timing.py").write_text("# CPU fixture: exit without services\n")
    (tools / "focused_full_workflow.py").write_text('''import json,os,time
from pathlib import Path
p=Path.cwd().parent
fields=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
identity={'pid':os.getpid(),'start_ticks':int(fields[19]),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
(p/'workflow_supervisor.json').write_text(json.dumps({'identity':identity}))
(p/'fixture_process.json').write_text(json.dumps({'pid':os.getpid(),'session':os.getsid(0),'stdin':os.readlink('/proc/self/fd/0'),'stdout':os.readlink('/proc/self/fd/1')}))
time.sleep(.5)
''')
    monkeypatch.setattr(launcher, "validate", lambda output: (tmp_path, tree))
    (tmp_path / "source_plan.json").write_text(json.dumps({"episodes": [None] * 72}))
    assert launcher.main(["--output", str(tmp_path)]) == 0
    row = json.loads((tmp_path / "fixture_process.json").read_text())
    assert row["session"] == row["pid"]
    assert row["stdin"] == "/dev/null"
    assert row["stdout"] == str(tmp_path / "detached_launcher/workflow.log")
    record = json.loads((tmp_path / "detached_launcher/launch_intent.json").read_text())
    assert record["automatic_replay"] is False and record["success_gate"] == .75 and record["formal_count"] == 72
    with pytest.raises(FileExistsError):
        launcher.main(["--output", str(tmp_path)])
    # Let the CPU-only fixture reap normally; no live native process is involved.
    time.sleep(.6)
