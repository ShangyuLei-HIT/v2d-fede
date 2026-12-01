"""Actual CPU process lifecycle checks; no simulator, GPU, or T1 claim."""
import json
import os
import signal
import sys
import time

import pytest

from fede.eal.scenes.native import supervise_process
from tools import run_eal_replay_campaign as driver

q = driver.qualification


class NoGpuSampler:
    def __init__(self, *args, **kwargs):
        pass

    def sample(self, owned):
        pass

    def close(self, **kwargs):
        pass

    def next_poll_seconds(self):
        return .02


@pytest.mark.parametrize("exit_code", [0, 7])
def test_actual_independent_finalizer_exit_is_observed(tmp_path, exit_code):
    code, timed_out = supervise_process([sys.executable, "-c", f"raise SystemExit({exit_code})"],
        output=tmp_path, deadline=time.monotonic() + 5, log_name="finalizer.log")
    process = json.loads((tmp_path / "process.json").read_text())
    assert code == exit_code and timed_out is False
    assert process["pid"] != os.getpid()
    assert process["owned_process_group"] == process["pid"]
    assert q.process_identity(process["pid"]) is None


@pytest.mark.parametrize("finalizer_exit", [0, 7])
def test_batch_supervisor_observes_worker_wait_for_separate_finalizer(tmp_path, monkeypatch, finalizer_exit):
    monkeypatch.setattr(q, "PerformanceSampler", NoGpuSampler)
    program = '''import json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
child = subprocess.Popen([sys.executable, "-c", "raise SystemExit("+sys.argv[2]+")", str(root)], start_new_session=True)
code = child.wait()
(root / "observed_finalizer.json").write_text(json.dumps({"pid": child.pid, "exit_code": code}))
raise SystemExit(code)
'''
    code, timed_out = q.supervise([sys.executable, "-c", program, str(tmp_path), str(finalizer_exit)],
                                  tmp_path, time.monotonic() + 5, "supervisor.log")
    assert (code, timed_out) == (finalizer_exit, False)
    assert json.loads((tmp_path / "observed_finalizer.json").read_text())["exit_code"] == finalizer_exit
    assert q.live_item_processes(tmp_path) == []


def test_finalizer_surviving_exit_zero_parent_blocks_next_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(q, "PerformanceSampler", NoGpuSampler)
    program = '''import json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)", str(root)], start_new_session=True)
(root / "orphan_finalizer.json").write_text(json.dumps({"pid": child.pid}))
'''
    child_identity = None
    try:
        with pytest.raises(RuntimeError, match="descendants remain alive"):
            q.supervise([sys.executable, "-c", program, str(tmp_path)], tmp_path,
                        time.monotonic() + 5, "supervisor.log")
        child_pid = json.loads((tmp_path / "orphan_finalizer.json").read_text())["pid"]
        child_identity = q.process_identity(child_pid)
        assert child_identity and child_identity["session"] == child_pid
        assert any(row["pid"] == child_pid for row in q.live_item_processes(tmp_path))
    finally:
        # This test owns exactly this child; no pre-existing process is signalled.
        if child_identity is None and (tmp_path / "orphan_finalizer.json").exists():
            child_identity = q.process_identity(json.loads((tmp_path / "orphan_finalizer.json").read_text())["pid"])
        if child_identity and q.same_process(child_identity):
            os.kill(child_identity["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 2
            while q.same_process(child_identity) and time.monotonic() < deadline:
                time.sleep(.01)
            assert not q.same_process(child_identity)
