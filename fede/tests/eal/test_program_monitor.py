from __future__ import annotations

import json
import subprocess
import sys
import threading

import pytest

from fede.eal.program_monitor import program_line_budget


def program(source):
    namespace = {}
    exec(compile(source, "<generated-budget-test>", "exec"), namespace)
    return namespace["policy"]


SOURCES = [
    "def policy():\n x=0\n while x<10: x+=1\n return x\n",
    "def policy():\n for x in range(10): pass\n return x\n",
    "def policy():\n return [i*i for i in range(10) if i%2]\n",
    "def policy():\n return {i:i*i for i in range(10)}\n",
    "def policy():\n return sum(i*i for i in range(10))\n",
    "def policy():\n def helper():\n  for x in range(10): pass\n  return x\n return helper()\n",
    "def helper(n):\n return n if n<1 else helper(n-1)+1\ndef policy():\n return helper(10)\n",
    "def policy():\n x=0\n for i in range(10):\n  if i%2: continue\n  x+=i\n return x\n",
    "def policy():\n x=0\n while x<10:\n  x+=1\n return x\n",
    "def policy():\n try:\n  raise ValueError('same')\n except ValueError:\n  return 4\n",
]


@pytest.mark.parametrize("source", SOURCES)
def test_local_and_trace_count_identical_generated_lines_and_wall_checks(source):
    function = program(source)
    results = []
    for legacy in (True, False):
        walls = []
        with program_line_budget(function, 260, lambda: walls.append(True), ValueError,
                                 force_legacy=legacy) as budget:
            result = function()
        results.append((result, budget.remaining, walls))
    assert results[0] == results[1]


@pytest.mark.parametrize("source", [
    "def policy():\n while True: pass\n",
    "def policy():\n x=0\n while True: x+=1\n",
    "def policy():\n def inner():\n  while True: pass\n inner()\n",
    "def helper():\n while True: pass\ndef policy():\n helper()\n",
])
@pytest.mark.parametrize("legacy", [False, True])
def test_infinite_same_line_loops_cannot_bypass_guard(source, legacy):
    # A regression must fail the test, never hang the test runner.
    script = """
import json
from fede.eal.program_monitor import program_line_budget
ns={}
exec(compile(SOURCE, '<bounded-loop>', 'exec'), ns)
try:
 with program_line_budget(ns['policy'], 20, lambda: None, ValueError, force_legacy=LEGACY) as budget:
  ns['policy']()
except ValueError as exc:
 print(json.dumps({'message':str(exc),'remaining':budget.remaining,'backend':budget.backend}))
else:
 raise AssertionError('loop escaped')
""".replace("SOURCE", repr(source)).replace("LEGACY", repr(legacy))
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5, check=True)
    assert json.loads(result.stdout)["remaining"] == -1


def test_existing_trace_is_restored_on_user_exception():
    function = program("def policy():\n raise RuntimeError('actual failure')\n")
    old = sys.gettrace()
    def external_trace(frame, event, arg):
        return external_trace
    sys.settrace(external_trace)
    try:
        with pytest.raises(RuntimeError, match="actual failure"):
            with program_line_budget(function, 20, lambda: None, ValueError) as budget:
                assert budget.backend == "settrace"
                function()
        assert sys.gettrace() is external_trace
    finally:
        sys.settrace(old)


def test_occupied_monitor_ids_are_not_stolen():
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        pytest.skip("Python 3.12 monitoring")
    claimed = []
    try:
        for tool in (3, 4):
            if monitoring.get_tool(tool) is None:
                monitoring.use_tool_id(tool, "other-owner")
                claimed.append(tool)
        function = program("def policy():\n return 4\n")
        with program_line_budget(function, 20, lambda: None, ValueError) as budget:
            assert budget.backend == "settrace"
            assert function() == 4
        assert all(monitoring.get_tool(tool) == "other-owner" for tool in claimed)
    finally:
        for tool in claimed:
            monitoring.free_tool_id(tool)


def test_unavailable_monitoring_uses_legacy(monkeypatch):
    monkeypatch.setattr(sys, "monitoring", None, raising=False)
    function = program("def policy():\n return 4\n")
    with program_line_budget(function, 20, lambda: None, ValueError) as budget:
        assert budget.backend == "settrace"
        assert function() == 4


def test_other_thread_execution_does_not_consume_this_thread_budget():
    function = program("def policy():\n return [i for i in range(50)]\n")
    with program_line_budget(function, 200, lambda: None, ValueError) as budget:
        worker = threading.Thread(target=function)
        worker.start()
        worker.join(timeout=3)
        assert not worker.is_alive()
        assert budget.remaining == 200
        function()
        assert budget.remaining < 200


def test_nested_guard_scopes_and_tool_events_clean_up():
    function = program("def policy():\n return [i for i in range(5)]\n")
    monitoring = getattr(sys, "monitoring", None)
    owners = {tool: monitoring.get_tool(tool) for tool in (3, 4)} if monitoring else {}
    with program_line_budget(function, 200, lambda: None, ValueError) as outer:
        with program_line_budget(function, 200, lambda: None, ValueError) as inner:
            function()
        assert outer.remaining == 200 and inner.remaining < 200
        function()
        assert outer.remaining < 200
    if monitoring:
        for tool, owner in owners.items():
            assert monitoring.get_tool(tool) == owner
            if owner is None:
                assert monitoring.get_local_events(tool, function.__code__) == 0


def test_wall_failure_propagates_and_cleans_up():
    function = program("def policy():\n for i in range(50): pass\n")
    def wall():
        raise TimeoutError("wall exhausted")
    old = sys.gettrace()
    with pytest.raises(TimeoutError, match="wall exhausted"):
        with program_line_budget(function, 129, wall, ValueError):
            function()
    assert sys.gettrace() is old


def test_concurrent_budgets_for_shared_code_remain_independent():
    function = program("def policy():\n return [i for i in range(50)]\n")
    barrier = threading.Barrier(2)
    results, errors = [], []
    def worker(limit):
        try:
            with program_line_budget(function, limit, lambda: None, ValueError) as budget:
                barrier.wait(timeout=3)
                function()
                results.append((limit, budget.remaining))
        except BaseException as exc:
            errors.append(exc)
    threads = [threading.Thread(target=worker, args=(limit,)) for limit in (200, 300)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors and len(results) == 2
    assert len({limit-remaining for limit, remaining in results}) == 1


def test_local_budget_exception_cannot_be_caught_to_disable_monitoring():
    if getattr(sys, "monitoring", None) is None or sys.gettrace() is not None:
        pytest.skip("requires local monitoring")
    if all(sys.monitoring.get_tool(tool) is not None for tool in (3, 4)):
        pytest.skip("local monitoring slots occupied")
    script = """
from fede.eal.program_monitor import program_line_budget
ns={}
exec(compile('def policy():\\n try:\\n  while True: pass\\n except Exception:\\n  while True: pass\\n', '<caught-budget>', 'exec'),ns)
try:
 with program_line_budget(ns['policy'],20,lambda:None,ValueError):
  ns['policy']()
except ValueError:
 print('bounded')
else:
 raise AssertionError('guard escaped')
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5, check=True)
    assert result.stdout.strip() == "bounded"
