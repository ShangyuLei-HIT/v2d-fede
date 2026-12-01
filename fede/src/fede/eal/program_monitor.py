"""Bound generated Python without tracing calls inside trusted native APIs.

Python 3.12 local LINE events omit same-line loop backedges, so JUMP events
charge those edges too. Older runtimes and occupied monitor IDs use the
original thread-local trace guard. No global monitoring events are enabled.
API: https://docs.python.org/3.12/library/sys.monitoring.html
"""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from types import CodeType, FunctionType

_ACTIVE = threading.local()
_TOOL_IDS = (3, 4)


def _program_codes(function):
    filename = function.__code__.co_filename
    pending = [function.__code__]
    pending.extend(value.__code__ for value in function.__globals__.values()
                   if isinstance(value, FunctionType) and value.__code__.co_filename == filename)
    result, seen = [], set()
    while pending:
        code = pending.pop()
        if id(code) in seen:
            continue
        seen.add(id(code))
        result.append(code)
        pending.extend(value for value in code.co_consts if isinstance(value, CodeType))
    return result


class _LineBudget:
    def __init__(self, function, limit, check_wall, error_type):
        self.remaining = limit
        self.check_wall, self.error_type = check_wall, error_type
        self.filename = function.__code__.co_filename
        self.backend = "settrace"
        self.lines = {}

    def charge(self):
        # Monitoring is process-wide; settrace's original scope is this thread
        # and its innermost currently executing program budget.
        if getattr(_ACTIVE, "budget", None) is not self:
            return
        self.remaining -= 1
        if self.remaining < 0:
            raise self.error_type("generated program Python line limit exhausted")
        if self.remaining % 128 == 0:
            self.check_wall()

    def line(self, code, line_number):
        self.charge()

    def jump(self, code, offset, destination):
        if destination <= offset:
            lines = self.lines[code]
            if lines.get(offset) == lines.get(destination):
                self.charge()

    def trace(self, frame, event, arg):
        if frame.f_code.co_filename != self.filename:
            return None
        if event == "line":
            self.charge()
        return self.trace


@contextmanager
def program_line_budget(function, limit, check_wall, error_type, *, force_legacy=False):
    """Count generated lines/backedges and restore every owned hook on exit."""
    budget = _LineBudget(function, limit, check_wall, error_type)
    previous = getattr(_ACTIVE, "budget", None)
    old_trace = sys.gettrace()
    monitoring = getattr(sys, "monitoring", None)
    tool_id, codes = None, []
    if monitoring is not None and not force_legacy and old_trace is None:
        for candidate in _TOOL_IDS:
            try:
                monitoring.use_tool_id(candidate, "fede.generated_program_budget")
            except ValueError:
                continue
            tool_id = candidate
            break
    _ACTIVE.budget = budget
    try:
        if tool_id is None:
            try:
                sys.settrace(budget.trace)
                yield budget
            finally:
                sys.settrace(old_trace)
        else:
            budget.backend = "sys.monitoring.local"
            try:
                codes = _program_codes(function)
                budget.lines = {code: {offset: line for start, end, line in code.co_lines()
                                      for offset in range(start, end)} for code in codes}
                monitoring.register_callback(tool_id, monitoring.events.LINE, budget.line)
                monitoring.register_callback(tool_id, monitoring.events.JUMP, budget.jump)
                for code in codes:
                    monitoring.set_local_events(tool_id, code, monitoring.events.LINE | monitoring.events.JUMP)
                yield budget
            finally:
                # free_tool_id alone deliberately does NOT clear events or
                # callbacks in CPython; clear both before releasing ownership.
                for code in codes:
                    monitoring.set_local_events(tool_id, code, 0)
                monitoring.register_callback(tool_id, monitoring.events.LINE, None)
                monitoring.register_callback(tool_id, monitoring.events.JUMP, None)
                monitoring.free_tool_id(tool_id)
    finally:
        _ACTIVE.budget = previous
