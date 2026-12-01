"""Same-thread continuation of a native API program across physical callbacks.

A command suspends the program; only the native host applies it. The next host
observation resumes the same stack. No thread, simulator reset, observation
prediction, or action replay is used. See greenlet's documented switch protocol.
"""
from __future__ import annotations

import contextvars
import math
from pathlib import Path
import sys
import threading


def greenlet_runtime():
    try:
        import greenlet
    except ImportError:
        dependency = Path("/workspace/fede/.runtime/greenlet_py312")
        if not (dependency / "greenlet").is_dir():
            raise RuntimeError("native program continuation requires the pinned Public greenlet runtime")
        sys.path.insert(0, str(dependency))
        import greenlet
    if greenlet.__version__ != "3.5.6":
        raise RuntimeError("native continuation requires pinned greenlet 3.5.6")
    return greenlet


class NativeProgramPump:
    def __init__(self, program, bind_observation):
        runtime = greenlet_runtime()
        self._runtime = runtime
        self._thread = threading.get_ident()
        self._bind = bind_observation
        self._program = program
        self._worker = None
        self._closed = False
        self._pending = False
        self._last_time = None
        self.commands_emitted = 0
        self.commands_confirmed_by_new_observation = 0

    def command(self, command):
        if self._closed or self._runtime.getcurrent() is not self._worker:
            raise RuntimeError("only the currently running native program may submit commands")
        self._pending = True
        self.commands_emitted += 1
        # The host's next observation is the only acknowledgement. A switch
        # return does not itself certify a grasp or task outcome.
        return self._worker.parent.switch(command)

    def __call__(self, observation, public_task):
        if threading.get_ident() != self._thread:
            raise RuntimeError("native SDK continuation cannot move between threads")
        if self._closed:
            return None
        now = observation.get("sim_time", observation.get("robot_observable", {}).get("sim_time"))
        if type(now) not in (int, float) or not math.isfinite(now) or self._last_time is not None and now < self._last_time:
            raise ValueError("native continuation requires a monotonic observed clock")
        if self._pending:
            if now <= self._last_time:
                raise ValueError("an unapplied command cannot be acknowledged or replayed")
            self._pending = False
            self.commands_confirmed_by_new_observation += 1
        self._last_time = now
        self._bind(observation, public_task)
        if self._worker is None:
            self._worker = self._runtime.greenlet(self._program)
            self._worker.gr_context = contextvars.copy_context()
        try:
            result = self._worker.switch()
        except BaseException:
            self._closed = True
            raise
        if self._worker.dead:
            self._closed = True
            if result is not None:
                raise ValueError("native API program must return None after completing its commands")
            return None
        if not self._pending or not isinstance(result, dict):
            self._closed = True
            raise ValueError("native program suspended outside the guarded command interface")
        return result

    def reject_unapplied(self, exception):
        """Stop rather than retry a suspended command with ambiguous outcome."""
        self._closed = True
        if self._worker is not None and not self._worker.dead:
            self._worker.throw(exception)

    def close(self):
        """Unwind a suspended program when its native host ends the episode."""
        self._closed = True
        if self._worker is not None and not self._worker.dead:
            try:
                self._worker.throw(NativeProgramHostStopped())
            except NativeProgramHostStopped:
                pass


class NativeProgramHostStopped(BaseException):
    """Host control flow, deliberately outside generated error-repair loops."""
