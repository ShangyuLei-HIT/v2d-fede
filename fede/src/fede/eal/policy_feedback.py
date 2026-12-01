"""Return unapplied command errors to a frozen live-repair policy.

No state restore or physics stepping occurs here. Errors after physical time
advanced remain terminal, since replaying them could duplicate real actions.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path


class LivePolicyFeedback:
    def __init__(self, max_rejections=8):
        self.max_rejections = max_rejections
        self.events = []

    def rejected(self, policy, error, command, *, task, tick, action_index,
                 physics_unchanged):
        hook = getattr(policy, "record_native_feedback", None)
        if (not physics_unchanged or not callable(hook)
                or len(self.events) >= self.max_rejections):
            return False
        event = {"schema": "fede.eal.native_live_repair_event.v1",
            "event_index": len(self.events), "task": task,
            "kind": "native_command_rejected", "recovery_mode": "live_continue",
            "physics_tick": tick, "native_action_index": action_index,
            "command_applied": False, "physics_advanced": False,
            "command": copy.deepcopy(command),
            "error_type": type(error).__name__, "error": str(error)}
        self.events.append(event)
        directory = os.environ.get("FEDE_EAL_PROVIDER_TRACE_DIR")
        if directory:
            path = Path(directory).parent / "native_live_repair_events.jsonl"
            with path.open("a") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
        hook(copy.deepcopy(event), repair=True)
        return True


def forward_feedback(wrapper, wrapped):
    """Keep the explicit repair hook through observation/action boundary wrappers."""
    hook = getattr(wrapped, "record_native_feedback", None)
    if callable(hook):
        wrapper.record_native_feedback = hook
    return wrapper
