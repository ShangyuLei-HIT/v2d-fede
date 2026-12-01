"""Frozen policy loading preserves an explicit native rejection feedback hook."""
import sys

import pytest

from fede.eal.comparison_campaign import integration_revision, load_attached_policy
from fede.eal.scenes.contracts import file_sha256


@pytest.mark.parametrize("hook", ["module", "function", "absent"])
def test_attached_policy_forwards_feedback_hook(tmp_path, monkeypatch, hook):
    module = "attached_feedback_fixture_" + hook
    source = tmp_path / (module + ".py")
    text = "events = []\ndef policy(*args): return None\n"
    if hook != "absent":
        text += ("def record_native_feedback(event, **kwargs):\n"
                 "    events.append(('module', event, kwargs))\n")
    if hook == "function":
        text += ("def function_hook(event, **kwargs):\n"
                 "    events.append(('function', event, kwargs))\n"
                 "policy.record_native_feedback = function_hook\n")
    source.write_text(text)
    contract = {"provider_kind": "codex_cli", "model_id": "fixture-model",
                "context_window_tokens": 10000, "model_max_output_tokens": 1000,
                "provider_timeout_seconds": 180, "limits_source": "CPU fixture",
                "output_limit_enforcement": "observed_after_response", "output_limit_parameter": None}
    integration = {"agent_profile": "offline_data_engine", "provider_contract": contract,
                   "entrypoints": {"tote_exchange": module + ":policy"},
                   "source_files": {str(source): file_sha256(source)}}
    integration["revision_sha256"] = integration_revision(integration)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        callback = load_attached_policy({"policy": module + ":policy", "agent_integration": integration,
                                        "agent_profile": "offline_data_engine"}, "tote_exchange")
        if hook == "absent":
            assert not hasattr(callback, "record_native_feedback")
        else:
            callback.record_native_feedback({"command_applied": False}, repair=True)
            assert sys.modules[module].events == [(hook, {"command_applied": False}, {"repair": True})]
    finally:
        sys.modules.pop(module, None)
