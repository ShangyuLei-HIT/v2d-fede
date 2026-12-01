"""Synthetic grasp-service integration checks; no provider, model, or robot calls."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest

from tools.fede.aspire_service_protocol import (
    GRASPING_IDENTITY_KEYS,
    GRASPING_PUBLIC_CONTRACT,
    check_unavailable_tool_references,
    configure_worker_tools,
    grasping_transition,
    grasping_url,
    guard_public_functions,
    optional_tool,
    repair_protocol_transition,
    same_tool_protocol,
    verify_grasping_identity,
    worker_tool_settings,
)
from tools.fede.aspire_staged_generation import build_implementation_prompt, build_planner_prompt
from tools.fede.run_aspire_task_debug import Pilot, sha


def fixture_identity(tmp_path):
    script = tmp_path / "service.py"
    script.write_text("# synthetic model service only\n")
    expected = {"enabled": True, "backend": "finegrasp", "variant": "fixture",
                "model_repository": "fixture/model", "model_revision": "fixed-model",
                "source_revision": "fixed-source", "checkpoint_sha256": "a" * 64,
                "checkpoint_hash_kind": "file", "runtime_source_manifest_sha256": "b" * 64,
                "adapter_sha256": sha(script.read_bytes())[7:], "service_script": str(script),
                "service_url": "http://127.0.0.1:8115"}
    actual = {key: expected[key] for key in GRASPING_IDENTITY_KEYS}
    actual.update(fully_loaded=True, inference={"dtype": "float32"}, runtime_packages={"torch": "fixture"},
                  output_contract={"frame": "camera"})
    return expected, actual


def pilot(tmp_path, config):
    result = Pilot.__new__(Pilot)
    result.root = tmp_path
    result.config = config
    result.previous_roots = []
    return result


@pytest.mark.parametrize("pointing,grasping", [(False, False), (True, False), (False, True), (True, True)])
def test_tools_are_independent_and_method_requires_availability(tmp_path, pointing, grasping):
    run = pilot(tmp_path, {"pointing": {"enabled": pointing, "variant": "point"},
                           "grasping": {"enabled": grasping, "variant": "grasp"}})
    available = run._service_capabilities()
    assert ("plan_grasp" not in available["unavailable_functions"]) is grasping
    assert ("point_prompt_molmo" not in available["unavailable_functions"]) is pointing
    run.config["method"] = {"name": "grasp proposal use", "requirements": ["Use an actual returned proposal"],
                            "required_public_tools": ["plan_grasp"]}
    if grasping:
        assert run._method_requirements()["required_public_tools"] == ["plan_grasp"]
    else:
        with pytest.raises(ValueError, match="unavailable"):
            run._method_requirements()


def test_disabled_omitted_protocols_match_but_new_model_and_adapter_do_not():
    assert same_tool_protocol({}, {"pointing": {"enabled": False}, "grasping": {"enabled": False}})
    config = {"grasping": {"enabled": True, "model_revision": "one", "adapter_sha256": "a"}}
    for key in ("model_revision", "adapter_sha256", "runtime_source_manifest_sha256"):
        changed = copy.deepcopy(config)
        changed["grasping"][key] = "different"
        assert not same_tool_protocol(config, changed)
    with pytest.raises(ValueError, match="boolean"):
        optional_tool({"grasping": {"enabled": 1}}, "grasping")


def test_grasping_identity_requires_loaded_model_exact_source_and_runtime(tmp_path):
    expected, actual = fixture_identity(tmp_path)
    assert verify_grasping_identity(expected, actual)["fully_loaded"]
    for key in GRASPING_IDENTITY_KEYS:
        changed = {**actual, key: "different"}
        with pytest.raises(ValueError, match=key):
            verify_grasping_identity(expected, changed)
    with pytest.raises(ValueError, match="complete verified"):
        verify_grasping_identity(expected, {**actual, "fully_loaded": False})
    Path(expected["service_script"]).write_text("# replaced adapter\n")
    with pytest.raises(ValueError, match="adapter differs"):
        verify_grasping_identity(expected, actual)


def test_campaign_identity_cannot_drift(tmp_path, monkeypatch):
    expected, actual = fixture_identity(tmp_path)
    run = pilot(tmp_path, {"grasping": expected})
    class Opener:
        def open(self, url, timeout):
            assert url == expected["service_url"] + "/metadata"
            return io.BytesIO(json.dumps(actual).encode())
    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    run._verify_grasping_identity()
    run._verify_grasping_identity()
    actual["inference"] = {"dtype": "changed"}
    with pytest.raises(ValueError, match="changed during"):
        run._verify_grasping_identity()


@pytest.mark.parametrize("url", ["http://remote:8115", "https://127.0.0.1:8115", "http://user:pass@127.0.0.1:8115", "http://127.0.0.1:8115/plan"])
def test_worker_endpoint_is_local_only(url):
    with pytest.raises(ValueError, match="loopback"):
        grasping_url({"grasping": {"enabled": True, "service_url": url}})


def test_worker_overrides_ambient_endpoint_and_blocks_aliases():
    config = {"grasping": {"enabled": True, "service_url": "http://127.0.0.1:8115"}}
    environment = {"GRASPNET_SERVICE_URL": "http://wrong:9999"}
    settings = worker_tool_settings(config)
    unavailable = configure_worker_tools({"tool_services": settings}, environment)
    assert environment["GRASPNET_SERVICE_URL"] == "http://127.0.0.1:8115"
    assert unavailable == {"point_prompt_molmo"}
    unavailable = configure_worker_tools({"tool_services": worker_tool_settings({})}, environment)
    assert "GRASPNET_SERVICE_URL" not in environment
    for source in ("plan_grasp(depth,K,mask)", "f=plan_grasp\nf(depth,K,mask)"):
        with pytest.raises(ValueError, match="unavailable"):
            check_unavailable_tool_references(source, unavailable)
    guarded = guard_public_functions({"plan_grasp": lambda: pytest.fail("must not call service")}, unavailable)
    with pytest.raises(ValueError, match="unavailable"):
        guarded["plan_grasp"]()
    assert configure_worker_tools({}, environment) == set()  # Explicit standalone legacy compatibility.


def test_disabled_alias_stops_before_native_environment_construction(tmp_path):
    from tools.fede.aspire_native_worker import run_attempt
    result = run_attempt({"seed": 101, "source": "f=plan_grasp\nf(None,None,None)",
                          "tool_services": worker_tool_settings({})}, tmp_path)
    assert result["program_ok"] is False
    assert "unavailable" in json.dumps(result)
    assert not (tmp_path / "public_trace.jsonl").exists()


def test_cross_grasping_repair_requires_explicit_reason_and_never_crosses_other_tools():
    old = {"perception": {"backend": "seg"}, "pointing": {"enabled": True, "model_revision": "point"}}
    new = {**old, "grasping": {"enabled": True, "model_revision": "grasp"}}
    assert repair_protocol_transition(new, old) is False
    new["feedback"] = {"cross_grasping_repair": True}
    with pytest.raises(ValueError, match="grasping_change_reason"):
        repair_protocol_transition(new, old)
    new["development"] = {"grasping_change_reason": "Explicit addition of grasp proposals"}
    transition = repair_protocol_transition(new, old)
    assert transition["prior_scores_are_current_protocol_evidence"] is False
    assert grasping_transition(new, old)["previous_scores_pooled_with_current"] is False
    assert repair_protocol_transition(new, new) is None
    other = {**old, "pointing": {"enabled": True, "model_revision": "different"}}
    assert repair_protocol_transition(new, other) is False


def test_repair_roots_preserve_explicit_old_source_but_duplicate_protocol_stays_distinct(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    (old / "config.toml").write_text('[perception]\nbackend="seg"\n')
    current = tmp_path / "current"
    current.mkdir()
    config = {"perception": {"backend": "seg"}, "grasping": {"enabled": True, "variant": "candidate"},
              "feedback": {"cross_grasping_repair": True},
              "development": {"grasping_change_reason": "Candidate model addition"}}
    run = pilot(current, config)
    run.previous_roots = [old]
    assert run._repair_compatible_roots() == [old, current]
    assert not same_tool_protocol(config, run._config_for_root(old))
    config["feedback"]["cross_grasping_repair"] = False
    assert run._repair_compatible_roots() == [current]


def test_transition_metadata_survives_both_staged_roles():
    transition = {"scope": "implementation input only", "prior_scores_are_current_protocol_evidence": False}
    prompt = {"repair_targets": [{"program": "print('synthetic')", "source_sha256": "hash",
                                   "source_tool_protocol": {"grasping": {"enabled": False}},
                                   "current_tool_protocol": {"grasping": {"enabled": True}},
                                   "tool_protocol_transition": transition}]}
    planned = build_planner_prompt(prompt, include_repair_source=True)
    assert planned["repair_targets"][0]["tool_protocol_transition"] == transition
    actor = build_implementation_prompt(prompt, json.dumps({"hypothesis": "synthetic test"}),
                                        plan_id="synthetic-plan", finish_reason="stop")
    assert actor["repair_targets"][0]["tool_protocol_transition"] == transition


def test_annotated_pack_budget_counts_protocols_and_rejects_overflow(tmp_path, monkeypatch):
    import tools.fede.aspire_temporal_evidence as module
    def build(*args, **kwargs):
        return {"image_paths": [], "evidence": [], "budget": {"serialized_chars": 3}}
    monkeypatch.setattr(module, "build_debug_evidence", build)
    run = pilot(tmp_path, {"feedback": {"temporal": True, "max_chars": 8000},
                           "grasping": {"enabled": True, "variant": "candidate", "declared_note": "x" * 500}})
    pack, _ = run._public_evidence()
    actual = len(json.dumps(pack, ensure_ascii=False, sort_keys=True, default=str))
    assert pack["budget"]["serialized_chars"] == actual and actual > 500
    run.config["feedback"]["max_chars"] = 100
    with pytest.raises(ValueError, match="annotated public evidence exceeds"):
        run._public_evidence()


def test_public_docs_replace_incorrect_offset_free_claim():
    from tools.fede.aspire_native_worker import public_api_documentation
    text = public_api_documentation()
    assert GRASPING_PUBLIC_CONTRACT in text
    assert "apply any camera/world transforms or TCP offsets" not in text
    assert "robot0-base" in text and "Trans(0,0,0.12)" in text
