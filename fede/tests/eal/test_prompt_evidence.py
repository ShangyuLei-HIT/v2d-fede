import hashlib
import json

from fede.eal.prompt_evidence import bounded_context


def test_large_replan_and_memory_keep_exact_evidence_without_large_provider_input(tmp_path):
    geometry = "geometry record " * 300000
    context = {"reason": {"error_type": "ReplanRequested", "error": geometry},
               "current_memory": {"map": geometry},
               "parent": {"source": "def policy(api, memory, public_task):\n    return None\n"}}
    packet = bounded_context(context, tmp_path, evidence_prefix="generation/request_0002")
    assert len(json.dumps(packet, ensure_ascii=False)) < 100000
    assert packet["parent"] == context["parent"]
    assert packet["reason"]["error_type"] == "ReplanRequested"
    for key in ("reason", "current_memory"):
        assert json.loads((tmp_path / f"prompt_evidence_{key}.json").read_text()) == context[key]
        original = json.dumps(context[key], ensure_ascii=False, sort_keys=True, allow_nan=False)
        assert packet[key]["source_sha256"] == "sha256:" + hashlib.sha256(original.encode()).hexdigest()
    assert context["reason"]["error"] == geometry


def test_normal_repair_evidence_remains_exact(tmp_path):
    context = {"reason": {"error": "exact native geometry excerpt " * 2000}}
    assert bounded_context(context, tmp_path, evidence_prefix="generation/x") == context
    assert not list(tmp_path.iterdir())
