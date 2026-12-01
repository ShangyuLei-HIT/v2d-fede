"""Primitive summaries preserve identity without duplicating large payloads."""
import json
import numpy as np
from fede.eal.primitive_summary import primitive_summary
from fede.eal.offline_cap import CapabilityProxy


def test_generated_diagnostic_text_is_bounded_with_full_unicode_digest():
    import hashlib
    from fede.eal.primitive_summary import bounded_diagnostic_text
    value = "BEGIN:" + "物流几何" * 1000000 + ":END"
    summary = bounded_diagnostic_text(value)
    assert len(summary) == 32768
    assert summary.startswith("BEGIN:") and summary.endswith(":END")
    assert f"original_characters={len(value)}" in summary
    assert hashlib.sha256(value.encode()).hexdigest() in summary
    assert bounded_diagnostic_text("ordinary native failure") == "ordinary native failure"


def test_large_images_clouds_and_source_are_bounded_and_hash_sensitive():
    image = np.arange(480*640*3, dtype=np.uint8).reshape(480,640,3)
    cloud = np.linspace(0,1,30000).reshape(-1,3).tolist()
    value = {"image": image, "points": cloud, "source": "x" * 6000}
    summary = primitive_summary(value)
    assert len(json.dumps(summary)) < 3000
    assert summary["image"]["shape"] == [480,640,3]
    assert summary["points"]["sequence_length"] == 10000
    cloud[50][1] += .1
    assert primitive_summary(value)["points"]["value_sha256"] != summary["points"]["value_sha256"]
    assert image.shape == (480,640,3)


def test_guarded_proxy_records_inputs_before_mutation_and_one_terminal_outcome():
    calls = []
    def trace(phase, name, args, kwargs, result, error, before):
        if phase == "begin":
            value = primitive_summary(args)
            calls.append((phase,name,value))
            return value
        calls.append((phase,name,before,result,type(error).__name__ if error else None))
    class Api:
        def mark(self, value): value.append(2);return {"ok":True}
        def observe(self): raise ValueError("fixture failure")
    proxy = CapabilityProxy(Api(),trace=trace)
    value = [1];assert proxy.mark(value) == {"ok":True}
    assert calls[0][2] == [[1]] and calls[1][2] == [[1]] and value == [1,2]
    import pytest
    with pytest.raises(ValueError,match="fixture failure"):proxy.observe()
    assert calls[-1][-1] == "ValueError" and len(calls) == 4
