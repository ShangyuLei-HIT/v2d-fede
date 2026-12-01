from __future__ import annotations

import json

import pytest

from fede.eal.execution_engine import PrimitiveTrace, RobotExecutionEngine


def test_engine_records_multimodal_before_after_and_prompt_view(tmp_path):
    state = {"tick": 0, "rgb_ref": "frames/000.png"}

    def observe():
        return {"robot_observable": {"tick": state["tick"]},
                "visual_evidence": {"rgb": state["rgb_ref"]}}

    def execute(primitive, inputs):
        assert primitive == "navigation.plan"
        state["tick"] += int(inputs["ticks"])
        return {"status": "planned", "waypoints": 2}

    engine = RobotExecutionEngine(execute, observe=observe, output_dir=tmp_path)
    result = engine.call("navigation.plan", {"ticks": 3},
                         visual_evidence={"before": "frames/000.png", "after": "frames/001.png"},
                         diagnostics={"planner": "native"})
    assert result["status"] == "planned"
    assert len(engine.traces) == 1
    trace = engine.traces[0]
    row = trace.as_dict()
    assert row["schema"] == "fede.eal.primitive_trace.v1"
    assert row["observation_before"]["robot_observable"]["tick"] == 0
    assert row["observation_after"]["robot_observable"]["tick"] == 3
    assert row["visual_evidence"]["after"] == "frames/001.png"
    assert PrimitiveTrace.from_dict(row).trace_id == trace.trace_id
    assert json.loads(next((tmp_path / "traces").glob("*.json")).read_text())["trace_sha256"]
    prompt = engine.prompt_view(failure_signature="missing", limit=1)
    assert prompt["full_trace_count"] == 1
    assert prompt["traces"][0]["trace_id"] == trace.trace_id


def test_engine_records_and_reraises_primitive_error():
    def execute(_primitive, _inputs):
        raise RuntimeError("planner blocked")

    engine = RobotExecutionEngine(execute)
    with pytest.raises(RuntimeError, match="planner blocked"):
        engine.call("navigation.plan", failure_signature="planner_error")
    trace = engine.traces[0]
    assert trace.status == "error"
    assert trace.error_type == "RuntimeError"
    assert trace.failure_signature == "planner_error"


def test_trace_rejects_nonfinite_values():
    engine = RobotExecutionEngine(lambda _primitive, _inputs: None)
    with pytest.raises(ValueError, match="non-finite"):
        engine.record("grasp.close", outputs={"force": float("nan")})


def test_error_text_is_bounded_before_trace_serialization(tmp_path):
    engine = RobotExecutionEngine(lambda _primitive, _inputs: None, output_dir=tmp_path)
    trace = engine.record("generated.replan", status="error", error=ValueError("x" * 2000000))
    assert trace.error_type == "ValueError"
    assert len(trace.error) == 32768
    assert "original_characters=2000000" in trace.error
    assert next((tmp_path / "traces").glob("*.json")).stat().st_size < 40000
