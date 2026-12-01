from __future__ import annotations

import asyncio
import base64
import io
import json

import numpy as np
from PIL import Image

from fede.evaluation.baseline import run_e1_baseline, run_native_baseline
from fede.generation.visual_feedback import VisualFeedback
from fede.providers.base import GenerationResponse, ProviderError


def test_episode_token_stop_preserves_already_rendered_feedback_receipt(tmp_path):
    import pytest

    from fede.episode_budget import ACTIVE_BUDGET, EpisodeBudget, EpisodeBudgetExhausted

    class CountingExecutor(Executor):
        async def verify(self, *args, **kwargs):
            return {**await super().verify(*args, **kwargs), "ticks": 42}

    executor, provider = CountingExecutor(tmp_path), Provider()
    callback = VisualFeedback(executor, provider=provider)
    token = ACTIVE_BUDGET.set(EpisodeBudget({"execution": {"episode_max_tokens": 1}}))
    try:
        with pytest.raises(EpisodeBudgetExhausted) as caught:
            asyncio.run(callback({"instruction": "Stack blocks"}, _rows(tmp_path), tmp_path / "feedback"))
        assert caught.value.render_ticks == 42 and len(executor.renders) == 1
        assert provider.requests == []
        saved = json.loads((tmp_path / "feedback/feedback.json").read_text())
        assert saved["status"] == "budget_exhausted" and saved["render_ticks"] == 42
    finally:
        ACTIVE_BUDGET.reset(token)


class Executor:
    def __init__(self, root, *, provider="openai-compatible", mismatch=False):
        self.output = root
        self.config = {"generation": {"vision": {"provider": provider, "model": "vision-test",
            "max_images": 99, "max_failures": 99, "max_image_size": 128,
            "timeout_s": 999}}}
        self.renders = []
        self.mismatch = mismatch

    def episode_spec(self, cell):
        return {**cell, "load_simulator": True}

    async def verify(self, spec, attempt, output, *, render, feedback_only=False):
        assert render is True and feedback_only is True
        self.renders.append((spec, attempt, output))
        output.mkdir(parents=True, exist_ok=True)
        frames = np.zeros((2, 256, 256, 3), dtype=np.uint8)
        frames[0, :, :, 0] = 255
        frames[1, :, :, 1] = 255
        path = output / "observations.npz"
        np.savez(path, frame_tick=[10, 20], head_camera__rgb=frames,
                 left_camera__rgb=frames, grader_private=np.array([12345]),
                 head_camera__segmentation=np.ones((2, 256, 256), dtype=np.uint32))
        return {"status": "valid", "digest_match": not self.mismatch,
                "verdict_match": True, "fresh_worker": True, "observation_ref": str(path)}


class Provider:
    def __init__(self, *, error=None, private=False):
        self.requests, self.closed = [], False
        self.error, self.private = error, private

    def generate(self, request):
        self.requests.append(request)
        if self.error:
            raise ProviderError(self.error)
        blocks = request.messages[1]["content"]
        count = sum(b["type"] in {"image", "image_url"} for b in blocks)
        rows = [{"image_index": i,
                 "visible_state": "check_success is false" if self.private else "The gripper is above the block.",
                 "possible_issue": "The fingers may not enclose the block.",
                 "suggested_adjustment": "Align the gripper with the block before closing.",
                 "confidence": 0.6} for i in range(count)]
        return GenerationResponse(text=json.dumps({"observations": rows}), model_id="actual-vision-v2",
                                  usage={"input_tokens": 17, "output_tokens": 9}, latency_s=.25)

    def close(self):
        self.closed = True


def _rows(root, n=1):
    rows = []
    for i in range(n):
        stream = root / f"stream-{i}.npz"
        stream.write_bytes(f"native stream {i}".encode())
        attempt = {"status": "valid", "attempt_id": f"at-{i}", "stream_ref": str(stream),
                   "failure": {"type": "secret_detector_type", "first_detected_tick": 10},
                   "world_fact": {"private_pose": [99, 98, 97]},
                   "verdict": {"hb_strict": "fail", "grader_sha256": "SECRET_GRADER"},
                   "episode_spec": {"task": "t", "seed": i, "embodiment": "aloha-agilex"}}
        rows.append({"status": "valid", "task": "t", "seed": i, "attempts": [attempt]})
    return rows


def test_visual_factory_inherits_delivery_total_and_independent_vision_cap(tmp_path, monkeypatch):
    from run_delivery_validation import delivery_budget_scope

    from fede.providers.base import GenerationRequest
    from fede.providers.factory import provider_from_config

    executor = Executor(tmp_path)
    executor.config['budget'] = {'max_llm_calls': 2}
    executor.config['generation']['vision']['max_calls'] = 1
    scope = delivery_budget_scope(executor.config, tmp_path)
    scope_path = tmp_path / 'scope.json'
    scope_path.write_text(json.dumps(scope))
    monkeypatch.setenv('FEDE_BUDGET_SCOPE_FILE', str(scope_path))
    monkeypatch.setenv('FEDE_BUDGET_SCOPE_SHA256', scope['sha256'])
    native = provider_from_config({'generation': {'provider': 'fake'},
        'budget': executor.config['budget']}, output=tmp_path / 'native')
    native.generate(GenerationRequest(messages=({'role': 'user', 'content': 'native fixture'},)))
    observed = []
    def fixture_factory(config, *, output):
        observed.append(config['budget'])
        config['generation'] = {'provider': 'fake', 'fake_program': json.dumps({'observations': [{
            'image_index': 0, 'visible_state': 'The gripper is above the block.',
            'possible_issue': 'The object may not be held.', 'suggested_adjustment': 'Align the fingers.',
            'confidence': .5}]})}
        return provider_from_config(config, output=output)
    monkeypatch.setattr('fede.generation.visual_feedback.provider_from_config', fixture_factory)
    callback = VisualFeedback(executor)
    rows = _rows(tmp_path)
    first = asyncio.run(callback({'instruction': 'Stack the blocks.'}, rows, tmp_path / 'first'))
    assert first['status'] == 'valid' and observed[0]['scope'] == 'vision'
    second = asyncio.run(callback({'instruction': 'Place the block.'}, rows, tmp_path / 'second'))
    assert second['status'] == 'unavailable' and 'budget exhausted' in second['reason']
    global_rows = list(map(json.loads, (tmp_path / 'budget/global_calls.jsonl').read_text().splitlines()))
    vision_rows = list(map(json.loads, (tmp_path / 'budget/vision_calls.jsonl').read_text().splitlines()))
    assert sum(row['event'] == 'reserved' for row in global_rows) == 2
    assert sum(row['event'] == 'reserved' for row in vision_rows) == 1
    callback.close()


def test_rgb_images_are_bounded_and_private_state_never_reaches_vlm(tmp_path):
    executor, provider = Executor(tmp_path), Provider()
    callback = VisualFeedback(executor, provider=provider)
    candidate = {"instruction": "Stack the blocks.", "program": "DO_NOT_SEND_PROGRAM",
                 "world_fact": "DO_NOT_SEND_TRUTH"}
    rows = _rows(tmp_path, 7)
    result = asyncio.run(callback(candidate, rows, tmp_path / "feedback"))
    assert result["status"] == "valid" and result["vlm_called"]
    assert len(executor.renders) == len(result["images"]) == 4
    assert result["usage"] == {"input_tokens": 17, "output_tokens": 9}
    assert result["model_id"] == "actual-vision-v2"
    request = provider.requests[0]
    text = json.dumps(request.as_dict())
    for forbidden in ("SECRET_GRADER", "secret_detector_type", "private_pose",
                      "DO_NOT_SEND_PROGRAM", "DO_NOT_SEND_TRUTH", "grader_private"):
        assert forbidden not in text
    assert request.max_output_tokens <= 1024
    image_blocks = [b for b in request.messages[1]["content"] if b["type"] == "image_url"]
    assert len(image_blocks) == 4
    png = base64.b64decode(image_blocks[0]["image_url"]["url"].split(",", 1)[1])
    image = Image.open(io.BytesIO(png))
    assert max(image.size) == 128
    assert image.getpixel((0, 0)) == (255, 0, 0)
    assert result["privilege"] == "P0+P1" and not result["posthoc"]
    # Identical feedback resumes without repeating render or billable VLM calls.
    resumed = asyncio.run(callback(candidate, rows, tmp_path / "feedback"))
    assert resumed["observations"] == result["observations"]
    assert resumed["reused_receipt_sha256"] == result["receipt_sha256"]
    assert resumed["billed_usage"] == {} and resumed["render_ticks"] == 0
    assert resumed["logical_usage"] == result["logical_usage"] == {"input_tokens": 17, "output_tokens": 9}
    assert resumed["cache_hit"] and not resumed["vlm_called"]
    assert len(provider.requests) == 1 and len(executor.renders) == 4
    callback.close()
    assert provider.closed


def test_anthropic_receives_native_image_content_blocks(tmp_path):
    provider = Provider()
    callback = VisualFeedback(Executor(tmp_path, provider="anthropic"), provider=provider)
    result = asyncio.run(callback({"instruction": "Place the object."}, _rows(tmp_path), tmp_path / "out"))
    assert result["status"] == "valid"
    blocks = provider.requests[0].messages[1]["content"]
    image = next(b for b in blocks if b["type"] == "image")
    assert image["source"]["type"] == "base64"
    assert image["source"]["media_type"] == "image/png"
    assert base64.b64decode(image["source"]["data"]).startswith(b"\x89PNG")


def test_missing_or_text_only_vision_configuration_is_unavailable(tmp_path):
    executor = Executor(tmp_path)
    executor.config["generation"]["vision"]["supports_images"] = False
    provider = Provider()
    result = asyncio.run(VisualFeedback(executor, provider=provider)(
        {"instruction": "Place the object."}, _rows(tmp_path), tmp_path / "out"))
    assert result["status"] == "unavailable" and not result["vlm_called"]
    assert provider.requests == [] and executor.renders == []


def test_model_image_rejection_does_not_fall_back_to_text(tmp_path):
    provider = Provider(error="model does not support image input")
    result = asyncio.run(VisualFeedback(Executor(tmp_path), provider=provider)(
        {"instruction": "Place the object."}, _rows(tmp_path), tmp_path / "out"))
    assert result["status"] == "unavailable" and result["vlm_called"]
    assert "does not support image" in result["reason"]
    assert len(provider.requests) == 1
    assert any(b["type"] == "image_url" for b in provider.requests[0].messages[1]["content"])


def test_unverified_render_and_private_vlm_output_are_rejected(tmp_path):
    provider = Provider()
    result = asyncio.run(VisualFeedback(Executor(tmp_path, mismatch=True), provider=provider)(
        {"instruction": "Place the object."}, _rows(tmp_path), tmp_path / "unverified"))
    assert result["status"] == "unavailable" and provider.requests == []
    result = asyncio.run(VisualFeedback(Executor(tmp_path), provider=Provider(private=True))(
        {"instruction": "Place the object."}, _rows(tmp_path), tmp_path / "private"))
    assert result["status"] == "unavailable"
    assert "hidden-state terminology" in result["reason"]
    assert result["usage"]["input_tokens"] == 17


def test_provider_timeout_is_capped_and_configuration_is_separate(tmp_path, monkeypatch):
    captured, provider = [], Provider()

    def factory(config, *, output):
        captured.append((config, output))
        return provider

    monkeypatch.setattr("fede.generation.visual_feedback.provider_from_config", factory)
    callback = VisualFeedback(Executor(tmp_path))
    result = asyncio.run(callback({"instruction": "Stack the blocks."}, _rows(tmp_path), tmp_path / "out"))
    assert result["status"] == "valid"
    assert captured[0][0]["generation"]["model"] == "vision-test"
    assert captured[0][0]["generation"]["provider_timeout_s"] == 60
    assert captured[0][1] == tmp_path / "vision_provider"


def test_mm_baseline_stops_if_visual_feedback_is_unavailable(tmp_path):
    generated = []

    async def generate(cell, output, *, feedback):
        generated.append(feedback)
        return {"program": "program", "model_id": "text-model"}

    async def evaluate(candidate, cell, output):
        return {"backend": "fake", "status": "valid", "result": "complete_fail",
                "verdict": {"hb_strict": "fail", "rt_native": "fail"}}

    async def unavailable(candidate, rows, output):
        return {"status": "unavailable", "reason": "image model rejected input", "usage": {}}

    report = asyncio.run(run_e1_baseline(tmp_path, generate=generate, evaluate=evaluate,
        tasks=("task",), variants=("MM-FB",), backend="fake", multimodal_feedback=unavailable,
        bootstrap_samples=20))
    assert len(generated) == 1
    assert report["status"] == "partial"
    assert report["task_results"][0]["rounds"][0]["status"] == "unavailable"


def test_native_baseline_installs_and_closes_configured_callback(tmp_path, monkeypatch):
    callbacks = []

    class Callback:
        def __init__(self, executor, *, output):
            callbacks.append(self)
            self.closed = False

        def close(self):
            self.closed = True

    async def baseline(*args, **kwargs):
        assert kwargs["multimodal_feedback"] is callbacks[0]
        return {"status": "partial"}

    executor = Executor(tmp_path)
    executor.generate = lambda *args, **kwargs: None
    monkeypatch.setattr("fede.generation.visual_feedback.VisualFeedback", Callback)
    monkeypatch.setattr("fede.evaluation.baseline.run_e1_baseline", baseline)
    result = asyncio.run(run_native_baseline(executor, tmp_path))
    assert result["status"] == "partial" and callbacks[0].closed


def test_visual_feedback_accepts_tolerance_state_without_rewriting_raw_digest(tmp_path):
    class ToleranceExecutor(Executor):
        async def verify(self, *args, **kwargs):
            rendered = await super().verify(*args, **kwargs)
            rendered.update(digest_match=False, state_match=True)
            self.receipt = rendered
            return rendered

    executor, provider = ToleranceExecutor(tmp_path), Provider()
    result = asyncio.run(VisualFeedback(executor, provider=provider)(
        {"instruction": "Place the object."}, _rows(tmp_path), tmp_path / "out"))
    assert result["status"] == "valid" and len(provider.requests) == 1
    assert executor.receipt["digest_match"] is False
