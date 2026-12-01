"""Wire compatibility and fail-closed input validation; no checkpoint or GPU."""
import ast
import base64
import io
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tools.fede.aspire_molmopoint_service import (
    MODEL_ID, IncompleteGenerationError, create_app, legacy_point_tags, parse_request,
    require_terminal_eos,
)


def request_body():
    buffer = io.BytesIO()
    Image.new("RGB", (640, 480)).save(buffer, "PNG")
    return {"model": "allenai/Molmo2-8B", "max_tokens": 1024, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Point at the visible item"},
                {"type": "image_url", "image_url": {"url":
                    "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()}}
            ]}]}


def test_original_wire_alias_is_accepted_with_bounded_generation():
    prompt, image, maximum = parse_request(request_body())
    assert prompt == "Point at the visible item"
    assert image.size == (640, 480)
    assert maximum == 200


@pytest.mark.parametrize("url", ["https://example.com/image.png", "file:///etc/passwd",
                                 "/tmp/image.png", "data:image/png;base64,invalid!"])
def test_request_never_fetches_url_or_reads_local_image_path(url):
    body = request_body()
    body["messages"][0]["content"][1]["image_url"]["url"] = url
    with pytest.raises(ValueError):
        parse_request(body)


def original_parser():
    # Compile only the public generic parser, avoiding upstream service imports.
    source = Path(__file__).parents[2] / "renference/code/ASPIRE-paper/aspire/sim/cap/integrations/vision/molmo.py"
    tree = ast.parse(source.read_text())
    parser = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_parse_points")
    namespace = {"re": re}
    exec(compile(ast.Module(body=[parser], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["_parse_points"]


def test_percent_tags_round_trip_through_unmodified_upstream_parser():
    text, valid, discarded = legacy_point_tags(
        [[0, 0, 12.5, 300.5], [1, 0, 639.5, 479.5]], (640, 480))
    points, scale = original_parser()(text)
    assert scale == 100
    assert [(int(x / scale * 640), int(y / scale * 480)) for x, y in points] == [(12, 300), (639, 479)]
    assert len(valid) == 2 and discarded == 0


@pytest.mark.parametrize("pixel", [(0, 0), (100, 100), (100.01, 100.99),
                                   (639, 479), (639.999, 479.999)])
def test_nonsquare_integer_boundaries_preserve_original_pixel_floor(pixel):
    text, valid, _ = legacy_point_tags([[0, 0, *pixel]], (640, 480))
    points, scale = original_parser()(text)
    assert [(int(x / scale * 640), int(y / scale * 480)) for x, y in points] == [
        (int(pixel[0]), int(pixel[1]))]
    assert (valid[0]["x"], valid[0]["y"]) == pixel


def test_invalid_model_points_cannot_become_fabricated_clamped_targets():
    text, valid, discarded = legacy_point_tags(
        [[0, 0, -1, 5], [0, 0, 640, 5], [0, 1, 20, 30],
         [0, 0, float("nan"), 5]], (640, 480))
    assert text == "" and valid == [] and discarded == 4


def test_alias_response_discloses_actual_model_and_unknown_model_never_runs():
    class Runtime:
        calls = 0

        def infer(self, prompt, image, maximum):
            self.calls += 1
            return {"text": '<point x="25" y="50"></point>', "points": [],
                    "generation_complete": True,
                    "discarded_points": 0, "official_generated_text": "test fixture",
                    "prompt_tokens": 30, "completion_tokens": 7}

    runtime = Runtime()
    client = TestClient(create_app(runtime))
    response = client.post("/v1/chat/completions", json=request_body())
    assert response.status_code == 200
    assert response.json()["model"] == MODEL_ID
    assert response.json()["choices"][0]["message"]["content"].startswith("<point ")
    body = request_body()
    body["model"] = "arbitrary/other-model"
    assert client.post("/v1/chat/completions", json=body).status_code == 400
    assert runtime.calls == 1


def test_empty_official_output_remains_empty_in_wire_response():
    assert legacy_point_tags([], (640, 480)) == ("", [], 0)


@pytest.mark.parametrize("tokens", [[], [42] * 200, [151645, 42], [42, 151643]])
def test_generated_partial_or_unterminated_point_tokens_fail_closed(tokens):
    with pytest.raises(IncompleteGenerationError):
        require_terminal_eos(tokens, 151645, 151643)


def test_terminal_eos_at_cap_or_before_padding_is_complete():
    require_terminal_eos([42] * 199 + [151645], 151645, 151643)
    require_terminal_eos([42, 151645, 151643], [151645], 151643)


@pytest.mark.parametrize("has_eos", [True, False])
def test_capped_output_only_returns_points_after_actual_eos(has_eos):
    class Runtime:
        def infer(self, prompt, image, maximum):
            generated = [42] * 199 + ([151645] if has_eos else [42])
            require_terminal_eos(generated, 151645, 151643)
            return {"text": '<point x="25" y="50"></point>', "points": [],
                    "generation_complete": True, "prompt_tokens": 30,
                    "completion_tokens": len(generated)}

    response = TestClient(create_app(Runtime())).post("/v1/chat/completions", json=request_body())
    if has_eos:
        assert response.status_code == 200
        assert response.json()["choices"][0]["finish_reason"] == "stop"
    else:
        assert response.status_code == 503
        assert "choices" not in response.json()


def test_runtime_partial_result_cannot_pass_as_a_valid_first_point():
    class Runtime:
        def infer(self, prompt, image, maximum):
            return {"text": '<point x="25" y="50"></point>', "generation_complete": False}

    response = TestClient(create_app(Runtime())).post("/v1/chat/completions", json=request_body())
    assert response.status_code == 503
    assert "choices" not in response.json()
