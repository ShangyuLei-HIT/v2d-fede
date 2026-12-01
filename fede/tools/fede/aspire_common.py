"""Provider IO and evidence helpers for the matched ASPIRE benchmark port.

This module supplies no robot policy, recovery strategy, or success judgement.
Those belong to the upstream ASPIRE executor, benchmark adapter, and frozen grader.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from fede.providers.base import GenerationRequest, scrub_secrets
from fede.providers.factory import provider_from_config


ROOT = Path(__file__).resolve().parents[2]
ASPIRE_ROOT = ROOT / "renference/code/ASPIRE"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(scrub_secrets(value), ensure_ascii=False, indent=2,
                                    default=str) + "\n")
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def digest_file(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_key():
    """Reuse the existing campaign's authorized credential without recording it."""
    if not os.environ.get("FEDE_API_KEY"):
        from tools.fede.watch_quality_campaign import load_key
        os.environ["FEDE_API_KEY"] = load_key()


def create_provider(config, output):
    ensure_key()
    # The original quality launcher's process environment supplied this option
    # (watch_quality_campaign.py), even though it was absent from its TOML.
    # Pin it explicitly so the same alias does not silently enable reasoning.
    thinking = config.get("generation", {}).get("thinking_type", "disabled")
    if thinking != "disabled":
        raise ValueError("Matched ASPIRE comparison requires the original thinking=disabled")
    os.environ["FEDE_OPENAI_THINKING_TYPE"] = thinking
    return provider_from_config(config, output=Path(output))


def extract_code(reply):
    text = str(reply).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return "\n\n".join(blocks).strip() if blocks else text


def request_code(provider, *, messages, model, temperature, max_output_tokens,
                 output, sample_idx=0, top_p=None):
    """Dispatch one real model call, preserving exact messages and response usage."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    request = GenerationRequest(messages=tuple(messages), model=model,
                                temperature=float(temperature),
                                max_output_tokens=int(max_output_tokens),
                                sample_idx=int(sample_idx), top_p=top_p,
                                metadata={"thinking_type": os.environ.get("FEDE_OPENAI_THINKING_TYPE")})
    write_json(output / "request.json", request.as_dict())
    response = provider.generate(request)
    write_json(output / "response.json", {**response.as_dict(), "raw": response.raw})
    source = extract_code(response.text)
    (output / "program.py").write_text(source + "\n")
    return {"source": source, "program": source, "raw": response.text,
            "usage": dict(response.usage), "cache_hit": response.cache_hit,
            "model": response.model_id, "model_id": response.model_id,
            "latency_s": response.latency_s}


def validate_output(output, *, test=False):
    output = Path(output).absolute()
    tests = (ROOT / "runs/test").resolve()
    under_test = output.resolve().is_relative_to(tests)
    if bool(test) != under_test:
        raise ValueError("Diagnostic runs require --test and an output under runs/test; "
                         "formal runs must be outside runs/test")
    return output
