"""Provider protocol and portable request/response records."""

from __future__ import annotations

import hashlib
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


class ProviderError(RuntimeError):
    """Base class for provider failures."""


class BusyError(ProviderError):
    """The provider is temporarily rate limited or at capacity."""


class ProviderTimeout(ProviderError):
    """The provider did not answer within its configured timeout."""


# Historical CAP name retained for callers migrating to FEDE.
ProviderBusy = BusyError


@dataclass(frozen=True)
class GenerationRequest:
    messages: tuple[Mapping[str, Any], ...] = ()
    model: str = ""
    temperature: float = 0.2
    max_output_tokens: int = 4096
    sample_idx: int = 0
    prompt_hash: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    top_p: float | None = None

    @property
    def prompt(self) -> str:
        return "\n".join(str(message.get("content", "")) for message in self.messages)

    def as_dict(self) -> dict[str, Any]:
        return {
            "messages": [dict(item) for item in self.messages],
            "model": self.model,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "sample_idx": self.sample_idx,
            "prompt_hash": self.prompt_hash,
            "metadata": dict(self.metadata),
            "top_p": self.top_p,
        }

    def canonical(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def cache_key(self) -> str:
        return "sha256:" + hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GenerationResponse:
    text: str
    model_id: str = ""
    usage: Mapping[str, int] = field(default_factory=dict)
    latency_s: float = 0.0
    raw: Any = None
    cache_hit: bool = False
    request_id: str | None = None
    model_version: str | None = None

    @property
    def input_tokens(self) -> int:
        return int(self.usage.get("input_tokens", 0))

    @property
    def output_tokens(self) -> int:
        return int(self.usage.get("output_tokens", 0))

    def as_dict(self) -> dict[str, Any]:
        value = {
            "text": self.text,
            "model_id": self.model_id,
            "usage": dict(self.usage),
            "latency_s": float(self.latency_s),
            "cache_hit": self.cache_hit,
            "request_id": self.request_id,
            "model_version": self.model_version,
            "usage_is_exact": exact_usage(self),
            "usage_source": (self.raw.get("usage_source", "provider_response_usage")
                             if isinstance(self.raw, Mapping) else "unknown"),
        }
        if isinstance(self.raw, Mapping) and isinstance(self.raw.get("fede_timing"), Mapping):
            value["provider_timing"] = dict(self.raw["fede_timing"])
        return value

    to_dict = as_dict


class Provider(ABC):
    """Synchronous provider interface used by the generation worker."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        method = cls.__dict__.get("generate")
        if method is None or getattr(method, "__isabstractmethod__", False):
            return
        from functools import wraps

        @wraps(method)
        def accounted(self, request):
            from ..eal.native_budget import account_provider_call
            from ..eal.timing import timing_span
            # Inclusive wall time includes wrapper admission, known-capacity
            # waits and transport. It is not a network or inference estimate.
            with timing_span("provider.request_total", category="provider",
                    provider=type(self).__name__, requested_model_id=request.model,
                    includes_admission_and_capacity_wait=True) as span:
                span["metrics"].update(dns_seconds=None, tcp_connect_seconds=None,
                    tls_seconds=None, server_queue_seconds=None, inference_seconds=None,
                    time_to_first_token_seconds=None, returned_model_id=None,
                    input_tokens=None, output_tokens=None, cached_input_tokens=None,
                    unavailable_reason="provider phases are opaque unless explicitly instrumented")
                response = account_provider_call(method, self, request)
                raw = response.raw if isinstance(response.raw, Mapping) else {}
                known_usage = exact_usage(response)
                span["metrics"].update(response_model_id=response.model_id,
                    returned_model_id=(raw.get("reported_model_id") if getattr(self, "native_provider_kind", None)
                                       == "codex_cli" else response.model_id),
                    input_tokens=response.usage.get("input_tokens") if known_usage else None,
                    output_tokens=response.usage.get("output_tokens") if known_usage else None,
                    cached_input_tokens=response.usage.get("cached_input_tokens") if known_usage else None,
                    estimated_input_tokens=None if known_usage else response.usage.get("input_tokens"),
                    estimated_output_tokens=None if known_usage else response.usage.get("output_tokens"),
                    usage_is_exact=known_usage, cache_hit=response.cache_hit,
                    provider_reported_latency_seconds=response.latency_s)
                span["metrics"].update(dict(raw.get("fede_timing", {})))
                return response
        cls.generate = accounted

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        raise NotImplementedError

    def close(self) -> None:
        return None


def exact_usage(response):
    """Exactness is provenance, not the mere presence of integer estimates."""
    raw = response.raw
    if not isinstance(raw, Mapping):
        return False
    if "usage_is_exact" in raw:
        return raw["usage_is_exact"] is True
    usage = raw.get("usage")
    if not isinstance(usage, Mapping):
        return False
    fields = ("prompt_tokens", "completion_tokens") if "prompt_tokens" in usage else ("input_tokens", "output_tokens")
    return all(type(usage.get(key)) is int and usage[key] >= 0 for key in fields)


_SECRET_PATTERNS = (
    re.compile(r"(?i)(sk-[A-Za-z0-9_-]{16,})"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)([^\s,;]+)"),
    re.compile(r"(?i)(bearer\s+)([^\s,;]+)"),
)


def scrub_secrets(value: Any) -> Any:
    """Remove common API-key shaped values recursively before logging."""

    if isinstance(value, str):
        result = value
        for pattern in _SECRET_PATTERNS:
            result = pattern.sub(
                lambda match: (
                    match.group(1) + "[REDACTED]"
                    if match.lastindex and match.lastindex > 1
                    else "[REDACTED]"
                ),
                result,
            )
        return result
    if isinstance(value, Mapping):
        return {str(key): ("[REDACTED]" if re.search(
            r"(?i)(api[_-]?key|authorization|access_token|password|secret)", str(key)
        ) else scrub_secrets(item)) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrub_secrets(item) for item in value)
    return value


def response_from_text(
    text: str, request: GenerationRequest, *, model_id: str = ""
) -> GenerationResponse:
    started = time.monotonic()
    text = str(text)
    # Token accounting is deliberately conservative; real providers may
    # replace it with their exact counters.
    usage = {"input_tokens": len(request.prompt.split()), "output_tokens": len(text.split())}
    return GenerationResponse(
        text=text,
        model_id=model_id or request.model,
        usage=usage,
        latency_s=max(0.0, time.monotonic() - started),
    )
