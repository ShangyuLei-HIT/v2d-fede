"""Anthropic Messages API provider."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest
from urllib.request import urlopen

from .base import (
    BusyError,
    GenerationRequest,
    GenerationResponse,
    Provider,
    ProviderError,
    ProviderTimeout,
    scrub_secrets,
)


class AnthropicProvider(Provider):
    native_output_limit_enforced = True
    native_provider_kind = "anthropic"
    native_output_limit_parameter = "max_tokens"
    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        version: str = "2023-06-01",
        transport: Callable[[str, Mapping[str, Any], Mapping[str, str], float], Mapping[str, Any]]
        | None = None,
    ) -> None:
        self.endpoint = endpoint or os.getenv(
            "FEDE_ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1/messages"
        )
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY") or os.getenv("FEDE_API_KEY")
        self.timeout_s, self.version, self.transport = float(timeout_s), version, transport

    def _request(self, request: GenerationRequest) -> Mapping[str, Any]:
        system: list[str] = []
        messages: list[dict[str, Any]] = []
        for item in request.messages:
            role, content = str(item.get("role", "user")), item.get("content", "")
            if role == "system":
                system.append(str(content))
            else:
                messages.append(
                    {"role": "assistant" if role == "assistant" else "user", "content": content}
                )
        payload: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "messages": messages,
        }
        if system:
            payload["system"] = "\n\n".join(system)
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        headers = {"Content-Type": "application/json", "anthropic-version": self.version}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        if self.transport:
            return self.transport(self.endpoint, payload, headers, self.timeout_s)
        obj = UrlRequest(
            self.endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        try:
            with urlopen(obj, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise BusyError(f"provider busy (HTTP {exc.code})") from exc
            raise ProviderError(f"provider rejected request (HTTP {exc.code})") from exc
        except (URLError, TimeoutError) as exc:
            raise ProviderTimeout("provider request timed out") from exc

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        data = self._request(request)
        content = data.get("content", []) if isinstance(data, Mapping) else []
        text = "".join(str(item.get("text", "")) for item in content if isinstance(item, Mapping))
        usage_raw = data.get("usage", {}) if isinstance(data, Mapping) else {}
        usage = {
            "input_tokens": int(usage_raw.get("input_tokens", 0)),
            "output_tokens": int(usage_raw.get("output_tokens", 0)),
        }
        return GenerationResponse(
            text,
            str(data.get("model", request.model)),
            usage,
            raw=scrub_secrets(data),
            cache_hit=False,
        )
