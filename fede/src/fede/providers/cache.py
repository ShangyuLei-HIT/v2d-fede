"""Content-addressed generation response cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fede_runtime.ids import canonical_json, sha256

from .base import GenerationRequest, GenerationResponse, Provider


class CachedProvider(Provider):
    """Wrap a provider with a deterministic JSON-lines or JSON-file cache.

    A mapping can be supplied for in-memory tests.  File caches are written
    atomically and contain only scrubbed provider output, never credentials.
    """

    def __init__(
        self,
        provider: Provider,
        path: str | Path | None = None,
        *,
        mapping: dict[str, Any] | None = None,
    ) -> None:
        self.provider = provider
        self.path = Path(path) if path is not None else None
        self.mapping = mapping if mapping is not None else {}
        self._loaded = False

    @staticmethod
    def key(request: GenerationRequest) -> str:
        identity = {
            "prompt_hash": request.prompt_hash,
            "messages": [dict(item) for item in request.messages],
            "model": request.model,
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
            "sample_idx": request.sample_idx,
            "top_p": request.top_p,
        }
        # Native comparison requests carry their actual callback/trial identity.
        # Retain the historical cache key for all other provider users.
        if "eal_task_context" in request.metadata:
            identity["eal_task_context"] = request.metadata["eal_task_context"]
        return sha256(identity)

    def _load(self) -> None:
        if self._loaded or self.path is None:
            self._loaded = True
            return
        self._loaded = True
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.mapping.update(data)
            except (OSError, json.JSONDecodeError):
                # A corrupt cache must not prevent a campaign from running.
                self.mapping.clear()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(canonical_json(self.mapping), encoding="utf-8")
        tmp.replace(self.path)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self._load()
        key = self.key(request)
        item = self.mapping.get(key)
        if item is not None:
            if isinstance(item, str):
                return GenerationResponse(item, request.model, cache_hit=True)
            return GenerationResponse(
                str(item.get("text", "")),
                str(item.get("model_id", request.model)),
                dict(item.get("usage", {})),
                float(item.get("latency_s", 0.0)),
                raw=item.get("raw") or {"usage_is_exact": item.get("usage_is_exact", False),
                                        "usage_source": item.get("usage_source", "unknown")},
                cache_hit=True,
            )
        response = self.provider.generate(request)
        self.mapping[key] = response.as_dict()
        self._save()
        return response

    def close(self) -> None:
        self.provider.close()
