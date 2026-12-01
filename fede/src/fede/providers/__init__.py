"""Code providers used by the FEDE orchestrator.

The provider boundary is intentionally small: providers receive a typed
request and return a typed response.  This keeps the fake provider useful for
M0 tests and makes network backed providers optional.
"""

from .anthropic import AnthropicProvider
from .base import (
    BusyError,
    GenerationRequest,
    GenerationResponse,
    Provider,
    ProviderBusy,
    ProviderError,
    ProviderTimeout,
    scrub_secrets,
)
from .cache import CachedProvider
from .codex_cli import CodexCLIProvider
from .fake import FakeProvider
from .openai_compatible import OpenAICompatibleProvider

__all__ = [
    "AnthropicProvider",
    "BusyError",
    "CachedProvider",
    "CodexCLIProvider",
    "FakeProvider",
    "GenerationRequest",
    "GenerationResponse",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderBusy",
    "ProviderError",
    "ProviderTimeout",
    "scrub_secrets",
]
