"""Deterministic provider for M0 and offline smoke runs."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Mapping

from .base import GenerationRequest, GenerationResponse, Provider, response_from_text, scrub_secrets


class FakeProvider(Provider):
    """Return pre-seeded responses without network access.

    ``responses`` may be a string, an iterable of strings, or a callable that
    receives the request.  An empty provider emits a tiny valid FEDE program.
    """

    DEFAULT_PROGRAM = """PROGRAM = {'schema': 'fede.program.v1', 'task': 'fake', 'intent': 'noop'}\n\ndef block_01_noop(self):\n    self.mark('fake')\n"""

    def __init__(
        self,
        responses: str
        | Iterable[str]
        | Mapping[int, str]
        | Callable[[GenerationRequest], str]
        | None = None,
        *,
        model_id: str = "fake",
        default: str | None = None,
        selector: Callable[[GenerationRequest], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.calls = 0
        self.requests: list[GenerationRequest] = []
        if selector is not None:
            self._callback = selector
            self._responses = None
        elif callable(responses):
            self._callback = responses
            self._responses = None
        elif isinstance(responses, Mapping):
            self._callback = lambda request: str(
                responses.get(request.sample_idx, default or self.DEFAULT_PROGRAM)
            )
            self._responses = None
        elif isinstance(responses, str):
            self._callback = None
            self._responses = itertools.cycle((responses,))
        elif responses is None:
            self._callback = None
            self._responses = itertools.cycle((self.DEFAULT_PROGRAM,))
        else:
            values = tuple(str(item) for item in responses)
            self._callback = None
            self._responses = itertools.cycle(values or (self.DEFAULT_PROGRAM,))

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        self.calls += 1
        text = scrub_secrets(self._callback(request) if self._callback else next(self._responses))
        result = response_from_text(str(text), request, model_id=self.model_id)
        return GenerationResponse(
            result.text,
            result.model_id,
            result.usage,
            result.latency_s,
            raw={"provider": "fake"},
            cache_hit=False,
        )
