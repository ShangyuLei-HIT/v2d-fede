"""Provider/gate candidate generation facade."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from fede_runtime.native_gate import check_native_program as check_program
from fede_runtime.program import ProgramError, extract_source


@dataclass(frozen=True)
class GeneratedCandidate:
    candidate_id: str
    source: str
    code_hash: str
    prompt_hash: str
    response: Any
    gate: Any
    gate_repair_of: str | None = None
    usage: dict[str, int] | None = None
    logical_usage: dict[str, int] | None = None

    def as_dict(self):
        gate = self.gate.to_dict() if hasattr(self.gate, "to_dict") else self.gate.as_dict()
        return {
            "candidate_id": self.candidate_id,
            "code_hash": self.code_hash,
            "prompt_hash": self.prompt_hash,
            "model_id": getattr(self.response, "model_id", ""),
            "gate": {**gate, "ok": bool(self.gate.ok)},
            "usage": self.usage or {},
            "logical_usage": self.logical_usage if self.logical_usage is not None else (self.usage or {}),
            "response_usage": dict(getattr(self.response, "usage", {})),
        }


class CandidateGenerator:
    def __init__(self, provider, *, max_gate_repairs: int = 2):
        self.provider = provider
        self.max_gate_repairs = max_gate_repairs

    def generate(
        self,
        prompt: str,
        *,
        prompt_hash: str = "",
        model: str = "fake",
        sample_idx: int = 0,
        temperature: float = 0.2,
        max_output_tokens: int = 4096,
        repair_context: str = "",
        self_attrs: Iterable[str] | None = None,
        top_p: float | None = None,
        image_blocks: Iterable[dict] = (),
        require_recovery: bool = False,
    ):
        from fede.episode_budget import EpisodeBudgetExhausted
        from fede.providers.base import GenerationRequest

        previous_id = None
        context = repair_context
        manifest_attrs = None if self_attrs is None else frozenset(self_attrs)
        usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cache_hits": 0}
        logical_usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
        image_blocks = list(image_blocks)
        candidate = None
        for repair_idx in range(self.max_gate_repairs + 1):
            request = GenerationRequest(
                    messages=({"role": "user", "content":
                        [{"type": "text", "text": prompt + context}, *image_blocks]
                        if image_blocks else prompt + context},),
                    model=model,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    sample_idx=sample_idx,
                    prompt_hash=prompt_hash,
                    top_p=top_p,
                )
            try:
                response = self.provider.generate(request)
            except EpisodeBudgetExhausted:
                if candidate is None:
                    raise
                return candidate
            for key in ("input_tokens", "output_tokens"):
                logical_usage[key] += int(getattr(response, key, 0))
            logical_usage["calls"] += 1
            if response.cache_hit:
                usage["cache_hits"] += 1
            else:
                for key in ("input_tokens", "output_tokens"):
                    usage[key] += int(getattr(response, key, 0))
                usage["calls"] += 1
            try:
                source = extract_source(response.text)
            except ProgramError:
                source = str(response.text)
            # The static manifest is task-specific: actor names and public
            # anchors are only known after ``episode.start``.  Passing it here
            # makes the orchestrator reject those accesses before spending a
            # worker attempt, while ``BlockExecutor`` still rechecks the same
            # set at execution time.
            gate = check_program(source, self_attrs=manifest_attrs, require_recovery=require_recovery)
            cid = (
                "cd_"
                + hashlib.sha256(
                    (prompt_hash + source + str(sample_idx) + str(repair_idx)).encode()
                ).hexdigest()[:26]
            )
            candidate = GeneratedCandidate(
                cid,
                source,
                "sha256:" + hashlib.sha256(source.encode()).hexdigest(),
                prompt_hash,
                response,
                gate,
                previous_id,
                dict(usage),
                dict(logical_usage),
            )
            if gate.ok or repair_idx >= self.max_gate_repairs:
                return candidate
            previous_id = cid
            errors = "; ".join(error.message for error in gate.errors)
            context = (
                f"\n\nPrevious rejected program:\n```python\n{source}\n```\n"
                f"Repair the Python program. Static gate errors: {errors}\n"
                "Return exactly one corrected Python program."
            )
        raise RuntimeError("unreachable gate repair loop")
