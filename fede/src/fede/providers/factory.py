"""Configured providers with persistent, hard call limits and no fake fallback."""

from __future__ import annotations

import json
import os
import threading
from contextlib import ExitStack, contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

from fede_runtime.ids import sha256

from .base import Provider, ProviderError, scrub_secrets
from .cache import CachedProvider


class BudgetedProvider(Provider):
    def __init__(self, provider, *, max_calls=0, ledger=None, max_usd=0, pricing=None,
                 global_budget=None, scope="provider"):
        self.provider = provider
        self.max_calls = int(max_calls)
        if self.max_calls < 0:
            raise ProviderError("max_llm_calls must be nonnegative")
        self.ledger = Path(ledger) if ledger else None
        self.global_budget, self.scope = global_budget, scope
        if (global_budget and self.ledger and global_budget.ledger
                and self.ledger.resolve() == global_budget.ledger.resolve()):
            raise ProviderError("local and global budget ledgers must be distinct")
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self._lock = threading.Lock()
        self.max_usd = self._money(max_usd, "max_llm_usd")
        self.pricing = dict(pricing or {})
        self.committed_usd = Decimal(0)
        self._reservations = {}
        self.rates = None
        if self.max_usd:
            if not all(key in self.pricing for key in ("input_per_million", "output_per_million")):
                raise ProviderError("max_llm_usd requires generation.pricing.input_per_million and output_per_million")
            self.rates = tuple(self._money(self.pricing[key], key) for key in
                               ("input_per_million", "output_per_million"))
        # Construction can race with another process appending a reservation.
        # Restore under the same file lock used by dispatch, never from a
        # potentially partial JSONL line.
        with self._ledger_lock():
            pass

    def _restore(self):
        if self.ledger and self.ledger.exists():
            self.calls = self.input_tokens = self.output_tokens = 0
            self.committed_usd = Decimal(0)
            self._reservations = {}
            for line in self.ledger.read_text().splitlines():
                row = json.loads(line)
                self.calls += row.get("event") == "reserved"
                self.input_tokens += int(row.get("input_tokens", 0))
                self.output_tokens += int(row.get("output_tokens", 0))
                if row.get("event") == "reserved":
                    if self.scope == "delivery_total" and (row.get("scope") != self.scope
                            or row.get("max_calls") != self.max_calls):
                        raise ProviderError("global budget ledger scope or call limit changed")
                    if self.max_usd and ("reserved_usd" not in row or not row.get("usd_budget_enabled")):
                        raise ProviderError("USD budget cannot resume a historical ledger without cost reservations")
                    reserved = self._money(row.get("reserved_usd", 0), "reserved_usd")
                    self._reservations[row.get("call_id", self.calls)] = reserved
                    self.committed_usd += reserved
                elif row.get("event") == "response" and row.get("actual_usd") is not None:
                    reserved = self._reservations.pop(row.get("call_id"), None)
                    if reserved is None:
                        raise ProviderError("provider ledger response has no matching reservation")
                    self.committed_usd += self._money(row["actual_usd"], "actual_usd") - reserved

    @contextmanager
    def _ledger_lock(self):
        if self.ledger is None:
            yield
            return
        import fcntl

        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        # Multiple processes sharing a campaign must observe the same reserve.
        # Serializing dispatch also makes per-provider call limits exact.
        with self.ledger.with_suffix(self.ledger.suffix + ".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                self._restore()
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @staticmethod
    def _money(value, name):
        try:
            amount = Decimal(str(value))
        except InvalidOperation as exc:
            raise ProviderError(f"{name} must be a finite nonnegative number") from exc
        if not amount.is_finite() or amount < 0:
            raise ProviderError(f"{name} must be a finite nonnegative number")
        return amount

    def _reserve_usd(self, request):
        if not self.rates:
            return Decimal(0)
        if type(request.max_output_tokens) is not int or request.max_output_tokens <= 0:
            raise ProviderError("USD reservation requires a positive max_output_tokens")
        # Text token count cannot exceed UTF-8 byte count for the supported byte
        # tokenizers; reserve ample per-message framing overhead as well.
        encoded = json.dumps(list(request.messages), ensure_ascii=False).encode("utf-8")
        bound = len(encoded) + 4096 + 1024 * len(request.messages)
        multimodal = any(isinstance(message.get("content"), list) and any(
            isinstance(part, dict) and part.get("type") in {"image", "image_url", "input_image"}
            for part in message["content"]) for message in request.messages)
        explicit = self.pricing.get("input_token_upper_bound")
        if multimodal and explicit is None:
            raise ProviderError("USD-budgeted images require pricing.input_token_upper_bound for the model context")
        if explicit is not None:
            if type(explicit) is not int or explicit <= 0:
                raise ProviderError("pricing.input_token_upper_bound must be a positive integer")
            # An explicit model context ceiling bounds image cost independently
            # of compressed image size; text uses the stricter byte estimate.
            bound = explicit if multimodal else max(bound, explicit)
        return (Decimal(bound) * self.rates[0]
                + Decimal(request.max_output_tokens) * self.rates[1]) / Decimal(1_000_000)

    def _record(self, value):
        if self.ledger:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("a") as handle:
                handle.write(json.dumps(scrub_secrets(value)) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _check(self, request):
        if self.max_calls and self.calls >= self.max_calls:
            raise ProviderError(f"LLM call budget exhausted ({self.scope})")
        reserved = self._reserve_usd(request)
        if self.max_usd and self.committed_usd + reserved > self.max_usd:
            raise ProviderError("LLM USD budget exhausted before request reservation")
        return reserved

    def _reserve(self, request, reserved):
        self.calls += 1
        call_id = self.calls
        self._record({"event": "reserved", "request_hash": request.cache_key(),
                      "call_id": call_id, "reserved_usd": str(reserved),
                      "usd_budget_enabled": bool(self.max_usd), "scope": self.scope,
                      "max_calls": self.max_calls})
        self._reservations[call_id] = reserved
        self.committed_usd += reserved
        return call_id

    def _settle(self, request, response, call_id, reserved):
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        actual = None
        if self.rates and all(type(response.usage.get(key)) is int and response.usage[key] >= 0
                              for key in ("input_tokens", "output_tokens")):
            actual = (Decimal(response.input_tokens) * self.rates[0]
                      + Decimal(response.output_tokens) * self.rates[1]) / Decimal(1_000_000)
            self.committed_usd += actual - reserved
            self._reservations.pop(call_id)
        self._record({"event": "response", "request_hash": request.cache_key(),
                      "call_id": call_id, "actual_usd": str(actual) if actual is not None else None,
                      "scope": self.scope, "model": response.model_id,
                      "input_tokens": response.input_tokens, "output_tokens": response.output_tokens})
        return actual is not None and actual > reserved

    def generate(self, request):
        budgets = [self] + ([self.global_budget] if self.global_budget else [])
        # Lock every scope in the same order, then check every limit before any
        # reservation. Nested wrappers would charge the outer scope when an
        # exhausted inner scope rejects a request that was never dispatched.
        budgets.sort(key=lambda budget: str(budget.ledger.resolve()) if budget.ledger else "")
        with ExitStack() as stack:
            for budget in budgets:
                stack.enter_context(budget._lock)
                stack.enter_context(budget._ledger_lock())
            reservations = [(budget, budget._check(request)) for budget in budgets]
            reserved_calls = [(budget, budget._reserve(request, amount), amount)
                              for budget, amount in reservations]
            # Exceptions intentionally retain the reservation: an HTTP timeout
            # does not prove the provider did not execute or bill the request.
            response = self.provider.generate(request)
            exceeded = [budget._settle(request, response, call_id, amount)
                        for budget, call_id, amount in reserved_calls]
            if any(exceeded):
                raise ProviderError("provider usage exceeded conservative reservation; pricing input bound must be corrected")
            return response

    def close(self):
        self.provider.close()


def configured_budget(config):
    """Resolve an optional driver-sealed scope without copying credentials."""
    budget = dict(config.get("budget", {}))
    scope_path = os.getenv("FEDE_BUDGET_SCOPE_FILE")
    if scope_path:
        scope = json.loads(Path(scope_path).read_text())
        expected = scope.pop("sha256", None)
        if (expected != sha256(scope) or expected != os.getenv("FEDE_BUDGET_SCOPE_SHA256")
                or scope.get("schema") != "fede.delivery.budget.v1"):
            raise ProviderError("delivery budget scope integrity mismatch")
        budget.update({key: scope[key] for key in
                       ("global_ledger_path", "global_max_llm_calls", "global_max_llm_usd")})
        if budget.get("scope") == "vision":
            budget.update(ledger_path=scope["vision_ledger_path"], max_llm_calls=scope["vision_max_calls"])
    return budget


def provider_from_config(config, *, output=None):
    generation = config.get("generation", config)
    name = str(generation.get("provider", "fake")).replace("_", "-")
    timeout = float(generation.get("provider_timeout_s", 180))
    key_env = generation.get("api_key_env", "FEDE_API_KEY")
    if name == "fake":
        from .fake import FakeProvider
        provider = FakeProvider(generation.get("fake_program"))
    elif name == "openai-compatible":
        from .openai_compatible import OpenAICompatibleProvider
        provider = OpenAICompatibleProvider(endpoint=generation.get("endpoint"),
            api_key=os.getenv(key_env), timeout_s=timeout,
            verify_tls=generation.get("verify_tls", True),
            use_proxy=generation.get("use_proxy", True), http_host=generation.get("http_host"))
        if not provider.api_key and not generation.get("allow_anonymous", False):
            raise ProviderError(f"missing credential environment variable: {key_env}")
    elif name == "anthropic":
        from .anthropic import AnthropicProvider
        provider = AnthropicProvider(endpoint=generation.get("endpoint"),
                                    api_key=os.getenv(key_env), timeout_s=timeout)
        if not provider.api_key:
            raise ProviderError(f"missing credential environment variable: {key_env}")
    elif name == "codex-cli":
        from .codex_cli import CodexCLIProvider
        provider = CodexCLIProvider(command=generation.get("command"), timeout_s=timeout,
                                    model_id=generation.get("model", "codex-cli"))
    else:
        raise ValueError(f"unknown provider: {name}")
    output = Path(output) if output else None
    budget = configured_budget(config)
    global_budget = None
    if budget.get("global_ledger_path"):
        global_budget = BudgetedProvider(None,
            max_calls=budget.get("global_max_llm_calls", budget.get("max_llm_calls", 0)),
            max_usd=budget.get("global_max_llm_usd", 0), pricing=generation.get("pricing"),
            ledger=budget["global_ledger_path"], scope="delivery_total")
    provider = BudgetedProvider(provider,
        max_calls=budget.get("max_llm_calls", 0),
        max_usd=budget.get("max_llm_usd", 0),
        pricing=generation.get("pricing"),
        ledger=budget.get("ledger_path") or (output / "provider_calls.jsonl" if output else None),
        global_budget=global_budget, scope=budget.get("scope", "provider"))
    return CachedProvider(provider, output / "provider_cache.json" if output else None)
