"""Shared policy-compute caps, independent of provider billing and cache hits."""
from __future__ import annotations

import json
import threading
from contextvars import ContextVar

from .providers.base import Provider


class EpisodeBudgetExhausted(RuntimeError):
    """A new request/branch cannot fit; previous physical outcomes stay intact."""


class BudgetAccountingError(RuntimeError):
    """A backend exceeded its reserved bound or omitted required usage."""


ACTIVE_BUDGET = ContextVar("fede_episode_budget", default=None)
MATCHED_GROUPS = frozenset({"A_k", "B", "B_prime", "D"})


class EpisodeBudget:
    def __init__(self, config):
        execution = config.get("execution", {})
        self.limits = {"tokens": execution.get("episode_max_tokens", 1_000_000),
                       "sim_ticks": execution.get("episode_max_sim_ticks", 1_000_000)}
        self.image_input_bound = execution.get("episode_image_input_token_bound", 131072)
        for name, value in {**self.limits, "image_input_bound": self.image_input_bound}.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.used = dict.fromkeys(self.limits, 0)
        self.reserved = dict.fromkeys(self.limits, 0)
        self.events = []
        self.stops = []
        self._lock = threading.Lock()

    def reserve(self, kind, amount, purpose):
        if type(amount) is not int or amount < 0:
            raise ValueError("budget reservation must be a nonnegative integer")
        with self._lock:
            available = self.limits[kind] - self.used[kind] - self.reserved[kind]
            if amount > available:
                stop = {"kind": kind, "purpose": purpose, "requested": amount, "remaining": available}
                self.stops.append(stop)
                raise EpisodeBudgetExhausted(f"episode {kind} budget exhausted before {purpose}")
            token = {"kind": kind, "amount": amount, "purpose": purpose, "settled": False}
            self.reserved[kind] += amount
            self.events.append(token)
            return token

    def note_stop(self, kind, purpose, *, requested, remaining):
        with self._lock:
            self.stops.append({"kind": kind, "purpose": purpose,
                               "requested": requested, "remaining": remaining})

    def settle(self, reservation, actual):
        if type(actual) is not int or actual < 0:
            raise BudgetAccountingError("usage must be a nonnegative integer")
        with self._lock:
            if reservation["settled"]:
                raise BudgetAccountingError("budget reservation already settled")
            if actual > reservation["amount"]:
                reservation["observed_overrun"] = actual
                raise BudgetAccountingError("backend usage exceeded the conservative episode reservation")
            self.reserved[reservation["kind"]] -= reservation["amount"]
            self.used[reservation["kind"]] += actual
            reservation.update(settled=True, actual=actual)

    def charge_tokens(self, usage, purpose="cached visual feedback"):
        actual = sum(_counter(usage, key) for key in ("input_tokens", "output_tokens"))
        self.settle(self.reserve("tokens", actual, purpose), actual)

    def report(self):
        return {"schema": "fede.episode_budget.v1", "limits": dict(self.limits),
                "used": dict(self.used), "unsettled_reservations": dict(self.reserved),
                "image_input_token_bound": self.image_input_bound,
                "scope": {"tokens": "all logical requests, cache hits, gate repairs and F3",
                          "sim_ticks": "recorded execution, settle, prefix, verification and F1/F3 replay; setup excluded"},
                "stopped": bool(self.stops), "stops": list(self.stops), "events": list(self.events)}


def _counter(usage, key):
    value = usage.get(key)
    if type(value) is not int or value < 0:
        raise BudgetAccountingError("provider must report exact nonnegative token usage")
    return value


class EpisodeProvider(Provider):
    """Wrap outside the shared cache, so cached policy computation still counts."""
    def __init__(self, provider, budget):
        self.provider, self.budget = provider, budget

    def generate(self, request):
        messages = []
        has_images = False
        for message in request.messages:
            message = dict(message)
            if isinstance(message.get("content"), list):
                content = []
                for part in message["content"]:
                    if isinstance(part, dict) and part.get("type") in {"image", "image_url", "input_image"}:
                        has_images = True
                        content.append({"type": part["type"]})
                    else:
                        content.append(part)
                message["content"] = content
            messages.append(message)
        # UTF-8 bytes bound supported byte-tokenizer text; account for framing.
        bound = len(json.dumps(messages, ensure_ascii=False).encode()) + 4096 + 1024 * len(messages)
        # image_input_bound is the frozen upper bound for TOTAL input tokens in
        # an image request, including its text; base64 is not tokenized text.
        if has_images:
            bound = max(bound, self.budget.image_input_bound)
        if type(request.max_output_tokens) is not int or request.max_output_tokens < 1:
            raise ValueError("positive output token bound required")
        reserved = self.budget.reserve("tokens", bound + request.max_output_tokens, "provider request")
        # Uncertain failures retain their reserve; this wrapper never owns the cache.
        response = self.provider.generate(request)
        input_tokens, output_tokens = (_counter(response.usage, key) for key in ("input_tokens", "output_tokens"))
        if input_tokens > bound or output_tokens > request.max_output_tokens:
            raise BudgetAccountingError("provider usage exceeded its frozen input/output bound")
        actual = input_tokens + output_tokens
        self.budget.settle(reserved, actual)
        return response


def budgeted_provider(provider):
    budget = ACTIVE_BUDGET.get()
    return EpisodeProvider(provider, budget) if budget is not None else provider


def simulation_reserve(budgets, *, sustain_checks=50, parent_ticks=0, feedback_replays=0):
    """Full branch upper bound before any new physics, including recorded holds."""
    ticks = int(budgets["max_ticks"])
    if ticks < 1 or min(sustain_checks, parent_ticks, feedback_replays) < 0:
        raise ValueError("invalid simulation reservation inputs")
    suffix = ticks + max(250, int(sustain_checks))
    return 2 * suffix + (2 + int(feedback_replays)) * int(parent_ticks)


def uncertain_physics(record):
    """A restore_failed wrapper must not hide an unknown failed replay's work."""
    if not isinstance(record, dict):
        return False
    return (record.get("status") == "infra_error" or any(uncertain_physics(record.get(key))
            for key in ("replay", "endpoint", "checkpoint_replay", "recovery")))
