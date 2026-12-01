"""Keep billed provider usage separate from cache-independent policy cost."""
from __future__ import annotations

TOKEN_KEYS = ("input_tokens", "output_tokens")
COST_TOKEN_KEYS = (*TOKEN_KEYS, "logical_input_tokens", "logical_output_tokens")


def token_cost(candidate):
    """Return existing billed fields plus logical token counters.

    Legacy receipts without logical_usage retain their recorded usage; we do
    not guess unrecorded gate-repair tokens. Visual feedback's usage has always
    described the response, with an explicit billed_usage override for hits.
    """
    billed = candidate.get("billed_usage", candidate.get("usage", {})) or {}
    logical = candidate.get("logical_usage", candidate.get("usage", {})) or {}
    return {**billed, **{key: int(billed.get(key, 0)) for key in TOKEN_KEYS},
            **{"logical_" + key: int(logical.get(key, 0)) for key in TOKEN_KEYS}}


def logical_tokens(cost, row=None):
    """Read scientific counters with explicit backwards-compatible fallback."""
    row = row or {}
    return tuple(float(cost.get("logical_" + key, row.get("logical_" + key,
                       cost.get(key, row.get(key, 0))))) for key in TOKEN_KEYS)
