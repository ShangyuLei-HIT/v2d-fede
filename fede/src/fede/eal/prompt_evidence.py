"""Bound model input while preserving exact offline evidence and runtime access."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fede.eal.interactive_trial import write_new_json


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def bounded_context(context, directory, *, evidence_prefix, field_limit=100000,
                    total_limit=750000):
    """Keep ordinary fields exact; archive oversized fields before dispatch.

    References are evidence, not filesystem capabilities granted to generated
    programs. Full observations, sources and memory remain readable at runtime.
    """
    result = dict(context)
    directory = Path(directory)

    def compact(key, encoded):
        value = context[key]
        name = f"prompt_evidence_{key}.json"
        write_new_json(directory / name, value)
        packet = {"prompt_encoding": "bounded evidence preview",
                  "full_evidence_ref": f"{evidence_prefix}/{name}",
                  "source_characters": len(encoded),
                  "source_sha256": "sha256:" + hashlib.sha256(encoded.encode()).hexdigest(),
                  "preview": encoded[:24000], "tail_preview": encoded[-8000:],
                  "runtime_access": "Full memory and authorized knowledge/source APIs remain available. Request targeted excerpts, not complete maps."}
        if isinstance(value, dict):
            # Preserve the immediate error classification for repair logic.
            for name in ("error_type", "static_rejection", "command_applied", "state_continuable"):
                if name in value and isinstance(value[name], (str, bool, int, type(None))):
                    packet[name] = value[name][:512] if isinstance(value[name], str) else value[name]
        result[key] = packet

    encoded_fields = {key: _json(value) for key, value in context.items()}
    for key, encoded in encoded_fields.items():
        if len(encoded) > field_limit:
            compact(key, encoded)
    # Several individually legal fields can still exceed the transport limit.
    for key in sorted(result, key=lambda k: len(_json(result[k])), reverse=True):
        if len(_json(result)) <= total_limit:
            break
        if result[key] is context[key] and len(encoded_fields[key]) > 32000:
            compact(key, encoded_fields[key])
    if len(_json(result)) > total_limit:
        raise ValueError("bounded prompt still exceeds local character budget; provider not dispatched")
    return result
