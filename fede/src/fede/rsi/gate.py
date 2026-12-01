"""Mechanical limits for generator-only RSI edits."""
from __future__ import annotations

import json
import math
import re
from typing import Any

ALLOWED_FIELDS = {
    "system_contract", "capability_manifest", "embodiment_card", "lessons", "exemplars",
    "sampler_params", "recovery_candidates", "recovery_strategy", "checkpoint_preference",
    "curriculum", "model",
}
_FORBIDDEN = re.compile(
    r"\b(check_success|stage_success_tag|grader(?:_sha256|_hash)?|eps|monitor_thresholds|"
    r"success_predicate|rt_native|hb_strict)\b", re.IGNORECASE,
)
_COORDINATES = re.compile(r"(?:\b(?:target|position|pose|xyz)\s*[:=]\s*)?"
                          r"[\[(]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?"
                          r"\s*,\s*-?\d+(?:\.\d+)?(?:\s*,[^\])]+)?\s*[\])]")


def validate_patch(patch: dict[str, Any], *, test_tasks=(), lesson_token_budget=1500) -> list[str]:
    errors = [f"field not patchable: {k}" for k in patch if k not in ALLOWED_FIELDS]
    if not patch:
        errors.append("empty patch")
    text = json.dumps(patch, ensure_ascii=False, sort_keys=True)
    errors.extend(f"P3 term in patch: {term}" for term in sorted(set(_FORBIDDEN.findall(text))))
    errors.extend(f"test task leaked: {t}" for t in test_tasks if t in text)
    lessons = patch.get("lessons", [])
    if not isinstance(lessons, list):
        errors.append("lessons must be a list")
    else:
        lesson_text = json.dumps(lessons, ensure_ascii=False)
        # Conservative upper bound: one token per UTF-8 byte. No tokenizer/model
        # mismatch can silently exceed the fixed 1.5k token memory budget.
        if len(lesson_text.encode("utf-8")) > lesson_token_budget:
            errors.append("lesson token budget exceeded (conservative UTF-8 bound)")
        if _COORDINATES.search(lesson_text):
            errors.append("concrete coordinate vector in lesson")
        if all(re.search(rf"\b{axis}(?:[\"'])?\s*[:=]\s*-?\d", lesson_text) for axis in "xyz"):
            errors.append("concrete coordinate mapping in lesson")
    params = patch.get("sampler_params", {})
    if not isinstance(params, dict):
        errors.append("sampler_params must be a mapping")
    else:
        allowed_params = {"n", "temperature", "temperatures", "max_output_tokens", "top_p"}
        errors.extend(f"sampler parameter not patchable: {k}" for k in params if k not in allowed_params)
        for key in ("n", "max_output_tokens"):
            if key in params and (not isinstance(params[key], int) or params[key] <= 0):
                errors.append(f"sampler_params.{key} must be a positive integer")
        for key in ("temperature", "top_p"):
            if key in params:
                value = params[key]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    errors.append(f"sampler_params.{key} must be finite and nonnegative")
    if "recovery_candidates" in patch:
        value = patch["recovery_candidates"]
        if not isinstance(value, int) or value < 0:
            errors.append("recovery_candidates must be a nonnegative integer")
    return errors
