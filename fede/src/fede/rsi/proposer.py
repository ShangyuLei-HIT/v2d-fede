"""Provider-driven one-cluster-at-a-time generator proposals."""
from __future__ import annotations

import json
import re

from fede.providers.base import GenerationRequest

from .controller import Patch, _hash
from .gate import ALLOWED_FIELDS, validate_patch


class ProviderProposer:
    def __init__(self, provider, *, model: str, max_patches=4, test_tasks=()):
        self.provider, self.model = provider, model
        self.max_patches, self.test_tasks = min(4, int(max_patches)), tuple(test_tasks)
        self.last_response = None

    def __call__(self, context):
        # Campaign builds this context from train evidence only. Neither dev
        # rows nor sealed test outcomes are ever passed to the proposer.
        safe = {key: context[key] for key in ("clusters", "examples", "spec", "tabu")}
        # Hash identities can remain in stored specifications, but do not belong
        # to the provider-visible prompt or editable generator paragraphs.
        safe["spec"] = {k: v for k, v in safe["spec"].items()
                        if k not in {"grader_hash", "split_hash"}}
        # Rejection reasons and malformed historical programs may themselves
        # contain denied vocabulary. They must not reintroduce held-out task
        # names or private evaluator details into the next provider prompt.
        safe_text = json.dumps(safe, ensure_ascii=False, sort_keys=True)
        for task in self.test_tasks:
            safe_text = safe_text.replace(task, "[held-out-task]")
        safe_text = re.sub(r"\b(check_success|stage_success_tag|grader(?:_hash|_sha256)?|"
                           r"rt_native|hb_strict|eps|success_predicate)\b",
                           "[private-field]", safe_text)
        prompt = (
            "Propose typed generator improvements from train failures. Return JSON only: "
            '{"patches":[{"patch_id":"...","cluster_key":[...],"fields":{...},'
            '"evidence_attempt_ids":[...],"expected_effect":"..."}]}. '
            f"At most {self.max_patches} patches; one eligible cluster per patch. "
            f"Allowed fields: {', '.join(sorted(ALLOWED_FIELDS))}. "
            "Do not change evaluation or permissions. Lessons must be general, avoid numeric "
            "coordinate vectors, and have a combined conservative UTF-8 byte budget of 1500.\n"
            + safe_text
        )
        response = self.provider.generate(GenerationRequest(
            messages=({"role": "user", "content": prompt},), model=self.model,
            temperature=0.2, max_output_tokens=4096, prompt_hash=_hash(prompt),
            metadata={"purpose": "rsi_train_proposal"},
        ))
        self.last_response = response.as_dict()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", response.text.strip())
        value = json.loads(text)
        patches = value.get("patches", [])
        if not isinstance(patches, list) or len(patches) > self.max_patches:
            raise ValueError("proposer exceeded max_patches_per_round")
        allowed_clusters = {tuple(c["key"]): set(c["attempt_ids"])
                            for c in context["clusters"] if c.get("eligible", True)}
        result = []
        for value in patches:
            patch = Patch(str(value["patch_id"]), tuple(value["cluster_key"]),
                          dict(value["fields"]), tuple(value.get("evidence_attempt_ids", [])),
                          str(value.get("expected_effect", "")))
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", patch.patch_id):
                raise ValueError("invalid patch identifier")
            evidence = allowed_clusters.get(patch.cluster_key)
            if evidence is None or not patch.evidence_attempt_ids or not set(patch.evidence_attempt_ids) <= evidence:
                raise ValueError("patch evidence must belong to exactly one eligible train cluster")
            errors = validate_patch(patch.fields, test_tasks=self.test_tasks)
            if errors:
                raise ValueError("invalid proposal: " + "; ".join(errors))
            result.append(patch)
        if len({p.patch_id for p in result}) != len(result):
            raise ValueError("duplicate patch identifiers")
        return result
