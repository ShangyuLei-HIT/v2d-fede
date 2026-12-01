"""Deterministic sectioned prompt assembly and privacy lint."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

P3_TERMS = ("check_success", "stage_success_tag", "grader_sha256", "eps")


@dataclass
class PromptBuilder:
    sections: dict[str, str] = field(default_factory=dict)
    mode: str = "instruction"
    agent_profile: str = "online_runtime"

    def add(self, name: str, text: str) -> PromptBuilder:
        self.sections[str(name)] = str(text)
        return self

    def lint(self, *, test_tasks: tuple[str, ...] = ()) -> list[str]:
        joined = "\n".join(self.sections.values())
        errors = [f"P3 term leaked: {t}" for t in P3_TERMS
                  if self.agent_profile != "offline_data_engine"
                  and re.search(r"\b" + re.escape(t) + r"\b", joined)]
        if self.mode == "instruction":
            errors.extend(f"test task leaked: {t}" for t in test_tasks if t in joined)
        return errors

    def build(self, *, test_tasks: tuple[str, ...] = ()) -> str:
        errors = self.lint(test_tasks=test_tasks)
        if errors:
            raise ValueError("prompt lint failed: " + "; ".join(errors))
        return "\n\n".join(self.sections[name] for name in self.sections)

    def hashes(self) -> dict[str, str]:
        return {
            k: "sha256:" + hashlib.sha256(v.encode()).hexdigest() for k, v in self.sections.items()
        }

    def hash(self) -> str:
        return prompt_hash(self.hashes())


def prompt_hash(sections: Mapping[str, str] | list[str]) -> str:
    values = list(sections.values()) if isinstance(sections, Mapping) else list(sections)
    return "sha256:" + hashlib.sha256("".join(values).encode()).hexdigest()
