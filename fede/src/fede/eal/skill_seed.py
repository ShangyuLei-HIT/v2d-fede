"""Pinned import of the public ASPIRE skill guidance.

The upstream library is Markdown guidance for Coding Agents, not an executable
Python package.  FEDE keeps an immutable, hash-checked base snapshot and an
editable working copy derived from it.  The working entries are exposed as
``seed_skill_context``.  They remain separate from the released evidence-bound
``SkillRegistry``: imported guidance is useful prior knowledge, but it has not
been independently reproduced on a FEDE logistics task.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SEED_ROOT = ROOT / "configs/fede/skills/official_aspire"
MANIFEST_PATH = SEED_ROOT / "manifest.json"
UPSTREAM_COMMIT = "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
SCHEMA = "fede.aspire_skill_seed.v1"


def _file_hash(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _title(content: str, fallback: str) -> str:
    match = re.search(r"^#\s+(.+?)\s*$", content, flags=re.MULTILINE)
    return match.group(1).strip() if match else fallback


def _read_entry(path: Path, *, source: str, status: str, scope: str,
                skill_id_prefix: str = "working") -> dict[str, Any]:
    content = path.read_text(encoding="utf-8")
    # Keep prompt context bounded.  The immutable file remains available to a
    # local Coding Agent through source_path and is never rewritten here.
    if len(content) <= 1800:
        excerpt = content
    else:
        excerpt = (content[:900] + "\n\n[... middle omitted; consult the pinned working file ...]\n\n"
                   + content[-900:])
    return {
        "skill_id": f"aspire.{skill_id_prefix}.{path.stem}",
        "title": _title(content, path.stem),
        "source": source,
        "source_path": str(path.resolve()),
        "source_sha256": _file_hash(path),
        "version": 1,
        "skill_hash": _file_hash(path),
        "frozen_content": content,
        "line_count": len(content.splitlines()),
        "sections": re.findall(r"^#{1,6}\s+(.+?)\s*$", content, re.MULTILINE),
        "scope": scope,
        "status": status,
        "guidance_excerpt": excerpt,
    }


def verify_seed_integrity() -> dict[str, Any]:
    """Verify the copied official files and return the pinned manifest."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("schema") != "fede.aspire_skill_seed_manifest.v1":
        raise ValueError("unexpected ASPIRE seed manifest schema")
    if manifest.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError("ASPIRE seed commit differs from the pinned upstream commit")
    for row in manifest.get("source_files", ()):
        name = Path(str(row["path"])).name
        path = SEED_ROOT / "seed" / name
        if _file_hash(path) != row["sha256"]:
            raise ValueError("ASPIRE seed bytes changed: " + str(path))
    return copy.deepcopy(manifest)


def load_skill_context(*, task: str | None = None, robot: str | None = None,
                       agent_profile: str = "offline_data_engine") -> dict[str, Any]:
    """Return official seed guidance plus the scoped logistics overlays."""
    manifest = verify_seed_integrity()
    entries = []
    if agent_profile not in {"offline_data_engine", "aspire_reference"}:
        raise ValueError("unknown skill information profile")
    working_root = SEED_ROOT / ("seed" if agent_profile == "aspire_reference" else "working")
    for row in manifest["source_files"]:
        name = Path(str(row["path"])).name
        entries.append(_read_entry(working_root / name,
                                   source="official_aspire_reference_seed" if agent_profile == "aspire_reference" else "official_aspire_working_library",
                                   status="working_imported_unverified",
                                   scope="logistics_sorting" if task == "logistics_sorting"
                                   else "generic_manipulation"))
    if task == "tote_exchange" and robot in {"g1_dex3", "pal_tiago_dual"} and agent_profile == "offline_data_engine":
        # FEDE protocol overlay is separate from the immutable ASPIRE seed.
        overlay = ROOT / "configs/fede/skills/native_protocols/loaded_tote_tools_v1.md"
        entry = _read_entry(overlay, source="fede_native_controller_protocol",
            status="working_source_guidance_unverified", scope="tote_exchange")
        entry["skill_id"] = "fede.native.loaded_tote_tools"
        entries.append(entry)
    return {
        "schema": SCHEMA,
        "upstream_repository": manifest["upstream_repository"],
        "upstream_commit": manifest["upstream_commit"],
        "manifest_path": str(MANIFEST_PATH.resolve()),
        "working_library_root": str(working_root.resolve()),
        "task": task,
        "robot": robot,
        "agent_profile": agent_profile,
        "lifecycle": "seed guidance only; independent native verification required before release",
        "skills": entries,
    }


def skill_prompt_block(*, task: str | None = None, robot: str | None = None) -> str:
    """Serialize bounded seed guidance for an actor prompt."""
    return json.dumps(prompt_context(load_skill_context(task=task, robot=robot)),
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_context(value):
    """Keep frozen bytes out of default prompts, preserving the readable index."""
    if isinstance(value, dict):
        result = {key: prompt_context(item) for key, item in value.items() if key != "frozen_content"}
        if 'retrieval_score' in value and 'definition' in value and 'skill_id' in value:
            result.pop('definition',None)
            for field in ('repair_strategy','when_to_apply','code_sketch'):
                if field in result and result[field] is not None:
                    content = result[field] if isinstance(result[field],str) else json.dumps(result[field],ensure_ascii=False)
                    result[field] = content[:600]
            result['full_content_access'] = 'read_skill by frozen ID/version/hash and inclusive line range'
        if "guidance_excerpt" in result:
            result["guidance_excerpt"] = result["guidance_excerpt"][:450]
        if "sections" in result:
            result["section_count"] = len(result["sections"])
            result["sections"] = result["sections"][:12]
        return result
    if isinstance(value, (list, tuple)):
        return [prompt_context(item) for item in value]
    return copy.deepcopy(value)


def bind_released_skills(seed, released):
    result = copy.deepcopy(seed)
    for row in released:
        entry = copy.deepcopy(row)
        definition = entry.get("definition", {})
        content = json.dumps(definition, ensure_ascii=False, sort_keys=True, indent=2)
        # A registry's skill_hash binds its entire immutable revision. Preserve
        # that identity and separately bind the text exposed to section reads.
        entry["frozen_content"] = content
        entry["content_sha256"] = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
        entry['line_count'] = len(content.splitlines())
        result.setdefault("skills", []).append(entry)
    return result


def read_frozen_skill(context, skill_id, *, version=None, skill_hash=None, section=None, start=1, end=None):
    """Read only a bound immutable entry; never resolve a caller-supplied path."""
    rows = context.get("skills", []) if isinstance(context, dict) else context
    row = next((row for row in rows if row["skill_id"] == skill_id
                and (version is None or version == row["version"])
                and (skill_hash is None or skill_hash == row.get("skill_hash", row.get("source_sha256")))), None)
    if row is None:
        raise ValueError("skill ID/version/hash is not bound in the frozen round")
    content = row.get("frozen_content")
    if not isinstance(content, str):
        raise ValueError("frozen skill body is unavailable")
    actual = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    if actual != row.get("content_sha256", row.get("skill_hash", row.get("source_sha256"))):
        raise ValueError("frozen skill content hash mismatch")
    lines = content.splitlines(keepends=True)
    if section is not None:
        matches = [(i, len(m.group(1))) for i, line in enumerate(lines)
                   if (m := re.match(r"^(#{1,6})\s+(.+?)\s*$", line)) and m.group(2) == section]
        if len(matches) != 1:
            raise ValueError("skill section must match one complete heading")
        first, level = matches[0]
        last = next((i for i in range(first+1,len(lines))
                     if (m := re.match(r"^(#{1,6})\s+",lines[i])) and len(m.group(1)) <= level), len(lines))
        start, end = first+1, last
    end = len(lines) if end is None else end
    if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(lines):
        raise ValueError("skill line range is invalid")
    return {"skill_id": skill_id, "version": row["version"], "skill_hash": row.get("skill_hash", actual), "content_sha256": actual,
            "start": start, "end": end, "content": "".join(lines[start-1:end]),
            "source": "frozen_round_content", "ok": True}

