"""Campaign provenance without leaking secrets."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fede_runtime.ids import canonical_json, sha256


def _git(root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, timeout=3
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain"], text=True, timeout=3
            ).strip()
        )
        return {"root": str(root), "commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"root": str(root), "commit": None, "dirty": None}


def collect_provenance(
    *,
    root: str | os.PathLike[str] | None = None,
    config: Mapping[str, Any] | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    root_path = Path(root).resolve() if root else Path.cwd().resolve()
    value: dict[str, Any] = {
        "schema": "fede.provenance.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git": _git(root_path),
        "environment": {"FEDE_ROBOTWIN_ROOT": os.environ.get("FEDE_ROBOTWIN_ROOT")},
    }
    if config is not None:
        value["config_hash"] = sha256(config)
    if model_id:
        value["model_id"] = str(model_id)
    return value


def write_provenance(path: str | os.PathLike[str], **kwargs: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(canonical_json(collect_provenance(**kwargs)) + "\n", encoding="utf-8")
    return target
