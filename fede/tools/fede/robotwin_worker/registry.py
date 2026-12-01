from __future__ import annotations

from pathlib import Path


def discover_tasks(root: str | Path) -> list[str]:
    path = Path(root) / "envs"
    return sorted(
        p.stem
        for p in path.glob("*.py")
        if p.stem not in {"__init__", "_base_task", "_GLOBAL_CONFIGS", "model_utils"}
    )


def discover_embodiments(root: str | Path) -> list[str]:
    config = Path(root) / "env_cfg"
    return sorted(p.stem for p in config.glob("*.yml"))
