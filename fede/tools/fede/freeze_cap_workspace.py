#!/usr/bin/env python3
"""Create an isolated selected-source runtime without moving active paths.

Source/config stay in Personal. Existing environments, assets and all output
entries retain their original paths; large dependencies remain immutable refs
validated separately by the native execution identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def freeze(source: Path, destination: Path):
    source, destination = source.resolve(), destination.absolute()
    destination.mkdir(parents=True, exist_ok=False)
    copied = {}

    def copy_tree(origin, target):
        if origin.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            for child in sorted(origin.iterdir()):
                if child.name not in {"__pycache__", ".pytest_cache", ".ruff_cache", ".git"}:
                    copy_tree(child, target / child.name)
        elif origin.is_file():
            data = origin.read_bytes()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            shutil.copymode(origin, target)
            copied[str(origin.relative_to(source))] = hashlib.sha256(data).hexdigest()

    def link(origin, target):
        if origin.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(origin, target_is_directory=origin.is_dir())

    for name in ("src", "tools", "configs"):
        copy_tree(source / name, destination / name)
    for name in ("AGENTS.md", "README.md", "pyproject.toml"):
        copy_tree(source / name, destination / name)
    for origin in source.glob(".venv*"):
        link(origin, destination / origin.name)
    for name in ("runs", ".cache", ".runtime", "renference", "vendor", ".nvidia-omniverse"):
        link(source / name, destination / name)
    for origin in (source / "assets").iterdir():
        if origin.name != "real2sim":
            link(origin, destination / "assets" / origin.name)
    real = source / "assets/real2sim"
    for origin in real.iterdir():
        if origin.name != "logistics_sorting_benchmark":
            link(origin, destination / "assets/real2sim" / origin.name)
    benchmark = real / "logistics_sorting_benchmark"
    for origin in benchmark.iterdir():
        target = destination / "assets/real2sim/logistics_sorting_benchmark" / origin.name
        if origin.name in {"src", "tools", "tasks", "vendor", "configs"} or origin.suffix in {".json", ".toml", ".yaml"}:
            copy_tree(origin, target)
        elif origin.name not in {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}:
            link(origin, target)
    for name, expected in copied.items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        archived = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        if expected != actual or expected != archived:
            raise ValueError("source changed during isolated checkout; preserve this attempt and use a fresh destination: " + name)
    manifest = {"schema": "fede.cap.isolated_workspace.v1", "source": str(source),
        "destination": str(destination), "files": copied, "source_files": len(copied),
        "bytes": sum((destination / name).stat().st_size for name in copied),
        "external_paths": "assets, environments and reference pins are external; native closure verifies selected bytes",
        "existing_paths_moved": False}
    (destination / "isolated_source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    value = freeze(args.source, args.destination)
    print(json.dumps({key: value[key] for key in ("destination", "source_files", "bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
