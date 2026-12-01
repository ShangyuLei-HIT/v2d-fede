#!/usr/bin/env python3
"""Read-only RoboTwin worker bring-up diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path


def _version(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "available")
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {type(exc).__name__}: {exc}"


def diagnose(root: str | os.PathLike[str]) -> dict:
    path = Path(root).expanduser().resolve()
    result = {
        "root": str(path),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "cwd": os.getcwd(),
        "gpu": None,
        "modules": {},
        "missing_paths": [],
    }
    for name in ("envs", "scripts", "assets", "README.md"):
        if not (path / name).exists():
            result["missing_paths"].append(name)
    for name in ("numpy", "torch", "sapien", "mplib", "curobo", "pytorch3d"):
        result["modules"][name] = _version(name)
    try:
        import torch

        result["gpu"] = {
            "available": bool(torch.cuda.is_available()),
            "count": int(torch.cuda.device_count()),
            "names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except Exception as exc:  # noqa: BLE001
        result["gpu"] = {"available": False, "error": str(exc)}
    result["pytorch3d"] = {"version": result["modules"].get("pytorch3d")}
    try:
        import torch
        from pytorch3d.ops import sample_farthest_points

        points = torch.zeros((1, 8, 3), device="cuda" if torch.cuda.is_available() else "cpu")
        sample_farthest_points(points, K=[2])
        result["pytorch3d"]["cuda_extension"] = bool(points.is_cuda)
    except RuntimeError as exc:
        result["pytorch3d"]["cuda_extension"] = False
        result["pytorch3d"]["fallback"] = "cpu"
        result["pytorch3d"]["extension_error"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        result["pytorch3d"]["cuda_extension"] = False
        result["pytorch3d"]["extension_error"] = f"{type(exc).__name__}: {exc}"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=os.getenv(
            "FEDE_ROBOTWIN_ROOT", "/workspace/robotwin_fede/RoboTwin-2.0"
        ),
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    data = diagnose(args.root)
    print(
        json.dumps(data, ensure_ascii=False, indent=2)
        if args.json
        else "\n".join(f"{k}: {v}" for k, v in data.items())
    )
    return 0 if not data["missing_paths"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
