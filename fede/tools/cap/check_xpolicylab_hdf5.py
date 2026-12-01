#!/usr/bin/env python3
"""Run RoboTwin's XPolicyLab v1 dataloader against a CAP HDF5 file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check(root: Path, source: Path) -> dict:
    xpolicy = root / "XPolicyLab"
    if not (xpolicy / "XPolicyLab").exists() and not (xpolicy / "utils").exists():
        # The checkout used by RoboTwin stores the package directly under the
        # submodule root; retain a clear error for an uninitialised submodule.
        raise FileNotFoundError(f"XPolicyLab package is unavailable under {xpolicy}")
    sys.path.insert(0, str(xpolicy))
    from XPolicyLab.utils.data_loader import load

    data = load(str(source), data_type="xspark", data_version="v1.0")
    state = data.get("state", {}).get("arm_joint_states")
    action = data.get("action", {}).get("arm_joint_states")
    result = {
        "schema": "xpolicylab.xspark.v1.0",
        "source": str(source),
        "data_format_version": data.get("data_format_version"),
        "keys": sorted(data),
        "state_shape": list(state.shape) if state is not None else None,
        "action_shape": list(action.shape) if action is not None else None,
        "frequency": int(data.get("additional_info", {}).get("frequency", 0)),
    }
    if result["data_format_version"] != "v1.0":
        raise ValueError(f"unexpected data format: {result['data_format_version']!r}")
    if result["state_shape"] != result["action_shape"]:
        raise ValueError("state/action shapes differ")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = check(args.root, args.input)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
