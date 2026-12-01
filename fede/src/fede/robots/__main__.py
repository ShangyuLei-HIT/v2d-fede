"""Catalog, verify, or acquire robot descriptions: python -m fede.robots."""

import argparse
import json
from pathlib import Path

from .assets import fetch_github_description
from .registry import asset_status, get_robot_profile, list_robots, workspace_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "check", "fetch"))
    parser.add_argument("robot", nargs="?")
    parser.add_argument("--root", type=Path, default=workspace_root())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "list":
        result = [dict(robot, availability=asset_status(get_robot_profile(robot["id"], args.root), args.root))
                  for robot in list_robots(args.root)]
    else:
        if not args.robot:
            parser.error("check/fetch require a robot ID")
        profile = get_robot_profile(args.robot, args.root)
        result = (asset_status(profile, args.root) if args.action == "check"
                  else fetch_github_description(profile, args.root))
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
