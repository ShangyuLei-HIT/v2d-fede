#!/usr/bin/env python3
"""Run or inspect the explicitly registered 144-slot EAL Agent research matrix."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.research_campaign import run_research_campaign, summarize_research_campaign


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", action="store_true", help="Read receipts without dispatching native work")
    args = parser.parse_args(argv)
    if not args.summary and args.config is None:
        parser.error("--config is required for research execution")
    if args.summary:
        result = summarize_research_campaign(args.output)
    else:
        result = run_research_campaign(json.loads(args.config.read_text()), args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
