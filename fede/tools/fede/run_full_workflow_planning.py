#!/usr/bin/env python3
"""Retired planning-only entry point: it cannot authorize native experiments.

Use tools/fede/focused_full_workflow.py for the focused native development loop,
then the genuine full-workflow campaign. The previous implementation generated
fixed dummy candidate scores and could not exercise EvolutionarySearch or an
independent physical verifier. Existing artifacts are retained for audit only.
"""
from __future__ import annotations

import sys


def main(argv=None):
    print("Planning-only workflow artifacts cannot authorize a native campaign. "
          "Use the native focused_full_workflow coordinator; no evaluation was dispatched.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
