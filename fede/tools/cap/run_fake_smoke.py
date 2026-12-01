#!/usr/bin/env python3
"""Run an offline CAP/FEDE smoke campaign against the deterministic worker."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fede_runtime.contracts import (
    Attempt,
    AttemptKind,
    Status,
    Verdict,
    VerdictRecord,
    derive_attempt_outcome,
)
from fede_runtime.fake_world import FakeWorker

SUCCESS = "PROGRAM = {'schema':'fede.program.v1'}\ndef block_01_ok(self):\n    self.mark('ok')\n"

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='runs/test/cap-smoke')
    args = p.parse_args(argv)
    root = Path(args.output); root.mkdir(parents=True, exist_ok=True)
    rows = []; outcomes = {}
    scenarios = [('first_success', 'initial', False, True), ('complete_fail', 'initial', True, False),
                 ('episode_recovery_success', 'recovery', False, True), ('correction_still_fail', 'recovery', True, False)]
    for name, kind, failed, expected in scenarios:
        worker = FakeWorker(seed=len(rows)); worker.start_episode({'task':'fake','seed':len(rows)})
        result = worker.run_attempt({'attempt_kind': kind, 'force_failure': failed})
        verdict = Verdict.SUCCESS if result['verdict']['hb_strict'] == 'success' else Verdict.FAIL
        attempt = Attempt(attempt_id='at_'+name, episode_id='ep_'+name, attempt_kind=AttemptKind.parse(kind), status=Status.VALID,
                          verdict=VerdictRecord(rt_native=verdict, hb_strict=verdict))
        outcome = derive_attempt_outcome(attempt)
        rows.append({'scenario':name, 'result':result, 'outcome':outcome.value if outcome else None})
        outcomes[outcome.value] = outcomes.get(outcome.value, 0) + 1
    payload = {'schema':'cap.smoke.v1','outcomes':outcomes,'attempts':rows,'fake_provider_calls':0}
    (root/'summary.json').write_text(json.dumps(payload, indent=2)+'\n')
    print(json.dumps(payload, indent=2))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
