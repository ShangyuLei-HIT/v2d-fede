"""Append-only timing spans with explicit scope and overlap-aware wall summaries."""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class SpanRecorder:
    def __init__(self, path, *, identity=None, clock=time.monotonic):
        self.path, self.identity, self.clock = Path(path), dict(identity or {}), clock
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, row):
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @contextmanager
    def span(self, phase, **identity):
        span_id, start = uuid.uuid4().hex, self.clock()
        self._append({**self.identity, **identity, "event": "span_started", "phase": phase,
                      "span_id": span_id, "start_monotonic": start})
        status = "completed"
        try:
            yield span_id
        except BaseException:
            status = "failed"
            raise
        finally:
            end = self.clock()
            self._append({**self.identity, **identity, "event": "span_finished", "phase": phase,
                          "span_id": span_id, "start_monotonic": start, "end_monotonic": end,
                          "wall_seconds": end - start, "status": status})

    def summary(self):
        rows = [json.loads(line) for line in self.path.read_text().splitlines() if line]
        spans = [row for row in rows if row["event"] == "span_finished"]
        phases = {}
        for phase in sorted({row["phase"] for row in spans}):
            intervals = sorted((row["start_monotonic"], row["end_monotonic"])
                               for row in spans if row["phase"] == phase)
            union, end = 0., float("-inf")
            for start, stop in intervals:
                union += max(0., stop - max(start, end))
                end = max(end, stop)
            phases[phase] = {"span_count": len(intervals), "wall_union_seconds": union,
                             "cumulative_span_seconds": sum(b - a for a, b in intervals)}
        finished = {row["span_id"] for row in spans}
        return {"schema": "fede.span_summary.v1", "phases": phases,
                "unfinished_span_ids": [row["span_id"] for row in rows
                    if row["event"] == "span_started" and row["span_id"] not in finished]}
