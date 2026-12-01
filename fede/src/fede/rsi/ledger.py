from __future__ import annotations

import json
import time
from pathlib import Path


class TestLedger:
    def __init__(self, path):
        self.path = Path(path)

    def record(self, *, generator_hash: str, item_count: int, result_hash: str, metadata=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.time(),
            "generator_hash": generator_hash,
            "item_count": int(item_count),
            "result_hash": result_hash,
            "metadata": metadata or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    def rows(self):
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
