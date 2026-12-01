"""Optional observer-only native streams for inspecting an active task.

These files are deliberately unsealed. They are neither policy inputs nor a
replacement for the final RunRecorder bundle and its integrity checks.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path


class NativeLiveEvidence:
    def __init__(self, output, *, context):
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.context = copy.deepcopy(context)
        self.streams = {}
        self.closed = False
        self._write_index()

    def _write_index(self):
        value = {
            "schema": "fede.eal.native_live_evidence.v1",
            "state": "closed_unsealed" if self.closed else "live_unsealed",
            "scope": "observer-only native observation/action copies",
            "sealed_eal_qualified": False,
            "task_success_evaluated": False,
            "policy_feedback": False,
            "extra_physics_ticks": 0,
            "counts_are_final": self.closed,
            "counter_updates": "stream creation and close; inspect JSONL while running",
            "initialization_context": self.context,
            "streams": [{"attempt_id": attempt, "branch_epoch": epoch,
                "directory": str(stream["directory"].relative_to(self.output)),
                "observations": len(stream["sample_hashes"]), "actions": stream["actions"]}
                for (attempt, epoch), stream in self.streams.items()],
        }
        (self.output / "index.json").write_text(json.dumps(value, indent=2) + "\n")

    def _stream(self, row):
        if self.closed:
            raise RuntimeError("Live evidence is already closed")
        attempt, epoch = row["attempt_id"], row["branch_epoch"]
        if (not isinstance(attempt, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", attempt)
                or attempt in {".", ".."}):
            raise ValueError("Unsafe live-evidence attempt identifier")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Live evidence requires a nonnegative branch epoch")
        key = (attempt, epoch)
        if key not in self.streams:
            directory = self.output / attempt / f"epoch_{epoch:04d}"
            directory.mkdir(parents=True, exist_ok=False)
            self.streams[key] = {"directory": directory, "sample_hashes": {}, "actions": 0,
                "observations_file": (directory / "observations.jsonl").open("x"),
                "actions_file": (directory / "actions.jsonl").open("x")}
            self._write_index()
        return self.streams[key]

    @staticmethod
    def _encoded(row):
        return json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"

    def observe(self, sample):
        stream = self._stream(sample)
        encoded = self._encoded(sample)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        identity = sample["sample_id"]
        previous = stream["sample_hashes"].get(identity)
        if previous is not None:
            if previous != digest:
                raise ValueError("An existing live sample identity changed")
            return
        stream["observations_file"].write(encoded)
        stream["observations_file"].flush()
        stream["sample_hashes"][identity] = digest

    def action(self, action):
        stream = self._stream(action)
        if type(action["action_index"]) is not int or action["action_index"] != stream["actions"]:
            raise ValueError("Live native actions must retain their original sequence")
        stream["actions_file"].write(self._encoded(action))
        stream["actions_file"].flush()
        stream["actions"] += 1

    def close(self):
        if self.closed:
            return
        try:
            for stream in self.streams.values():
                stream["observations_file"].close()
                stream["actions_file"].close()
        finally:
            self.closed = True
            self._write_index()
