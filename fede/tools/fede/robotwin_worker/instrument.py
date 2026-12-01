"""Native action and privileged-access recorders."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from fede_runtime.stream import NativeActionStream, write_stream


class Recorder:
    def __init__(self, out_dir, joint_names=(), articulation_names=()):
        self.out_dir = Path(out_dir)
        self.stream = NativeActionStream(joint_names, articulation_names)
        self.facts = []
        self.events = []
        self.api_calls = []
        self.privileged_access = []
        self.observations = []
        self.actions = []
        self.control_reapply = []

    def record_tick(self, **kwargs):
        self.control_reapply.append(kwargs.pop("drive_reapply", None))
        self.stream.append(**kwargs)

    def record_fact(self, fact):
        self.facts.append(fact)

    def record_event(self, event):
        self.events.append(event.as_dict() if hasattr(event, "as_dict") else dict(event))

    def record_observation(self, observation):
        self.observations.append(dict(observation))

    def record_action(self, action):
        self.actions.append(dict(action))

    def write(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        arrays = self.stream.to_arrays()
        if self.control_reapply and any(value is not None for value in self.control_reapply):
            arrays["drive_reapply"] = np.asarray(self.control_reapply, dtype=np.uint8)
        write_stream(self.out_dir / "stream.npz", arrays)
        for name, rows in (
            ("facts.jsonl", self.facts),
            ("events.jsonl", self.events),
            ("api_calls.jsonl", self.api_calls),
            ("privileged_access.jsonl", self.privileged_access),
            ("observations.jsonl", self.observations),
            ("action_edges.jsonl", self.actions),
        ):
            target = self.out_dir / name
            # JSONL must contain an actual LF byte.  The old implementation
            # wrote two literal backslashes, making the whole file one JSON
            # value and preventing independent row recovery.
            with target.open("w", encoding="utf-8", newline="\n") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
                    handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        return self.out_dir / "stream.npz"
