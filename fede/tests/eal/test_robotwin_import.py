from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fede.eal.robotwin_import import import_robotwin_stream
from fede.eal.validate import validate_manifest


def test_robotwin_stream_import_preserves_post_step_gap(tmp_path: Path):
    source = tmp_path / "smoke"
    stream = source / "expert_stream"
    stream.mkdir(parents=True)
    rows = 3
    values = np.zeros((rows, 2), dtype=np.float64)
    np.savez_compressed(
        stream / "stream.npz",
        tick=np.arange(1, rows + 1),
        drive_pos=values,
        drive_vel=values,
        qf=values,
        qpos=values,
        qvel=values,
    )
    (source / "start.json").write_text(json.dumps({"start": {"setup_digest": "sha256:setup"}}), encoding="utf-8")
    (source / "expert.json").write_text(json.dumps({"ticks": rows, "state_digest": "sha256:state"}), encoding="utf-8")
    output = tmp_path / "bundle"
    receipt = import_robotwin_stream(source, output)
    assert receipt["status"] == "native_validation_pending"
    assert receipt["gates"]["action_alignment"] == "pending_post_step_observations"
    assert validate_manifest(output)["status"] == "valid"
    observations = next(output.rglob("observations.jsonl")).read_text(encoding="utf-8").splitlines()
    assert len(observations) == rows + 1


def test_robotwin_import_consumes_native_pre_post_sidecars(tmp_path: Path):
    source = tmp_path / "instrumented"
    stream = source / "expert_stream"
    stream.mkdir(parents=True)
    rows = 2
    values = np.zeros((rows, 1), dtype=np.float64)
    np.savez_compressed(
        stream / "stream.npz",
        tick=np.arange(1, rows + 1),
        drive_pos=values,
        drive_vel=values,
        qf=values,
        qpos=values,
        qvel=values,
    )
    (source / "start.json").write_text(json.dumps({"start": {"setup_digest": "sha256:setup"}}), encoding="utf-8")
    (source / "expert.json").write_text(json.dumps({"ticks": rows}), encoding="utf-8")
    (source / "native_receipt.json").write_text(json.dumps({"stage_sha256": "sha256:stage", "task": "task"}), encoding="utf-8")
    observations = []
    for tick in range(rows + 1):
        observations.append({
            "schema": "fede.eal.observation.v1",
            "sample_id": f"obs_{tick}",
            "attempt_id": "native-attempt",
            "branch_epoch": 0,
            "local_tick": tick,
            "physics_tick": tick,
            "sim_time": float(tick),
            "world_fact": {"available": tick > 0, "actors": {}},
            "robot_observable": {"available": True, "qpos": [0.0], "qvel": [0.0]},
            "availability": {"world_fact": tick > 0, "robot_observable": True, "post_step": tick > 0},
        })
    actions = []
    for tick in range(rows):
        actions.append({
            "schema": "fede.eal.action.v1",
            "attempt_id": "native-attempt",
            "branch_epoch": 0,
            "action_index": tick,
            "native_action_index": tick,
            "local_tick": tick,
            "physics_tick": tick,
            "physics_tick_start": tick,
            "physics_tick_end": tick + 1,
            "control_tick": tick,
            "pre_sample_id": f"obs_{tick}",
            "post_sample_id": f"obs_{tick + 1}",
            "hold_ticks": 1,
            "action_hold_ticks": 1,
            "observation_sample_id": f"obs_{tick}",
            "observation_ref": {"ref": f"observations.jsonl#obs_{tick}"},
            "world_fact_ref": {"ref": f"observations.jsonl#obs_{tick + 1}/world_fact"},
            "robot_observable_ref": {"ref": f"observations.jsonl#obs_{tick + 1}/robot_observable"},
            "requested": {"drive_pos": [0.0]},
            "clipped": {"drive_pos": [0.0]},
            "applied": {"drive_pos": [0.0]},
            "source": "native",
            "action_timing": "pre_physics_step",
            "action_status": "applied",
            "event_ids": [],
            "valid": True,
        })
    (stream / "observations.jsonl").write_text("\n".join(json.dumps(row) for row in observations) + "\n", encoding="utf-8")
    (stream / "action_edges.jsonl").write_text("\n".join(json.dumps(row) for row in actions) + "\n", encoding="utf-8")
    output = tmp_path / "bundle"
    receipt = import_robotwin_stream(source, output)
    assert receipt["native_sidecars"]["available"] is True
    assert receipt["gates"]["action_alignment"] == "valid"
    canonical_observations = next(output.rglob("observations.jsonl"))
    assert len(canonical_observations.read_text(encoding="utf-8").splitlines()) == rows + 1
