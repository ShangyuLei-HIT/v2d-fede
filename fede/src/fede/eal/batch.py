"""Deterministic batch planning and resumable run receipts for EaL.

The batch planner is deliberately simulator agnostic.  It computes stable
episode identities from the declared matrix and leaves execution to an
adapter.  This keeps a resumed run from depending on worker start order.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fede_runtime.ids import canonical_bytes, sha256_bytes


def _digest(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


@dataclass(frozen=True)
class MatrixItem:
    task: str
    scene: str
    scene_seed: int
    embodiment: str
    initial_state: str
    repetition: int = 0
    split: str = "dev"


def derive_seed(
    namespace: str,
    *,
    task: str,
    scene: str,
    split: str,
    embodiment: str,
    initial_state: str,
    repetition: int,
    stream_name: str = "simulator",
    seed_policy_version: str = "seed_policy_v1",
    scene_seed: int | None = None,
    candidate_index: int = 0,
) -> int:
    """Derive a uint64 seed, retaining historical v1 bytes by default.

    Procedural scenes explicitly opt into v2, whose identity includes the root
    scene seed and candidate index. Existing CaP and other v1 callers preserve
    their original seed values and do not silently change campaigns.
    """

    if seed_policy_version == "seed_policy_v1":
        material = canonical_bytes(
            [namespace, task, scene, split, embodiment, initial_state, int(repetition), stream_name]
        )
    elif seed_policy_version == "seed_policy_v2":
        from fede.eal.scenes.random import validate_seed

        validate_seed(scene_seed)
        for name, value in (("repetition", repetition), ("candidate_index", candidate_index)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        material = canonical_bytes({
            "seed_policy_version": seed_policy_version, "namespace": namespace,
            "task": task, "scene": scene, "split": split, "embodiment": embodiment,
            "initial_state": initial_state, "repetition": repetition,
            "scene_seed": scene_seed, "candidate_index": candidate_index,
            "stream_name": stream_name,
        })
    else:
        raise ValueError(f"unsupported seed policy: {seed_policy_version}")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def episode_key(
    *,
    task: str,
    scene: str,
    stage_sha256: str,
    split: str,
    seed: int,
    embodiment: str,
    initial_state_hash: str,
    config_sha256: str,
) -> str:
    return _digest(
        {
            "task": task,
            "scene": scene,
            "stage_sha256": stage_sha256,
            "split": split,
            "seed": int(seed),
            "embodiment": embodiment,
            "initial_state_hash": initial_state_hash,
            "config_sha256": config_sha256,
        }
    )


def plan_matrix(
    *,
    namespace: str,
    config_sha256: str,
    tasks: Iterable[str],
    scenes: Iterable[str],
    scene_seeds: Iterable[int],
    embodiments: Iterable[str],
    initial_states: Iterable[str] = ("authored",),
    repetitions: int = 1,
    split: str = "dev",
    stage_sha256: dict[str, str] | None = None,
    seed_policy_version: str = "seed_policy_v1",
) -> list[dict[str, Any]]:
    """Return a deterministic, sorted list of episode plans."""

    stage_sha256 = dict(stage_sha256 or {})
    if seed_policy_version not in {"seed_policy_v1", "seed_policy_v2"}:
        raise ValueError(f"unsupported seed policy: {seed_policy_version}")
    # Iterables may be generators; freeze once so nested loops do not consume
    # dimensions differently depending on task or worker order.
    tasks, scenes, scene_seeds = tuple(tasks), tuple(scenes), tuple(scene_seeds)
    embodiments, initial_states = tuple(embodiments), tuple(initial_states)
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for scene in scenes:
            for seed_index in scene_seeds:
                for embodiment in embodiments:
                    for initial_state in initial_states:
                        for repetition in range(int(repetitions)):
                            derived = derive_seed(
                                namespace,
                                task=task,
                                scene=scene,
                                split=split,
                                embodiment=embodiment,
                                initial_state=initial_state,
                                repetition=repetition,
                                seed_policy_version=seed_policy_version,
                                scene_seed=seed_index,
                            )
                            init_hash = _digest(
                                {"initial_state": initial_state, "scene_seed": int(seed_index)}
                            )
                            key = episode_key(
                                task=task,
                                scene=scene,
                                stage_sha256=stage_sha256.get(scene, "unavailable"),
                                split=split,
                                seed=derived,
                                embodiment=embodiment,
                                initial_state_hash=init_hash,
                                config_sha256=config_sha256,
                            )
                            rows.append(
                                {
                                    "episode_key": key,
                                    "task": task,
                                    "scene": scene,
                                    "scene_seed": int(seed_index),
                                    "derived_seed": derived,
                                    "split": split,
                                    "embodiment": embodiment,
                                    "initial_state": initial_state,
                                    "initial_state_hash": init_hash,
                                    "repetition": int(repetition),
                                    "stage_sha256": stage_sha256.get(scene),
                                    "status": "planned",
                                }
                            )
                            if seed_policy_version == "seed_policy_v2":
                                rows[-1]["seed_policy_version"] = seed_policy_version
    return sorted(rows, key=lambda row: row["episode_key"])


def environment_receipt(*, config_sha256: str, command: list[str] | None = None) -> dict[str, Any]:
    """Capture the interpreter and lock identity required in every gate receipt."""

    lock_candidates = [Path("configs/logistics_requirements.lock"), Path("pyproject.toml")]
    lock_hashes: dict[str, str] = {}
    for path in lock_candidates:
        if path.exists():
            lock_hashes[str(path)] = _file_sha256(path)
    return {
        "sys_executable": sys.executable,
        "python_version": platform.python_version(),
        "environment_lock": lock_hashes,
        "config_sha256": config_sha256,
        "command": list(command or []),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


class ResumeLedger:
    """Append-only episode completion ledger.

    A finalized episode can only occur once.  Replaying a resume operation is
    therefore an idempotent read of the existing row, never an overwrite.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.rows: dict[str, dict[str, Any]] = {}
        self._reload()

    def _reload(self) -> None:
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = str(row["episode_key"])
                if row.get("status") == "finalized":
                    self.rows[key] = row

    @contextmanager
    def _locked(self):
        """Serialize cross-process resume writers without replacing evidence."""

        self.lock_path.touch(exist_ok=True)
        handle = self.lock_path.open("r+")
        try:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            except (ImportError, OSError):
                # Windows/remote filesystems may not expose flock.  The
                # append-only row still has compare-before-write semantics;
                # callers receive a mutation error if a race is observable.
                pass
            self._reload()
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass
            handle.close()

    def complete(self, episode_key_value: str, result: dict[str, Any]) -> bool:
        key = str(episode_key_value)
        with self._locked():
            if key in self.rows:
                existing = {name: value for name, value in self.rows[key].items() if name not in {"episode_key", "status"}}
                candidate = {name: value for name, value in dict(result).items() if name not in {"episode_key", "status"}}
                if existing != candidate:
                    raise ValueError(f"finalized episode mutation: {key}")
                return False
            row = dict(result)
            row.update({"episode_key": key, "status": "finalized"})
            payload = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(payload + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.rows[key] = row
            return True

    def pending(self, plans: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        return [plan for plan in plans if plan["episode_key"] not in self.rows]

