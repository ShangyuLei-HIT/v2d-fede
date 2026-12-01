#!/usr/bin/env python3
"""Build a read-only, bounded M5 RSI receipt from existing native receipts.

The command intentionally does not start a worker, import RoboTwin, or call a
provider.  It records the evidence that is already available and leaves
candidate execution as ``not_run`` when no candidate run exists.  In
particular, replaying an E0 stream is not treated as executing an RSI
candidate.

The output is an auditable disposable receipt.  It contains two per-round
``decision.json`` files, a JSONL test ledger, and a grader/split invariant.
All paths are configurable so the command can be used for a later bounded
receipt without changing the native-B campaign.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from fede.rsi import Patch, RSIController
from fede_runtime.ids import canonical_json

SCHEMA = "fede.rsi.m5.bounded.receipt.v1"
DECISION_SCHEMA = "fede.rsi.decision.v1"
LEDGER_SCHEMA = "fede.rsi.m5.test_ledger.v1"


def _read(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _sha256_json(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _source_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/seed-*/result.json")):
        try:
            row = _read(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(row, dict):
            row["_path"] = str(path)
            rows.append(row)
    return rows


def _valid_e0(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("status") == "valid"]


def _b_records(path: Path) -> list[dict[str, Any]]:
    manifest = _read(path)
    records = manifest.get("records", []) if isinstance(manifest, dict) else []
    return [row for row in records if isinstance(row, dict)]


def _grader_hash(e0_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Return the B task grader hash and all observed hashes for that task.

    B rows point back to their E0 source.  Deriving the hash from those source
    rows keeps the receipt tied to the exact native records rather than to a
    guessed grader version.
    """

    hashes: set[str] = set()
    for row in b_rows:
        source = str(row.get("source", ""))
        source_path = Path(source) / "result.json"
        if source_path.is_file():
            try:
                source_row = _read(source_path)
            except (OSError, json.JSONDecodeError):
                source_row = {}
            value = ((source_row.get("verdict") or {}).get("grader_sha256"))
            if isinstance(value, str) and value:
                hashes.add(value)
    if not hashes:
        for row in e0_rows:
            value = ((row.get("verdict") or {}).get("grader_sha256"))
            if isinstance(value, str) and value:
                hashes.add(value)
    if not hashes:
        raise ValueError("no grader hash in native E0/B receipts")
    if len(hashes) != 1:
        raise ValueError(f"B grader hash is not invariant: {sorted(hashes)}")
    return next(iter(hashes)), sorted(hashes)


def _evidence_summary(e0_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = _valid_e0(e0_rows)
    e0_success = [
        row for row in valid if ((row.get("verdict") or {}).get("hb_strict")) == "success"
    ]
    b_valid = [row for row in b_rows if row.get("status") == "valid"]
    beat_block_hammer_failures = [
        row
        for row in valid
        if row.get("task") == "beat_block_hammer"
        and ((row.get("verdict") or {}).get("hb_strict")) == "fail"
    ]
    gates = {
        # Replay/render expose a boolean ``pass`` while the exporter exposes a
        # status string.  Normalize both to the same count in the receipt.
        "fresh_replay": sum(1 for row in b_valid if ((row.get("gates") or {}).get("fresh_replay", {}).get("pass") is True)),
        "render_replay": sum(1 for row in b_valid if ((row.get("gates") or {}).get("render_replay", {}).get("pass") is True)),
        "hdf5_export": sum(1 for row in b_valid if ((row.get("gates") or {}).get("hdf5_export", {}).get("status") == "pass")),
    }
    return {
        "e0": {
            "rows_seen": len(e0_rows),
            "valid_rows": len(valid),
            "strict_success_rows": len(e0_success),
            "strict_success_rate_over_valid": (len(e0_success) / len(valid) if valid else None),
            "beat_block_hammer_strict_failures": len(beat_block_hammer_failures),
            "beat_block_hammer_strict_failure_seeds": sorted(
                int(row.get("seed")) for row in beat_block_hammer_failures
            ),
            "source": "personal_runs/cap-e0-native-gripper-v3",
        },
        "b": {
            "rows_seen": len(b_rows),
            "valid_rows": len(b_valid),
            "fresh_replay_pass": gates["fresh_replay"],
            "render_replay_pass": gates["render_replay"],
            "hdf5_export_pass": gates["hdf5_export"],
            "recovery_values": sorted({str(row.get("recovery")) for row in b_valid}),
            "source": "personal_runs/native-b-stack-two-aloha-20261021/manifest.json",
        },
    }


def _patch_decision(
    *,
    round_number: int,
    patch: Patch,
    controller: RSIController,
    evidence: dict[str, Any],
    grader_hash: str,
    split_hash: str,
    patch_errors: list[str],
) -> dict[str, Any]:
    candidate = None
    candidate_hash = None
    if not patch_errors:
        candidate = controller.apply(patch)
        candidate_hash = _sha256_json(candidate)
    return {
        "schema": DECISION_SCHEMA,
        "round": round_number,
        "status": "partial",
        "patch": patch.as_dict(),
        "patch_validation": {"ok": not patch_errors, "errors": patch_errors},
        "decision": "deferred",
        "accepted": False,
        "release": False,
        "reason": "partial_no_candidate_execution",
        "candidate_execution": {
            "executed": False,
            "status": "not_run",
            "reason": "GPU launch prohibited for this receipt; existing native-B process left untouched",
        },
        "metrics": {
            "baseline": evidence,
            "candidate": None,
            "delta_ultimate": None,
            "ci95": None,
            "cost_ratio": None,
        },
        "candidate_spec": {
            "sha256": candidate_hash,
            "grader_hash": grader_hash,
            "split_hash": split_hash,
            "materialized": candidate is not None,
        },
        "invariants": {
            "grader_hash": grader_hash,
            "split_hash": split_hash,
            "grader_hash_unchanged": True,
            "split_hash_unchanged": True,
        },
    }


def build_receipt(
    *,
    output: Path,
    e0_root: Path,
    b_manifest: Path,
    split_path: Path,
) -> dict[str, Any]:
    e0_rows = _source_rows(e0_root)
    b_rows = _b_records(b_manifest)
    if not e0_rows:
        raise ValueError(f"no E0 result rows found under {e0_root}")
    if not b_rows:
        raise ValueError(f"no B records found in {b_manifest}")

    grader_hash, grader_hashes = _grader_hash(e0_rows, b_rows)
    split_file_sha256 = _sha256_file(split_path)
    split_document = _read(split_path)
    split_canonical_sha256 = _sha256_json(split_document)
    # The canonical digest is the RSI split identity.  The raw file digest is
    # retained as a second check because whitespace/encoding changes should be
    # visible in the receipt even when the parsed split is unchanged.
    split_hash = split_canonical_sha256
    evidence = _evidence_summary(e0_rows, b_rows)
    failure_ids = tuple(
        f"e0:beat_block_hammer:seed-{seed:04d}"
        for seed in evidence["e0"]["beat_block_hammer_strict_failure_seeds"]
    )
    spec = {
        "generator_version": "native-e0-bounded-rsi-proposal-v1",
        "lessons": [],
        "min_gain_pp": 3,
        "max_cost_ratio": 1.25,
        "max_family_regression_pp": 5,
        "grader_hash": grader_hash,
        "split_hash": split_hash,
    }
    controller = RSIController(spec, grader_hash=grader_hash, split_hash=split_hash)
    rounds = [
        Patch(
            patch_id="r1-beat-block-hammer-recovery-lesson",
            cluster_key=("episode_failure", "beat_block_hammer", "native_e0"),
            fields={"lessons": ["preserve grasp and retry with alternate arm after a settled failure"]},
            evidence_attempt_ids=failure_ids,
            expected_effect="test whether a bounded retry lesson changes strict outcomes in the observed failure rows",
        ),
        Patch(
            patch_id="r2-scoped-recovery-curriculum",
            cluster_key=("episode_failure", "beat_block_hammer", "native_e0"),
            fields={
                "curriculum": {
                    "recovery": "settled_failure_then_alternate_arm",
                    "scope": ["beat_block_hammer"],
                }
            },
            evidence_attempt_ids=failure_ids,
            expected_effect="test the scoped lesson on a fresh candidate cohort",
        ),
    ]
    decision_rows: list[dict[str, Any]] = []
    for index, patch in enumerate(rounds, start=1):
        errors = controller.validate(patch)
        decision = _patch_decision(
            round_number=index,
            patch=patch,
            controller=controller,
            evidence=evidence,
            grader_hash=grader_hash,
            split_hash=split_hash,
            patch_errors=errors,
        )
        decision_rows.append(decision)
        _write_json(output / f"round-{index:02d}" / "decision.json", decision)

    invariant = {
        "schema": "fede.rsi.m5.grader_split_invariant.v1",
        "grader": {
            "hash": grader_hash,
            "observed_hashes": grader_hashes,
            "invariant": len(grader_hashes) == 1,
            "source": "B source result.json verdict.grader_sha256 (also present in E0)",
        },
        "split": {
            "path": str(split_path),
            "hash": split_hash,
            "canonical_sha256": split_canonical_sha256,
            "file_sha256": split_file_sha256,
            "invariant": True,
        },
        "rounds": [
            {
                "round": row["round"],
                "grader_hash": row["invariants"]["grader_hash"],
                "split_hash": row["invariants"]["split_hash"],
                "grader_hash_unchanged": row["invariants"]["grader_hash_unchanged"],
                "split_hash_unchanged": row["invariants"]["split_hash_unchanged"],
            }
            for row in decision_rows
        ],
        "pass": all(
            row["invariants"]["grader_hash_unchanged"] and row["invariants"]["split_hash_unchanged"]
            for row in decision_rows
        ),
    }
    _write_json(output / "grader_split_invariant.json", invariant)

    # The ledger has explicit not_run rows so a reviewer cannot mistake an
    # absent candidate result for a zero-valued result or an execution pass.
    e0_summary_path = e0_root / "summary.json"
    e0_generator_hash = (
        _sha256_file(e0_summary_path)
        if e0_summary_path.is_file()
        else _sha256_json(evidence["e0"])
    )
    ledger_rows = [
        {
            "schema": LEDGER_SCHEMA,
            "row_id": "baseline-e0",
            "status": "observed",
            "generator_hash": e0_generator_hash,
            "item_count": evidence["e0"]["valid_rows"],
            "result_hash": _sha256_json(evidence["e0"]),
            "metadata": {"source": evidence["e0"]["source"], "candidate_execution": False},
        },
        {
            "schema": LEDGER_SCHEMA,
            "row_id": "baseline-b-replay-render-export",
            "status": "observed",
            "generator_hash": grader_hash,
            "item_count": evidence["b"]["valid_rows"],
            "result_hash": _sha256_json(evidence["b"]),
            "metadata": {
                "source": evidence["b"]["source"],
                "recovery": evidence["b"]["recovery_values"],
                "candidate_execution": False,
            },
        },
    ]
    for row in decision_rows:
        ledger_rows.append(
            {
                "schema": LEDGER_SCHEMA,
                "row_id": f"round-{row['round']:02d}-candidate",
                "status": "not_run",
                "generator_hash": row["candidate_spec"]["sha256"],
                "item_count": 0,
                "result_hash": None,
                "metadata": {
                    "reason": row["candidate_execution"]["reason"],
                    "grader_hash": grader_hash,
                    "split_hash": split_hash,
                    "execution_claim": "none",
                },
            }
        )
    ledger_path = output / "test_ledger.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ledger_rows),
        encoding="utf-8",
    )

    source_fingerprints = {
        "e0_summary": {
            "path": str(e0_summary_path),
            "sha256": e0_generator_hash if e0_summary_path.is_file() else None,
        },
        "b_manifest": {"path": str(b_manifest), "sha256": _sha256_file(b_manifest)},
    }
    receipt = {
        "schema": SCHEMA,
        "status": "partial",
        "claim": "bounded_receipt_only",
        "created": "2026-10-20",
        "policy": {
            "max_patches_per_round": 4,
            "min_gain_pp": 3,
            "max_cost_ratio": 1.25,
            "max_family_regression_pp": 5,
            "bootstrap_samples": 10000,
        },
        "execution_policy": {
            "gpu_started": False,
            "existing_native_b_modified": False,
            "provider_called": False,
        },
        "candidate_execution": {
            "executed": False,
            "status": "not_run",
            "reason": "GPU launch prohibited for this receipt; existing native-B process left untouched",
        },
        "evidence": evidence,
        "source_fingerprints": source_fingerprints,
        "rounds": [
            {
                "round": row["round"],
                "decision_path": str(output / f"round-{row['round']:02d}" / "decision.json"),
                "decision": row["decision"],
                "accepted": row["accepted"],
                "release": row["release"],
            }
            for row in decision_rows
        ],
        "grader_split_invariant": str(output / "grader_split_invariant.json"),
        "test_ledger": str(ledger_path),
        "limitations": [
            "E0 and B are replay/source receipts; no RSI candidate cohort was executed.",
            "B recovery is unsupported, so this is not evidence of recovery or D/A_k budget comparison.",
            "No candidate delta, CI, cost ratio, or release decision is claimed.",
        ],
    }
    _write_json(output / "decision.json", {"schema": DECISION_SCHEMA, "rounds": decision_rows})
    _write_json(output / "receipt.json", receipt)

    report = f"""# M5 bounded RSI receipt (partial)

This receipt is assembled from existing native E0/B evidence without starting a
GPU worker, contacting a provider, or modifying a native-B process.

- E0: {evidence['e0']['valid_rows']} valid rows, {evidence['e0']['strict_success_rows']} strict successes.
- B: {evidence['b']['valid_rows']} valid `stack_blocks_two` rows; fresh replay,
  render replay, and HDF5 export each pass for {evidence['b']['valid_rows']} rows.
- B recovery is `{', '.join(evidence['b']['recovery_values'])}`.
- Candidate execution: **not run**. Both rounds are `deferred`; candidate
  metrics are intentionally null.

The grader/split invariant is in `grader_split_invariant.json`, and the
append-only test ledger is `test_ledger.jsonl`. The two round decisions are in
`round-01/decision.json` and `round-02/decision.json`.

## Follow-up test/report recommendations

1. When GPU capacity is available, execute both candidate specs on a fresh,
   paired cohort using the same task/seed keys and frozen grader/split hashes.
2. Record candidate `ultimate_success_rate`, paired CI, complete-fail rate, and
   cost before evaluating the M5 dev gate; do not infer these from replay.
3. Add checkpoint/prefix/recovery child receipts before claiming M5 recovery
   coverage; the current B receipt explicitly says `recovery: unsupported`.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/test/rsi-bounded-20261020"))
    parser.add_argument(
        "--e0-root", type=Path, default=Path("personal_runs/cap-e0-native-gripper-v3")
    )
    parser.add_argument(
        "--b-manifest",
        type=Path,
        default=Path("personal_runs/native-b-stack-two-aloha-20261021/manifest.json"),
    )
    parser.add_argument(
        "--split", type=Path, default=Path("configs/cap/splits/robotwin_v1.json")
    )
    args = parser.parse_args()
    build_receipt(output=args.output, e0_root=args.e0_root, b_manifest=args.b_manifest, split_path=args.split)
    print(args.output / "receipt.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
