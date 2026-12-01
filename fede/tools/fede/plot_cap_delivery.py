#!/usr/bin/env python3
"""Render descriptive CaP figures from sealed rounds and paired native receipts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fede.rsi.round_archive import RoundArchive, digest


def load(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def verified_rounds(root, read=load):
    archive, rounds = RoundArchive(root), []
    for directory in sorted((root / "rounds").glob("round-*")):
        if not (directory / "round_seal.json").is_file():
            continue
        archive.verify_seal(directory.name)
        read(directory / "round_seal.json")
        rounds.append((read(directory / "round_manifest.json"), read(directory / "metrics.json")))
    return rounds


def verified_cost_cases(root, read=load):
    """A plotted pair must bind the full registered matrix and both native roots."""
    directory = root / "development/handover_program"
    cost = directory / "cost_repair_0001"
    policy = read(cost / "policy.json")
    registration = read(cost / "candidate_registration.json")
    document = read(directory / "session/protocol.json")
    config = document["config"]
    if document["protocol_hash"] != digest(config) or registration["acceptance_policy_hash"] != digest(policy):
        raise ValueError("paired cost protocol or preregistered policy hash changed")
    by_id = {case["case_id"]: case for case in config["cases"]}
    with (cost / "paired_cost_cases.csv").open() as stream:
        cases = list(csv.DictReader(stream))
    if (len(by_id) != len(config["cases"]) or len(cases) != len(by_id)
            or len(cases) < policy["minimum_paired_cases"]
            or len({case["case_id"] for case in cases}) != len(cases)
            or set(by_id) != set(policy["planned_case_ids"])
            or {case["case_id"] for case in cases} != set(by_id)):
        raise ValueError("paired cost CSV is not the complete unique preregistered matrix")
    revisions = {"parent": policy["parent_revision_id"], "candidate": registration["candidate"]["revision_id"]}
    bundles = {}
    for side, revision in revisions.items():
        bundle = read(directory / "session/programs" / revision / "bundle.json")
        if bundle["bundle_hash"] != digest({key: value for key, value in bundle.items() if key != "bundle_hash"}):
            raise ValueError("paired cost bundle hash changed")
        bundles[side] = bundle
    if bundles["parent"]["bundle_hash"] != policy["parent_bundle_hash"] or bundles["candidate"] != registration["candidate"]:
        raise ValueError("paired cost bundle differs from preregistration")
    roots = set()
    for case in cases:
        spec, raw_pair = by_id[case["case_id"]], {}
        for side, revision in revisions.items():
            path = Path(case[side + "_receipt"]).resolve()
            expected_path = directory / "session/validation" / revision / case["case_id"] / "repeat-000/native/result.json"
            if path != expected_path.resolve() or case[side + "_revision"] != revision:
                raise ValueError("paired receipt is outside its registered case/revision")
            raw, bundle = read(path), bundles[side]
            wrapper = read(path.parent.parent / "receipt.json")
            if (Path(wrapper.get("native_receipt_path", "")).resolve() != path
                    or wrapper.get("native_receipt_sha256") != checksum(path)):
                raise ValueError("paired native receipt hash differs from the immutable program receipt")
            expected = {"seed": spec["execution_seed"], "case_hash": spec["case_hash"], "task": config["task"],
                        "program_bundle_hash": bundle["bundle_hash"], "program_hash": bundle["program_bytes_sha256"],
                        "protocol_hash": document["protocol_hash"], "budget_hash": policy["budget_hash"],
                        "execution_role": "program_validation", "execution_complete": True, "native_success": True}
            if any(raw.get(name) != value for name, value in expected.items()):
                raise ValueError("paired cost native execution identity or verdict differs")
            if any(wrapper.get(name) != value for name, value in {
                    "bundle_hash": bundle["bundle_hash"], "case_hash": spec["case_hash"],
                    "physical_episode_id": raw.get("physical_episode_id")}.items()):
                raise ValueError("paired immutable program receipt identity differs")
            physical_id = raw.get("physical_episode_id")
            if not physical_id or physical_id in roots:
                raise ValueError("paired cost roots must be distinct")
            roots.add(physical_id)
            if raw.get("steps_executed") != int(case[side + "_native_actions"]):
                raise ValueError("paired cost CSV differs from raw native action count")
            raw_pair[side] = raw
        if (not raw_pair["parent"].get("initial_state_hash") or
                raw_pair["parent"]["initial_state_hash"] != raw_pair["candidate"].get("initial_state_hash")):
            raise ValueError("paired initial states differ")
        for name in ("scene_hash", "model_hash", "runtime_hash", "controller_hash", "harness_hash"):
            value = raw_pair["parent"].get("checkpoint_binding", {}).get(name)
            if not value or value != raw_pair["candidate"].get("checkpoint_binding", {}).get(name):
                raise ValueError("paired physical or worker identity differs")
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.archive.resolve()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = root / "reports/figures"
    out.mkdir(parents=True, exist_ok=True)
    inputs, outputs = {}, []

    def read(path):
        inputs[str(path)] = checksum(path)
        return load(path)

    def save(fig, name):
        for suffix in ("svg", "pdf", "png"):
            path = out / f"{name}.{suffix}"
            fig.savefig(path)
            outputs.append(path)
        plt.close(fig)

    rounds = verified_rounds(root, read)
    if not rounds:
        raise ValueError("no sealed rounds")
    # Different protocols, panels, and synthetic fixtures never share a line.
    groups = {}
    for manifest, metrics in rounds:
        key = (manifest["protocol_hash"], manifest["case_matrix_hash"], metrics["synthetic"])
        groups.setdefault(key, []).append((manifest, metrics))
    point_rows = []
    for group_index, (key, members) in enumerate(groups.items()):
        cumulative = {"provider_calls": 0, "native_action_count": 0, "wall_seconds": 0.}
        coordinates = {name: [] for name in cumulative}
        for manifest, metrics in members:
            row = {"group": group_index, "round_id": metrics["round_id"],
                   "protocol_hash": key[0], "case_matrix_hash": key[1], "synthetic": key[2],
                   "metrics_path": str(root / "rounds" / metrics["round_id"] / "metrics.json")}
            for name, previous in cumulative.items():
                value = metrics[name]
                total = None if previous is None or value is None else previous + value
                cumulative[name] = total
                coordinates[name].append(np.nan if total is None else total)
                row["cumulative_" + name] = total
            for name in ("N_planned", "N_closed", "S0", "Sr", "F0", "Fr", "final_success_rate",
                         "final_failure_rate", "success_per_planned", "unresolved_per_planned", "closure_coverage"):
                row[name] = metrics[name]
            point_rows.append(row)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        for axis, (name, label) in zip(axes, (("provider_calls", "Cumulative model requests"),
                                             ("native_action_count", "Cumulative environment actions"),
                                             ("wall_seconds", "Cumulative slot wall (s)"))):
            for metric, legend in (("success_per_planned", "Success / planned"),
                                   ("final_failure_rate", "Physical failure / closed"),
                                   ("unresolved_per_planned", "Unresolved / planned")):
                axis.plot(coordinates[name], [m[metric] if m[metric] is not None else np.nan
                                             for _, m in members], marker="o", label=legend)
            for x, (_, metrics) in zip(coordinates[name], members):
                if not np.isfinite(x):
                    continue
                axis.annotate("H" + str(int(metrics["round_id"].removeprefix("round-"))),
                              (x, metrics["success_per_planned"]), xytext=(0, 7),
                              textcoords="offset points", ha="center", fontsize=8)
            axis.set(xlabel=label, ylim=(-.05, 1.15))
        axes[0].legend(fontsize=8)
        fig.suptitle("SYNTHETIC fixture" if key[2] else
                     "Seen-panel Agent rounds | descriptive, one seed per round | all candidates")
        save(fig, f"agent_cost_axes_{group_index:02d}")

        bucket_names = ("first_success", "episode_recovery_success", "complete_fail", "correction_still_fail",
                        "zero_action_error", "infrastructure_error", "truncated", "invalid_physics",
                        "protocol_violation", "unknown", "not_executed")
        values = np.array([[m["counts"].get(name, 0) for name in bucket_names] for _, m in members])
        fig, axis = plt.subplots(figsize=(11, 3), constrained_layout=True)
        axis.imshow(values, cmap="Blues", vmin=0, vmax=max(1, values.max()), aspect="auto")
        for i in range(len(members)):
            for j in range(len(bucket_names)):
                axis.text(j, i, str(values[i, j]), ha="center", va="center")
        axis.set_xticks(range(len(bucket_names)), [s.replace("_", " ") for s in bucket_names], rotation=25, ha="right")
        axis.set_yticks(range(len(members)), [m["round_id"] for _, m in members])
        axis.set_title("Raw mutually exclusive slot counts | unknown is separate from physical failure")
        save(fig, f"agent_outcome_heatmap_{group_index:02d}")
    point_path = root / "reports/growth_cost_points.csv"
    with point_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(point_rows[0]))
        writer.writeheader()
        writer.writerows(point_rows)
    outputs.append(point_path)

    paired_path = root / "development/handover_program/cost_repair_0001/paired_cost_cases.csv"
    if paired_path.is_file():
        inputs[str(paired_path)] = checksum(paired_path)
        cases = verified_cost_cases(root, read)
        parent = [int(c["parent_native_actions"]) for c in cases]
        candidate = [int(c["candidate_native_actions"]) for c in cases]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        x = [int(case["case_id"].rsplit("seed", 1)[1]) for case in cases]
        axes[0].plot(x, parent, "o-", label="Parent")
        axes[0].plot(x, candidate, "o-", label="Localized cost repair")
        axes[0].set(xlabel="Frozen case (seed 101–125)", ylabel="Native environment actions")
        axes[0].legend()
        axes[1].scatter(parent, candidate)
        limits = [min(candidate) * .95, max(parent) * 1.05]
        axes[1].plot(limits, limits, "--", color="gray", label="Equal action count")
        axes[1].set(xlabel="Parent actions", ylabel="Repair actions", xlim=limits, ylim=limits)
        reduction = 1 - sum(candidate) / sum(parent)
        n = len(cases)
        fig.suptitle(f"TaskProgram: {n}/{n} → {n}/{n} success; actions −{100*reduction:.3f}% | single paired campaign")
        save(fig, "task_program_paired_cost")
    manifest = {"schema": "fede.cap.delivery_figures.v1", "source_inputs": inputs,
                "outputs": {str(path): checksum(path) for path in outputs},
                "uncertainty": "Descriptive single campaign; no independent campaign replicates or inferred confidence intervals",
                "cost_axes": "Cumulative evaluation slot costs only; reference, development, qualification and production separate",
                "native_clock": "ASPIRE environment actions, not MuJoCo substeps",
                "code_sha256": checksum(Path(__file__))}
    (out / "delivery_figures_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"figures_and_data": len(outputs), "rounds": len(rounds), "groups": len(groups)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
