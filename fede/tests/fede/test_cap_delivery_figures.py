"""Published figures must reject altered seals and incomplete paired matrices."""
import csv
import json

import pytest

from fede.rsi.round_archive import RoundArchive, digest, snapshot_agent
from tools.fede.plot_cap_delivery import verified_cost_cases, verified_rounds


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_plot_inputs_reject_a_changed_sealed_success_rate(tmp_path):
    workspace = tmp_path / "source"
    workspace.mkdir()
    (workspace / "agent.py").write_text("pass\n")
    root = tmp_path / "archive"
    agent = snapshot_agent(root, workspace, ["agent.py"], {})
    archive = RoundArchive(root)
    manifest = archive.initialize("round-0000", agent["agent_revision"], [{"case_id": "one", "task": "fixture", "seed": 1}],
                                  {"slot_aggregation": "single_root_final_outcome"}, synthetic=True)
    archive.record("round-0000", {"case_id": "one", "case_hash": digest(manifest["cases"][0]),
        "attempt_id": "attempt", "physical_episode_id": "root", "execution_role": "round_evaluation",
        "agent_bundle_hash": manifest["agent_bundle_hash"], "protocol_hash": manifest["protocol_hash"],
        "case_matrix_hash": manifest["case_matrix_hash"], "native_action_count": 10,
        "native_terminal_confirmed": True, "task_success": False})
    archive.seal("round-0000")
    assert verified_rounds(root)[0][1]["F0"] == 1
    path = archive.directory("round-0000") / "metrics.json"
    value = json.loads(path.read_text())
    value["final_success_rate"] = 1.
    write(path, value)
    with pytest.raises(ValueError, match="artifact changed"):
        verified_rounds(root)


def cost_fixture(root):
    directory = root / "development/handover_program"
    cases = [{"case_id": f"handover-seed{seed}", "execution_seed": seed, "case_hash": digest(seed)} for seed in (101, 102)]
    config = {"cases": cases, "task": "fixture"}
    protocol = digest(config)
    write(directory / "session/protocol.json", {"config": config, "protocol_hash": protocol})
    bundles = {}
    for side in ("parent", "candidate"):
        value = {"revision_id": side, "program_bytes_sha256": digest(side)}
        bundles[side] = {**value, "bundle_hash": digest(value)}
        write(directory / "session/programs" / side / "bundle.json", bundles[side])
    policy = {"minimum_paired_cases": 2, "planned_case_ids": [case["case_id"] for case in cases],
              "parent_revision_id": "parent", "parent_bundle_hash": bundles["parent"]["bundle_hash"], "budget_hash": digest("budget")}
    write(directory / "cost_repair_0001/policy.json", policy)
    write(directory / "cost_repair_0001/candidate_registration.json", {"acceptance_policy_hash": digest(policy), "candidate": bundles["candidate"]})
    rows = []
    for case in cases:
        row = {"case_id": case["case_id"]}
        for side, actions in (("parent", 10), ("candidate", 8)):
            path = directory / "session/validation" / side / case["case_id"] / "repeat-000/native/result.json"
            write(path, {"seed": case["execution_seed"], "case_hash": case["case_hash"], "task": "fixture",
                "program_bundle_hash": bundles[side]["bundle_hash"], "program_hash": bundles[side]["program_bytes_sha256"],
                "protocol_hash": protocol, "budget_hash": policy["budget_hash"], "execution_role": "program_validation",
                "execution_complete": True, "native_success": True, "physical_episode_id": side + case["case_id"],
                "steps_executed": actions, "initial_state_hash": digest(case),
                "checkpoint_binding": dict.fromkeys(("scene_hash", "model_hash", "runtime_hash", "controller_hash", "harness_hash"), digest("pin"))})
            write(path.parent.parent / "receipt.json", {"native_receipt_path": str(path),
                "native_receipt_sha256": digest(path.read_bytes()), "bundle_hash": bundles[side]["bundle_hash"],
                "case_hash": case["case_hash"], "physical_episode_id": side + case["case_id"]})
            row.update({side + "_receipt": str(path), side + "_revision": side, side + "_native_actions": actions})
        rows.append(row)
    csv_path = directory / "cost_repair_0001/paired_cost_cases.csv"
    write_csv(csv_path, rows)
    return csv_path, rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("corruption", ["missing_case", "duplicate_case", "wrong_seed", "wrong_bundle", "duplicate_root", "raw_and_csv_modified"])
def test_paired_cost_plot_requires_all_unique_bound_native_pairs(tmp_path, corruption):
    path, rows = cost_fixture(tmp_path)
    assert len(verified_cost_cases(tmp_path)) == 2
    if corruption == "missing_case":
        write_csv(path, rows[:1])
    elif corruption == "duplicate_case":
        write_csv(path, [rows[0], rows[0]])
    else:
        native = rows[0]["candidate_receipt"]
        from pathlib import Path
        value = json.loads(Path(native).read_text())
        if corruption == "wrong_seed":
            value["seed"] = 999
        elif corruption == "wrong_bundle":
            value["program_bundle_hash"] = digest("unrelated")
        elif corruption == "duplicate_root":
            value["physical_episode_id"] = "parent" + rows[0]["case_id"]
        else:
            value["steps_executed"] = 1
            rows[0]["candidate_native_actions"] = 1
            write_csv(path, rows)
        write(Path(native), value)
    with pytest.raises(ValueError, match="matrix|identity|distinct|hash"):
        verified_cost_cases(tmp_path)
