"""CPU comparator fixtures are contract tests, never native execution evidence."""
import copy
from types import SimpleNamespace

import pytest

from fede.eal.adapters.base import NativeAction, ObservationSample, action_digest, canonical_hash
from fede.eal.tote_replay import (
    build_native_tote_replay_report,
    native_episode_context,
    prepare_native_replay,
)

PROFILE = {"usd_sha256": "0" * 64, "joints": {"arm": {"control": "position", "limits": [-1., 2.]}}}


def execution(attempt="source"):
    context = native_episode_context(SimpleNamespace(stage_hash="0" * 64,
        manifest={"physics_hz": 120}, profile=PROFILE, spec={}, settle_steps=480,
        render=False, simulator_version="cpu_contract_fixture"))
    world = {"physics_valid": True, "robot_fallen": False,
        "robot_base_position": [0., 0., 0.], "robot_base_quaternion_xyzw": [0., 0., 0., 1.],
        "joint_names": ["arm"], "joint_positions": [0.], "joint_velocities": [0.],
        "controller_state": {"position_targets": {"arm": 0.}, "velocity_targets": {}},
        "contact_pairs": [], "tote_exchange": {"bins": {}, "products": {}, "terminal_receipts": []}}
    body = {"position": [0., 0., 1.], "quaternion_xyzw": [0., 0., 0., 1.],
            "linear_velocity": [0., 0., 0.], "angular_velocity": [0., 0., 0.]}
    world["tote_exchange"]["bins"]["tote"] = {**copy.deepcopy(body), "held_by": [], "support_id": "rack"}
    world["tote_exchange"]["products"]["parcel"] = {**copy.deepcopy(body), "damaged": False, "recoverable": True}
    actor = {"joint_names": ["arm"], "joint_positions": [0.], "joint_velocities": [0.], "terminal_results": []}
    observations = [ObservationSample(f"{attempt}_s{i}", attempt, 0, i * 6, 480 + i * 6,
        4. + i * .05, copy.deepcopy(world), copy.deepcopy(actor), {"world_fact": True}).to_dict() for i in range(3)]
    requested = {"hold_ticks": 6}
    applied = {**requested, "joint_positions": {}, "joint_velocities": {}}
    actions = [NativeAction(i, attempt, 0, i * 6, 480 + i * 6,
        observations[i]["sample_id"], observations[i+1]["sample_id"], requested, applied, applied, hold_ticks=6).to_dict()
        for i in range(2)]
    return {"attempt_id": attempt, "status": "valid", "outcome": "complete_fail", "task_success": False,
        "observations": observations, "actions": actions, "events": [], "action_digest": action_digest(actions),
        "state_digest": canonical_hash(observations[-1]["world_fact"]),
        "final_state": copy.deepcopy(observations[-1]["world_fact"]),
        "judgement": {"attempt_id": attempt, "task_success": False, "conditions": {}, "events": []},
        "native_execution": {"executed": True, "state_source": "PhysX tensors",
            "control_source": "articulation_drive_targets"},
        "capability": {"backend": "isaac_tote_exchange"}, "native_episode_context": context}


def pair():
    source, replay = execution(), execution("replay")
    replay["native_replay_receipt"] = {
        "schema": "fede.eal.native_tote_restore.v1", "cold_stage_reload": True,
        "restore_mode": "cold_stage_prefix_replay", "snapshot_state_assignment": False,
        "source_sha256": canonical_hash(source), "source_action_digest": source["action_digest"],
        "initialization_context": source["native_episode_context"], "prefix_native_actions": 1,
        "suffix_native_actions": 1, "checkpoint_local_tick": 6,
        "checkpoint_world_sha256": canonical_hash(replay["observations"][1]["world_fact"]),
    }
    return source, replay


def rebind_replay(replay):
    replay["final_state"] = copy.deepcopy(replay["observations"][-1]["world_fact"])
    replay["state_digest"] = canonical_hash(replay["final_state"])
    replay["native_replay_receipt"]["checkpoint_world_sha256"] = canonical_hash(replay["observations"][1]["world_fact"])


def test_native_t1_pair_can_reproduce_an_unsuccessful_task_without_claiming_task_success():
    source, replay = pair()
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "pass"
    assert report["determinism_tier"] == "T1_state_tolerance"
    assert not report["source_task_success"] and not report["replay_task_success"]
    assert report["native_actions_source"] == report["native_actions_replayed"] == 2


def test_recorded_native_requested_commands_are_revalidated_before_cold_restart():
    source, _ = pair()
    assert prepare_native_replay(source, PROFILE) == ([{"hold_ticks": 6}, {"hold_ticks": 6}], 1)
    source["actions"][0]["requested"]["set_object_pose"] = {}
    with pytest.raises(ValueError):
        prepare_native_replay(source, PROFILE)


@pytest.mark.parametrize("boundary", [0, 2, -1, True, 1.5])
def test_prefix_suffix_requires_a_nonempty_integer_split(boundary):
    source, _ = pair()
    with pytest.raises(ValueError, match="nonempty"):
        prepare_native_replay(source, PROFILE, checkpoint_action_index=boundary)


@pytest.mark.parametrize("source_actions", [1, 2])
def test_branch_can_reconstruct_the_last_committed_boundary(source_actions):
    source = execution()
    source["actions"] = source["actions"][:source_actions]
    source["observations"] = source["observations"][:source_actions + 1]
    source["action_digest"] = action_digest(source["actions"])
    source["final_state"] = copy.deepcopy(source["observations"][-1]["world_fact"])
    source["state_digest"] = canonical_hash(source["final_state"])
    commands, boundary = prepare_native_replay(source, PROFILE,
        checkpoint_action_index=source_actions, allow_empty_source_suffix=True)
    assert len(commands) == boundary == source_actions
    with pytest.raises(ValueError):
        prepare_native_replay(source, PROFILE, checkpoint_action_index=source_actions)


@pytest.mark.parametrize("boundary", [0, 3, -1, True, 1.5])
def test_branch_still_requires_a_real_committed_integer_boundary(boundary):
    with pytest.raises(ValueError, match="nonempty"):
        prepare_native_replay(execution(), PROFILE, checkpoint_action_index=boundary,
                              allow_empty_source_suffix=True)


@pytest.mark.parametrize("field,value", [
    ("cold_stage_reload", False), ("snapshot_state_assignment", True),
    ("restore_mode", "exact_state"), ("source_sha256", "0" * 64),
    ("prefix_native_actions", 0), ("checkpoint_world_sha256", "0" * 64),
])
def test_unqualified_restore_cannot_pass(field, value):
    source, replay = pair()
    replay["native_replay_receipt"][field] = value
    assert build_native_tote_replay_report(source, replay)["status"] == "not_verified"


def test_matching_final_state_cannot_hide_transient_parcel_drift():
    source, replay = pair()
    replay["observations"][1]["world_fact"]["tote_exchange"]["products"]["parcel"]["position"][0] += .03
    rebind_replay(replay)
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "fail"
    assert report["state_digest_raw_match"] is True
    assert report["max_abs_drift"]["position_m"] == pytest.approx(.03)


def test_small_pose_drift_and_antipodal_quaternion_use_measured_tolerances():
    source, replay = pair()
    for sample in replay["observations"]:
        sample["world_fact"]["robot_base_position"][0] += .001
        sample["world_fact"]["robot_base_quaternion_xyzw"] = [0., 0., 0., -1.]
    rebind_replay(replay)
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "pass"
    assert report["state_digest_raw_match"] is False
    assert report["max_abs_drift"]["position_m"] == pytest.approx(.001)


@pytest.mark.parametrize("field", ["robot_base_quaternion_xyzw", "joint_positions", "controller_state", "contact_pairs"])
def test_missing_complete_physics_evidence_cannot_qualify(field):
    source, replay = pair()
    del replay["observations"][1]["world_fact"][field]
    rebind_replay(replay)
    assert build_native_tote_replay_report(source, replay)["status"] == "not_verified"


def test_actor_joint_and_terminal_differences_are_compared():
    source, replay = pair()
    replay["observations"][1]["robot_observable"]["terminal_results"].append({"accepted": True})
    assert build_native_tote_replay_report(source, replay)["status"] == "fail"


def test_native_replay_does_not_inherit_fake_determinism():
    source, replay = pair()
    replay["capability"] = {"backend": "fake", "determinism_tier": "T0_bitwise"}
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "not_verified"
    assert report["determinism_tier"] is None


def test_replay_rejects_changed_initialization():
    source, replay = pair()
    replay["native_episode_context"]["settle_steps"] = 0
    assert build_native_tote_replay_report(source, replay)["status"] == "not_verified"


def test_backend_replay_cold_opens_before_actuator_submission(tmp_path):
    import hashlib

    from fede.eal.backends.isaac_tote import IsaacToteBackend

    backend = object.__new__(IsaacToteBackend)
    backend.scene = tmp_path
    (tmp_path / "scene.usda").write_text("#usda 1.0\n")
    (tmp_path / "robot.usd").write_bytes(b"cpu contract fixture")
    backend.stage_hash = hashlib.sha256((tmp_path / "scene.usda").read_bytes()).hexdigest()
    backend.profile = {**PROFILE, "usd_sha256": hashlib.sha256((tmp_path / "robot.usd").read_bytes()).hexdigest()}
    backend.manifest = {"physics_hz": 120, "robot": {"asset_reference": "robot.usd"}}
    backend.spec, backend.render, backend.settle_steps = {}, False, 480
    backend.simulator_version = "cpu_contract_fixture"
    backend.episode = {"episode_id": "contract_test"}
    calls = []

    def start(spec):
        calls.append(("cold_start", spec))
        return {"status": "available"}

    def run(request):
        calls.append(("actuator_stream", request))
        return execution(request["attempt_id"])

    backend.start_episode, backend.run_attempt = start, run
    source = execution()
    source["native_episode_context"] = native_episode_context(backend)
    result = backend.replay({"source": source, "attempt_id": "replay"})
    assert [call[0] for call in calls] == ["cold_start", "actuator_stream"]
    assert calls[1][1]["actions"] == [{"hold_ticks": 6}, {"hold_ticks": 6}]
    assert result["native_replay_receipt"]["snapshot_state_assignment"] is False
    assert result["native_replay_receipt"]["prefix_native_actions"] == 1
    assert result["native_replay_receipt"]["suffix_native_actions"] == 1


def test_independent_audit_reconstructs_the_exact_source_and_replay_from_sealed_streams(tmp_path):
    from fede.eal.tote_replay import load_tote_attempt
    from tools.audit_tote_native_replay import main as audit
    from tools.run_tote_exchange_eal import save_episode

    source, replay = pair()
    for result in (source, replay):
        result["judgement"].update(conditions={}, evidence_errors=[])
    replay["native_replay_receipt"]["source_sha256"] = canonical_hash(source)
    report = build_native_tote_replay_report(source, replay)
    backend = SimpleNamespace(episode={"episode_id": "serialization_contract"}, spec={},
        manifest={"variant": "base"}, stage_hash="0" * 64, frames=[],
        simulator_version="cpu_contract_fixture",
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    profile = {"id": "cpu_contract_fixture", "usd_sha256": "0" * 64}
    source_path, replay_path = tmp_path / "source", tmp_path / "replay"
    # Diagnostic bundles are always excluded from task metrics.
    save_episode(source_path, backend, source, profile, diagnostic=True)
    save_episode(replay_path, backend, replay, profile, diagnostic=True, replay_report=report)
    source_attempt = next(source_path.rglob("attempt.json")).parent
    replay_attempt = next(replay_path.rglob("attempt.json")).parent
    assert load_tote_attempt(source_attempt) == source
    assert load_tote_attempt(replay_attempt) == replay
    assert audit(["--source", str(source_attempt), "--replay", str(replay_attempt),
        "--output", str(tmp_path / "audit")]) == 0


def journal_pair(tmp_path, *, codec="jsonl"):
    from fede.eal.tote_native_journal import SCHEMA, ToteNativeJournal
    from fede.eal.native_journal_codec import journal_filename
    from fede.eal.tote_replay import _file_digest, native_result_hash

    source, replay = pair()
    for result in (source, replay):
        path = tmp_path / result["attempt_id"] / journal_filename(codec)
        journal = ToteNativeJournal(path,codec=codec)
        for index, edge in enumerate(result["actions"]):
            pre, post = result["observations"][index:index+2]
            journal.write("begin", index, pre["physics_tick"], pre_sample_id=pre["sample_id"],
                requested=edge["requested"], clipped=edge["clipped"])
            journal.write("applied", index, pre["physics_tick"], native_drive_targets={
                "position_targets": {"arm": 0.}, "velocity_targets": {"arm": 0.}}, terminal_results=[])
            for step in range(1, edge["hold_ticks"]+1):
                point = {"position_m": [0., 0., .1], "normal": [0., 0., 1.],
                    "impulse_Ns": [0., 0., .03], "separation_m": -.00001}
                second = {**copy.deepcopy(point), "position_m": [.1, 0., .1]}
                report = {"type": "ContactEventType.CONTACT_PERSIST", "actor0": "/World/Parcel",
                    "actor1": "/World/Platform", "collider0": "/World/Parcel/Shape", "collider1": "/World/Platform",
                    "points": [point, second], "friction_anchors": [
                        {"position_m": [0., 0., .1], "impulse_Ns": [.01, 0., 0.]}]}
                journal.write("step", index, pre["physics_tick"] + step,
                    sim_time=pre["sim_time"] + step/120, dt=1/120,
                    contact_reports=[report], contact_callback_count=1, contact_coverage="reported")
            journal.write("commit", index, post["physics_tick"], post_sample_id=post["sample_id"],
                action_sha256=canonical_hash(edge))
        journal.close()
        result["native_step_journal"] = {"path": path.name, "sha256": _file_digest(path),
                                         "schema": SCHEMA, "committed_actions": len(result["actions"]),
                                         **({"codec":codec} if codec!="jsonl" else {})}
        result["native_step_journal_path"] = str(path)
    replay["native_replay_receipt"]["source_sha256"] = native_result_hash(source)
    return source, replay


def rewrite_journal(result, change):
    import json
    from pathlib import Path

    from fede.eal.tote_replay import _file_digest

    path = Path(result["native_step_journal_path"])
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result["native_step_journal"]["sha256"] = _file_digest(path)


@pytest.mark.parametrize("codec",["jsonl","zstd_command_frames_v1"])
def test_native_step_pair_has_independent_frozen_contact_profile(tmp_path,codec):
    from fede.eal.tote_replay import NATIVE_STEP_PROFILE, TOLERANCES
    source, replay = journal_pair(tmp_path,codec=codec)
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "pass", report
    assert report["native_step_comparison"]["physics_steps_compared"] == 12
    assert report["native_step_comparison"]["profile_sha256"] == canonical_hash(NATIVE_STEP_PROFILE)
    assert report["tolerances"] == TOLERANCES
    assert prepare_native_replay(source, PROFILE)[1] == 1


def test_contact_point_order_does_not_change_geometry_evidence(tmp_path):
    source, replay = journal_pair(tmp_path)
    def reorder(rows):
        for row in rows:
            if row["phase"] == "step":
                row["contact_reports"][0]["points"].reverse()
    rewrite_journal(replay, reorder)
    assert build_native_tote_replay_report(source, replay)["status"] == "pass"


@pytest.mark.parametrize("field,delta", [
    ("position_m", .01), ("normal", .03), ("impulse_Ns", .001), ("separation_m", .002),
    ("friction_impulse", .002), ("native_drive_targets", .001),
])
def test_endpoint_equality_cannot_hide_a_transient_step_change(tmp_path, field, delta):
    source, replay = journal_pair(tmp_path)
    def mutate(rows):
        if field == "native_drive_targets":
            rows[1][field]["position_targets"]["arm"] += delta
            return
        step = next(row for row in rows if row["phase"] == "step")
        point = step["contact_reports"][0]["points"][0]
        if field == "separation_m":
            point[field] += delta
        elif field == "friction_impulse":
            step["contact_reports"][0]["friction_anchors"][0]["impulse_Ns"][0] += delta
        else:
            point[field][0] += delta
    rewrite_journal(replay, mutate)
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "fail", report
    assert report["state_digest_raw_match"]
    assert report["native_step_comparison"]["mismatches"]


@pytest.mark.parametrize("damage", ["missing_step", "missing_apply", "reordered_steps", "uncertain_tail", "partial_line", "unknown_coverage", "wrong_commit"])
def test_incomplete_or_unordered_new_journal_cannot_reach_t1(tmp_path, damage):
    from pathlib import Path

    from fede.eal.tote_replay import _file_digest, native_result_hash
    source, replay = journal_pair(tmp_path)
    def mutate(rows):
        if damage == "missing_step":
            del rows[2]
        elif damage == "missing_apply":
            del rows[1]
        elif damage == "reordered_steps":
            rows[2], rows[3] = rows[3], rows[2]
        elif damage == "uncertain_tail":
            rows.pop()
        elif damage == "unknown_coverage":
            rows[2].update(contact_callback_count=0, contact_coverage="no_callback_unknown")
        elif damage == "wrong_commit":
            next(r for r in rows if r["phase"] == "commit")["action_sha256"] = "sha256:" + "0" * 64
    rewrite_journal(source, mutate)
    if damage == "partial_line":
        path = Path(source["native_step_journal_path"])
        with path.open("ab") as stream:
            stream.write(b'{"phase":"begin"')
        source["native_step_journal"]["sha256"] = _file_digest(path)
    replay["native_replay_receipt"]["source_sha256"] = native_result_hash(source)
    with pytest.raises((ValueError, TypeError)):
        prepare_native_replay(source, PROFILE)
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "not_verified", report
    assert report["determinism_tier"] is None


def test_new_source_requires_new_replay_journal_and_prefix_uses_complete_boundaries(tmp_path):
    from fede.eal.tote_replay import compare_native_step_journals
    source, replay = journal_pair(tmp_path)
    prefix = copy.deepcopy(replay)
    prefix["actions"], prefix["observations"] = prefix["actions"][:1], prefix["observations"][:2]
    prefix["native_step_journal"]["committed_actions"] = 1
    rewrite_journal(prefix, lambda rows: rows.__delitem__(slice(9, None)))
    report = compare_native_step_journals(source, prefix, prefix_actions=1)
    assert report["status"] == "pass", report
    assert report["physics_steps_compared"] == 6
    replay.pop("native_step_journal")
    assert build_native_tote_replay_report(source, replay)["status"] == "not_verified"


@pytest.mark.parametrize("codec",["jsonl","zstd_command_frames_v1"])
def test_sealed_step_journal_load_checks_hash_and_excludes_transport_from_identity(tmp_path,codec):
    from fede.eal.tote_replay import load_tote_attempt, native_result_hash
    from tools.run_tote_exchange_eal import save_episode
    source, _ = journal_pair(tmp_path,codec=codec)
    source["judgement"].update(conditions={}, evidence_errors=[])
    backend = SimpleNamespace(episode={"episode_id": "journal_serialization_contract"}, spec={},
        manifest={"variant": "base"}, stage_hash="0" * 64, frames=[],
        simulator_version="cpu_contract_fixture", terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    profile = {"id": "cpu_contract_fixture", "usd_sha256": "0" * 64}
    output = tmp_path / "sealed"
    save_episode(output, backend, source, profile, diagnostic=True)
    attempt = next(output.rglob("attempt.json")).parent
    loaded = load_tote_attempt(attempt)
    assert loaded["native_step_journal_path"] != source["native_step_journal_path"]
    assert native_result_hash(source) == native_result_hash(loaded)
    assert prepare_native_replay(loaded, PROFILE)[1] == 1


def test_codec_descriptor_cannot_mislabel_native_bytes(tmp_path):
    source,_=journal_pair(tmp_path,codec="zstd_command_frames_v1")
    source["native_step_journal"].pop("codec")
    with pytest.raises(ValueError,match="codec differs"):
        prepare_native_replay(source,PROFILE)


def test_native_control_provenance_distinguishes_g1_amo_and_wheeled_drives():
    from fede.eal.tote_replay import _native_evidence_error
    source = execution()
    source["capability"]["embodiment"] = "g1_dex3"
    assert _native_evidence_error(source) == "native_physx_actuator_provenance_missing"
    source["native_execution"]["control_source"] = "AMO_native_joint_efforts"
    assert _native_evidence_error(source) == "native_g1_effort_journal_missing"
    source["capability"]["embodiment"] = "pal_tiago_dual"
    assert _native_evidence_error(source) == "native_physx_actuator_provenance_missing"
