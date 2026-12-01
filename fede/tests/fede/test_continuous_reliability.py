"""Fault/competition checks for continuous-program orchestration, CPU only."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from fede.deadlines import Deadline, DeadlineExceeded
from fede.scheduler import Scheduler
from fede.store import CampaignStore, LeaseLostError, StoreError
from fede.tracing import SpanRecorder


def test_deadline_restart_charges_downtime_and_reserves_finalization():
    monotonic, wall = [10.], [100.]
    parent = Deadline("session", 100., 10., lambda: monotonic[0], lambda: wall[0], "boot-a")
    monotonic[0], wall[0] = 40., 130.
    receipt = parent.checkpoint()
    monotonic[0], wall[0] = 70., 160.
    resumed = Deadline.restore(receipt, clock=lambda: monotonic[0], wall_clock=lambda: wall[0], boot="boot-a")
    assert resumed.admit(1000) == 30.
    assert resumed.child("candidate", 1000).limit_s == 30.
    monotonic[0] = 100.
    with pytest.raises(DeadlineExceeded):
        resumed.admit()
    assert resumed.remaining(include_reserve=True) == 10.
    # A reboot still charges wall downtime, never resets the frozen limit.
    monotonic[0], wall[0] = 1., 180.
    rebooted = Deadline.restore(receipt, clock=lambda: monotonic[0], wall_clock=lambda: wall[0], boot="boot-b")
    assert rebooted.remaining(include_reserve=True) == 20.


def test_deadline_rejects_hash_drift_and_backwards_restart_clock():
    deadline = Deadline("root", 20., clock=lambda: 3., wall_clock=lambda: 100., boot="a")
    receipt = deadline.checkpoint()
    changed = {**receipt, "limit_s": 200.}
    with pytest.raises(ValueError, match="changed"):
        Deadline.restore(changed, clock=lambda: 4., wall_clock=lambda: 101., boot="a")
    with pytest.raises(ValueError, match="backwards"):
        Deadline.restore(receipt, clock=lambda: 2., wall_clock=lambda: 99., boot="b")


def test_atomic_claim_competing_connections_and_immutable_job_identity(tmp_path):
    store = CampaignStore(tmp_path, "race")
    store.enqueue("one", "physical", {"case": "A", "release": "v1"})
    with pytest.raises(StoreError, match="different case"):
        store.enqueue("one", "physical", {"case": "B", "release": "v1"})
    barrier = threading.Barrier(4)

    def claim(index):
        worker = CampaignStore(tmp_path, "race")
        try:
            barrier.wait()
            return worker.lease_job("worker-" + str(index))
        finally:
            worker.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(claim, range(4)))
    assert len([row for row in rows if row]) == 1
    assert store.db.execute("SELECT count(*) FROM job_leases").fetchone()[0] == 1
    store.close()


def test_concurrent_enqueue_cannot_silently_change_or_drop_job_binding(tmp_path):
    store = CampaignStore(tmp_path, "enqueue-race")
    store.close()
    barrier = threading.Barrier(4)

    def enqueue(index):
        worker = CampaignStore(tmp_path, "enqueue-race")
        try:
            barrier.wait()
            try:
                worker.enqueue("one", "physical", {"case": index})
            except StoreError:
                return "rejected"
            return "inserted"
        finally:
            worker.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(enqueue, range(4)))
    assert outcomes.count("inserted") == 1
    assert outcomes.count("rejected") == 3


def test_lease_generation_fences_same_owner_retry_and_duplicate_completion(tmp_path):
    store = CampaignStore(tmp_path, "fence")
    store.enqueue("j", "physical", {})
    first = store.lease_job("same-owner", now=10., lease_s=600.)
    store.renew_job("j", "same-owner", first["lease_generation"], now=600., lease_s=600.)
    # Passing the old default 600 s boundary cannot dispatch a second worker.
    assert store.lease_job("other", now=611.) is None
    second = store.lease_job("same-owner", now=1201.)
    assert second["lease_generation"] == first["lease_generation"] + 1
    with pytest.raises(LeaseLostError):
        store.finish_job("j", "same-owner", lease_generation=first["lease_generation"], result={"attempt": "old"}, now=1202.)
    assert store.finish_job("j", "same-owner", lease_generation=second["lease_generation"], result={"attempt": "retry"}, now=1202.)
    assert store.finish_job("j", "same-owner", lease_generation=second["lease_generation"], result={"attempt": "retry"}, now=1203.) is False
    with pytest.raises(StoreError, match="different result"):
        store.finish_job("j", "same-owner", lease_generation=second["lease_generation"], result={"attempt": "changed"}, now=1203.)
    leases = store.db.execute("SELECT status FROM job_leases ORDER BY lease_generation").fetchall()
    assert [row[0] for row in leases] == ["expired", "done"]
    store.close()


def test_expired_worker_cannot_renew_or_finish_without_a_new_claim(tmp_path):
    store = CampaignStore(tmp_path, "expired")
    store.enqueue("j", "physical", {})
    job = store.lease_job("owner", now=10., lease_s=5.)
    with pytest.raises(LeaseLostError):
        store.renew_job("j", "owner", job["lease_generation"], now=15.)
    with pytest.raises(LeaseLostError):
        store.finish_job("j", "owner", lease_generation=job["lease_generation"], now=15.)
    with pytest.raises(LeaseLostError):
        store.complete_job("j")
    store.close()


def test_reclamation_checks_registered_live_physical_process(tmp_path):
    from fede.eal.native_certification import process_identity
    store = CampaignStore(tmp_path, "live")
    store.enqueue("j", "physical", {})
    job = store.lease_job("owner", now=10., lease_s=5.)
    store.bind_job_process("j", "owner", job["lease_generation"], process_identity(os.getpid()), now=11.)
    assert store.recover_expired_jobs(now=20.) == 0
    assert store.lease_job("replacement", now=20.) is None
    # PID reuse/start mismatch is a dead ownership identity.
    stale = process_identity(os.getpid())
    stale["start_ticks"] -= 1
    store.db.execute("UPDATE jobs SET process_identity=?", (json.dumps(stale),))
    store.db.commit()
    assert store.recover_expired_jobs(now=20.) == 1
    assert store.lease_job("replacement", now=21.)["lease_generation"] == 2
    store.close()


def test_scheduler_heartbeats_long_handler_beyond_original_lease(tmp_path):
    store = CampaignStore(tmp_path, "heartbeat")
    scheduler = Scheduler(store, owner="owner", lease_s=.4)
    scheduler.enqueue("physical", {}, key="j")

    def handler(job):
        time.sleep(.8)
        competitor = CampaignStore(tmp_path, "heartbeat")
        try:
            assert competitor.recover_expired_jobs() == 0
            assert competitor.lease_job("other") is None
        finally:
            competitor.close()
        return {"attempt": "original"}

    scheduler.run_once(handler)
    assert store.db.execute("SELECT status,attempts FROM jobs").fetchone()[:] == ("done", 1)
    store.close()


def test_old_store_schema_is_migrated_without_replacing_jobs(tmp_path):
    root = tmp_path / "old"
    root.mkdir()
    db = sqlite3.connect(root / "index.sqlite")
    db.execute("CREATE TABLE jobs (job_key TEXT PRIMARY KEY,kind TEXT,payload TEXT,status TEXT,lease_until REAL)")
    db.execute("INSERT INTO jobs VALUES ('preserved','physical','{}','queued',NULL)")
    db.commit()
    db.close()
    store = CampaignStore(tmp_path, "old")
    assert store.lease_job("owner")["job_key"] == "preserved"
    store.close()


def test_native_budget_resume_keeps_unknown_reservation_and_elapsed(tmp_path):
    from pathlib import Path

    from fede.deadlines import boot_id
    from fede.eal.comparison import budget_for
    from fede.eal.native_budget import NativeBudgetGuard
    budget = budget_for(json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text()), "tote_exchange", 8, 120)
    mono = [10.]
    guard = NativeBudgetGuard(budget, clock=lambda: mono[0])
    guard.before_command(10)
    guard.before_provider(input_bound=100, output_bound=100)
    mono[0] = 20.
    receipt = guard.report()
    mono[0] = 30.
    resumed = NativeBudgetGuard.from_report(budget, receipt, clock=lambda: mono[0], boot=boot_id())
    assert resumed.used["native_commands"] == 1
    assert resumed.pending_ticks == 10
    assert resumed.provider_reserved is None
    assert resumed.provider_uncertain[0]["input_tokens"] == 100
    assert resumed.report()["policy_wall_seconds"] == 20.


def test_timing_summary_uses_interval_union_for_concurrent_requests(tmp_path):
    now = [0.]
    spans = SpanRecorder(tmp_path / "timing.jsonl", identity={"campaign_id": "c"}, clock=lambda: now[0])
    with spans.span("provider", request_id="1"):
        now[0] = 2.
        with spans.span("provider", request_id="2"):
            now[0] = 5.
    phase = spans.summary()["phases"]["provider"]
    assert phase["cumulative_span_seconds"] == 8.
    assert phase["wall_union_seconds"] == 5.


def test_native_supervisor_stops_hung_worker_and_owned_descendant(tmp_path):
    import sys
    from pathlib import Path

    from fede.eal.scenes.native import supervise_process
    script = (
        "import subprocess,sys,time,pathlib; "
        "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid)); time.sleep(60)"
    )
    code, timed_out = supervise_process([sys.executable, "-c", script, str(tmp_path / "child.pid")],
        output=tmp_path, deadline=time.monotonic() + .8, log_name="worker.log")
    assert timed_out and code != 0
    pid = int((tmp_path / "child.pid").read_text())
    stat = Path("/proc") / str(pid) / "stat"
    # A stopped orphan may remain a zombie until PID 1 reaps it; it cannot run.
    assert not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
    assert (tmp_path / "process.json").is_file()


def test_aspire_worker_timeout_preserves_previous_seed_and_last_reliable_tick(tmp_path, monkeypatch):
    from fede_runtime.permissions import information_access
    from tools.fede.aspire_data_engine import AspireDataEngine

    engine = object.__new__(AspireDataEngine)
    engine.root, engine.model = tmp_path, "test-fixture"
    engine.access = information_access(agent_profile="offline_data_engine")
    engine.attempts = [{"attempt_id": "previous-completed-seed", "seed": 101}]

    def timed_out(command, *, output, **kwargs):
        (output / "host").mkdir()
        (output / "host/trajectory.jsonl").write_text('{"step": 7}\n{"step":8')
        (output / "launcher.log").write_text("worker hung after native tick 7")
        return -15, True

    monkeypatch.setattr("fede.eal.scenes.native.supervise_process", timed_out)
    row = engine.execute("print('fixture')", 102, round_index=1, kind="initial")
    assert row["infrastructure_failure"] and not row["execution_complete"]
    assert row["steps_executed"] == 7
    assert row["supervisor_termination"]["last_reliable_tick"] == 7
    assert row["supervisor_termination"]["timed_out"]
    assert len(json.loads((tmp_path / "attempts.json").read_text())) == 2
    assert engine.attempts[0]["attempt_id"] == "previous-completed-seed"


def test_quota_error_stops_request_dispatch_without_personal_fallback(tmp_path, monkeypatch):
    from pathlib import Path

    from fede.providers.base import GenerationRequest
    from fede.providers.reliable import ReliableProvider

    class Backend:
        def generate(self, request):
            pytest.fail("quota exhaustion must stop before provider dispatch")

    original_open = Path.open

    def full(path, *args, **kwargs):
        if path.name == "lifecycle.jsonl":
            raise OSError(122, "Disk quota exceeded")
        return original_open(path, *args, **kwargs)

    sentinel = tmp_path / "existing-formal.json"
    sentinel.write_text('{"preserved":true}')
    monkeypatch.setattr(Path, "open", full)
    with pytest.raises(OSError) as error:
        ReliableProvider(Backend(), tmp_path / "requests").generate(GenerationRequest())
    assert error.value.errno == 122
    assert sentinel.read_text() == '{"preserved":true}'
