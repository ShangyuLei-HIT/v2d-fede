"""Real process deadlines and frozen worker phase boundaries."""
import json
import sys
import time

import pytest

from fede.eal.schema import sha256
from fede.eal.scenes.native import phase_watchdog_deadline, supervise_process


def budget():
    return {"setup_wall_seconds": 2., "policy_wall_seconds": 3.,
            "finalize_wall_seconds": 4., "watchdog_grace_seconds": .1}


def marker(path, value):
    path.write_text(json.dumps(value))


def start(root, frozen, at):
    marker(root / "budget_policy_start.json", {"budget_hash": sha256(frozen),
           "policy_started_monotonic": at, "setup_wall_seconds": at - 10.})


def end(root, frozen, at):
    marker(root / "budget_policy_end.json", {"budget_hash": sha256(frozen),
           "finalize_started_monotonic": at})


def test_phase_deadlines_do_not_borrow_unused_allowances(tmp_path):
    frozen = budget()
    assert phase_watchdog_deadline(tmp_path, frozen, origin=10., now=11.) == ("setup", 12.1)
    start(tmp_path, frozen, 11.)
    assert phase_watchdog_deadline(tmp_path, frozen, origin=10., now=12.) == ("policy", 14.1)
    end(tmp_path, frozen, 13.)
    assert phase_watchdog_deadline(tmp_path, frozen, origin=10., now=13.) == ("finalize", 17.1)


@pytest.mark.parametrize("late_phase", ["setup", "policy"])
def test_late_boundary_cannot_erase_expired_phase(tmp_path, late_phase):
    frozen = budget()
    start(tmp_path, frozen, 13. if late_phase == "setup" else 11.)
    end(tmp_path, frozen, 15.)
    phase, deadline = phase_watchdog_deadline(tmp_path, frozen, origin=10., now=16.)
    assert phase == late_phase and deadline < 15.


@pytest.mark.parametrize("bad", ["hash", "nan", "future", "before_origin", "bool"])
def test_invalid_start_never_extends_supervisor_deadline(tmp_path, bad):
    frozen = budget()
    value = {"budget_hash": sha256(frozen), "policy_started_monotonic": 11.}
    value["budget_hash" if bad == "hash" else "policy_started_monotonic"] = {
        "hash": "changed", "nan": float("nan"), "future": 20.,
        "before_origin": 9., "bool": True}[bad]
    marker(tmp_path / "budget_policy_start.json", value)
    with pytest.raises(ValueError, match="policy phase boundary"):
        phase_watchdog_deadline(tmp_path, frozen, origin=10., now=12.)


@pytest.mark.parametrize("bad", ["hash", "nan", "future", "reversed", "bool", "missing_start"])
def test_invalid_finalize_boundary_rejected(tmp_path, bad):
    frozen = budget()
    if bad != "missing_start":
        start(tmp_path, frozen, 11.)
    value = {"budget_hash": sha256(frozen), "finalize_started_monotonic": 12.}
    if bad != "missing_start":
        value["budget_hash" if bad == "hash" else "finalize_started_monotonic"] = {
            "hash": "changed", "nan": float("nan"), "future": 20.,
            "reversed": 10., "bool": True}[bad]
    marker(tmp_path / "budget_policy_end.json", value)
    with pytest.raises(ValueError):
        phase_watchdog_deadline(tmp_path, frozen, origin=10., now=13.)


@pytest.mark.parametrize("phase", ["setup", "policy", "finalize"])
def test_real_hung_worker_stops_at_current_phase(tmp_path, phase):
    frozen = budget()
    frozen[phase + "_wall_seconds"] = .25
    frozen["watchdog_grace_seconds"] = .05
    origin = time.monotonic()
    if phase != "setup":
        start(tmp_path, frozen, origin)
    if phase == "finalize":
        end(tmp_path, frozen, origin)
    code, timed_out = supervise_process([sys.executable, "-c", "import time;time.sleep(30)"],
        output=tmp_path, deadline=origin + 10., log_name="worker.log", phase_budget=frozen,
        phase_origin=origin)
    assert timed_out and code != 0 and time.monotonic() - origin < 2.
    stopped = json.loads((tmp_path / "watchdog_stop.json").read_text())
    assert stopped["phase"] == phase and stopped["reason"] == "frozen_phase_deadline"


def test_verifier_uses_worker_boundary_directory(tmp_path):
    frozen = budget()
    frozen["finalize_wall_seconds"] = .25
    frozen["watchdog_grace_seconds"] = .05
    worker, verifier = tmp_path / "worker", tmp_path / "verifier"
    worker.mkdir()
    verifier.mkdir()
    origin = time.monotonic()
    start(worker, frozen, origin)
    end(worker, frozen, origin)
    code, timed_out = supervise_process([sys.executable, "-c", "import time;time.sleep(30)"],
        output=verifier, deadline=origin + 10., log_name="verification.log", phase_budget=frozen,
        phase_origin=origin, phase_root=worker)
    assert timed_out and code != 0
    assert json.loads((verifier / "watchdog_stop.json").read_text())["phase"] == "finalize"


def test_supervisor_commits_its_measured_phase_file(tmp_path, monkeypatch):
    from pathlib import Path
    from fede.eal.comparison import budget_for
    from fede.eal.scenes import native
    from fede.eal.scenes.contracts import file_sha256
    frozen = budget_for(json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text()),
                        "tote_exchange", 1, 120)
    monkeypatch.setattr(native, "load_scene", lambda _: {"task": {"id": "tote_exchange"}})
    monkeypatch.setattr(native, "source_versions", lambda *args: {})

    def supervise(command, *, output, **kwargs):
        assert kwargs["phase_budget"] == frozen
        if output.name == "finalization":
            assert kwargs["phase_root"] == output.parent
            return 1, False  # No SDK or qualification is simulated by this test.
        beginning = time.monotonic()
        marker(output / "budget_policy_start.json", {"budget_hash": sha256(frozen),
               "policy_started_monotonic": beginning, "setup_wall_seconds": .001})
        marker(output / "native_receipt.json", {"status": "failed",
               "native_budget_enforcement": {"policy_wall_seconds": .001}})
        return 0, False

    monkeypatch.setattr(native, "supervise_process", supervise)
    output = tmp_path / "execution"
    result = native.run_native_attempt(tmp_path / "scene.json", output,
                                      effective_budget=frozen, budget_hash=sha256(frozen))
    assert result["budget_phase_timings_ref"] == "budget_phase_timings.json"
    assert result["budget_phase_timings_sha256"] == file_sha256(output / "budget_phase_timings.json")
    assert json.loads((output / "result.json").read_text())["budget_phase_timings_sha256"] == result["budget_phase_timings_sha256"]


def test_wait_exclusion_is_clipped_to_each_phase_and_cannot_erase_expired_work(tmp_path,monkeypatch):
    from fede.eal.scenes import native
    frozen={**budget(),"provider_wait_policy":{"mode":"exclude_from_execution_wall_v1"}}
    # Two measured provider waits, one in setup and one in policy.
    intervals=[(10.5,12.5),(14.,19.)]
    def waited(output,budget,beginning,ending):
        return sum(max(0.,min(ending,end)-max(beginning,start)) for start,end in intervals)
    monkeypatch.setattr(native,'measured_provider_wait',waited)
    assert phase_watchdog_deadline(tmp_path,frozen,origin=10.,now=13.)==('setup',14.1)
    start(tmp_path,frozen,13.)
    assert phase_watchdog_deadline(tmp_path,frozen,origin=10.,now=20.)==('policy',21.1)
    end(tmp_path,frozen,20.)
    # Prior 7 seconds of waits do not extend the 4-second finalizer.
    assert phase_watchdog_deadline(tmp_path,frozen,origin=10.,now=20.)==('finalize',24.1)
    end(tmp_path,frozen,22.)
    phase,deadline=phase_watchdog_deadline(tmp_path,frozen,origin=10.,now=23.)
    assert phase=='policy' and deadline==21.1


def test_total_process_watchdog_excludes_measured_wait_even_with_short_raw_deadline(tmp_path,monkeypatch):
    from fede.eal.scenes import native
    frozen={**budget(),"provider_wait_policy":{"mode":"exclude_from_execution_wall_v1"}}
    frozen['setup_wall_seconds']=2.
    origin=time.monotonic()
    def waited(output,budget,beginning,ending):
        return min(.45,max(0.,ending-max(origin,beginning)))
    monkeypatch.setattr(native,'measured_provider_wait',waited)
    code,timed_out=supervise_process([sys.executable,'-c','import time;time.sleep(.5)'],
        output=tmp_path,deadline=origin+.3,log_name='worker.log',phase_budget=frozen,phase_origin=origin)
    assert code==0 and timed_out is False


def test_previous_provider_wait_cannot_extend_hung_finalization(tmp_path,monkeypatch):
    from fede.eal.scenes import native
    frozen={**budget(),"provider_wait_policy":{"mode":"exclude_from_execution_wall_v1"}}
    frozen['finalize_wall_seconds']=.15
    frozen['watchdog_grace_seconds']=.02
    origin=time.monotonic()
    start(tmp_path,frozen,origin)
    end(tmp_path,frozen,origin)
    # A prior completed provider wait belongs to total policy execution only.
    monkeypatch.setattr(native,'measured_provider_wait',lambda output,budget,beginning,ending:0.)
    code,timed_out=supervise_process([sys.executable,'-c','import time;time.sleep(30)'],
        output=tmp_path,deadline=origin+10.,log_name='worker.log',phase_budget=frozen,phase_origin=origin)
    assert timed_out is True and code!=0
    assert time.monotonic()-origin<1.


def test_real_provider_clock_extends_total_and_policy_only_by_measured_service_wait(tmp_path):
    import os
    from pathlib import Path
    frozen={**budget(),"provider_wait_policy":{"mode":"exclude_from_execution_wall_v1"}}
    frozen['policy_wall_seconds']=.3
    origin=time.monotonic()
    program="""import json,time
from pathlib import Path
from fede.eal.provider_wait_clock import ProviderWaitClock
root=Path(%r)
beginning=time.monotonic()
(root/'budget_policy_start.json').write_text(json.dumps({'budget_hash':%r,'policy_started_monotonic':beginning,'setup_wall_seconds':beginning-%r}))
clock=ProviderWaitClock(budget_hash=%r,policy_started_monotonic=beginning)
clock.bind_output(root)
with clock.wait(kind='provider_call',request_id='measured-fixture'):
    time.sleep(2.3)
time.sleep(.04)
""" % (str(tmp_path),sha256(frozen),origin,sha256(frozen))
    env={**os.environ,'PYTHONPATH':str(Path(__file__).resolve().parents[2]/'src')}
    code,timed_out=supervise_process([sys.executable,'-c',program],output=tmp_path,
        deadline=origin+2.,log_name='worker.log',env=env,phase_budget=frozen,phase_origin=origin)
    assert code==0 and timed_out is False
    assert not (tmp_path/'watchdog_stop.json').exists()


def test_historical_phase_wait_uses_current_clock_validation_then_clips(tmp_path):
    from fede.eal.provider_wait_clock import ProviderWaitClock
    from fede.eal.scenes.native import measured_provider_wait
    frozen={**budget(),"provider_wait_policy":{"mode":"exclude_from_execution_wall_v1"}}
    times=iter([100.,100.,105.,105.])
    clock=ProviderWaitClock(budget_hash=sha256(frozen),policy_started_monotonic=99.,clock=lambda:next(times))
    clock.bind_output(tmp_path)
    with clock.wait():
        pass
    # status.updated=105; historical end=103 must not make the reader reject
    # an otherwise valid completed clock as a future timestamp.
    assert measured_provider_wait(tmp_path,frozen,99.,103.)==3.
