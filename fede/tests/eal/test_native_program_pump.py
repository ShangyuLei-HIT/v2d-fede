"""Same-thread native continuations preserve stack and never acknowledge replay."""
import threading
import pytest

from fede.eal.native_program_pump import NativeProgramPump


def test_blocking_tool_returns_only_after_real_host_observation():
    observed, log = {}, []
    def bind(observation, task): observed.update(observation)
    def program():
        log.append(("before", observed["sim_time"], threading.get_ident()))
        acknowledgement = pump.command({"hold_ticks": 2, "joint_positions": {"arm": .1}})
        log.append(("after", observed["sim_time"], acknowledgement))
        pump.command({"hold_ticks": 2, "joint_positions": {"arm": .2}})
    pump = NativeProgramPump(program, bind)
    assert pump({"sim_time": 0.}, {})["joint_positions"]["arm"] == .1
    assert len(log) == 1
    assert pump({"sim_time": .02}, {})["joint_positions"]["arm"] == .2
    assert log[1][1] == .02
    assert pump({"sim_time": .04}, {}) is None
    assert pump.commands_emitted == pump.commands_confirmed_by_new_observation == 2
    assert log[0][2] == threading.get_ident()


def test_unadvanced_or_invalid_clock_never_replays_command():
    def program(): pump.command({"hold_ticks": 1})
    pump = NativeProgramPump(program, lambda observation, task: None)
    pump({"sim_time": 1.}, {})
    with pytest.raises(ValueError, match="unapplied"):
        pump({"sim_time": 1.}, {})
    assert pump.commands_emitted == 1
    with pytest.raises(ValueError): pump({"sim_time": float("nan")}, {})


def test_program_exception_is_propagated_without_retry():
    calls = []
    def program():
        calls.append(1)
        raise ValueError("known program failure")
    pump = NativeProgramPump(program, lambda observation, task: None)
    with pytest.raises(ValueError, match="known program failure"): pump({"sim_time": 0.}, {})
    assert pump({"sim_time": 1.}, {}) is None
    assert calls == [1]


def test_host_stop_unwinds_program_finally_without_acknowledging_last_action():
    log = []
    def program():
        try: pump.command({"hold_ticks": 1})
        finally: log.append("closed")
    pump = NativeProgramPump(program, lambda observation, task: None)
    pump({"sim_time": 0.}, {})
    pump.close()
    assert log == ["closed"]
    assert pump.commands_confirmed_by_new_observation == 0
