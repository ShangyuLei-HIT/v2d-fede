import pytest

from tools.run_eal_scene_native import tote_initialization_actions


@pytest.mark.parametrize("hz", [120, 1000, 123])
def test_native_initialization_probe_covers_three_seconds_at_actual_robot_clock(hz):
    commands = tote_initialization_actions(hz)
    assert sum(command["hold_ticks"] for command in commands) / hz == 3
    assert max(command["hold_ticks"] / hz for command in commands) <= .1
    assert len(commands) <= 62


@pytest.mark.parametrize("hz", [0, -1, True, 120.0])
def test_probe_rejects_unknown_or_noninteger_native_clock(hz):
    with pytest.raises(ValueError):
        tote_initialization_actions(hz)
