"""Frozen limits cover physical clock work; CPU accounting is not calibration."""
import json
import math
from pathlib import Path

import pytest

from fede.eal.comparison import budget_for
from fede.eal.native_budget import NativeBudgetGuard,facade_limits,native_action_limit
from fede.eal.schema import sha256

CONFIG=json.loads(Path('configs/eal/aspire_cap_comparison_v1.json').read_text())


@pytest.mark.parametrize('task,count,hz',[('logistics_sorting',1,1000),('logistics_sorting',17,1000),
 ('tote_exchange',1,120),('tote_exchange',8,120),('tote_exchange',1,1000),('tote_exchange',8,1000)])
def test_actual_frozen_clocks_replace_every_legacy_limit_consistently(task,count,hz):
    from fede.eal.cap_executor import EALCAPExecutor
    b=budget_for(CONFIG,task,count,hz)
    request={'effective_budget':b,'budget_hash':sha256(b)}
    assert native_action_limit(request)==b['native_commands']>40000
    executor=EALCAPExecutor(task,**request)
    assert executor.budgets==facade_limits(b)
    assert executor.budgets['attempt_timeout_s']==executor.budgets['block_timeout_s']==b['policy_wall_seconds']>30
    assert executor.facade.max_delay_ticks==b['native_commands']>500
    assert b['physics_ticks']==b['sim_seconds']*hz
    assert b['process_wall_seconds']==sum(b[k] for k in ['setup_wall_seconds','policy_wall_seconds','finalize_wall_seconds','watchdog_grace_seconds'])


@pytest.mark.parametrize('hz', [120,1000])
def test_all_four_guide_max_travel_raise_and_home_are_accounted_before_work(hz):
    # Four pads move in parallel. Full mechanical3.88m/.03m/s is129.333s
    # one way, not129s for all four in sequence. The1m lift adds25s each way.
    guide_cycle=2*3.88/.03
    lift_cycle=2*1./.04
    total=guide_cycle+lift_cycle
    b=budget_for(CONFIG,'tote_exchange',8,hz)
    assert total<CONFIG['unit_budgets']['tote_exchange']['sim_seconds']
    guard=NativeBudgetGuard(b)
    actual_ticks=math.ceil(total*hz)
    max_hold=math.floor(hz*.1)
    remaining=actual_ticks
    while remaining:
        hold=min(max_hold,remaining)
        guard.before_command(hold);guard.after_command(hold)
        remaining-=hold
    assert guard.report()['used']['physics_ticks']==actual_ticks
    assert guard.report()['used']['native_commands']==math.ceil(actual_ticks/max_hold)
    assert guard.report()['unsettled_physics_ticks']==0
    assert b['physics_ticks']>=8*actual_ticks
