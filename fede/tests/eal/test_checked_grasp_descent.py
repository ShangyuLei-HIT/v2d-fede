"""Source planning/execution contracts; no native physics success is asserted."""
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from logistics_benchmark.runtime.skills import pick
from logistics_benchmark.runtime.skills.contract import SkillFailure
from logistics_benchmark.runtime.motion import arm as motion


def transform(position=(0., 0., 0.)):
    result = np.eye(4)
    result[:3, 3] = position
    return result


def test_grasp_search_retains_the_joint_branch_it_checked():
    pre, grasp = np.arange(7) * .01, np.arange(7) * .03
    calls = []
    class Arm:
        def solve(self, target, seed):
            calls.append(np.asarray(seed).copy())
            return pre.copy() if len(calls) == 1 else grasp.copy()
    search = object.__new__(pick.GraspSearch)
    search.arm, search.seed, search.torso = Arm(), np.zeros(7), np.eye(4)
    search.counts, search.blockers = dict.fromkeys(search.GATES, 0), Counter()
    checked = []
    search.descent = SimpleNamespace(path_violation=lambda a, b: checked.append((a.copy(), b.copy())))
    candidate = SimpleNamespace(pre=transform((0., 0., .1)), palm=np.eye(4))
    reachable = list(search.reachable([candidate]))
    assert len(reachable) == 1
    np.testing.assert_array_equal(reachable[0].grasp_joints, grasp)
    np.testing.assert_array_equal(calls[1], pre)
    np.testing.assert_array_equal(checked[0][1], grasp)


def descent_fixture(monkeypatch, *, solve=True, obstruction=None, moved=False):
    seed, refined, measured = np.full(7, .1), np.full(7, .2), np.full(7, .03)
    torso = transform((.4, -.1, .8))
    goal = transform((.7, .1, 1.))
    shift = np.array([.01, -.02, .005])
    seen = {'moves': [], 'servos': [], 'events': [], 'checks': []}
    class Arm:
        lower, upper = np.full(7, -3.), np.full(7, 3.)
        def solve(self, target, start, *, restarts):
            seen['ik_target'], seen['ik_seed'], seen['restarts'] = target.copy(), start.copy(), restarts
            return refined.copy() if solve else None
    frame = SimpleNamespace(world_torso=torso, frame_id=(1, 4),
        arm_joints=lambda side: measured.copy(), hands={'right': SimpleNamespace(joints=np.zeros(7))})
    ctx = SimpleNamespace(observations=SimpleNamespace(time=30.), observe=lambda epoch: frame,
        settings=SimpleNamespace(motion=SimpleNamespace(arm_timeout=15.), collision=object()),
        arms={'right': Arm()}, emit=seen['events'].append)
    def update(state):
        if moved:
            raise SkillFailure('TARGET_MOVED', 'native tracked geometry moved')
        return shift.copy()
    target = SimpleNamespace(update=update)
    class Clearance:
        def __init__(self, current, arms, side, collision, excludes, *, fingers):
            assert current is frame and excludes == (17,)
            np.testing.assert_array_equal(fingers, np.zeros(7))
        def path_violation(self, start, end):
            seen['checks'].append((start.copy(), end.copy()))
            return obstruction
    monkeypatch.setattr(pick, 'Clearance', Clearance)
    monkeypatch.setattr(pick, 'move_path', lambda *args, **kwargs: seen['moves'].append((args, kwargs)))
    returned = object()
    def servo(*args, **kwargs):
        seen['servos'].append((args, kwargs))
        return returned
    monkeypatch.setattr(pick, 'servo', servo)
    plan = SimpleNamespace(epoch=1, side='right', label=17, palm=goal, grasp_joints=seed)
    return plan, ctx, target, seen, torso, shift, refined, returned


def test_descent_refreshes_actual_torso_and_tracking_then_executes_checked_branch(monkeypatch):
    plan, ctx, tracker, seen, torso, shift, refined, returned = descent_fixture(monkeypatch)
    assert pick.descend_on_checked_branch(plan, ctx, tracker) is returned
    expected = plan.palm.copy()
    expected[:3, 3] += shift
    np.testing.assert_allclose(seen['ik_target'], np.linalg.inv(torso) @ expected)
    np.testing.assert_array_equal(seen['ik_seed'], plan.grasp_joints)
    assert seen['restarts'] is False
    np.testing.assert_array_equal(seen['checks'][0][1], refined)
    args, kwargs = seen['moves'][0]
    np.testing.assert_array_equal(args[3][0], refined)
    assert kwargs['exclude_labels'] == (17,) and kwargs['tracked_target'] is tracker
    assert kwargs['deadline'] == 45.
    np.testing.assert_array_equal(kwargs['fixed_target_shift'], shift)
    np.testing.assert_array_equal(kwargs['checked_world_torso'], torso)
    args, kwargs = seen['servos'][0]
    np.testing.assert_array_equal(args[3], plan.palm)  # the shift is not added twice
    assert kwargs['tracked_target'] is tracker and kwargs['exclude_labels'] == (17,)
    assert kwargs['deadline'] == 45.
    assert [row['phase'] for row in seen['events']] == ['planning', 'checked']
    assert seen['events'][1]['path_clearance_verified'] is True


@pytest.mark.parametrize('fault,code', [('ik', 'UNREACHABLE'), ('scene', 'COLLISION'), ('target', 'TARGET_MOVED')])
def test_fresh_ik_scene_or_target_failure_rejects_before_any_descent(fault, code, monkeypatch):
    plan, ctx, tracker, seen, *_ = descent_fixture(monkeypatch, solve=fault != 'ik',
        obstruction='fixture' if fault == 'scene' else None, moved=fault == 'target')
    with pytest.raises(SkillFailure) as failure:
        pick.descend_on_checked_branch(plan, ctx, tracker)
    assert failure.value.code == code
    assert not seen['moves'] and not seen['servos']
    if fault != 'target':
        planning, refused = seen['events']
        assert [planning['phase'], refused['phase']] == ['planning', 'refused']
        expected = plan.palm.copy()
        expected[:3, 3] += np.array([.01, -.02, .005])
        np.testing.assert_allclose(planning['world_goal'], expected)
        np.testing.assert_array_equal(planning['checked_world_torso'], ctx.observe(1).world_torso)
        np.testing.assert_array_equal(planning['planned_grasp_joints'], plan.grasp_joints)
        np.testing.assert_array_equal(planning['measured_start_joints'], np.full(7, .03))
        assert planning['goal_frame'] == 'world' and planning['native_grasp_verified'] is False
        assert planning['kinematic_provenance'] == 'source_ik_fk_from_measured_native_joints_and_torso'
        assert refused['code'] == code and refused['frame_id'] == planning['frame_id']


class LinearArm:
    """Analytic joint plant solely for exercising the real source control flow."""
    lower, upper = np.full(7, -3.), np.full(7, 3.)
    def forward(self, joints):
        pose = transform(np.asarray(joints)[:3])
        pose[:3, :3] = Rotation.from_rotvec(np.asarray(joints)[3:6]).as_matrix()
        return pose, np.c_[np.eye(6), np.zeros(6)]


class Context:
    def __init__(self, *, stuck=False, body_move_after=None):
        self.time, self.sequence, self.q = 0., 0, np.zeros(7)
        self.reference, self.commands, self.events, self.checks = self.q.copy(), [], [], []
        self.stuck, self.body_move_after = stuck, body_move_after
        self.observations, self.actions, self.arms = self, self, {'right': LinearArm()}
        self.settings = SimpleNamespace(physics=SimpleNamespace(arm_rate=1.5),
            motion=SimpleNamespace(arm_timeout=.5, palm_tolerance=.015),
            grasp=SimpleNamespace(target_surface_tolerance=.015),
            servo=SimpleNamespace(tick=.04, perception_period=.2, position_gain=2., rotation_gain=2.,
                max_linear_speed=.08, max_angular_speed=.4, damping_squared=.002, max_joint_lag=.35,
                rotation_tolerance=.12, stable_frames=3))
    def state(self):
        self.sequence += 1
        torso = transform((.03 if self.body_move_after is not None and
                           len(self.commands) >= self.body_move_after else 0., 0., 0.))
        q, arm = self.q.copy(), self.arms['right']
        return SimpleNamespace(epoch=1, sequence=self.sequence, time=self.time, world_torso=torso,
            arm_joints=lambda side: q.copy(), palm=lambda model, side: torso @ model.forward(q)[0])
    def observe(self, epoch): return self.state()
    def measure(self, epoch): return self.state()
    def check(self, epoch): assert epoch == 1
    def arm_target(self, epoch, side, reference):
        self.reference = np.asarray(reference).copy()
        self.commands.append(self.reference.copy())
    def advance(self, epoch, seconds):
        self.time = round(self.time + seconds, 10)
        if not self.stuck: self.q = self.reference.copy()
    def emit(self, row): self.events.append(row)


def checked_context(monkeypatch, **kwargs):
    ctx = Context(**kwargs)
    def live_check(context, side, excludes=()):
        ctx.excludes = excludes
        def check(state, reference):
            ctx.checks.append(reference.copy())
            return None
        return check
    monkeypatch.setattr(motion, 'live_check', live_check)
    return ctx


def test_joint_descent_preserves_rate_and_live_guard_each_command(monkeypatch):
    ctx = checked_context(monkeypatch)
    updates = []
    tracker = SimpleNamespace(update=lambda state: updates.append(state.time) or np.zeros(3))
    motion.move_path(ctx, 1, 'right', (np.full(7, .2),), tracked_target=tracker,
        exclude_labels=(17,), deadline=.5, fixed_target_shift=np.zeros(3), checked_world_torso=np.eye(4))
    assert ctx.excludes == (17,) and len(ctx.checks) == len(ctx.commands) == len(updates)
    deltas = np.diff(np.vstack((np.zeros(7), ctx.commands)), axis=0)
    assert np.max(np.abs(deltas)) <= 1.5 * .04 + 1e-12


@pytest.mark.parametrize('fault', ['target', 'body'])
def test_stale_target_or_torso_stops_before_next_joint_command(monkeypatch, fault):
    ctx = checked_context(monkeypatch, body_move_after=1 if fault == 'body' else None)
    def update(state):
        return np.array([.02 if fault == 'target' and ctx.commands else 0., 0., 0.])
    with pytest.raises(SkillFailure, match='checked joint descent'):
        motion.move_path(ctx, 1, 'right', (np.full(7, .2),), tracked_target=SimpleNamespace(update=update),
            exclude_labels=(17,), deadline=.5, fixed_target_shift=np.zeros(3), checked_world_torso=np.eye(4))
    assert len(ctx.commands) == 1


def test_joint_path_budget_cannot_extend_original_servo_deadline(monkeypatch):
    ctx = checked_context(monkeypatch)
    with pytest.raises(SkillFailure, match='original servo deadline'):
        motion.move_path(ctx, 1, 'right', (np.full(7, .4),), deadline=.1)
    assert ctx.commands == []


def test_live_collision_stops_before_issuing_the_blocked_reference(monkeypatch):
    ctx = Context()
    checked = []
    def live_check(context, side, excludes=()):
        def check(state, reference):
            checked.append(reference.copy())
            return 'new obstacle' if len(checked) == 2 else None
        return check
    monkeypatch.setattr(motion, 'live_check', live_check)
    with pytest.raises(SkillFailure) as failure:
        motion.move_path(ctx, 1, 'right', (np.full(7, .2),), exclude_labels=(17,), deadline=.5)
    assert failure.value.code == 'COLLISION'
    assert len(checked) == 2 and len(ctx.commands) == 1


def test_elapsed_budget_has_truthful_tracked_goal_and_issues_no_command(monkeypatch):
    ctx = checked_context(monkeypatch)
    tracker = SimpleNamespace(update=lambda state: np.array([.02, 0., 0.]))
    with pytest.raises(SkillFailure) as failure:
        motion.servo(ctx, 1, 'right', transform((.05, 0., 0.)), tracked_target=tracker, deadline=0.)
    assert failure.value.code == 'ARM_NOT_REACHED' and ctx.commands == []
    assert len(ctx.events) == 1 and ctx.events[0]['outcome'] == 'timeout'
    assert ctx.events[0]['distance_m'] == pytest.approx(.07)
    assert np.asarray(ctx.events[0]['world_goal'])[0, 3] == pytest.approx(.07)


def test_joint_commands_are_not_final_cartesian_success(monkeypatch):
    ctx = checked_context(monkeypatch, stuck=True)
    with pytest.raises(SkillFailure) as failure:
        motion.servo(ctx, 1, 'right', transform((.05, 0., 0.)), deadline=.2)
    assert failure.value.code == 'ARM_NOT_REACHED'
    assert ctx.time <= .2 + .04
    boundaries = [event for event in ctx.events if event['type'] == 'arm_servo_boundary']
    assert [event['outcome'] for event in boundaries] == ['start', 'timeout']
    assert boundaries[-1]['distance_m'] == pytest.approx(.05)
    assert len(boundaries[-1]['measured_joints']) == 7
    assert boundaries[-1]['palm_provenance'] == 'source_fk_from_measured_native_joints_and_torso'
    assert boundaries[-1]['goal_frame'] == 'world'
    assert boundaries[-1]['palm_tolerance_m'] == .015
    assert boundaries[-1]['rotation_tolerance_rad'] == .12
    assert boundaries[-1]['required_stable_frames'] == 3


def test_position_inside_tolerance_with_wrong_orientation_still_fails(monkeypatch):
    ctx = checked_context(monkeypatch, stuck=True)
    goal = transform()
    goal[:3, :3] = Rotation.from_rotvec([0., 0., .2]).as_matrix()
    with pytest.raises(SkillFailure) as failure:
        motion.servo(ctx, 1, 'right', goal, deadline=.2)
    assert failure.value.code == 'ARM_NOT_REACHED'
    assert ctx.events[-1]['distance_m'] == pytest.approx(0.)
    assert ctx.events[-1]['rotation_error_rad'] == pytest.approx(.2)


def test_original_cartesian_tolerances_and_three_fresh_records_still_gate_success(monkeypatch):
    ctx = checked_context(monkeypatch)
    returned = motion.servo(ctx, 1, 'right', transform((.02, 0., 0.)))
    assert returned.time > 0.
    boundaries = [event for event in ctx.events if event['type'] == 'arm_servo_boundary']
    assert [event['outcome'] for event in boundaries] == ['start', 'success']
    assert boundaries[-1]['distance_m'] < .015
    assert boundaries[-1]['rotation_error_rad'] < .12
    assert len(ctx.commands) >= 3
