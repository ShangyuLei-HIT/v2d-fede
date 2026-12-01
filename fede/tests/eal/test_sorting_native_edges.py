"""CPU contract tests; these do not certify a native PhysX replay."""
import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_sorting import IsaacSortingBackend, NativeSortingTrace
from fede.eal.validate import check_action_alignment, privacy_gate
from logistics_benchmark.runtime.backends.isaac import IsaacBackend
from logistics_benchmark.runtime.backends.native_edges import (
    NativeEdgeJournal,
    read_committed_prefix,
)


def bare_backend():
    native = object.__new__(IsaacBackend)
    native.settings = SimpleNamespace(physics=SimpleNamespace(timestep=.01, control_hz=50))
    native.world = SimpleNamespace(current_time=0.)
    native.world.step = lambda **kwargs: setattr(native.world, "current_time", native.time + .01)
    native.articulation = SimpleNamespace(dof_names=["motor"], set_joint_efforts=lambda value: None)
    native.controller = SimpleNamespace(last_efforts=np.zeros(1))
    native._command_source = "control"
    native._logistics = None
    native._native_edge_active = False
    native._native_edge_sink = None
    native._native_boundary_state = lambda: {"physics": {"time": native.time,
        "ctrl": native.controller.last_efforts.tolist()}}
    return native


def test_actual_apply_step_order_detached_values_and_per_physics_tick():
    native, received, order = bare_backend(), [], []
    native.articulation.set_joint_efforts = lambda value: order.append(("apply", value.copy()))
    native.world.step = lambda **kwargs: (order.append(("step", None)),
        setattr(native.world, "current_time", native.time + .01))

    def sink(row):
        received.append(deepcopy(row))
        if row["phase"] == "begin":
            row["clipped"]["joint_efforts"][0] = 999.
        order.append((row["phase"], None))

    native.set_native_edge_sink(sink)
    native._submit_native_tick(np.array([20.]), np.array([3.]), control_boundary=False)
    native._submit_native_tick(np.array([21.]), np.array([4.]), control_boundary=True)
    assert [name for name, _ in order] == ["begin", "apply", "applied", "step", "commit"] * 2
    np.testing.assert_equal(order[1][1], [3.])
    assert received[0]["pre"]["physics"]["ctrl"] == [0.]
    assert received[2]["post"]["physics"]["ctrl"] == [3.]
    assert [row["physics_tick"] for row in received if row["phase"] == "begin"] == [0, 1]


def test_applied_but_missing_post_is_an_uncertain_tail(tmp_path):
    native = bare_backend()
    path = tmp_path / "edges.jsonl"
    with NativeEdgeJournal(path) as journal:
        native.set_native_edge_sink(journal)
        native._submit_native_tick([1.], [1.], control_boundary=True)

        def fail(**kwargs):
            raise RuntimeError("simulated process/SDK step failure")

        native.world.step = fail
        with pytest.raises(RuntimeError, match="step failure"):
            native._submit_native_tick([2.], [2.], control_boundary=True)
    evidence = read_committed_prefix(path)
    assert len(evidence["committed"]) == 1
    assert evidence["last_committed_physics_tick"] == 1
    assert evidence["uncertain_tail"][0]["failure"]["applied"]
    assert not evidence["uncertain_tail"][0]["failure"]["post_state_available"]
    with pytest.raises(FileExistsError):
        NativeEdgeJournal(path)


@pytest.mark.parametrize('failed_at',['begin','step'])
def test_secondary_failed_row_error_cannot_replace_original_effort_error(failed_at):
    native=bare_backend()
    rows=[]
    def fail_step(**kwargs):
        raise ValueError('original SDK step failure')
    if failed_at=='step': native.world.step=fail_step
    def sink(row):
        rows.append(deepcopy(row))
        if row['phase']=='begin' and failed_at=='begin':
            raise ValueError('original begin rejection')
        if row['phase']=='failed':
            raise RuntimeError('secondary recorder rejection')
    native.set_native_edge_sink(sink)
    with pytest.raises(ValueError,match='original') as caught:
        native._submit_native_tick([1.],[1.],control_boundary=True)
    assert native.time==0. and rows[-1]['phase']=='failed'
    assert rows[-1]['applied'] is (failed_at=='step')
    assert caught.value.__notes__==[
        'Native failure recording also failed: RuntimeError: secondary recorder rejection']


def test_partial_line_preserved_and_not_treated_as_committed(tmp_path):
    path = tmp_path / "edges.jsonl"
    row = {"schema": "logistics.native_edge.v1", "phase": "begin", "physics_tick": 6}
    path.write_bytes((json.dumps(row) + "\n").encode() + b'{"phase":"applied"')
    result = read_committed_prefix(path)
    assert not result["committed"]
    assert {item["reason"] for item in result["uncertain_tail"]} == {
        "partial_jsonl_line", "uncommitted_native_edge"}


def test_reset_cannot_append_new_world_to_attached_journal():
    native = bare_backend()
    native._closed = False
    native.set_native_edge_sink(lambda row: None)
    with pytest.raises(ValueError, match="Detach native journal"):
        native.reset()


def test_canonical_trace_binds_actual_edges_and_hides_private_state():
    native = bare_backend()
    native._native_boundary_state = lambda: {"physics": {"time": native.time,
        "qpos": [1., 2., 3., 1., 0., 0., 0., .25], "qvel": [0.] * 7,
        "objects": {"private_parcel": {"position": [1., 0., 0.], "barcode": "secret"}},
        "logistics_cycle": {"events": []}}, "controller": {"private": "state"}}
    trace = NativeSortingTrace("attempt", branch_epoch=3)
    native.set_native_edge_sink(trace)
    native._submit_native_tick([2.], [1.], control_boundary=False)
    native._submit_native_tick([3.], [1.5], control_boundary=True)
    assert trace.complete()
    assert len(trace.observations) == 3
    assert trace.actions[0]["requested"] == {"joint_efforts": [2.]}
    assert trace.actions[0]["applied"] == {"joint_efforts": [1.]}
    check_action_alignment(trace.actions, observations=trace.observations, events=trace.events)
    for row in trace.observations:
        assert row["robot_observable"] == {"joint_positions": [.25], "joint_velocities": [0.]}
        privacy_gate([{"channel": "robot_observable", "payload": row["robot_observable"]}])


def test_trace_rejects_missing_physics_tick_and_never_fills_gap():
    trace = NativeSortingTrace("attempt")
    state = {"physics": {"time": 0., "qpos": [0.] * 8, "qvel": [0.] * 7}}
    trace({"phase": "begin", "physics_tick": 0, "pre": state,
        "requested": {"joint_efforts": [1.]}, "clipped": {"joint_efforts": [1.]}, "source": "test"})
    trace({"phase": "applied", "physics_tick": 0, "applied": {"joint_efforts": [1.]}})
    trace({"phase": "commit", "physics_tick": 0, "physics_tick_end": 1,
           "post": {"physics": {**state["physics"], "time": .01}}})
    with pytest.raises(RuntimeError, match="unrecorded physics interval"):
        trace({"phase": "begin", "physics_tick": 2, "pre": state})


def test_actual_policy_media_is_detached_and_contains_no_semantics_or_truth_map():
    backend = object.__new__(IsaacSortingBackend)
    frame = SimpleNamespace(rgb=np.ones((2, 3, 3), dtype=np.uint8),
        depth=np.ones((2, 3)), intrinsics=np.eye(3), time=10.,
        labels=np.ones((2, 3), dtype=np.int32), world_camera=np.eye(4), navigation={"private": True})
    backend.native = SimpleNamespace(snapshot=lambda: frame, time=10.,
        settings=SimpleNamespace(physics=SimpleNamespace(timestep=.01)), _camera_local=np.eye(4),
        label_ids={"parcel": 1}, manifest={"objects": {"parcel": {}}, "robot": {"camera_prim": "/World/Robot/torso_link/ego"}},
        evaluation_state=lambda: {"qpos": [0.] * 8, "qvel": [0.] * 7})
    backend.task_id, backend.target = "physical_sorting_v2", None
    backend.frames, backend.depth_frames, backend.deliveries = [], [], []
    backend.semantic_frames, backend.evaluator_visibility = [], []
    trace = NativeSortingTrace("policy_attempt")
    observed = backend._capture_media(trace, delivered=True)
    assert "labels" not in observed and "navigation" not in observed
    assert "world_camera" not in observed
    observed["rgb"][:] = 250
    observed["depth"][:] = 42.
    assert np.all(backend.frames[0][1] == 1)
    assert np.all(backend.depth_frames[0][1] == 1)
    assert backend.deliveries[0]["delivered_to_control"] is True
    assert backend.deliveries[0]["physics_tick"] == 1000


def test_public_job_instruction_only_discloses_operator_target_barcode():
    backend=IsaacSortingBackend.__new__(IsaacSortingBackend)
    backend.task_id,backend.target='physical_sorting_single_v2','selected'
    backend.native=SimpleNamespace(manifest={'objects':{
        'selected':{'initial_position':[1,2,3],'barcode':{'value':'1234567890123','normal_local':[0,0,1]}},
        'other_private':{'barcode':{'value':'PRIVATE_OTHER_BARCODE'}}}})
    job=backend._public_job_instruction()
    assert job=={'task_id':'physical_sorting_single_v2','operation':'sort_single_parcel','target_id':'selected','target_barcode':'1234567890123'}
    assert 'initial_position' not in repr(job) and 'PRIVATE_OTHER_BARCODE' not in repr(job)
    backend.target=None;backend.task_id='physical_sorting_v2'
    assert backend._public_job_instruction()=={'task_id':'physical_sorting_v2','operation':'clear_supply_trough'}
