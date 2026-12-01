"""Continuous program composition must preserve live observations and identity."""
import copy
import math
import json
from pathlib import Path
import pytest

from fede.eal.tiago_full_shelf_policy import FullShelfTiagoPolicy, safe_scan_departure


class Controller:
    def __init__(self, profile, layout, phases, trace):
        self.phases, self.status, self.failure_reason = phases, "pending", None

    def __call__(self, actor, public):
        self.status = "complete"
        return {"terminal": {"operation": "confirm", "transaction_id": self.phases[0]["transaction_id"]}}


def fixture():
    targets = [{"slot_id": f"slot{i}", "old_bin_id": f"old{i}", "spare_bin_ids": [f"spare{i}"],
                "reserve_id": "reserve", "product_ids": [], "destination_id": f"destination{i}",
                "terminal_id": "terminal"} for i in range(2)]
    public = {"scene_id": "scene", "episode_seed": 1, "goal": {"targets": targets},
              "workcell": {"navigation": {"spawn_xyz": [0, 0, 0]}, "nominal_totes": [
                  {"id": "spare0", "position_xyz": [0, 0, .3]}, {"id": "spare1", "position_xyz": [0, 0, .7]}]}}
    calls = []
    def builder(task, profile):
        calls.append(copy.deepcopy(task))
        return [{"op": "confirm", "transaction_id": "seed1"}]
    controller = FullShelfTiagoPolicy({"joint_groups": {"wheels": ["left", "right"]}},
        {"hold_ticks": 6}, builder, controller_factory=Controller)
    return public, calls, controller


def test_upper_spare_first_next_target_uses_actual_odometry_and_distinct_transaction():
    public, calls, controller = fixture()
    original = copy.deepcopy(public)
    actor = {"odometry": {"position_xyz": [1, 2, 0]}, "terminal_results": []}
    first = controller(actor, public)
    assert calls[0]["goal"]["slot_id"] == "slot1"
    assert calls[0]["workcell"]["navigation"]["spawn_xyz"] == [1, 2, 0]
    actor["terminal_results"].append({"type": "confirm", "accepted": True,
                                     "slot_id": "slot1", "old_bin_id": "old1", "new_bin_id": "spare1"})
    actor["odometry"]["position_xyz"] = [3, 4, 0]
    second = controller(actor, public)
    assert calls[1]["goal"]["slot_id"] == "slot0"
    assert calls[1]["workcell"]["navigation"]["spawn_xyz"] == [3, 4, 0]
    assert first["terminal"]["transaction_id"] != second["terminal"]["transaction_id"]
    assert controller.completed_slots == ["slot1"]
    assert original == public


def test_no_registration_or_failed_controller_cannot_advance_roster():
    public, calls, controller = fixture()
    actor = {"odometry": {"position_xyz": [1, 2, 0]}, "terminal_results": []}
    controller(actor, public)
    assert controller(actor, public) is None
    assert controller.status == "failed" and len(calls) == 1


def test_delivery_rear_row_is_filled_before_front_row_preserving_stack_access():
    public, calls, controller = fixture()
    for i in range(2, 4):
        target = copy.deepcopy(public["goal"]["targets"][i - 2])
        for key, prefix in (("slot_id", "slot"), ("old_bin_id", "old"),
                            ("destination_id", "destination")):
            target[key] = prefix + str(i)
        target["spare_bin_ids"] = ["spare" + str(i)]
        public["goal"]["targets"].append(target)
        public["workcell"]["nominal_totes"].append(
            {"id": "spare" + str(i), "position_xyz": [1., 0., .3 if i == 2 else .7]})
    for i, target in enumerate(public["goal"]["targets"]):
        target["reserve_id"] = "front_stack" if i < 2 else "rear_stack"
    public["workcell"]["regions"] = {
        "destination" + str(i): {"support_prim_path": "/Table", "center_xyz": [i % 2, 1. if i >= 2 else 0., 1.],
                                 "support_yaw_rad": 0., "yaw_rad": math.pi if i >= 2 else 0.}
        for i in range(4)}
    actor = {"odometry": {"position_xyz": [0, 0, 0]}, "terminal_results": []}
    for expected in (3, 2, 1, 0):
        controller(actor, public)
        assert calls[-1]["goal"]["slot_id"] == "slot" + str(expected)
        actor["terminal_results"].append({"type": "confirm", "accepted": True,
            "slot_id": "slot" + str(expected), "old_bin_id": "old" + str(expected),
            "new_bin_id": "spare" + str(expected)})
    assert controller(actor, public) is None
    assert controller.completed_slots == ["slot3", "slot2", "slot1", "slot0"]


def scan_departure_fixture():
    return json.loads((Path(__file__).parent / 'fixtures/tiago_full_shelf_scan_departure.json').read_text())


def test_actual_scan_stations_need_safe_departure_without_removing_obstacles():
    from fede.eal.tiago_exchange_policy import astar_path

    data=scan_departure_fixture();navigation=data['navigation'];original=copy.deepcopy(navigation)
    for start in data['scan_origins']:
        with pytest.raises(ValueError,match='inflated public layout'):
            astar_path(start,start,navigation,radius=.75,resolution=.03)
        selected=safe_scan_departure(navigation,start)
        assert selected['radius_m']==.62 and selected['next_program_radius_m']==.75
        assert selected['stop_reserve_m']==.08 and selected['map_guard_m']==.015
        assert selected['ignored_obstacle_ids']==[] and selected['route_length_m']<=2.
        assert math.dist(start,selected['waypoint_xy'])<=1.2
        astar_path(start,selected['waypoint_xy'],navigation,radius=.62,resolution=.03)
        astar_path(selected['waypoint_xy'],selected['waypoint_xy'],navigation,radius=.83,resolution=.03)
    assert navigation==original


def test_scan_departure_does_not_move_when_clear_or_escape_invalid_scan_footprint():
    assert safe_scan_departure({},[0.,0.]) is None
    with pytest.raises(ValueError,match='no bounded safe'):
        safe_scan_departure({'bounds_xy':[[-1.,-.7],[1.,.7]]},[0.,0.])
    with pytest.raises(ValueError,match='inflated public layout'):
        safe_scan_departure({'obstacles':[{'id':'actual_solid','center_xyz':[0.,0.,1.],
            'dimensions_xyz':[.1,.1,2.]}]},[0.,0.])


def test_connector_runs_only_after_matching_confirmation_and_defers_next_target():
    public,calls,controller=fixture();data=scan_departure_fixture()
    public['workcell']['navigation']=data['navigation']
    actor={'odometry':{'position_xyz':[*data['scan_origins'][0],0.]},'terminal_results':[]}
    created=[]
    class RecordingController(Controller):
        def __init__(self,profile,layout,phases,trace):
            super().__init__(profile,layout,phases,trace);created.append(self)
        def __call__(self,actor,public):
            self.status='complete'
            return {'synthetic_controller_phase':self.phases[0]['op']}
    controller.controller_factory=RecordingController
    controller(actor,public)
    assert len(created)==1 and controller.target_index==0
    actor['terminal_results'].append({'type':'confirm','accepted':True,
        'slot_id':'slot1','old_bin_id':'old1','new_bin_id':'spare1'})
    command=controller(actor,public)
    assert command['synthetic_controller_phase']=='navigate'
    assert controller.controller_role=='registered_scan_departure'
    assert len(calls)==1 and controller.target_index==1 and controller.completed_slots==['slot1']
    connector=created[-1].phases[0]
    assert connector['carry_radius_m']==.62 and 'terminal' not in command
    assert connector['name']=='registered_scan_departure_for_next_slot'
    assert all(p['op'] not in {'read_label','scan_exchange','confirm'} for p in created[-1].phases)
    # A synthetic measured arrival drives this CPU lifecycle test only. The
    # production controller requires real native odometry for this transition.
    actor['odometry']['position_xyz']=[*connector['xy'],0.]
    controller(actor,public)
    assert len(calls)==2 and calls[-1]['goal']['slot_id']=='slot0'
    assert calls[-1]['workcell']['navigation']['spawn_xyz']==actor['odometry']['position_xyz']
    assert controller.completed_slots==['slot1']
