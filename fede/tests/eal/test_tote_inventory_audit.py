"""Inventory beyond task cargo must be measured, compared, and event-accounted."""

import copy

from fede.eal.tasks.tote_inventory_audit import audit_inventory_stream, compare_inventory_replay


def fixture():
    manifest = {
        "bins": [{"id": "target"}, {"id": "other"}],
        "products": [
            {"id": "task_parcel", "belongs_to": "target", "half_extents_xyz": [0.1, 0.1, 0.1]}
        ],
        "inventory_products": [
            {"id": "other_parcel", "belongs_to": "other", "half_extents_xyz": [0.1, 0.1, 0.1]}
        ],
        "bin_geometry": {
            b: {"interior_half_extents": [0.3, 0.2, 0.2]} for b in ("target", "other")
        },
    }

    def state(position):
        return {
            "position": position,
            "quaternion_xyzw": [0, 0, 0, 1],
            "linear_velocity": [0, 0, 0],
            "angular_velocity": [0, 0, 0],
        }

    row = {
        "sample_id": "s0",
        "local_tick": 0,
        "physics_tick": 600,
        "sim_time": 5.0,
        "robot_observable": {},
        "world_fact": {
            "tote_exchange": {
                "bins": {"target": state([0, 0, 1]), "other": state([2, 0, 1])},
                "products": {"task_parcel": state([0, 0, 1])},
            },
            "inventory_products": {"other_parcel": state([2, 0, 1])},
        },
    }
    rows = [copy.deepcopy(row) for _ in range(3)]
    for index, row in enumerate(rows):
        row.update(
            sample_id=f"s{index}",
            local_tick=index * 6,
            physics_tick=600 + index * 6,
            sim_time=5 + index * 0.05,
        )
    return manifest, rows


def test_non_target_drop_is_never_silently_omitted():
    manifest, rows = fixture()
    rows[1]["world_fact"]["inventory_products"]["other_parcel"]["position"][2] = 0.1
    report = audit_inventory_stream(manifest, rows, [])
    assert not report["passed"] and len(report["original_eal_missing_inventory_events"]) == 2
    assert [e["kind"] for e in report["derived_inventory_events"]] == ["drop", "product_recovered"]
    recorded = [
        {"kind": "drop", "entities": ["other_parcel"], "start_tick": 6},
        {"kind": "product_recovered", "entities": ["other_parcel"], "start_tick": 12},
    ]
    assert audit_inventory_stream(manifest, rows, recorded)["passed"]


def test_missing_inventory_native_readback_fails_and_replay_compares_background():
    manifest, rows = fixture()
    changed = copy.deepcopy(rows)
    changed[-1]["world_fact"]["inventory_products"]["other_parcel"]["position"][0] += 0.003
    assert not compare_inventory_replay(manifest, rows, changed)["passed"]
    del changed[0]["world_fact"]["inventory_products"]["other_parcel"]
    assert not audit_inventory_stream(manifest, changed)["passed"]
