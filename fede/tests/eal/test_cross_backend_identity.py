from __future__ import annotations

from types import SimpleNamespace

import pytest

from fede.eal.backends.isaac_sorting import IsaacSortingBackend
from fede.eal.backends.isaac_tote import AdapterError, IsaacToteBackend


class _SortingNative:
    stage_file = __file__
    manifest = {"robot": {"embodiment": "g1_dex3"}}

    def set_native_edge_sink(self, *_): pass
    def _submit_native_tick(self, *_): pass
    def evaluation_state(self): return {"physics": {}}
    def replay_native_effort(self, *_): pass
    def advance(self, *_): pass
    def reset(self): pass

    class controller:
        control_mode = "articulation_joint_efforts"


def test_sorting_backend_rejects_scene_native_robot_mismatch():
    with pytest.raises(AdapterError, match="scene robot differs"):
        IsaacSortingBackend(
            _SortingNative(),
            scene_manifest={"embodiment": {"id": "pal_tiago_dual"}},
        )


def test_sorting_backend_allows_legacy_native_manifest_without_robot_id():
    native = _SortingNative()
    native.manifest = {"robot": {}}
    backend = IsaacSortingBackend(
        native,
        scene_manifest={"embodiment": {"id": "g1_dex3"}},
    )
    assert backend.scene_manifest["embodiment"]["id"] == "g1_dex3"
