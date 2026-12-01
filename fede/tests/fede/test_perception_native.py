from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from robotwin_worker.perceived import CameraPoseSource, PerceivedNativeActor
from robotwin_worker.task_runtime import RoboTwinTaskRuntime

from fede.perception import PerceptionUnavailable, estimate_point_cloud_pose


def test_pca_rotation_is_proper_and_no_points_fails_closed():
    points = np.random.default_rng(2).normal(size=(100, 3)) * [3, 2, 1]
    matrix, receipt = estimate_point_cloud_pose(points)
    assert np.linalg.det(matrix[:3, :3]) == pytest.approx(1)
    assert receipt["p2_accesses"] == 0
    with pytest.raises(PerceptionUnavailable):
        estimate_point_cloud_pose(points[:2])


def test_camera_uses_raw_full_width_actor_ids_and_gl_position(monkeypatch):
    import sys

    matrix_seen = []
    monkeypatch.setitem(sys.modules, "sapien", SimpleNamespace(Pose=lambda p, q: (p, q)))
    monkeypatch.setitem(
        sys.modules,
        "transforms3d",
        SimpleNamespace(quaternions=SimpleNamespace(mat2quat=lambda matrix: [1, 0, 0, 0])),
    )
    labels = np.zeros((4, 4, 4), dtype=np.uint32)
    labels[..., 1] = 400
    positions = np.zeros((4, 4, 4), dtype=float)
    positions[..., 0], positions[..., 1] = np.meshgrid(np.arange(4), np.arange(4))
    positions[..., 2] = -2
    transform = np.eye(4)
    transform[:3, 3] = [10, 0, 0]
    camera = SimpleNamespace(
        get_picture=lambda key: labels if key == "Segmentation" else positions,
        get_model_matrix=lambda: transform,
    )
    manager = SimpleNamespace(
        static_camera_list=[camera], static_camera_name=["head_camera"], update_picture=lambda: None
    )
    runtime = SimpleNamespace(
        tick=0, task=SimpleNamespace(cameras=manager, _update_render=lambda: None)
    )
    source = CameraPoseSource(runtime)
    p, _q = source.pose((400,), "block")
    matrix_seen.append(p)
    np.testing.assert_allclose(p, [11.5, 1.5, -2])
    with pytest.raises(PerceptionUnavailable):
        source.pose((144,), "wrong_truncated_id")
    assert source.observations[0]["p2_accesses"] == 0


def test_native_proxy_never_calls_oracle_pose():
    class Original:
        actor = SimpleNamespace(per_scene_id=407)

        def __init__(self):
            self.config = {"scale": [1, 1, 1]}
            self.POINTS = {}

        def get_pose(self):
            raise AssertionError("oracle read")

    source = SimpleNamespace(pose=lambda ids, name: (ids, name))
    proxy = PerceivedNativeActor(Original(), source, "cube")
    assert proxy.get_pose() == ((407,), "cube")
    with pytest.raises(PerceptionUnavailable):
        proxy.get_qpos()


def test_public_task_info_excludes_current_code(tmp_path):
    path = tmp_path / "code_gen"
    path.mkdir()
    (path / "task_info.py").write_text(
        "TASK = {'task_name': 'cube', 'task_description': 'stack cube', 'current_code': 'expert_secret', 'actor_list': ['cube']}\n"
    )
    info = RoboTwinTaskRuntime(tmp_path).public_task_info("cube")
    assert info["task_description"] == "stack cube"
    assert "current_code" not in info
