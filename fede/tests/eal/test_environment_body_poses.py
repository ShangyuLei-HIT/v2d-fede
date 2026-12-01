"""Read-only machine pose tensors; CPU doubles are not native task proof."""
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.environment_actuators import bind_environment_body_paths, read_environment_body_poses


def native_double():
    names = ["Anchor", "deck", "negative_rear", "negative_front", "positive_rear", "positive_front"]
    paths = {name: "/World/Machine/" + name for name in names}
    values = np.zeros((1, len(names), 7), dtype=np.float32)
    values[0, :, 0] = np.arange(len(names))
    values[0, :, 6] = 1.
    calls = []

    def read():
        calls.append("get_link_transforms")
        return values

    view = SimpleNamespace(body_names=names, is_physics_handle_valid=lambda: True,
                           _physics_view=SimpleNamespace(get_link_transforms=read))
    return SimpleNamespace(_articulation_view=view), paths, values, calls


def test_all_six_actual_link_rows_keep_their_exact_body_binding_and_native_dtype():
    actuation, paths, values, calls = native_double()
    result = read_environment_body_poses(actuation, paths)
    assert calls == ["get_link_transforms"]
    assert set(result) == set(paths.values())
    for index, name in enumerate(paths):
        row = result[paths[name]]
        assert row["position"] == [float(index), 0., 0.]
        assert row["quaternion_xyzw"] == [0., 0., 0., 1.]
        assert row["native_dtype"] == "float32"
        assert row["source"] == "active_PhysX_articulation_link_transform_tensors"
    result[paths["deck"]]["position"][0] = 999
    assert values[0, 1, 0] == 1.


@pytest.mark.parametrize("fault", ["missing_binding", "wrong_name", "invalid_handle", "duplicate_names",
                                  "bad_shape", "bad_dtype", "nan", "bad_quaternion"])
def test_missing_or_unusable_native_pose_fails_without_an_authored_fallback(fault):
    actuation, paths, values, calls = native_double()
    if fault == "missing_binding": del paths["deck"]
    elif fault == "wrong_name": paths["deck"] = "/World/Machine/other"
    elif fault == "invalid_handle": actuation._articulation_view.is_physics_handle_valid = lambda: False
    elif fault == "duplicate_names": actuation._articulation_view.body_names[-1] = "deck"
    elif fault == "bad_shape": actuation._articulation_view._physics_view.get_link_transforms = lambda: values[0]
    elif fault == "bad_dtype": actuation._articulation_view._physics_view.get_link_transforms = lambda: values.astype(np.float16)
    elif fault == "nan": values[0, 1, 0] = np.nan
    else: values[0, 1, 6] = 0.
    with pytest.raises(ValueError):
        read_environment_body_poses(actuation, paths)


def test_source_rigid_body_binding_requires_unique_actual_names_and_complete_coverage():
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Machine")
    for path in ("/World/Machine/Anchor", "/World/Machine/deck", "/World/Machine/Guides/negative_rear"):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, path).GetPrim())
    names = ["Anchor", "deck", "negative_rear"]
    result = bind_environment_body_paths(stage, "/World/Machine", names)
    assert result["negative_rear"] == "/World/Machine/Guides/negative_rear"
    with pytest.raises(ValueError, match="differ"):
        bind_environment_body_paths(stage, "/World/Machine", names[:-1])
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, "/World/Machine/Other/deck").GetPrim())
    with pytest.raises(ValueError, match="ambiguous"):
        bind_environment_body_paths(stage, "/World/Machine", names)
