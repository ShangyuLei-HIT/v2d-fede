"""Exact contact evidence and native read cadence survive norm reuse."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.scenes.embodiments import BENCHMARK

sys.path.insert(0, str(BENCHMARK / "src"))
from logistics_benchmark.runtime.backends.isaac import IsaacBackend, PhysicsInvalid


def backend_for(matrix):
    class Core:
        def __init__(self):
            self.reads = []

        def get_world_pose(self):
            self.reads.append("pose")
            return np.array([1., 2., 3.]), np.array([1., 0., 0., 0.])

        def get_linear_velocity(self):
            self.reads.append("linear")
            return np.array([.1, .2, .3])

        def get_angular_velocity(self):
            self.reads.append("angular")
            return np.array([.4, .5, .6])

    class View:
        def __init__(self):
            self.matrix = matrix
            self.reads = []

        def get_contact_force_matrix(self, dt):
            self.reads.append(dt)
            return self.matrix

    backend = IsaacBackend.__new__(IsaacBackend)
    core, view = Core(), View()
    backend._views, backend._retired = {"parcel": (core, view)}, set()
    backend._objects = {"parcel": {"corners_local": np.zeros((8, 3))}}
    backend._contact_categories = [
        ("/Robot/A/finger", "hand", "right"),
        ("/Robot/B/finger", "hand", "right"),
        ("/Robot/left_finger", "hand", "left"),
        ("/Feed/one", "support", "feed"),
        ("/Feed/two", "support", "feed"),
        ("/Robot/torso", "robot", "torso"),
        ("/Parcel", "object", "parcel"),
        ("/Other", "object", "other"),
    ]
    backend._fixture_parts = {}
    backend.settings = SimpleNamespace(physics=SimpleNamespace(timestep=.001))
    backend._valid = True
    return backend, core, view


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("actors", [0, 1, 3, 17])
@pytest.mark.parametrize("strided", [False, True])
def test_force_columns_and_merged_actors_retain_exact_original_reductions(dtype, actors, strided):
    rng = np.random.default_rng(1947)
    matrix = rng.normal(size=(actors, 8, 6 if strided else 3)).astype(dtype)
    if strided:
        matrix = matrix[..., ::2]
    backend, core, view = backend_for(matrix)
    row = backend._object_states()["parcel"]
    # The original scalar-per-filter formula is the numerical reference.
    forces = [float(np.linalg.norm(matrix[:, index, :], axis=1).sum()) for index in range(8)]
    assert row["hand_link_force_n"] == {"finger": forces[0] + forces[1], "left_finger": forces[2]}
    vector = np.asarray([0., 0., 0.]) + matrix[:, 0, :].sum(axis=0)
    vector = np.asarray(vector.tolist()) + matrix[:, 1, :].sum(axis=0)
    assert row["hand_link_force_xyz_n"]["finger"] == vector.tolist()
    assert row["hand_force_n"] == {"left": forces[2], "right": forces[0] + forces[1]}
    assert row["robot_force_n"] == forces[5]
    assert row["support_force_n"] == ({"feed": forces[3] + forces[4]} if actors else {})
    assert row["object_contacts"] == (["other"] if actors else [])
    assert row["hand_link_force_evidence"]["rigid_actor_paths"]["finger"] == ["/Robot/A/finger", "/Robot/B/finger"]
    assert core.reads == ["pose", "linear", "angular"] and view.reads == [.001]
    # No state is cached: a later native matrix remains a new observation.
    view.matrix = np.zeros_like(matrix)
    assert backend._object_states()["parcel"]["robot_force_n"] == 0.
    assert view.reads == [.001, .001]
    backend._retired.add("parcel")
    assert backend._object_states() == {}
    assert view.reads == [.001, .001]


def test_contact_threshold_and_observed_zero_keep_their_original_meaning():
    matrix = np.zeros((3, 8, 3))
    matrix[0, 0, 0] = 1e-5
    matrix[0, 2, 0] = np.nextafter(1e-5, float("inf"))
    backend, _, _ = backend_for(matrix)
    row = backend._object_states()["parcel"]
    assert row["hand_contacts"] == ["left"]
    assert row["hand_force_n"]["right"] == 0.
    assert row["hand_link_force_n"]["finger"] == 1e-5
    assert row["hand_link_force_n"]["left_finger"] > 1e-5


@pytest.mark.parametrize("matrix", [np.full((1, 8, 3), np.nan), np.full((1, 8, 3), np.inf),
                                   np.zeros((1, 7, 3)), np.zeros((8, 3))])
def test_invalid_native_evidence_still_fails_closed(matrix):
    backend, _, view = backend_for(matrix)
    with pytest.raises(PhysicsInvalid, match="contact-force evidence is unavailable"):
        backend._object_states()
    assert backend._valid is False and view.reads == [.001]
