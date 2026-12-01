from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from fede.eal.batch import derive_seed, plan_matrix
from fede.eal.scenes.random import NamedStreams, derive_stream_seed, named_streams, seed32

IDENTITY = {"task": "tote_exchange", "embodiment": "pal_tiago_dual", "split": "dev", "episode_seed": 23002}


def test_named_streams_survive_new_process_and_hash_salt():
    code = "import json; from fede.eal.scenes.random import named_streams; print(json.dumps(named_streams(**" + repr(IDENTITY) + "), sort_keys=True))"
    receipts = []
    for salt in ("1", "594"):
        env = dict(os.environ, PYTHONHASHSEED=salt)
        receipts.append(json.loads(subprocess.check_output([sys.executable, "-c", code], env=env)))
    assert receipts == [named_streams(**IDENTITY)] * 2


def test_scene_seed_candidate_and_stream_are_all_identity_inputs():
    values = {derive_stream_seed(**{**IDENTITY, "episode_seed": seed}, candidate_index=candidate,
                                 repetition=repetition, stream_name=stream)
              for seed in range(200) for candidate in range(2) for repetition in range(2)
              for stream in ("layout", "inventory", "appearance")}
    assert len(values) == 200 * 2 * 2 * 3


def test_consuming_appearance_and_render_calls_does_not_change_layout():
    left, right = NamedStreams(**IDENTITY), NamedStreams(**IDENTITY)
    for _ in range(1000):
        left.rng("appearance").random()
        left.rng("lighting").random()
    assert [left.rng("layout").random() for _ in range(20)] == [right.rng("layout").random() for _ in range(20)]
    assert left.rng("inventory").randrange(100) == right.rng("inventory").randrange(100)


def test_uint32_mapping_is_explicit_and_not_truncation():
    assert seed32(2**64 - 1) != (2**64 - 1) & 0xFFFFFFFF
    assert 0 <= seed32(2**63) < 2**32
    for invalid in (-1, 2**64, True, 1.5):
        with pytest.raises(ValueError):
            named_streams(**{**IDENTITY, "episode_seed": invalid})


def test_v1_seed_remains_byte_compatible_and_v2_includes_scene_seed():
    inputs = {"task": "task", "scene": "scene", "split": "dev", "embodiment": "fake", "initial_state": "authored", "repetition": 0}
    assert derive_seed("ns", **inputs) == 11667948290962309572
    assert derive_seed("ns", **inputs, scene_seed=908) == 11667948290962309572
    left = derive_seed("ns", **inputs, seed_policy_version="seed_policy_v2", scene_seed=1)
    right = derive_seed("ns", **inputs, seed_policy_version="seed_policy_v2", scene_seed=2)
    assert left != right
    with pytest.raises(ValueError):
        derive_seed("ns", **inputs, seed_policy_version="seed_policy_v2")


def test_v2_batch_freezes_generators_without_worker_order_dependence():
    kwargs = {"namespace": "test", "config_sha256": "sha256:cfg", "tasks": ["t1", "t2"],
                  "scenes": ["s"], "scene_seeds": [1, 2, 3], "embodiments": ["r"], "repetitions": 2,
                  "seed_policy_version": "seed_policy_v2"}
    forward = plan_matrix(**kwargs)
    reverse = plan_matrix(**{**kwargs, "scene_seeds": reversed(kwargs["scene_seeds"])})
    assert forward == reverse
    assert len({row["derived_seed"] for row in forward}) == 12
    assert all(row["seed_policy_version"] == "seed_policy_v2" for row in forward)
    legacy = plan_matrix(**{**kwargs, "seed_policy_version": "seed_policy_v1"})
    assert all("seed_policy_version" not in row for row in legacy)
