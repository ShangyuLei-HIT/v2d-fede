"""Real-grid CPU checks for bounded negative routing and reverse safety."""

import copy
from itertools import pairwise

import pytest

from fede.eal import tiago_exchange_policy as policy


@pytest.fixture
def pocket():
    """A free inner grid component surrounded by four inflated walls."""
    return {
        "bounds_xy": [[-1, -1], [1, 1]],
        "obstacles": [
            {"id": "west", "center_xyz": [-.34, 0, 0], "dimensions_xyz": [.1, .9, 1]},
            {"id": "east", "center_xyz": [.34, 0, 0], "dimensions_xyz": [.1, .9, 1]},
            {"id": "north", "center_xyz": [0, .34, 0], "dimensions_xyz": [.9, .1, 1]},
            {"id": "south", "center_xyz": [0, -.34, 0], "dimensions_xyz": [.9, .1, 1]},
        ],
    }


@pytest.fixture
def heap_pops(monkeypatch):
    original = policy.heapq.heappop
    calls = []

    def counted(queue):
        calls.append(None)
        return original(queue)

    monkeypatch.setattr(policy.heapq, "heappop", counted)
    return calls


def exhausted(navigation, cache, *, start=(.75, 0), goal=(0, 0), **options):
    options = {"radius": .05, "resolution": .25, **options}
    with pytest.raises(ValueError, match="no collision-free public-grid route"):
        policy.astar_path(start, goal, navigation, search_from_goal=True,
                          _negative_grid_cache=cache, **options)


class NoCacheLookup(dict):
    def get(self, *args):
        raise AssertionError("cache consulted before original exact checks or reverse guard")


def test_exhausted_graph_is_reused_for_distinct_exact_goal_in_same_cell(pocket, heap_pops):
    cache = {}
    exhausted(pocket, cache)
    assert len(cache) == 1 and heap_pops
    heap_pops.clear()
    exhausted(pocket, cache, goal=(.01, 0))
    assert not heap_pops and len(cache) == 1


def test_exact_direct_path_precedes_negative_lookup(pocket):
    route = policy.astar_path([.75, -.3], [.75, .3], pocket, radius=.05,
                              resolution=.25, search_from_goal=True,
                              _negative_grid_cache=NoCacheLookup())
    assert route == [[.75, -.3], [.75, .3]]


def test_same_cell_goal_still_passes_original_exact_endpoint_check(pocket, heap_pops):
    cache = {}
    exhausted(pocket, cache)
    heap_pops.clear()
    # Both goals round to [0, 0], but this exact point intersects the wall.
    with pytest.raises(ValueError, match="intersects the inflated public layout"):
        policy.astar_path([.75, 0], [.12, .11], pocket, radius=.05,
                          resolution=.25, search_from_goal=True,
                          _negative_grid_cache=NoCacheLookup(cache))
    assert not heap_pops


@pytest.mark.parametrize("changed", ["map", "radius", "resolution", "ignored_ids", "search_cell"])
def test_changed_graph_or_search_identity_is_not_a_cached_failure(pocket, heap_pops, changed):
    cache = {}
    exhausted(pocket, cache)
    navigation = copy.deepcopy(pocket)
    options = {}
    if changed == "map":
        navigation["obstacles"][1]["center_xyz"][0] = .35
    elif changed == "radius":
        options["radius"] = .06
    elif changed == "resolution":
        options["resolution"] = .24
    elif changed == "ignored_ids":
        options["ignore_obstacle_ids"] = ["absent_fixture"]
    else:
        options["start"] = (.75, .5)
    heap_pops.clear()
    exhausted(navigation, cache, **options)
    assert heap_pops and len(cache) == 2


def test_negative_capacity_is_256_with_fifo_eviction(pocket, heap_pops):
    cache = {}
    for revision in range(257):
        navigation = copy.deepcopy(pocket)
        navigation["map_revision"] = revision
        heap_pops.clear()
        exhausted(navigation, cache)
        assert heap_pops and len(cache) <= 256
    assert len(cache) == 256
    navigation["map_revision"] = 1
    heap_pops.clear()
    exhausted(navigation, cache)
    assert not heap_pops  # The next-oldest proof is still present.
    navigation["map_revision"] = 0
    exhausted(navigation, cache)
    assert heap_pops and len(cache) == 256  # The oldest proof was evicted.


def test_original_200000_node_budget_unknown_is_never_cached(pocket, heap_pops):
    navigation = copy.deepcopy(pocket)
    navigation["bounds_xy"] = [[-18, -17], [18, 17]]
    cache = {}
    # The reverse search starts in the large exterior component, while the
    # original start is in the sealed inner pocket. Exercise the production
    # 200000 occupancy limit directly; do not lower or monkeypatch its budget.
    with pytest.raises(ValueError, match="exceeds its finite node budget"):
        policy.astar_path([0, 0], [4, 0], navigation, radius=.05,
                          resolution=.03, search_from_goal=True,
                          _negative_grid_cache=cache)
    assert heap_pops and not cache


def test_reverse_success_keeps_exact_endpoints_and_original_segment_clearance():
    navigation = {
        "bounds_xy": [[-2, -2], [2, 2]],
        "obstacles": [{"center_xyz": [0, 0, 0], "dimensions_xyz": [.4, 1, 1]}],
    }
    cache = {}
    route = policy.astar_path([-1, 0], [1, 0], navigation, radius=.1,
                              resolution=.1, search_from_goal=True,
                              _negative_grid_cache=cache)
    assert len(route) > 2 and route[0] == [-1, 0] and route[-1] == [1, 0]
    assert not cache
    for begin, end in pairwise(route):
        assert len(policy.astar_path(begin, end, navigation, radius=.1, resolution=.1)) == 2


def test_blocked_snapped_begin_keeps_original_special_start_search():
    navigation = {
        "bounds_xy": [[0, 0], [2, 2]],
        "obstacles": [
            {"center_xyz": [.5, .5, 0], "dimensions_xyz": [.3, .3, 1]},
            {"center_xyz": [1.1, 1, 0], "dimensions_xyz": [.1, .3, 1]},
        ],
    }
    with pytest.raises(ValueError, match="intersects the inflated public layout"):
        policy.astar_path([.8, .4], [.8, .4], navigation, radius=.1, resolution=.2)
    original = policy.astar_path([.89, .5], [1.6, 1.5], navigation,
                                 radius=.1, resolution=.2)
    guarded = policy.astar_path([.89, .5], [1.6, 1.5], navigation,
                                radius=.1, resolution=.2, search_from_goal=True,
                                _negative_grid_cache=NoCacheLookup())
    assert len(original) > 2 and guarded == original


def test_legacy_search_does_not_use_or_populate_reverse_cache(pocket, heap_pops):
    cache = NoCacheLookup()
    for _ in range(2):
        heap_pops.clear()
        with pytest.raises(ValueError, match="no collision-free public-grid route"):
            policy.astar_path([.75, 0], [0, 0], pocket, radius=.05,
                              resolution=.25, _negative_grid_cache=cache)
        assert heap_pops and not cache


@pytest.mark.parametrize("value", [1, None, "reverse"])
def test_reverse_direction_requires_boolean(value):
    with pytest.raises(ValueError, match="explicit boolean"):
        policy.astar_path([0, 0], [1, 0], {}, search_from_goal=value)


@pytest.mark.parametrize("value", [[], ()])
def test_private_cache_rejects_non_dictionary(value):
    with pytest.raises(ValueError, match="private dict or None"):
        policy.astar_path([0, 0], [1, 0], {}, _negative_grid_cache=value)
