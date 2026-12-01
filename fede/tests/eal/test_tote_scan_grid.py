"""Offline station routes retain all fixture and exact-endpoint clearances."""
import math
from itertools import pairwise

import numpy as np
import pytest

from fede.eal.tiago_exchange_policy import obstacle_contains
from tools.tote_scan_grid import SharedScanGrid


def test_shared_tree_routes_around_rotated_fixture_without_corner_cutting():
    navigation = {'bounds_xy': [[-4., -4.], [4., 4.]], 'obstacles': [
        {'id': 'fixture', 'center_xyz': [0., 0., 0.], 'dimensions_xyz': [1.6, 2., 1.], 'yaw_degrees': 27.}]}
    grid = SharedScanGrid(navigation, radius=.62, resolution=.06)
    start = [-3., -.2]
    routes = [grid.route(start, end) for end in ([3., .1], [3., 1.])]
    assert len(grid.trees) == 1
    for route, end in zip(routes, ([3., .1], [3., 1.])):
        np.testing.assert_array_equal(route[0], start)
        np.testing.assert_array_equal(route[-1], end)
        assert sum(math.dist(a, b) for a, b in pairwise(route)) > math.dist(start, end)
        for a, b in pairwise(route):
            for point in np.linspace(a, b, 301):
                assert not obstacle_contains(point, navigation['obstacles'][0], .65)


def test_station_inside_fixture_or_disconnected_by_wall_is_rejected():
    navigation = {'bounds_xy': [[-3., -3.], [3., 3.]], 'obstacles': [
        {'id': 'wall', 'center_xyz': [0., 0., 0.], 'dimensions_xyz': [.4, 6., 1.], 'yaw_degrees': 0.}]}
    grid = SharedScanGrid(navigation)
    with pytest.raises(ValueError, match='Station intersects'):
        grid.route([-2., 0.], [0., 0.])
    with pytest.raises(ValueError, match='No public-grid'):
        grid.route([-2., 0.], [2., 0.])


def test_direct_safe_route_needs_no_search_tree():
    grid = SharedScanGrid({'bounds_xy': [[-3., -3.], [3., 3.]], 'obstacles': []})
    assert grid.route([-2., 0.], [2., 0.]) == [[-2., 0.], [2., 0.]]
    assert not grid.trees
