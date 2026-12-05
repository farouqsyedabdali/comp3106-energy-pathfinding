import math

import pytest

from src.algorithms import (
    astar_search,
    dijkstra_search,
    greedy_best_first_search,
)
from src.environment import Environment
from src.heuristics import (
    c_terr,
    composite_heuristic,
    estimate_required_energy,
    h_octile,
    p_battery,
    select_target,
)


def _flat_environment(width=20, height=12):
    env = Environment(
        width=width,
        height=height,
        seed=42,
        obstacle_density=0.0,
        num_hazards=0,
    )
    env.elevation.fill(0.0)
    env.friction.fill(1.0)
    env.obstacles.fill(False)
    return env


@pytest.mark.parametrize(
    ("u", "v", "expected"),
    [
        ((0, 0), (3, 0), 3.0),
        ((0, 0), (2, 2), 2.0 * math.sqrt(2.0)),
        ((1, 2), (5, 5), 4.0 + 3.0 * (math.sqrt(2.0) - 1.0)),
    ],
)
def test_h_octile_exact_values(u, v, expected):
    assert h_octile(u, v) == pytest.approx(expected)


def test_battery_penalty_increases_nonlinearly_near_critical_energy():
    high = p_battery(90.0, 100.0, 20.0)
    middle = p_battery(40.0, 100.0, 20.0)
    near_critical = p_battery(21.0, 100.0, 20.0)

    assert high < middle < near_critical
    assert near_critical / middle > middle / high
    assert p_battery(20.0, 100.0, 20.0) == pytest.approx(1e10)
    assert math.isfinite(p_battery(20.0, 100.0, 20.0))


def test_select_target_switches_to_nearest_reachable_depot_when_energy_is_low():
    env = _flat_environment()
    current = (1, 1)
    goal = (12, 1)
    env.depots = [(5, 1), (3, 1), (1, 8)]

    target, switched = select_target(env, current, 3.0, goal)

    assert target == (3, 1)
    assert switched
    assert estimate_required_energy(env, current, target) <= 3.0
    assert c_terr(env, current, goal) == 0.0


def test_select_target_keeps_goal_when_energy_is_sufficient():
    env = _flat_environment()
    env.depots = [(3, 1)]
    goal = (12, 1)

    target, switched = select_target(env, (1, 1), 20.0, goal)

    assert target == goal
    assert not switched
    assert composite_heuristic(env, (1, 1), goal, 20.0, 100.0, 10.0) > 0.0


@pytest.mark.parametrize(
    ("algorithm", "kwargs"),
    [
        (dijkstra_search, {}),
        (greedy_best_first_search, {}),
        (astar_search, {}),
    ],
)
def test_baseline_algorithms_find_valid_seeded_environment_paths(algorithm, kwargs):
    env = Environment(seed=42, obstacle_density=0.1)
    e_max = 2000.0

    result = algorithm(env, e_max=e_max, **kwargs)

    assert result.success
    assert result.path[0] == env.start
    assert result.path[-1] == env.goal
    assert result.total_cost > 0.0
    assert result.remaining_energy > 0.0
    assert result.nodes_expanded > 0
    assert result.planning_time_ms > 0.0
    assert result.replan_count == 0
    energy = e_max
    for current, following in zip(result.path, result.path[1:]):
        assert any(
            (nx, ny) == following for nx, ny, _ in env.get_neighbors(*current)
        )
        energy -= env.step_energy_cost(current, following)
        assert energy > 0.0
        if following in env.depots:
            energy = e_max
    assert energy == pytest.approx(result.remaining_energy)


def test_dijkstra_cost_is_no_greater_than_greedy_on_small_map():
    env = _flat_environment(width=14, height=10)
    env.start = (1, 1)
    env.goal = (12, 8)

    dijkstra = dijkstra_search(env, e_max=100.0, allow_depots=False)
    greedy = greedy_best_first_search(env, e_max=100.0, allow_depots=False)

    assert dijkstra.success
    assert greedy.success
    assert dijkstra.total_cost <= greedy.total_cost + 1e-12


def test_astar_recharges_at_depot_when_direct_route_exceeds_battery():
    env = _flat_environment(width=12, height=8)
    env.start = (2, 2)
    env.goal = (9, 2)
    env.depots = [(5, 2)]

    result = astar_search(
        env,
        e_max=4.1,
        e_crit=0.5,
        gamma=0.0,
        allow_depots=True,
    )

    assert result.success
    assert result.depot_visits >= 1
    assert result.path[0] == env.start
    assert result.path[-1] == env.goal


@pytest.mark.parametrize(
    "algorithm",
    [dijkstra_search, greedy_best_first_search, astar_search],
)
def test_algorithms_fail_cleanly_when_battery_cannot_cover_a_step(algorithm):
    env = _flat_environment(width=10, height=8)
    env.start = (1, 1)
    env.goal = (8, 6)

    result = algorithm(env, e_max=1.0)

    assert not result.success
    assert result.path == []
    assert result.remaining_energy == 0.0
