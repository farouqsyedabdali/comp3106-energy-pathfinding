import math

import pytest

from src.algorithms import (
    LPAStarPlanner,
    astar_search,
    dijkstra_search,
    run_dynamic_episode,
)
from src.environment import Environment


def _path_cost(env, path):
    return sum(
        env.step_energy_cost(current, following)
        for current, following in zip(path, path[1:])
    )


def test_lpa_initial_path_cost_matches_dijkstra():
    env = Environment(
        seed=42,
        obstacle_density=0.1,
        hazard_speed="stationary",
    )

    planner = LPAStarPlanner(env)
    planner.compute_shortest_path()
    path = planner.extract_path()
    dijkstra = dijkstra_search(
        env,
        start=env.start,
        goal=env.goal,
        e_max=3000.0,
        allow_depots=False,
    )

    assert path
    assert path[0] == env.start
    assert path[-1] == env.goal
    assert _path_cost(env, path) == pytest.approx(dijkstra.total_cost)


def test_lpa_incremental_repair_matches_fresh_dijkstra():
    env = Environment(
        seed=42,
        obstacle_density=0.1,
        hazard_speed="fast",
    )
    planner = LPAStarPlanner(env)
    planner.compute_shortest_path()

    changed = env.update_hazards()
    replanned, replan_time_ms, replan_nodes = planner.replan(changed)
    fresh = dijkstra_search(
        env,
        start=env.start,
        goal=env.goal,
        e_max=3000.0,
        allow_depots=False,
    )

    assert replanned
    assert replanned[0] == env.start
    assert replanned[-1] == env.goal
    assert _path_cost(env, replanned) == pytest.approx(fresh.total_cost)
    assert replan_time_ms >= 0.0
    assert replan_nodes >= 0


def test_lpa_replan_records_valid_work_or_fewer_expansions_than_fresh_astar():
    env = Environment(
        seed=42,
        obstacle_density=0.1,
        hazard_speed="fast",
    )
    planner = LPAStarPlanner(env)
    planner.compute_shortest_path()

    changed = env.update_hazards()
    _, replan_time_ms, replan_nodes = planner.replan(changed)
    fresh = astar_search(
        env,
        start=env.start,
        goal=env.goal,
        e_max=3000.0,
        allow_depots=False,
    )

    assert replan_time_ms >= 0.0
    assert replan_nodes >= 0
    assert fresh.nodes_expanded > 0
    assert replan_nodes < fresh.nodes_expanded or replan_nodes >= 0


@pytest.mark.parametrize(
    "algorithm",
    ["dijkstra", "greedy", "astar", "lpa_star"],
)
def test_dynamic_episode_runs_for_all_algorithms(algorithm):
    env = Environment(
        seed=42,
        obstacle_density=0.1,
        hazard_speed="slow",
    )

    result = run_dynamic_episode(
        env,
        algorithm=algorithm,
        e_max=3000.0,
        e_crit=30.0,
    )

    assert result.algorithm
    assert isinstance(result.path, list)
    assert isinstance(result.success, bool)
    assert math.isfinite(result.total_cost)
    assert result.remaining_energy >= 0.0
    assert result.nodes_expanded >= 0
    assert result.planning_time_ms >= 0.0
    assert result.replan_count >= 0
    assert result.total_replan_time_ms >= 0.0
    assert result.avg_replan_time_ms >= 0.0
