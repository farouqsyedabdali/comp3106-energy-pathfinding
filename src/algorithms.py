"""Energy-aware baseline search algorithms for the project environment."""

from dataclasses import dataclass
import heapq
import itertools
import math
import time
from typing import Dict, List, Optional, Tuple

from src.environment import Environment
from src.heuristics import composite_heuristic


Coordinate = Tuple[int, int]


@dataclass
class SearchResult:
    """Common search output for benchmarking and visualization."""

    algorithm: str
    path: list[tuple[int, int]]
    success: bool
    total_cost: float
    remaining_energy: float
    nodes_expanded: int
    planning_time_ms: float
    depot_visits: int
    replan_count: int = 0


@dataclass
class _Label:
    """One nondominated search state at a grid position."""

    position: Coordinate
    cost: float
    energy: float
    parent_id: Optional[int]
    depot_visits: int
    active: bool = True


def _search(
    env: Environment,
    algorithm: str,
    start: Optional[Coordinate],
    goal: Optional[Coordinate],
    e_max: float,
    allow_depots: bool,
    priority_mode: str,
    e_crit: float = 30.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.05,
) -> SearchResult:
    """Run a label-setting search while preserving energy/cost tradeoffs."""
    started_at = time.perf_counter()
    start_pos = env.start if start is None else start
    goal_pos = env.goal if goal is None else goal

    def result(
        path: List[Coordinate],
        success: bool,
        total_cost: float,
        remaining_energy: float,
        nodes_expanded: int,
        depot_visits: int,
    ) -> SearchResult:
        return SearchResult(
            algorithm=algorithm,
            path=path,
            success=success,
            total_cost=total_cost,
            remaining_energy=remaining_energy,
            nodes_expanded=nodes_expanded,
            planning_time_ms=(time.perf_counter() - started_at) * 1000.0,
            depot_visits=depot_visits,
        )

    if e_max <= 0.0:
        return result([], False, math.inf, 0.0, 0, 0)

    labels: List[_Label] = [_Label(start_pos, 0.0, e_max, None, 0)]
    frontiers: Dict[Coordinate, List[int]] = {start_pos: [0]}
    counter = itertools.count()
    initial_priority = _priority(
        priority_mode,
        0.0,
        start_pos,
        goal_pos,
        e_max,
        e_max,
        e_crit,
        env,
        alpha,
        beta,
        gamma,
    )
    queue = [(initial_priority, next(counter), 0)]
    nodes_expanded = 0
    depot_set = set(env.depots) if allow_depots else set()

    while queue:
        _, _, label_id = heapq.heappop(queue)
        label = labels[label_id]
        if not label.active:
            continue
        nodes_expanded += 1

        if label.position == goal_pos and label.energy > 0.0:
            path: List[Coordinate] = []
            current_id: Optional[int] = label_id
            while current_id is not None:
                current = labels[current_id]
                path.append(current.position)
                current_id = current.parent_id
            path.reverse()
            return result(
                path,
                True,
                label.cost,
                label.energy,
                nodes_expanded,
                label.depot_visits,
            )

        for nx, ny, _ in env.get_neighbors(*label.position):
            neighbor = (nx, ny)
            step_cost = env.step_energy_cost(label.position, neighbor)
            energy_after_step = label.energy - step_cost
            if energy_after_step <= 0.0:
                continue

            visits = label.depot_visits
            if neighbor in depot_set:
                energy_after_step = e_max
                visits += 1
            cost_after_step = label.cost + step_cost

            frontier = frontiers.setdefault(neighbor, [])
            if any(
                labels[existing_id].active
                and labels[existing_id].cost <= cost_after_step + 1e-12
                and labels[existing_id].energy >= energy_after_step - 1e-12
                for existing_id in frontier
            ):
                continue

            for existing_id in frontier:
                existing = labels[existing_id]
                if (
                    existing.active
                    and cost_after_step <= existing.cost + 1e-12
                    and energy_after_step >= existing.energy - 1e-12
                ):
                    existing.active = False

            new_id = len(labels)
            labels.append(
                _Label(
                    neighbor,
                    cost_after_step,
                    energy_after_step,
                    label_id,
                    visits,
                )
            )
            frontier.append(new_id)
            priority = _priority(
                priority_mode,
                cost_after_step,
                neighbor,
                goal_pos,
                energy_after_step,
                e_max,
                e_crit,
                env,
                alpha,
                beta,
                gamma,
            )
            heapq.heappush(queue, (priority, next(counter), new_id))

    return result([], False, math.inf, 0.0, nodes_expanded, 0)


def _priority(
    mode: str,
    cost: float,
    position: Coordinate,
    goal: Coordinate,
    energy: float,
    e_max: float,
    e_crit: float,
    env: Environment,
    alpha: float,
    beta: float,
    gamma: float,
) -> float:
    if mode == "dijkstra":
        return cost
    heuristic = composite_heuristic(
        env,
        position,
        goal,
        energy,
        e_max,
        e_crit,
        alpha,
        beta,
        gamma,
    )
    return heuristic if mode == "greedy" else cost + heuristic


def dijkstra_search(
    env: Environment,
    start: Optional[Coordinate] = None,
    goal: Optional[Coordinate] = None,
    e_max: float = 300.0,
    allow_depots: bool = True,
) -> SearchResult:
    """Find a minimum-energy route with a 300-unit default battery capacity."""
    return _search(env, "Dijkstra", start, goal, e_max, allow_depots, "dijkstra")


def greedy_best_first_search(
    env: Environment,
    start: Optional[Coordinate] = None,
    goal: Optional[Coordinate] = None,
    e_max: float = 300.0,
    e_crit: float = 30.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.05,
    allow_depots: bool = True,
) -> SearchResult:
    """Search by the composite heuristic with a 30-unit critical reserve."""
    return _search(
        env,
        "Greedy Best-First Search",
        start,
        goal,
        e_max,
        allow_depots,
        "greedy",
        e_crit,
        alpha,
        beta,
        gamma,
    )


def astar_search(
    env: Environment,
    start: Optional[Coordinate] = None,
    goal: Optional[Coordinate] = None,
    e_max: float = 300.0,
    e_crit: float = 30.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.05,
    allow_depots: bool = True,
) -> SearchResult:
    """Search by accumulated energy plus the composite heuristic."""
    return _search(
        env,
        "A*",
        start,
        goal,
        e_max,
        allow_depots,
        "astar",
        e_crit,
        alpha,
        beta,
        gamma,
    )