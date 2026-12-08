"""Energy-aware baseline search algorithms for the project environment."""

from dataclasses import dataclass, field
import heapq
import itertools
import math
import time
from typing import Dict, List, Optional, Tuple

from src.environment import Environment
from src.heuristics import composite_heuristic, h_octile, select_target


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
    total_replan_time_ms: float = 0.0
    avg_replan_time_ms: float = 0.0
    replan_times_ms: list[float] = field(default_factory=list)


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


class LPAStarPlanner:
    """Incremental Lifelong Planning A* for an 8-connected grid."""

    def __init__(
        self,
        env: Environment,
        start: Optional[Coordinate] = None,
        goal: Optional[Coordinate] = None,
    ) -> None:
        self.env = env
        self.start = env.start if start is None else start
        self.goal = env.goal if goal is None else goal
        self.g: Dict[Coordinate, float] = {}
        self.rhs: Dict[Coordinate, float] = {}
        self.U: list[tuple[float, float, int, Coordinate]] = []
        self._versions: Dict[Coordinate, int] = {}
        self._counter = itertools.count()
        self.nodes_expanded = 0
        self.reset()

    def reset(self) -> None:
        """Reset search data when the start or target changes."""
        self.g.clear()
        self.rhs.clear()
        self.U.clear()
        self._versions.clear()
        self.nodes_expanded = 0
        self.rhs[self.start] = 0.0
        self._versions.setdefault(self.start, 0)
        self._insert(self.start)

    def set_start_goal(
        self,
        start: Coordinate,
        goal: Optional[Coordinate] = None,
    ) -> None:
        self.start = start
        if goal is not None:
            self.goal = goal
        self.reset()

    def _get_g(self, u: Coordinate) -> float:
        return self.g.get(u, math.inf)

    def _get_rhs(self, u: Coordinate) -> float:
        return self.rhs.get(u, math.inf)

    def h(self, u: Coordinate, goal: Coordinate) -> float:
        return h_octile(u, goal)

    def calculate_key(self, u: Coordinate) -> tuple[float, float]:
        minimum = min(self._get_g(u), self._get_rhs(u))
        return (minimum + self.h(u, self.goal), minimum)

    def _insert(self, u: Coordinate) -> None:
        version = self._versions.get(u, 0) + 1
        self._versions[u] = version
        key = self.calculate_key(u)
        heapq.heappush(self.U, (key[0], key[1], version, u))

    def _remove(self, u: Coordinate) -> None:
        self._versions[u] = self._versions.get(u, 0) + 1

    def _top_key(self) -> Optional[tuple[float, float]]:
        while self.U:
            key1, key2, version, u = self.U[0]
            if self._versions.get(u, -1) != version:
                heapq.heappop(self.U)
                continue
            return (key1, key2)
        return None

    def successors(self, u: Coordinate) -> list[Coordinate]:
        if self.env.obstacles[u[1], u[0]]:
            return []
        return [(nx, ny) for nx, ny, _ in self.env.get_neighbors(*u)]

    def predecessors(self, u: Coordinate) -> list[Coordinate]:
        predecessors: list[Coordinate] = []
        for y in range(max(0, u[1] - 1), min(self.env.height, u[1] + 2)):
            for x in range(max(0, u[0] - 1), min(self.env.width, u[0] + 2)):
                p = (x, y)
                if p == u or self.env.obstacles[y, x]:
                    continue
                if any(nx == u[0] and ny == u[1]
                       for nx, ny, _ in self.env.get_neighbors(*p)):
                    predecessors.append(p)
        return predecessors

    def update_vertex(self, u: Coordinate) -> None:
        if u != self.start:
            candidates = []
            for p in self.predecessors(u):
                cost = self._get_g(p) + self.env.step_energy_cost(p, u)
                candidates.append(cost)
            self.rhs[u] = min(candidates) if candidates else math.inf

        self._remove(u)
        if self._get_g(u) != self._get_rhs(u):
            self._insert(u)

    def compute_shortest_path(self) -> None:
        while True:
            top = self._top_key()
            if top is None:
                break
            goal_key = self.calculate_key(self.goal)
            if not (top < goal_key or
                    self._get_rhs(self.goal) != self._get_g(self.goal)):
                break

            _, _, version, u = heapq.heappop(self.U)
            if self._versions.get(u, -1) != version:
                continue

            key = self.calculate_key(u)
            if self._get_g(u) > self._get_rhs(u):
                self.g[u] = self._get_rhs(u)
            else:
                self.g[u] = math.inf
            self.nodes_expanded += 1

            self.update_vertex(u)
            for s in self.successors(u):
                self.update_vertex(s)

    def notify_changed_cells(self, changed_cells: set[Coordinate]) -> None:
        affected: set[Coordinate] = set(changed_cells)
        for x, y in changed_cells:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.env.width and 0 <= ny < self.env.height:
                        affected.add((nx, ny))

        for u in affected:
            self.update_vertex(u)
            for s in self.successors(u):
                self.update_vertex(s)

    def extract_path(self) -> list[Coordinate]:
        if self._get_g(self.goal) == math.inf:
            return []
        if self.start == self.goal:
            return [self.start]

        path = [self.goal]
        current = self.goal
        visited = {current}
        while current != self.start:
            candidates = [
                (self._get_g(p) + self.env.step_energy_cost(p, current), p)
                for p in self.predecessors(current)
            ]
            candidates = [
                item for item in candidates
                if math.isfinite(item[0])
                and abs(item[0] - self._get_g(current)) <= 1e-9
            ]
            if not candidates:
                return []
            _, next_cell = min(candidates, key=lambda item: (item[0], item[1]))
            if next_cell in visited:
                return []
            visited.add(next_cell)
            path.append(next_cell)
            current = next_cell
            if len(path) > self.env.width * self.env.height:
                return []
        path.reverse()
        return path

    def replan(
        self,
        changed_cells: set[Coordinate],
    ) -> tuple[list[Coordinate], float, int]:
        started_at = time.perf_counter()
        nodes_before = self.nodes_expanded
        self.notify_changed_cells(changed_cells)
        self.compute_shortest_path()
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        return (
            self.extract_path(),
            elapsed_ms,
            self.nodes_expanded - nodes_before,
        )


def run_dynamic_episode(
    env: Environment,
    algorithm: str = "lpa_star",
    e_max: float = 300.0,
    e_crit: float = 30.0,
) -> SearchResult:
    """Traverse an environment while moving hazards trigger replanning."""
    algorithm_names = {
        "dijkstra": "Dijkstra",
        "greedy": "Greedy Best-First Search",
        "astar": "A*",
        "lpa_star": "LPA*",
    }
    if algorithm not in algorithm_names:
        raise ValueError(
            "algorithm must be 'dijkstra', 'greedy', 'astar', or 'lpa_star'"
        )

    started_at = time.perf_counter()
    e = float(e_max)
    current = env.start
    traversed = [env.start]
    total_cost = 0.0
    depot_visits = 0
    replan_count = 0
    nodes_expanded = 0
    replan_times: list[float] = []

    target, _ = select_target(env, current, e, env.goal)
    planner: Optional[LPAStarPlanner] = None

    if algorithm == "lpa_star":
        planner = LPAStarPlanner(env, current, target)
        planner_start = time.perf_counter()
        planner.compute_shortest_path()
        nodes_expanded += planner.nodes_expanded
        planning_time_ms = (time.perf_counter() - planner_start) * 1000.0
        path = planner.extract_path()
    else:
        planning_start = time.perf_counter()
        if algorithm == "dijkstra":
            initial = dijkstra_search(
                env, start=current, goal=target, e_max=e_max, allow_depots=True
            )
        elif algorithm == "greedy":
            initial = greedy_best_first_search(
                env, start=current, goal=target, e_max=e_max,
                e_crit=e_crit, allow_depots=True
            )
        else:
            initial = astar_search(
                env, start=current, goal=target, e_max=e_max,
                e_crit=e_crit, allow_depots=True
            )
        planning_time_ms = (time.perf_counter() - planning_start) * 1000.0
        nodes_expanded += initial.nodes_expanded
        path = initial.path

    if not path:
        return SearchResult(
            algorithm=algorithm_names[algorithm],
            path=[],
            success=False,
            total_cost=0.0,
            remaining_energy=e,
            nodes_expanded=nodes_expanded,
            planning_time_ms=planning_time_ms,
            depot_visits=depot_visits,
            replan_count=0,
            total_replan_time_ms=0.0,
            avg_replan_time_ms=0.0,
            replan_times_ms=[],
        )

    while True:
        if len(path) < 2:
            if current == env.goal:
                break
            replan_target, _ = select_target(env, current, e, env.goal)
            if replan_target == current:
                break
            target = replan_target
            if algorithm == "lpa_star":
                planner.set_start_goal(current, target)
                planner.compute_shortest_path()
                path = planner.extract_path()
            else:
                if algorithm == "dijkstra":
                    result = dijkstra_search(
                        env, start=current, goal=target, e_max=e,
                        allow_depots=True
                    )
                elif algorithm == "greedy":
                    result = greedy_best_first_search(
                        env, start=current, goal=target, e_max=e,
                        e_crit=e_crit, allow_depots=True
                    )
                else:
                    result = astar_search(
                        env, start=current, goal=target, e_max=e,
                        e_crit=e_crit, allow_depots=True
                    )
                path = result.path
                nodes_expanded += result.nodes_expanded
            if not path:
                break

        following = path[1]
        if following not in [
            (nx, ny) for nx, ny, _ in env.get_neighbors(*current)
        ]:
            break

        step_cost = env.step_energy_cost(current, following)
        e -= step_cost
        total_cost += step_cost
        current = following
        traversed.append(current)
        path = [current] + path[2:]

        if current in env.depots:
            e = float(e_max)
            depot_visits += 1

        if e <= 0.0:
            return SearchResult(
                algorithm=algorithm_names[algorithm],
                path=traversed,
                success=False,
                total_cost=total_cost,
                remaining_energy=0.0,
                nodes_expanded=nodes_expanded,
                planning_time_ms=planning_time_ms,
                depot_visits=depot_visits,
                replan_count=replan_count,
                total_replan_time_ms=sum(replan_times),
                avg_replan_time_ms=(sum(replan_times) / replan_count
                                    if replan_count else 0.0),
                replan_times_ms=replan_times,
            )

        if current == env.goal:
            break

        new_target, switched = select_target(env, current, e, env.goal)
        if switched or new_target != target:
            target = new_target
            if algorithm == "lpa_star":
                replan_start = time.perf_counter()
                planner.set_start_goal(current, target)
                planner.compute_shortest_path()
                path = planner.extract_path()
                elapsed = (time.perf_counter() - replan_start) * 1000.0
                replan_times.append(elapsed)
                replan_count += 1
            else:
                replan_start = time.perf_counter()
                if algorithm == "dijkstra":
                    result = dijkstra_search(
                        env, start=current, goal=target, e_max=e,
                        allow_depots=True
                    )
                elif algorithm == "greedy":
                    result = greedy_best_first_search(
                        env, start=current, goal=target, e_max=e,
                        e_crit=e_crit, allow_depots=True
                    )
                else:
                    result = astar_search(
                        env, start=current, goal=target, e_max=e,
                        e_crit=e_crit, allow_depots=True
                    )
                elapsed = (time.perf_counter() - replan_start) * 1000.0
                replan_times.append(elapsed)
                replan_count += 1
                nodes_expanded += result.nodes_expanded
                path = result.path

        changed_cells = env.update_hazards()
        needs_replan = bool(changed_cells)
        if algorithm != "lpa_star":
            remaining = set(path)
            needs_replan = bool(changed_cells.intersection(remaining))

        if needs_replan:
            replan_count += 1
            if algorithm == "lpa_star":
                planner.set_start_goal(current, target)
                replanned_path, elapsed, replan_nodes = planner.replan(
                    changed_cells
                )
                replan_times.append(elapsed)
                nodes_expanded += replan_nodes
                path = replanned_path
            else:
                replan_start = time.perf_counter()
                if algorithm == "dijkstra":
                    replanned = dijkstra_search(
                        env, start=current, goal=target, e_max=e,
                        allow_depots=True
                    )
                elif algorithm == "greedy":
                    replanned = greedy_best_first_search(
                        env, start=current, goal=target, e_max=e,
                        e_crit=e_crit, allow_depots=True
                    )
                else:
                    replanned = astar_search(
                        env, start=current, goal=target, e_max=e,
                        e_crit=e_crit, allow_depots=True
                    )
                elapsed = (time.perf_counter() - replan_start) * 1000.0
                replan_times.append(elapsed)
                nodes_expanded += replanned.nodes_expanded
                path = replanned.path

        if not path:
            return SearchResult(
                algorithm=algorithm_names[algorithm],
                path=[],
                success=False,
                total_cost=total_cost,
                remaining_energy=max(0.0, e),
                nodes_expanded=nodes_expanded,
                planning_time_ms=planning_time_ms,
                depot_visits=depot_visits,
                replan_count=replan_count,
                total_replan_time_ms=sum(replan_times),
                avg_replan_time_ms=(sum(replan_times) / replan_count
                                    if replan_count else 0.0),
                replan_times_ms=replan_times,
            )

    return SearchResult(
        algorithm=algorithm_names[algorithm],
        path=traversed,
        success=True,
        total_cost=total_cost,
        remaining_energy=e,
        nodes_expanded=nodes_expanded,
        planning_time_ms=planning_time_ms,
        depot_visits=depot_visits,
        replan_count=replan_count,
        total_replan_time_ms=sum(replan_times),
        avg_replan_time_ms=(sum(replan_times) / replan_count
                            if replan_count else 0.0),
        replan_times_ms=replan_times,
    )