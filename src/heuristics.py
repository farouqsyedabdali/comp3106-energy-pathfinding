"""Heuristics for energy-constrained pathfinding."""

import math
from typing import Tuple

from src.environment import Environment


Coordinate = Tuple[int, int]


def h_octile(u: Coordinate, v: Coordinate) -> float:
    """Return the obstacle-free 8-connected distance between two grid cells."""
    dx = abs(u[0] - v[0])
    dy = abs(u[1] - v[1])
    return max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)


def c_terr(env: Environment, u: Coordinate, goal: Coordinate) -> float:
    """Return the nonnegative elevation gain from ``u`` to ``goal``."""
    ux, uy = u
    gx, gy = goal
    return max(0.0, float(env.elevation[gy, gx] - env.elevation[uy, ux]))


def p_battery(
    e_n: float,
    e_max: float,
    e_crit: float,
    eps: float = 1e-3,
) -> float:
    """Return a quadratic penalty that grows as energy approaches its reserve."""
    return (e_max / max(e_n - e_crit, eps)) ** 2


def estimate_required_energy(
    env: Environment,
    u: Coordinate,
    target: Coordinate,
) -> float:
    """Estimate a lower bound on energy to reach ``target`` from ``u``."""
    return h_octile(u, target) + c_terr(env, u, target)


def select_target(
    env: Environment,
    current_pos: Coordinate,
    current_energy: float,
    goal: Coordinate,
    safety_margin: float = 1.15,
) -> Tuple[Coordinate, bool]:
    """Select the goal or the closest depot reachable with current energy."""
    goal_energy = estimate_required_energy(env, current_pos, goal)
    if current_energy >= goal_energy * safety_margin:
        return goal, False

    reachable_depots = [
        depot
        for depot in env.depots
        if estimate_required_energy(env, current_pos, depot) <= current_energy
    ]
    if not reachable_depots:
        return goal, False

    target = min(reachable_depots, key=lambda depot: h_octile(current_pos, depot))
    return target, True


def composite_heuristic(
    env: Environment,
    u: Coordinate,
    goal: Coordinate,
    current_energy: float,
    e_max: float,
    e_crit: float,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 0.05,
) -> float:
    """Combine distance, uphill terrain, and low-battery costs."""
    target, _ = select_target(env, u, current_energy, goal)
    return (
        alpha * h_octile(u, target)
        + beta * c_terr(env, u, target)
        + gamma * p_battery(current_energy, e_max, e_crit)
    )