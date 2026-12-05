from collections import deque
import math

import numpy as np
import pytest

from src.environment import Environment


def _has_slope_valid_path(environment):
    visited = {environment.start}
    frontier = deque([environment.start])
    while frontier:
        current = frontier.popleft()
        for nx, ny, _ in environment.get_neighbors(*current):
            neighbor = (nx, ny)
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return environment.goal in visited


def test_seeded_environment_is_reproducible():
    first = Environment(seed=42)
    second = Environment(seed=42)

    np.testing.assert_array_equal(first.elevation, second.elevation)
    np.testing.assert_array_equal(first.obstacles, second.obstacles)
    np.testing.assert_array_equal(first.friction, second.friction)
    assert first.hazards == second.hazards


def test_seeded_maps_have_slope_valid_start_to_goal_paths():
    cases = [(42, density) for density in (0.1, 0.2, 0.3, 0.4)]
    cases.extend(
        (seed, density)
        for seed in range(43, 53)
        for density in (0.1, 0.2, 0.3)
    )
    unreachable = [
        (seed, density)
        for seed, density in cases
        if not _has_slope_valid_path(
            Environment(seed=seed, obstacle_density=density)
        )
    ]

    assert not unreachable


def test_seeded_terrain_retains_steep_slope_barriers():
    environment = Environment(seed=42, obstacle_density=0.1)
    horizontal_slopes = np.abs(np.diff(environment.elevation, axis=1))
    vertical_slopes = np.abs(np.diff(environment.elevation, axis=0))

    assert max(float(horizontal_slopes.max()), float(vertical_slopes.max())) > 1.0


def test_elevation_is_normalized_to_requested_range():
    environment = Environment(seed=42)

    assert environment.elevation.shape == (100, 100)
    assert np.all(environment.elevation >= 0.0)
    assert np.all(environment.elevation <= 50.0)
    assert float(environment.elevation.min()) == 0.0
    assert float(environment.elevation.max()) == 50.0


@pytest.mark.parametrize("density", [0.1, 0.2, 0.3, 0.4])
def test_obstacle_density_and_landmark_clearance(density):
    environment = Environment(seed=42, obstacle_density=density)

    actual_density = float(environment.obstacles.mean())
    assert abs(actual_density - density) <= 0.01
    for x, y in [environment.start, environment.goal] + environment.depots:
        assert not environment.obstacles[y, x]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < environment.width and 0 <= ny < environment.height:
                    assert not environment.obstacles[ny, nx]


def test_friction_is_bounded_before_and_after_hazard_updates():
    environment = Environment(seed=42)

    for _ in range(3):
        assert np.all(environment.friction >= 1.0)
        assert np.all(environment.friction <= 5.0)
        environment.update_hazards()
    assert np.all(environment.friction >= 1.0)
    assert np.all(environment.friction <= 5.0)


def test_neighbors_respect_grid_bounds_obstacles_and_slope():
    environment = Environment(seed=42, obstacle_density=0.1)
    environment.elevation.fill(0.0)
    environment.elevation[50, 51] = 50.0
    environment.obstacles[49, 50] = True

    neighbors = environment.get_neighbors(50, 50)
    assert all(0 <= nx < 100 and 0 <= ny < 100 for nx, ny, _ in neighbors)
    assert all(not environment.obstacles[ny, nx] for nx, ny, _ in neighbors)
    assert (51, 50) not in [(nx, ny) for nx, ny, _ in neighbors]
    assert (50, 49) not in [(nx, ny) for nx, ny, _ in neighbors]
    for nx, ny, distance in neighbors:
        assert abs(environment.elevation[ny, nx] - environment.elevation[50, 50]) / distance <= 1.0


@pytest.mark.parametrize(
    ("u", "v", "start_height", "end_height", "friction", "distance"),
    [
        ((10, 10), (11, 10), 10.0, 13.0, 2.0, 1.0),
        ((10, 10), (11, 10), 13.0, 10.0, 2.0, 1.0),
        ((10, 10), (11, 11), 10.0, 13.0, 2.0, math.sqrt(2.0)),
        ((10, 10), (11, 11), 13.0, 10.0, 2.0, math.sqrt(2.0)),
    ],
)
def test_step_energy_cost_matches_formula(
    u, v, start_height, end_height, friction, distance
):
    environment = Environment(seed=42)
    ux, uy = u
    vx, vy = v
    environment.elevation[uy, ux] = start_height
    environment.elevation[vy, vx] = end_height
    environment.friction[vy, vx] = friction

    expected = distance * (friction + max(0.0, end_height - start_height))
    assert environment.step_energy_cost(u, v) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("speed", "should_move"),
    [("stationary", False), ("slow", True), ("fast", True)],
)
def test_hazard_updates_report_exact_changed_friction(speed, should_move):
    environment = Environment(seed=42, hazard_speed=speed)
    previous_friction = environment.friction.copy()
    previous_positions = [(hazard.x, hazard.y) for hazard in environment.hazards]

    changed = environment.update_hazards()

    actual = {
        (int(x), int(y))
        for y, x in np.argwhere(previous_friction != environment.friction)
    }
    new_positions = [(hazard.x, hazard.y) for hazard in environment.hazards]
    assert changed == actual
    assert bool(changed) is should_move
    assert (new_positions != previous_positions) is should_move
    assert np.all(environment.friction >= 1.0)
    assert np.all(environment.friction <= 5.0)


def test_hazard_velocity_uses_selected_speed():
    for hazard in Environment(hazard_speed="stationary").hazards:
        assert math.hypot(hazard.vx, hazard.vy) == pytest.approx(0.0)
    for hazard in Environment(hazard_speed="slow").hazards:
        assert math.hypot(hazard.vx, hazard.vy) == pytest.approx(0.5)
    for hazard in Environment(hazard_speed="fast").hazards:
        assert math.hypot(hazard.vx, hazard.vy) == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("x", "vx", "expected_x", "expected_vx"),
    [(99.2, 1.5, 97.3, -1.5), (0.2, -1.5, 1.3, 1.5)],
)
def test_hazards_reflect_at_horizontal_grid_boundaries(
    x, vx, expected_x, expected_vx
):
    environment = Environment(seed=42, hazard_speed="fast")
    hazard = environment.hazards[0]
    hazard.x, hazard.y = x, 50.0
    hazard.vx, hazard.vy = vx, 0.0

    environment.update_hazards()

    assert hazard.x == pytest.approx(expected_x)
    assert hazard.vx == pytest.approx(expected_vx)
    assert 0.0 <= hazard.x <= environment.width - 1
