"""Interactive Pygame visualization for dynamic energy-constrained pathfinding."""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path
from typing import Optional

import pygame

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms import (
    LPAStarPlanner,
    astar_search,
    dijkstra_search,
    greedy_best_first_search,
)
from src.environment import Environment, Hazard
from src.heuristics import select_target


class PygameVisualizer:
    GRID_SIZE = 100
    CELL_SIZE = 8
    GRID_PIXELS = 800
    HUD_WIDTH = 300
    FPS = 60

    ALGORITHMS = (
        ("dijkstra", "Dijkstra"),
        ("greedy", "Greedy BFS"),
        ("astar", "A*"),
        ("lpa_star", "LPA*"),
    )

    def __init__(
        self,
        seed: int = 42,
        obstacle_density: float = 0.2,
        hazard_speed: str = "slow",
        headless: bool = False,
    ) -> None:
        pygame.init()
        self.headless = headless
        self.screen = pygame.display.set_mode(
            (self.GRID_PIXELS + self.HUD_WIDTH, self.GRID_PIXELS),
            pygame.SHOWN if not headless else pygame.HIDDEN,
        )
        pygame.display.set_caption("COMP 3106 - Dynamic Energy Pathfinding")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 20)
        self.small_font = pygame.font.Font(None, 16)
        self.large_font = pygame.font.Font(None, 28)

        self.seed = seed
        self.obstacle_density = obstacle_density
        self.hazard_speed = hazard_speed
        self.algorithm_index = 2
        self.algorithm = self.ALGORITHMS[self.algorithm_index][0]
        self.low_battery_mode = False
        self.e_max = 300.0
        self.e_crit = 30.0
        self.playing = False
        self.status = "RUNNING"
        self.static_surface = pygame.Surface((800, 800))
        self.reset()

    @property
    def algorithm_name(self) -> str:
        return self.ALGORITHMS[self.algorithm_index][1]

    def reset(self) -> None:
        """Reset the run while preserving the current map configuration."""
        self.env = Environment(
            width=100,
            height=100,
            seed=self.seed,
            obstacle_density=self.obstacle_density,
            hazard_speed=self.hazard_speed,
            num_hazards=5,
        )
        self.e_max = 70.0 if self.low_battery_mode else 300.0
        self.energy = self.e_max
        self.current = self.env.start
        self.trail = [self.env.start]
        self.total_cost = 0.0
        self.nodes_expanded = 0
        self.replan_count = 0
        self.last_replan_ms = 0.0
        self.depot_visits = 0
        self.status = "RUNNING"
        self.playing = False
        self.target, self.target_is_depot = select_target(
            self.env, self.current, self.energy, self.env.goal
        )
        self.planner: Optional[LPAStarPlanner] = None
        self.path = []
        self._build_static_surface()
        self._initial_plan()

    def _build_static_surface(self) -> None:
        """Pre-render terrain and obstacles once per scenario reset."""
        elevation = self.env.elevation
        elevation_min = float(elevation.min())
        elevation_max = float(elevation.max())
        elevation_range = max(1.0, elevation_max - elevation_min)

        for y in range(self.GRID_SIZE):
            py = y * self.CELL_SIZE
            for x in range(self.GRID_SIZE):
                px = x * self.CELL_SIZE
                if self.env.obstacles[y, x]:
                    color = (38, 38, 42)
                else:
                    value = (float(elevation[y, x]) - elevation_min) / elevation_range
                    if value < 0.45:
                        t = value / 0.45
                        color = (
                            int(92 + (190 - 92) * t),
                            int(145 + (170 - 145) * t),
                            int(78 + (95 - 78) * t),
                        )
                    else:
                        t = (value - 0.45) / 0.55
                        color = (
                            int(190 + (135 - 190) * t),
                            int(170 + (135 - 170) * t),
                            int(95 + (125 - 95) * t),
                        )
                pygame.draw.rect(
                    self.static_surface,
                    color,
                    (px, py, self.CELL_SIZE, self.CELL_SIZE),
                )

    def _initial_plan(self) -> None:
        started = time.perf_counter()
        if self.algorithm == "lpa_star":
            self.planner = LPAStarPlanner(self.env, self.current, self.target)
            self.planner.compute_shortest_path()
            self.path = self.planner.extract_path()
            self.nodes_expanded += self.planner.nodes_expanded
        else:
            result = self._search(self.algorithm)
            self.path = result.path
            self.nodes_expanded += result.nodes_expanded
        self.last_replan_ms = (time.perf_counter() - started) * 1000.0
        if not self.path:
            self.status = "NO PATH"

    def _search(self, algorithm: str):
        if algorithm == "dijkstra":
            return dijkstra_search(
                self.env, start=self.current, goal=self.target,
                e_max=self.energy, allow_depots=True,
            )
        if algorithm == "greedy":
            return greedy_best_first_search(
                self.env, start=self.current, goal=self.target,
                e_max=self.energy, e_crit=self.e_crit, allow_depots=True,
            )
        return astar_search(
            self.env, start=self.current, goal=self.target,
            e_max=self.energy, e_crit=self.e_crit, allow_depots=True,
        )

    def _replan(self, changed_cells=None) -> None:
        started = time.perf_counter()
        if self.algorithm == "lpa_star":
            if self.planner is None:
                self.planner = LPAStarPlanner(self.env, self.current, self.target)
                changed_cells = None
            else:
                if changed_cells is None:
                    self.planner.set_start_goal(self.current, self.target)
            if changed_cells:
                replanned, elapsed, replanned_nodes = self.planner.replan(
                    set(changed_cells)
                )
                self.path = replanned
                elapsed_ms = elapsed
                self.nodes_expanded += replanned_nodes
            else:
                self.planner.compute_shortest_path()
                self.path = self.planner.extract_path()
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                self.nodes_expanded += self.planner.nodes_expanded
        else:
            result = self._search(self.algorithm)
            self.path = result.path
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.nodes_expanded += result.nodes_expanded

        self.replan_count += 1
        self.last_replan_ms = elapsed_ms
        if not self.path:
            self.status = "NO PATH"

    def step(self) -> None:
        """Advance exactly one timestep."""
        if self.status not in ("RUNNING",):
            return
        if len(self.path) < 2:
            new_target, _ = select_target(
                self.env, self.current, self.energy, self.env.goal
            )
            if new_target != self.current:
                self.target = new_target
                self._replan()
            if len(self.path) < 2:
                self.status = "NO PATH"
                return

        following = self.path[1]
        legal = any(
            (nx, ny) == following
            for nx, ny, _ in self.env.get_neighbors(*self.current)
        )
        if not legal:
            self._replan()
            return

        step_cost = self.env.step_energy_cost(self.current, following)
        self.energy -= step_cost
        self.total_cost += step_cost
        self.current = following
        self.trail.append(following)

        if following in self.env.depots:
            self.energy = self.e_max
            self.depot_visits += 1

        if self.energy <= 0.0:
            self.energy = 0.0
            self.status = "OUT OF BATTERY"
            return
        if self.current == self.env.goal:
            self.status = "SUCCESS"
            self.playing = False
            return

        new_target, target_is_depot = select_target(
            self.env, self.current, self.energy, self.env.goal
        )
        if new_target != self.target:
            self.target = new_target
            self.target_is_depot = target_is_depot
            self._replan()
        else:
            self.target_is_depot = target_is_depot

        changed_cells = self.env.update_hazards()
        needs_replan = bool(changed_cells)
        if self.algorithm != "lpa_star" and changed_cells:
            remaining = set(self.path)
            needs_replan = bool(changed_cells.intersection(remaining))
        if needs_replan:
            self._replan(changed_cells)

        self.path = [self.current] + self.path[2:]

    step_simulation = step

    def add_hazard(self, grid_x: int, grid_y: int) -> None:
        """Add a high-friction hazard at a grid coordinate."""
        if not (0 <= grid_x < 100 and 0 <= grid_y < 100):
            return
        speed = Environment._HAZARD_SPEEDS[self.hazard_speed]
        angle = random.uniform(0.0, 2.0 * math.pi)
        self.env.hazards.append(
            Hazard(
                x=float(grid_x),
                y=float(grid_y),
                radius=7.0,
                vx=speed * math.cos(angle),
                vy=speed * math.sin(angle),
                intensity=4.0,
            )
        )
        changed = set(self._bounded_disc_cells(grid_x, grid_y, 7.0))
        self.env.friction = self.env._calculate_friction()
        if self.status == "RUNNING":
            self._replan(changed)

    def _bounded_disc_cells(self, cx: int, cy: int, radius: float):
        for y in range(max(0, int(cy - radius)), min(100, int(cy + radius + 1))):
            for x in range(max(0, int(cx - radius)), min(100, int(cx + radius + 1))):
                if math.sqrt((x - cx) ** 2 + (y - cy) ** 2) <= radius:
                    yield (x, y)

    def clear_nearest_hazard(self, grid_x: int, grid_y: int) -> None:
        if not self.env.hazards:
            return
        nearest = min(
            range(len(self.env.hazards)),
            key=lambda i: (
                (self.env.hazards[i].x - grid_x) ** 2
                + (self.env.hazards[i].y - grid_y) ** 2
            ),
        )
        del self.env.hazards[nearest]
        self.env.friction = self.env._calculate_friction()
        if self.status == "RUNNING":
            self._replan(set(self._bounded_disc_cells(grid_x, grid_y, 8.0)))

    def handle_mouse_click(self, mouse_x: int, mouse_y: int, button: int) -> None:
        if mouse_x >= self.GRID_PIXELS:
            return
        grid_x = mouse_x // self.CELL_SIZE
        grid_y = mouse_y // self.CELL_SIZE
        if button == 1:
            self.add_hazard(grid_x, grid_y)
        elif button == 3:
            self.clear_nearest_hazard(grid_x, grid_y)

    def switch_algorithm(self, index: int) -> None:
        if 0 <= index < len(self.ALGORITHMS):
            self.algorithm_index = index
            self.algorithm = self.ALGORITHMS[index][0]
            self.reset()

    def handle_key(self, key: int) -> None:
        if pygame.K_1 <= key <= pygame.K_4:
            self.switch_algorithm(key - pygame.K_1)
        elif key == pygame.K_SPACE:
            if self.status == "RUNNING":
                self.playing = not self.playing
        elif key == pygame.K_s:
            self.step()
        elif key == pygame.K_r:
            self.reset()
        elif key == pygame.K_n:
            self.seed = random.randint(1, 2_147_483_647)
            self.reset()
        elif key == pygame.K_d:
            densities = (0.1, 0.2, 0.3, 0.4)
            current = min(densities, key=lambda value: abs(value - self.obstacle_density))
            self.obstacle_density = densities[
                (densities.index(current) + 1) % len(densities)
            ]
            self.reset()
        elif key == pygame.K_h:
            speeds = ("stationary", "slow", "fast")
            self.hazard_speed = speeds[
                (speeds.index(self.hazard_speed) + 1) % len(speeds)
            ]
            self.reset()
        elif key == pygame.K_b:
            self.low_battery_mode = not self.low_battery_mode
            self.reset()

    def _draw_hazards(self) -> pygame.Surface:
        overlay = pygame.Surface((800, 800), pygame.SRCALPHA)
        for hazard in self.env.hazards:
            min_x = max(0, int(hazard.x - hazard.radius))
            max_x = min(100, int(hazard.x + hazard.radius + 1))
            min_y = max(0, int(hazard.y - hazard.radius))
            max_y = min(100, int(hazard.y + hazard.radius + 1))
            for y in range(min_y, max_y):
                for x in range(min_x, max_x):
                    distance = math.sqrt((x - hazard.x) ** 2 + (y - hazard.y) ** 2)
                    influence = max(0.0, 1.0 - distance / hazard.radius)
                    friction = float(self.env.friction[y, x])
                    if influence > 0.0:
                        alpha = int(35 + 95 * influence * (friction / 5.0))
                        red = int(255)
                        green = int(120 - 90 * ((friction - 1.0) / 4.0))
                        pygame.draw.rect(
                            overlay,
                            (red, max(20, green), 20, alpha),
                            (x * 8, y * 8, 8, 8),
                        )
        return overlay

    def draw(self) -> None:
        self.screen.blit(self.static_surface, (0, 0))
        self.screen.blit(self._draw_hazards(), (0, 0))

        for depot_x, depot_y in self.env.depots:
            rect = pygame.Rect(depot_x * 8 + 1, depot_y * 8 + 1, 6, 6)
            pygame.draw.rect(self.screen, (40, 220, 255), rect)
            pygame.draw.rect(self.screen, (220, 250, 255), rect, 1)

        start_x, start_y = self.env.start
        goal_x, goal_y = self.env.goal
        pygame.draw.rect(self.screen, (60, 255, 80), (start_x * 8, start_y * 8, 8, 8))
        pygame.draw.rect(self.screen, (255, 210, 50), (goal_x * 8, goal_y * 8, 8, 8))

        if len(self.trail) > 1:
            points = [
                (x * 8 + 4, y * 8 + 4)
                for x, y in self.trail
            ]
            trail_surface = pygame.Surface((800, 800), pygame.SRCALPHA)
            pygame.draw.lines(trail_surface, (200, 220, 255, 150), False, points, 3)
            self.screen.blit(trail_surface, (0, 0))

        if len(self.path) > 1:
            points = [
                (x * 8 + 4, y * 8 + 4)
                for x, y in self.path
            ]
            path_surface = pygame.Surface((800, 800), pygame.SRCALPHA)
            pygame.draw.lines(path_surface, (80, 230, 255, 220), False, points, 2)
            for px, py in points:
                pygame.draw.circle(path_surface, (230, 255, 255, 220), (px, py), 2)
            self.screen.blit(path_surface, (0, 0))

        cx, cy = self.current
        pygame.draw.circle(self.screen, (255, 255, 255), (cx * 8 + 4, cy * 8 + 4), 6)
        pygame.draw.circle(self.screen, (30, 120, 255), (cx * 8 + 4, cy * 8 + 4), 4)

        self._draw_hud()
        pygame.display.flip()

    def _draw_text(self, text, y, color=(235, 235, 235), font=None, x=816):
        font = font or self.font
        surface = font.render(text, True, color)
        self.screen.blit(surface, (x, y))

    def _draw_hud(self) -> None:
        pygame.draw.rect(self.screen, (18, 24, 32), (800, 0, 300, 800))
        pygame.draw.line(self.screen, (70, 80, 95), (800, 0), (800, 800), 2)
        y = 14
        self._draw_text("AI PATHFINDING DEMO", y, (255, 255, 255), self.large_font)
        y += 38
        self._draw_text(f"Current Algorithm: {self.algorithm_name}", y)
        y += 28

        self._draw_text("BATTERY", y)
        y += 22
        bar_x, bar_y, bar_w, bar_h = 816, y, 268, 22
        pygame.draw.rect(self.screen, (55, 62, 72), (bar_x, bar_y, bar_w, bar_h))
        ratio = max(0.0, min(1.0, self.energy / self.e_max))
        battery_color = (55, 220, 95) if ratio > 0.35 else (255, 185, 55)
        if ratio < (self.e_crit / self.e_max):
            battery_color = (255, 75, 75)
        pygame.draw.rect(
            self.screen, battery_color,
            (bar_x, bar_y, int(bar_w * ratio), bar_h),
        )
        pygame.draw.rect(self.screen, (220, 220, 220), (bar_x, bar_y, bar_w, bar_h), 1)
        critical_x = bar_x + int(bar_w * (self.e_crit / self.e_max))
        pygame.draw.line(
            self.screen, (255, 255, 255),
            (critical_x, bar_y - 4), (critical_x, bar_y + bar_h + 4), 2,
        )
        y += 30
        self._draw_text(
            f"e = {self.energy:.1f} / {self.e_max:.1f}   crit = {self.e_crit:.1f}",
            y, (210, 215, 220), self.small_font,
        )
        y += 32

        if self.target_is_depot:
            target_text = "TARGET: DEPOT (LOW BATTERY)"
            target_color = (90, 220, 255)
        else:
            target_text = "TARGET: GOAL"
            target_color = (255, 215, 75)
        pygame.draw.rect(self.screen, (38, 46, 58), (808, y - 5, 284, 34))
        self._draw_text(target_text, y + 3, target_color, self.font)
        y += 48

        self._draw_text("LIVE METRICS", y, (255, 255, 255))
        y += 24
        metrics = (
            f"Total Energy Cost: {self.total_cost:.1f}",
            f"Nodes Expanded: {self.nodes_expanded}",
            f"Replan Count: {self.replan_count}",
            f"Last Replan Time: {self.last_replan_ms:.2f} ms",
            f"Depot Visits: {self.depot_visits}",
        )
        for metric in metrics:
            self._draw_text(metric, y)
            y += 23

        status_color = (
            (85, 220, 100) if self.status == "SUCCESS"
            else (255, 90, 90) if self.status in ("OUT OF BATTERY", "NO PATH")
            else (255, 210, 70)
        )
        self._draw_text(f"Status: {self.status}", y, status_color)
        y += 34

        self._draw_text("CURRENT CONFIG", y, (255, 255, 255))
        y += 24
        for line in (
            f"Seed: {self.seed}",
            f"Obstacle Density: {self.obstacle_density:.1f}",
            f"Hazard Speed: {self.hazard_speed}",
            f"Low Battery Demo: {'ON' if self.low_battery_mode else 'OFF'}",
        ):
            self._draw_text(line, y, (210, 215, 220), self.small_font)
            y += 20

        y = 650
        self._draw_text("KEYBINDS", y, (255, 255, 255))
        y += 22
        for line in (
            "1 Dijkstra  2 Greedy  3 A*  4 LPA*",
            "SPACE Play/Pause    S Step",
            "R Reset             N New Seed",
            "D Density           H Hazard Speed",
            "B Low-Battery Mode",
            "Left Click Add Hazard",
            "Right Click Remove Hazard",
        ):
            self._draw_text(line, y, (205, 210, 218), self.small_font)
            y += 18

    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    else:
                        self.handle_key(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_mouse_click(*event.pos, event.button)

            if self.playing:
                self.step()
            self.draw()
            self.clock.tick(self.FPS)
        pygame.quit()


Visualizer = PygameVisualizer
InteractiveVisualizer = PygameVisualizer


def main() -> None:
    PygameVisualizer().run()


if __name__ == "__main__":
    main()
