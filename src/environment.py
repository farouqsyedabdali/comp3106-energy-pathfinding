from dataclasses import dataclass
import math
from typing import List, Set, Tuple

import numpy as np


Coordinate = Tuple[int, int]
Neighbor = Tuple[int, int, float]


@dataclass
class Hazard:
    x: float
    y: float
    radius: float
    vx: float
    vy: float
    intensity: float


def _perlin_noise(
    width: int,
    height: int,
    rng: np.random.Generator,
    scale: float,
) -> np.ndarray:
    grid_width = int(math.ceil((width - 1) / scale)) + 2
    grid_height = int(math.ceil((height - 1) / scale)) + 2
    angles = rng.uniform(0.0, 2.0 * math.pi, (grid_height, grid_width))
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))
    grid_x = x_coords / scale
    grid_y = y_coords / scale
    x0 = np.floor(grid_x).astype(int)
    y0 = np.floor(grid_y).astype(int)
    dx = grid_x - x0
    dy = grid_y - y0

    def dot(ix: np.ndarray, iy: np.ndarray, ox: np.ndarray, oy: np.ndarray):
        gradient = gradients[iy, ix]
        return gradient[..., 0] * ox + gradient[..., 1] * oy

    n00 = dot(x0, y0, dx, dy)
    n10 = dot(x0 + 1, y0, dx - 1.0, dy)
    n01 = dot(x0, y0 + 1, dx, dy - 1.0)
    n11 = dot(x0 + 1, y0 + 1, dx - 1.0, dy - 1.0)

    fade_x = dx * dx * dx * (dx * (dx * 6.0 - 15.0) + 10.0)
    fade_y = dy * dy * dy * (dy * (dy * 6.0 - 15.0) + 10.0)
    top = n00 + fade_x * (n10 - n00)
    bottom = n01 + fade_x * (n11 - n01)
    return top + fade_y * (bottom - top)


class Environment:
    _HAZARD_SPEEDS = {"stationary": 0.0, "slow": 0.5, "fast": 1.5}

    def __init__(
        self,
        width: int = 100,
        height: int = 100,
        seed: int = 42,
        obstacle_density: float = 0.2,
        hazard_speed: str = "slow",
        num_hazards: int = 5,
    ) -> None:
        if width < 8 or height < 8:
            raise ValueError("width and height must both be at least 8")
        if not 0.0 <= obstacle_density <= 1.0:
            raise ValueError("obstacle_density must be between 0.0 and 1.0")
        if hazard_speed not in self._HAZARD_SPEEDS:
            raise ValueError(
                "hazard_speed must be 'stationary', 'slow', or 'fast'"
            )
        if num_hazards < 0:
            raise ValueError("num_hazards cannot be negative")

        self.width = width
        self.height = height
        self.seed = seed
        self.obstacle_density = obstacle_density
        self.hazard_speed = hazard_speed
        self._rng = np.random.default_rng(seed)

        self.elevation = self._generate_elevation()
        self.start = (2, 2)
        self.goal = (width - 3, height - 3)
        self.depots = [
            (width // 4, height // 4),
            (3 * width // 4, height // 4),
            (width // 4, 3 * height // 4),
            (3 * width // 4, 3 * height // 4),
        ]
        self.obstacles = self._generate_obstacles()
        self.hazards = self._generate_hazards(num_hazards)
        self.friction = self._calculate_friction()

    def _generate_elevation(self) -> np.ndarray:
        noise = (
            0.60 * _perlin_noise(self.width, self.height, self._rng, 175.0)
            + 0.28 * _perlin_noise(self.width, self.height, self._rng, 87.5)
            + 0.12 * _perlin_noise(self.width, self.height, self._rng, 43.75)
        )
        minimum = float(noise.min())
        maximum = float(noise.max())
        if maximum == minimum:
            return np.zeros((self.height, self.width), dtype=float)
        elevation = (noise - minimum) * (50.0 / (maximum - minimum))
        return np.clip(elevation, 0.0, 50.0)

    def _protected_cells(self) -> Set[Coordinate]:
        protected: Set[Coordinate] = set()
        for x, y in [self.start, self.goal] + self.depots:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < self.width and 0 <= ny < self.height:
                        protected.add((nx, ny))
        return protected

    def _generate_obstacles(self) -> np.ndarray:
        obstacles = np.zeros((self.height, self.width), dtype=bool)
        protected = self._protected_cells()
        eligible = np.array(
            [
                (x, y)
                for y in range(self.height)
                for x in range(self.width)
                if (x, y) not in protected
            ],
            dtype=int,
        )
        obstacle_count = round(self.obstacle_density * self.width * self.height)
        if obstacle_count > len(eligible):
            raise ValueError("obstacle_density leaves too few unprotected cells")
        selected = self._rng.choice(len(eligible), size=obstacle_count, replace=False)
        chosen = eligible[selected]
        obstacles[chosen[:, 1], chosen[:, 0]] = True
        return obstacles

    def _generate_hazards(self, num_hazards: int) -> List[Hazard]:
        speed = self._HAZARD_SPEEDS[self.hazard_speed]
        hazards = []
        for _ in range(num_hazards):
            radius = float(
                self._rng.uniform(
                    max(2.0, min(self.width, self.height) * 0.06),
                    max(3.0, min(self.width, self.height) * 0.11),
                )
            )
            radius = min(radius, (min(self.width, self.height) - 2.0) / 2.0)
            x = float(self._rng.uniform(radius, self.width - 1.0 - radius))
            y = float(self._rng.uniform(radius, self.height - 1.0 - radius))
            angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
            hazards.append(
                Hazard(
                    x=x,
                    y=y,
                    radius=radius,
                    vx=speed * math.cos(angle),
                    vy=speed * math.sin(angle),
                    intensity=float(self._rng.uniform(1.0, 3.0)),
                )
            )
        return hazards

    def _calculate_friction(self) -> np.ndarray:
        y_coords, x_coords = np.ogrid[: self.height, : self.width]
        friction = np.ones((self.height, self.width), dtype=float)
        for hazard in self.hazards:
            distance = np.sqrt((x_coords - hazard.x) ** 2 + (y_coords - hazard.y) ** 2)
            influence = np.clip(1.0 - distance / hazard.radius, 0.0, 1.0)
            friction += hazard.intensity * influence
        return np.clip(friction, 1.0, 5.0)

    def get_neighbors(self, x: int, y: int) -> List[Neighbor]:
        neighbors = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.width and 0 <= ny < self.height):
                    continue
                if self.obstacles[ny, nx]:
                    continue
                distance = math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0
                elevation_change = abs(
                    float(self.elevation[ny, nx] - self.elevation[y, x])
                )
                if elevation_change / distance <= 1.0:
                    neighbors.append((nx, ny, distance))
        return neighbors

    def step_energy_cost(self, u: Coordinate, v: Coordinate) -> float:
        ux, uy = u
        vx, vy = v
        dx, dy = abs(vx - ux), abs(vy - uy)
        if max(dx, dy) != 1:
            raise ValueError("u and v must be distinct 8-connected cells")
        distance = math.sqrt(2.0) if dx == 1 and dy == 1 else 1.0
        uphill = max(
            0.0, float(self.elevation[vy, vx] - self.elevation[uy, ux])
        )
        return distance * (float(self.friction[vy, vx]) + uphill)

    def update_hazards(self) -> Set[Coordinate]:
        previous_friction = self.friction.copy()
        max_x, max_y = float(self.width - 1), float(self.height - 1)

        for hazard in self.hazards:
            hazard.x += hazard.vx
            hazard.y += hazard.vy
            while hazard.x < 0.0 or hazard.x > max_x:
                if hazard.x < 0.0:
                    hazard.x = -hazard.x
                    hazard.vx = abs(hazard.vx)
                elif hazard.x > max_x:
                    hazard.x = 2.0 * max_x - hazard.x
                    hazard.vx = -abs(hazard.vx)
            while hazard.y < 0.0 or hazard.y > max_y:
                if hazard.y < 0.0:
                    hazard.y = -hazard.y
                    hazard.vy = abs(hazard.vy)
                elif hazard.y > max_y:
                    hazard.y = 2.0 * max_y - hazard.y
                    hazard.vy = -abs(hazard.vy)

        self.friction = self._calculate_friction()
        changed_y, changed_x = np.nonzero(previous_friction != self.friction)
        return set(zip(changed_x.tolist(), changed_y.tolist()))


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    environment = Environment(seed=42)
    for _ in range(5):
        environment.update_hazards()

    print(
        "Environment summary: "
        f"grid={environment.width}x{environment.height}, "
        f"elevation=[{environment.elevation.min():.2f}, "
        f"{environment.elevation.max():.2f}], "
        f"obstacles={int(environment.obstacles.sum())} "
        f"({environment.obstacles.mean():.1%}), "
        f"friction=[{environment.friction.min():.2f}, "
        f"{environment.friction.max():.2f}]"
    )
    print(f"Start: {environment.start}; goal: {environment.goal}")
    print(f"Depots: {environment.depots}")
    print(f"Hazards after 5 steps: {len(environment.hazards)}")
    for start, end in [
        (environment.start, (environment.start[0] + 1, environment.start[1])),
        (environment.start, (environment.start[0] + 1, environment.start[1] + 1)),
    ]:
        print(
            f"Sample energy {start} -> {end}: "
            f"{environment.step_energy_cost(start, end):.3f}"
        )

    figure, axis = plt.subplots(figsize=(10, 10))
    axis.imshow(environment.elevation, cmap="terrain", origin="lower")
    axis.imshow(
        np.ma.masked_where(~environment.obstacles, environment.obstacles),
        cmap="gray",
        alpha=0.8,
        origin="lower",
    )
    for hazard in environment.hazards:
        axis.add_patch(
            Circle(
                (hazard.x, hazard.y),
                hazard.radius,
                facecolor="deepskyblue",
                edgecolor="blue",
                alpha=0.25,
            )
        )
    axis.scatter(*environment.start, color="lime", marker="o", label="Start")
    axis.scatter(*environment.goal, color="red", marker="*", label="Goal")
    depot_x, depot_y = zip(*environment.depots)
    axis.scatter(depot_x, depot_y, color="gold", marker="s", label="Depots")
    axis.set(title="Seed 42: Terrain, Obstacles, Hazards, and Landmarks")
    axis.set_xlim(-0.5, environment.width - 0.5)
    axis.set_ylim(-0.5, environment.height - 0.5)
    axis.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig("debug_map.png", dpi=150)
    plt.close(figure)
    print("Saved debug_map.png")
