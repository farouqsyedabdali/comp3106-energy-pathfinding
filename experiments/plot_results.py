from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ALGORITHMS = ("dijkstra", "greedy", "astar", "lpa_star")
ALGORITHM_LABELS = {
    "dijkstra": "Dijkstra",
    "greedy": "Greedy BFS",
    "astar": "A*",
    "lpa_star": "LPA*",
}
DENSITIES = (0.1, 0.2, 0.3, 0.4)
HAZARD_SPEEDS = ("stationary", "slow", "fast")
COLORS = ("#4C78A8", "#F58518", "#54A24B", "#E45756")


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def finite_float(value) -> float:
    try:
        parsed = float(value)
        return parsed if parsed == parsed and parsed not in (
            float("inf"),
            float("-inf"),
        ) else 0.0
    except (TypeError, ValueError):
        return 0.0


def grouped_mean(
    rows,
    field: str,
    algorithm: str,
    density=None,
    hazard_speed=None,
) -> float:
    selected = [
        row
        for row in rows
        if row["algorithm"] == algorithm
        and (density is None or finite_float(row["obstacle_density"]) == density)
        and (
            hazard_speed is None
            or row["hazard_speed"] == hazard_speed
        )
        and row[field] != ""
    ]
    values = [finite_float(row[field]) for row in selected]
    return sum(values) / len(values) if values else 0.0


def save_figure(fig, output_dir: Path, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_plots(csv_path: Path, plot_dir: Path) -> None:
    rows = read_csv(csv_path)
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(8, 5.5))
    for algorithm, color in zip(ALGORITHMS, COLORS):
        rates = []
        for density in DENSITIES:
            selected = [
                row
                for row in rows
                if row["algorithm"] == algorithm
                and finite_float(row["obstacle_density"]) == density
            ]
            success = sum(
                row["success"].strip().lower() == "true"
                for row in selected
            )
            rates.append(100.0 * success / len(selected) if selected else 0.0)
        axis.plot(
            [density * 100 for density in DENSITIES],
            rates,
            marker="o",
            linewidth=2,
            label=ALGORITHM_LABELS[algorithm],
            color=color,
        )
    axis.set(
        xlabel="Obstacle Density",
        ylabel="Success Rate (%)",
        title="Success Rate vs. Obstacle Density",
        ylim=(0, 105),
    )
    axis.set_xticks([density * 100 for density in DENSITIES])
    axis.grid(True, alpha=0.25)
    axis.legend()
    save_figure(fig, plot_dir, "success_rate_vs_density.png")

    fig, axis = plt.subplots(figsize=(8, 5.5))
    width = 0.18
    positions = list(range(len(DENSITIES)))
    for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
        values = [
            grouped_mean(rows, "nodes_expanded", algorithm, density=density)
            for density in DENSITIES
        ]
        offsets = [
            position + (index - 1.5) * width
            for position in positions
        ]
        axis.bar(
            offsets,
            values,
            width,
            label=ALGORITHM_LABELS[algorithm],
            color=color,
        )
    axis.set_yscale("log")
    axis.set(
        xlabel="Obstacle Density",
        ylabel="Nodes Expanded (log scale)",
        title="Nodes Expanded by Algorithm",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{density:.0%}" for density in DENSITIES])
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, plot_dir, "nodes_expanded_comparison.png")

    fig, axis = plt.subplots(figsize=(8, 5.5))
    width = 0.35
    positions = list(range(len(HAZARD_SPEEDS)))
    for index, algorithm in enumerate(("lpa_star", "astar")):
        values = [
            grouped_mean(
                rows,
                "lpa_vs_astar_replan_ms",
                algorithm,
                hazard_speed=speed,
            )
            for speed in HAZARD_SPEEDS
        ]
        offsets = [
            position + (index - 0.5) * width
            for position in positions
        ]
        axis.bar(
            offsets,
            values,
            width,
            label=ALGORITHM_LABELS[algorithm],
            color=COLORS[ALGORITHMS.index(algorithm)],
        )
    axis.set(
        xlabel="Hazard Speed",
        ylabel="Average Replan Time (ms)",
        title="LPA* vs. A* Replan Time",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([speed.title() for speed in HAZARD_SPEEDS])
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, plot_dir, "replan_time_lpa_vs_astar.png")

    fig, axis = plt.subplots(figsize=(8, 5.5))
    width = 0.18
    positions = list(range(len(DENSITIES)))
    for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
        values = []
        for density in DENSITIES:
            selected = [
                row
                for row in rows
                if row["algorithm"] == algorithm
                and finite_float(row["obstacle_density"]) == density
                and row["path_cost_ratio"] != ""
            ]
            ratio_values = [
                finite_float(row["path_cost_ratio"])
                for row in selected
            ]
            values.append(
                sum(ratio_values) / len(ratio_values)
                if ratio_values
                else 1.0
            )
        offsets = [
            position + (index - 1.5) * width
            for position in positions
        ]
        axis.bar(
            offsets,
            values,
            width,
            label=ALGORITHM_LABELS[algorithm],
            color=color,
        )
    axis.set(
        xlabel="Obstacle Density",
        ylabel="Path Cost Ratio (C / C*)",
        title="Dynamic Path Cost Relative to Optimal Baseline",
        ylim=(0.0, None),
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{density:.0%}" for density in DENSITIES])
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, plot_dir, "path_cost_ratio.png")

    fig, axis = plt.subplots(figsize=(8, 5.5))
    width = 0.18
    positions = list(range(len(DENSITIES)))
    for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
        values = [
            grouped_mean(
                rows,
                "plan_replan_time_ms",
                algorithm,
                density=density,
            )
            for density in DENSITIES
        ]
        offsets = [
            position + (index - 1.5) * width
            for position in positions
        ]
        axis.bar(
            offsets,
            values,
            width,
            label=ALGORITHM_LABELS[algorithm],
            color=color,
        )
    axis.set(
        xlabel="Obstacle Density",
        ylabel="Total Planning + Replanning Time (ms)",
        title="Planning and Replanning Time",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{density:.0%}" for density in DENSITIES])
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    save_figure(fig, plot_dir, "planning_time_comparison.png")


def main():
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    generate_plots(
        results_dir / "benchmark_results.csv",
        results_dir / "plots",
    )


if __name__ == "__main__":
    main()
