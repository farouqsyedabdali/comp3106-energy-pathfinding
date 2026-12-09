from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.algorithms import dijkstra_search, run_dynamic_episode
from src.environment import Environment


ALGORITHMS = ("dijkstra", "greedy", "astar", "lpa_star")
DENSITIES = (0.1, 0.2, 0.3, 0.4)
HAZARD_SPEEDS = ("stationary", "slow", "fast")


def run_combination(args):
    seed, obstacle_density, hazard_speed = args
    env = Environment(
        seed=seed,
        obstacle_density=obstacle_density,
        hazard_speed=hazard_speed,
        num_hazards=5,
    )

    baseline_env = Environment(
        seed=seed,
        obstacle_density=obstacle_density,
        hazard_speed="stationary",
        num_hazards=5,
    )
    baseline = dijkstra_search(
        baseline_env,
        e_max=3000.0,
        allow_depots=False,
    )
    baseline_cost = baseline.total_cost if baseline.success else float("inf")

    rows = []
    for algorithm in ALGORITHMS:
        result = run_dynamic_episode(
            Environment(
                seed=seed,
                obstacle_density=obstacle_density,
                hazard_speed=hazard_speed,
                num_hazards=5,
            ),
            algorithm=algorithm,
            e_max=300.0,
            e_crit=30.0,
        )
        ratio = ""
        if result.success and baseline_cost > 0.0 and baseline_cost != float("inf"):
            ratio = result.total_cost / baseline_cost

        replan_metric = (
            result.avg_replan_time_ms
            if algorithm in ("lpa_star", "astar")
            else 0.0
        )
        rows.append(
            {
                "nodes_expanded": result.nodes_expanded,
                "plan_replan_time_ms":
                    result.planning_time_ms + result.total_replan_time_ms,
                "path_cost_ratio": ratio,
                "lpa_vs_astar_replan_ms": replan_metric,
                "success": bool(result.success),
                "depot_visits": result.depot_visits,
                "replan_count": result.replan_count,
                "total_cost": result.total_cost,
                "seed": seed,
                "obstacle_density": obstacle_density,
                "hazard_speed": hazard_speed,
                "algorithm": algorithm,
            }
        )
    return rows


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def population_std(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    average = mean(values)
    return (
        sum((value - average) ** 2 for value in values) / len(values)
    ) ** 0.5


def finite_float(value) -> float:
    try:
        parsed = float(value)
        return parsed if parsed == parsed and parsed not in (
            float("inf"),
            float("-inf"),
        ) else 0.0
    except (TypeError, ValueError):
        return 0.0


def write_results(rows, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "benchmark_results.csv"
    fieldnames = [
        "seed",
        "obstacle_density",
        "hazard_speed",
        "algorithm",
        "nodes_expanded",
        "plan_replan_time_ms",
        "path_cost_ratio",
        "lpa_vs_astar_replan_ms",
        "success",
        "depot_visits",
        "replan_count",
        "total_cost",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows, results_dir: Path) -> None:
    numeric_fields = (
        "nodes_expanded",
        "plan_replan_time_ms",
        "path_cost_ratio",
        "lpa_vs_astar_replan_ms",
        "success",
        "depot_visits",
        "replan_count",
        "total_cost",
    )
    grouped = {}
    for row in rows:
        key = (
            row["algorithm"],
            row["obstacle_density"],
            row["hazard_speed"],
        )
        grouped.setdefault(key, []).append(row)

    fieldnames = ["algorithm", "obstacle_density", "hazard_speed"]
    for field in numeric_fields:
        fieldnames.extend((f"{field}_mean", f"{field}_std"))

    summary_rows = []
    for key in sorted(
        grouped,
        key=lambda item: (
            ALGORITHMS.index(item[0]),
            DENSITIES.index(item[1]),
            HAZARD_SPEEDS.index(item[2]),
        ),
    ):
        group = grouped[key]
        summary = {
            "algorithm": key[0],
            "obstacle_density": key[1],
            "hazard_speed": key[2],
        }
        for field in numeric_fields:
            values = [
                finite_float(row[field])
                if field != "success"
                else float(row[field])
                for row in group
                if row[field] != "" and row[field] is not None
            ]
            summary[f"{field}_mean"] = mean(values)
            summary[f"{field}_std"] = population_std(values)
        summary_rows.append(summary)

    summary_path = results_dir / "summary_stats.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSummary (mean)")
    print(
        f"{'Algorithm':<10} {'Density':>8} {'Hazards':<10} "
        f"{'Success':>9} {'Nodes':>10} {'Plan+Replan ms':>16}"
    )
    print("-" * 75)
    for row in summary_rows:
        print(
            f"{row['algorithm']:<10} "
            f"{row['obstacle_density']:>7.1%} "
            f"{row['hazard_speed']:<10} "
            f"{row['success_mean']:>8.1%} "
            f"{row['nodes_expanded_mean']:>10.1f} "
            f"{row['plan_replan_time_ms_mean']:>16.2f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Monte Carlo dynamic pathfinding benchmark."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=200,
        help="Number of seeds, starting at 0 (default: 200).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Process pool workers (default: available CPU cores).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.seeds < 1:
        raise SystemExit("--seeds must be at least 1")

    combinations = [
        (seed, density, speed)
        for seed in range(args.seeds)
        for density in DENSITIES
        for speed in HAZARD_SPEEDS
    ]

    worker_count = args.workers or min(
        os.cpu_count() or 1,
        32,
        len(combinations),
    )
    started = time.perf_counter()
    rows = []
    context = (
        ProcessPoolExecutor(max_workers=worker_count)
        if worker_count > 1
        else None
    )
    if context is not None:
        with context as pool:
            for combination_rows in pool.map(run_combination, combinations):
                rows.extend(combination_rows)
    else:
        for combination in combinations:
            rows.extend(run_combination(combination))

    elapsed = time.perf_counter() - started
    results_dir = PROJECT_ROOT / "results"
    write_results(rows, results_dir)
    write_summary(rows, results_dir)

    plots_dir = results_dir / "plots"
    sys.argv = [str(PROJECT_ROOT / "experiments" / "plot_results.py")]
    from plot_results import generate_plots
    generate_plots(results_dir / "benchmark_results.csv", plots_dir)

    print(
        f"\nRan {len(rows)} episodes for {args.seeds} seed(s) "
        f"with {worker_count} worker(s) in {elapsed:.2f} seconds."
    )


if __name__ == "__main__":
    main()
