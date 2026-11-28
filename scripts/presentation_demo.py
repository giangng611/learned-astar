"""A repeatable terminal demonstration with saved evidence and optional live search."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from learned_astar.data import reverse_bfs
from learned_astar.environments import Grid, validate_path
from learned_astar.models import load_model
from learned_astar.reproducibility import configure_torch
from learned_astar.search import astar
from learned_astar.search.learned import learned_astar
from learned_astar.terminal import render_map

ROOT = Path(__file__).resolve().parents[1]


def run_case(case="benefit", live=False):
    data = json.loads((ROOT / "presentation/demo" / f"{case}.json").read_text())
    grid, start, goal = Grid.from_ascii(data["grid"]), tuple(data["start"]), tuple(data["goal"])
    optimal = int(reverse_bfs(grid, goal)[start])
    results = data["methods"]
    if live:
        checkpoint = ROOT / data["checkpoint"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != data["checkpoint_sha256"]:
            raise ValueError("Demo checkpoint changed")
        configure_torch(7, 1)
        model, _ = load_model(checkpoint)
        methods = {
            "manhattan": lambda: astar(grid, start, goal),
            "learned": lambda: learned_astar(grid, start, goal, model),
        }
        current = {}
        for name, search in methods.items():
            search()  # Warm-up is outside the displayed query time.
            begun = time.perf_counter()
            result = search()
            elapsed = time.perf_counter() - begun
            row = asdict(result)
            if (
                any(row[k] != results[name][k] for k in ("status", "cost", "stats"))
                or [list(c) for c in result.path] != results[name]["path"]
            ):
                raise ValueError("Live result differs from the saved demonstration")
            current[name] = {**row, "timing": {"total_seconds": elapsed}}
        results = current
    for result in results.values():
        validate_path(grid, [tuple(c) for c in result["path"]], start, goal, result["cost"])
        if result["cost"] != optimal:
            raise ValueError("This demonstration expects two optimal paths")
    mode = "LIVE search (fresh CNN prediction)" if live else "REPLAY of saved development results"
    print(f"\n{case.upper()} CASE: {mode}")
    print("Selected illustration; use the full fresh test for performance claims.")
    print(f"Same map, start {start}, goal {goal}. BFS shortest length: {optimal}")
    print("S=start, G=goal, #=wall, *=returned path, .=free cell\n")
    print(f"{'MANHATTAN A*':<35} LEARNED A*")
    maps = [
        render_map(grid, start, goal, results[m]["path"]).splitlines()
        for m in ("manhattan", "learned")
    ]
    for left, right in zip(*maps, strict=True):
        print(f"{left:<35} {right}")
    print(
        f"\n{'Method':<15} {'Path length':>12} {'Expansions':>12} "
        f"{'Re-expansions':>14} {'Time (ms)':>12}"
    )
    for method, r in results.items():
        print(
            f"{method:<15} {r['cost']:>12} {r['stats']['expanded']:>12} "
            f"{r['stats']['reexpanded']:>14} {1000 * r['timing']['total_seconds']:>12.3f}"
        )
    print(
        "Live times are illustrative single-query values."
        if live
        else "Times are saved median-query repetitions from the development profile."
    )
    print("A shorter path and a faster computation are different goals.\n")
    return data, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("benefit", "regression"), default="benefit")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run_case(args.case, args.live)
