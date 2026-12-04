"""Render summary figures from archived, checksum-verified experiment summaries."""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("outputs/matplotlib-cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/presentation_summary"
COLORS = {"manhattan": "#45556C", "learned": "#087F8C", "bad": "#B74D37"}
ORDER = ["random_32", "walls_32", "random_64", "walls_64"]
LABELS = ["Random 32", "Walls 32", "Random 64", "Walls 64"]


def save(fig, name):
    fig.savefig(DEST / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(DEST / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    for name, sha in json.loads((DEST / "data_checksums.json").read_text()).items():
        if hashlib.sha256((DEST / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Archived data changed: {name}")
    data = json.loads((DEST / "data/fresh_test.json").read_text())["families"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#253247",
        }
    )
    x = np.arange(4)
    for metric, title, ylabel, filename in (
        ("mean_expanded", "Search work on fresh maps", "Mean expansions per query", "expansions"),
        (
            "mean_total_ms",
            "Complete query time on fresh maps",
            "Mean time per query (ms)",
            "runtime",
        ),
    ):
        fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
        for offset, method, label in (
            (-0.2, "manhattan", "Manhattan A*"),
            (0.2, "learned", "Learned A*"),
        ):
            bars = ax.bar(
                x + offset,
                [data[k]["methods"][method][metric] for k in ORDER],
                0.36,
                color=COLORS[method],
                label=label,
            )
            ax.bar_label(
                bars, fmt="%.1f" if metric == "mean_expanded" else "%.3f", padding=4, fontsize=10
            )
        ax.set_xticks(x, LABELS)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=18)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.16)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
        fig.supxlabel(
            "120 fresh maps; 30 per family. One frozen model seed; fresh inference per query.",
            fontsize=10,
        )
        save(fig, filename)
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    values = [
        100
        * data[k]["methods"]["learned"]["optimal_paths"]
        / data[k]["methods"]["learned"]["reachable_queries"]
        for k in ORDER
    ]
    bars = ax.bar(x, values, 0.55, color=COLORS["learned"])
    ax.axhline(100, color=COLORS["manhattan"], linestyle="--", label="Manhattan: 100%")
    for bar, k in zip(bars, ORDER, strict=True):
        m = data[k]["methods"]["learned"]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{m['optimal_paths']}/{m['reachable_queries']}",
            ha="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Optimal paths among reachable queries (%)")
    ax.set_title("Path quality drops on larger maps", loc="left", pad=18)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    fig.supxlabel(
        "All methods found every reachable goal. Learned priorities have no optimality guarantee.",
        fontsize=10,
    )
    save(fig, "path_quality")
    profile = json.loads((DEST / "data/profile.json").read_text())["families"]["walls"]
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    ax.barh(1, profile["mean_total_ms"]["manhattan"], color=COLORS["manhattan"])
    left = 0
    for part, color in (
        ("input", "#C7D4E4"),
        ("cnn", "#B74D37"),
        ("output", "#D5AB8C"),
        ("search", "#087F8C"),
        ("other", "#94A3B8"),
    ):
        width = profile["profile_components_ms"][part]
        ax.barh(
            0, width, left=left, color=color, label=part.upper() if part == "cnn" else part.title()
        )
        left += width
    ax.set_yticks([0, 1], ["Learned (profiled)", "Manhattan"])
    ax.set_xlabel("Mean milliseconds per query")
    ax.set_title("Prediction cost outweighs the wall-search saving", loc="left", pad=15)
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=10)
    fig.supxlabel(
        "Separate development profile: 24 wall maps, 96 queries. Not the fresh-test timing run.",
        fontsize=10,
    )
    save(fig, "runtime_components")
    # Maps and routes are measured experiment data, not an invented search illustration.
    case = json.loads((ROOT / "presentation/demo/benefit.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.3), layout="constrained")
    blocked = np.array([[c == "#" for c in row] for row in case["grid"]])
    for ax, method, title in zip(
        axes, ("manhattan", "learned"), ("Manhattan A*", "Learned A*"), strict=True
    ):
        r = case["methods"][method]
        ax.imshow(blocked, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        path = np.array(r["path"])
        ax.plot(path[:, 1], path[:, 0], color=COLORS[method], linewidth=2)
        for point, label, color in (
            (case["start"], "S", "#B74D37"),
            (case["goal"], "G", "#087F8C"),
        ):
            ax.scatter(point[1], point[0], s=130, color=color, edgecolors="white", zorder=4)
            ax.text(
                point[1],
                point[0],
                label,
                color="white",
                ha="center",
                va="center",
                fontsize=8,
                weight="bold",
                zorder=5,
            )
        ax.set_title(
            f"{title}\n{r['stats']['expanded']} expansions, path length {r['cost']}", fontsize=13
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.supxlabel(
        "Selected development illustration. Lines show returned paths, not expansion traces.",
        fontsize=10,
    )
    save(fig, "demo_paths")
    examples = json.loads((DEST / "data/environment_examples.json").read_text())["examples"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7), layout="constrained")
    for ax, example, title in zip(
        axes, examples, ("Random obstacles", "Walls with gaps"), strict=True
    ):
        blocked = np.array([[cell == "#" for cell in row] for row in example["grid"]])
        ax.imshow(blocked, cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=17, pad=12)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.supxlabel("32 × 32 examples. Black = blocked; white = free.", fontsize=12)
    save(fig, "environment_examples")
    print(f"Saved six PNG/SVG figure pairs in {DEST}")


if __name__ == "__main__":
    main()
