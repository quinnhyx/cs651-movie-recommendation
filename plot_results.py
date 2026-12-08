
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS = Path("results")
FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)

algorithm = pd.read_csv(RESULTS / "algorithm_results.csv")
performance = pd.read_csv(RESULTS / "performance_results.csv")
final = pd.read_csv(RESULTS / "final_results.csv")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.figsize": (7, 4.5),
    "figure.dpi": 150
})


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png",
                dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print(f"Generated: {name}")


# ==========================================
# Figure 1: Algorithm Development
# ==========================================

# Representative overall validation results
# from historical experiment records.
# These are explicitly selected configurations,
# not maxima across all user subgroups.

versions = [
    "V2", "V3", "V6", "V7", "V8",
    "V9", "V10", "V11", "V12-16"
]

ndcg = [
    0.06395308445860763,
    0.06872661444614704,
    0.11853218064926696,
    0.14957781625356267,
    0.16260355964907824,
    0.18395276025846546,
    0.2162599887049625,
    0.22743050476898355,
    0.22947210521724845
]

fig, ax = plt.subplots()

ax.plot(versions, ndcg, marker="o", linewidth=2)

for i, value in enumerate(ndcg):
    ax.annotate(
        f"{value:.3f}",
        (i, value),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_xlabel("Algorithm Version")
ax.set_ylabel("NDCG@10")
ax.set_title("Algorithm Development")
ax.set_ylim(0, 0.27)
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "01_algorithm_development")


# ==========================================
# Figure 2: Final Recommendation Quality
# ==========================================

test = final[final["split"] == "test"].copy()

methods = [
    "Popularity Count",
    "Positive Popularity",
    "Final User-based CF"
]

test = test.set_index("method").loc[methods]

metrics = ["Precision@K", "Recall@K", "NDCG@K"]
labels = ["Precision@10", "Recall@10", "NDCG@10"]

x = np.arange(len(metrics))
width = 0.24

fig, ax = plt.subplots()

for i, method in enumerate(methods):
    values = test.loc[method, metrics].astype(float)

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=method
    )

    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Score")
ax.set_title("Recommendation Quality on Test Set")
ax.set_ylim(0, 0.43)
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "02_recommendation_quality")


# ==========================================
# Figure 3: Shuffle Partition Tuning
# ==========================================

partition = performance[
    performance["category"] == "partition_tuning"
].sort_values("partitions")

partitions = partition["partitions"].astype(int)
runtime = partition["recommendationTimeSeconds"]

fig, ax = plt.subplots()

ax.plot(partitions, runtime, marker="o", linewidth=2)

best = partition.loc[runtime.idxmin()]

ax.scatter(
    best["partitions"],
    best["recommendationTimeSeconds"],
    s=100,
    zorder=3,
    label="Best configuration"
)

for p, t in zip(partitions, runtime):
    ax.annotate(
        f"{t:.1f}",
        (p, t),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_xlabel("Shuffle Partitions")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("Impact of Shuffle Partition Count")
ax.set_xscale("log", base=2)
ax.set_xticks(partitions)
ax.set_xticklabels(partitions)
ax.set_ylim(runtime.min() - 10, runtime.max() + 15)
ax.legend()
ax.grid(alpha=0.25)

save_figure(fig, "03_partition_tuning")


# ==========================================
# Figure 4: Strong Scaling
# ==========================================

scaling = performance[
    performance["category"] == "scalability"
].sort_values("threads")

threads = scaling["threads"].astype(int)
runtime = scaling["recommendationTimeSeconds"]

baseline = scaling.loc[
    scaling["threads"] == 1,
    "recommendationTimeSeconds"
].iloc[0]

speedup = baseline / runtime

fig, ax = plt.subplots()

ax.plot(
    threads, threads,
    linestyle="--",
    label="Ideal Speedup"
)

ax.plot(
    threads, speedup,
    marker="o",
    linewidth=2,
    label="Actual Speedup"
)

for p, s in zip(threads, speedup):
    ax.annotate(
        f"{s:.2f}x",
        (p, s),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_xlabel("Number of Spark Execution Threads")
ax.set_ylabel("Speedup")
ax.set_title("Strong Scaling Performance")
ax.set_xticks(threads)
ax.set_ylim(0, max(threads) + 0.5)
ax.legend()
ax.grid(alpha=0.25)

save_figure(fig, "04_strong_scaling")


# ==========================================
# Figure 5: Stage Runtime Breakdown
# ==========================================

stages = {
    "Similarity": "similarityTimeSeconds",
    "Neighbor Selection": "neighborSelectionTimeSeconds",
    "Candidate Generation": "candidateGenerationTimeSeconds",
    "Ranking": "rankingTimeSeconds"
}

fig, ax = plt.subplots()

x = np.arange(len(threads))
bottom = np.zeros(len(threads))

for label, column in stages.items():
    values = scaling[column].to_numpy()

    ax.bar(
        x, values,
        bottom=bottom,
        label=label,
        width=0.6
    )

    bottom += values

overhead = np.maximum(runtime.to_numpy() - bottom, 0)

ax.bar(
    x, overhead,
    bottom=bottom,
    label="Other Overhead",
    width=0.6
)

for i, t in enumerate(runtime):
    ax.text(
        i, t + 4,
        f"{t:.1f}s",
        ha="center",
        fontsize=10
    )

ax.set_xticks(x)
ax.set_xticklabels(threads)
ax.set_xlabel("Number of Spark Execution Threads")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("Stage-wise Runtime Breakdown")
ax.set_ylim(0, runtime.max() * 1.15)
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "05_runtime_breakdown")

print("\nAll figures generated successfully.")
