
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)

# Same style as User-Based CF figures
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
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)
    print(f"Generated: {name}")



# ==========================================
# Figure 1: Algorithm Development
# ==========================================

stages = [
    "Initial\nBinary Cosine",
    "Neighborhood\nSelection",
    "Common-User\nFiltering",
    "Popularity\nAdjustment",
    "Similarity\nExponent",
    "Activity\nWeighting"
]

ndcg = [
    0.18627907574147617,
    0.18843144884768714,
    0.1892592798062732,
    0.19328611751793198,
    0.19512735790810656,
    0.20414793603728185
]

fig, ax = plt.subplots()

ax.plot(
    stages,
    ndcg,
    marker="o",
    linewidth=2
)

for i, value in enumerate(ndcg):
    ax.annotate(
        f"{value:.3f}",
        (i, value),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

ax.set_xlabel("Algorithm Refinement")
ax.set_ylabel("NDCG@10")
ax.set_title("Algorithm Development")
ax.set_ylim(0.18, 0.208)
ax.grid(axis="y", alpha=0.25)

save_figure(fig, "item_01_algorithm_development")



# # ==========================================
# # Figure 2: Shuffle Partition Tuning
# # Fixed: 2 threads, V5 self-join
# # ==========================================

# partitions = np.array([8, 16, 32, 64, 128, 200])

# runtime = np.array([
#     34.641,
#     35.524,
#     36.428,
#     40.417,
#     50.052,
#     59.127
# ])

# fig, ax = plt.subplots()

# ax.plot(
#     partitions,
#     runtime,
#     marker="o",
#     linewidth=2
# )

# best_idx = np.argmin(runtime)

# ax.scatter(
#     partitions[best_idx],
#     runtime[best_idx],
#     s=100,
#     zorder=3,
#     label="Best configuration"
# )

# for p, t in zip(partitions, runtime):
#     ax.annotate(
#         f"{t:.1f}",
#         (p, t),
#         xytext=(0, 8),
#         textcoords="offset points",
#         ha="center",
#         fontsize=9
#     )

# ax.set_xlabel("Shuffle Partitions")
# ax.set_ylabel("Runtime (seconds)")
# ax.set_title("Impact of Shuffle Partition Count")

# ax.set_xscale("log", base=2)
# ax.set_xticks(partitions)
# ax.set_xticklabels(partitions)
# ax.set_ylim(runtime.min() - 10, runtime.max() + 15)

# ax.legend()
# ax.grid(alpha=0.25)

# save_figure(fig, "item_03_partition_tuning")


# # ==========================================
# # Figure 3: Strong Scaling
# # Fixed: 8 partitions, V5 self-join
# # ==========================================

# threads = np.array([1, 2, 4, 8])

# runtime = np.array([
#     47.231,
#     34.641,
#     33.203,
#     34.046
# ])

# baseline = runtime[0]
# speedup = baseline / runtime

# fig, ax = plt.subplots()

# ax.plot(
#     threads,
#     threads,
#     linestyle="--",
#     label="Ideal Speedup"
# )

# ax.plot(
#     threads,
#     speedup,
#     marker="o",
#     linewidth=2,
#     label="Actual Speedup"
# )

# for p, s in zip(threads, speedup):
#     ax.annotate(
#         f"{s:.2f}x",
#         (p, s),
#         xytext=(0, 8),
#         textcoords="offset points",
#         ha="center",
#         fontsize=9
#     )

# ax.set_xlabel("Number of Spark Execution Threads")
# ax.set_ylabel("Speedup")
# ax.set_title("Strong Scaling Performance")
# ax.set_xticks(threads)
# ax.set_ylim(0, max(threads) + 0.5)

# ax.legend()
# ax.grid(alpha=0.25)

# save_figure(fig, "item_04_strong_scaling")


# print("\nAll item-based figures generated successfully.")
