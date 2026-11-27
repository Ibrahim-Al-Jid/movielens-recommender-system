"""Figures for the README."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"Random": "#9aa0a6", "Popularity": "#f4b400", "ItemKNN": "#4285f4",
          "ALS": "#0f9d58", "Content": "#ab47bc", "Hybrid": "#db4437"}


def make_plots(payload: dict, tune, als_loss, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    test = payload["test"]
    names = list(test)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, key, title in zip(axes, ("ndcg", "recall", "coverage"),
                              ("NDCG@10", "Recall@10", "Catalogue coverage@10")):
        vals = [test[n][key] for n in names]
        ax.bar(names, vals, color=[COLORS[n] for n in names])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        if key == "ndcg":
            err = [[test[n]["ndcg"] - test[n]["ndcg_ci95"][0] for n in names],
                   [test[n]["ndcg_ci95"][1] - test[n]["ndcg"] for n in names]]
            ax.errorbar(range(len(names)), vals, yerr=err, fmt="none", ecolor="black", capsize=3)
    fig.suptitle("Held-out test: later ratings of each user (error bars: 95% bootstrap CI over users)")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4))
    for n in names:
        ax.scatter(test[n]["popularity_percentile"], test[n]["ndcg"], s=90, color=COLORS[n], label=n)
        ax.annotate(n, (test[n]["popularity_percentile"], test[n]["ndcg"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Average popularity percentile of recommended items")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Accuracy vs. reliance on blockbusters")
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_popularity.png", dpi=140)
    plt.close(fig)

    act = payload["ndcg_by_user_activity"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    models = ["Popularity", "ItemKNN", "ALS", "Hybrid"]
    x = np.arange(len(act))
    for i, m in enumerate(models):
        ax.bar(x + i * 0.2 - 0.3, [act[b][m] for b in act], 0.2, label=m, color=COLORS[m])
    ax.set_xticks(x, [f"{b}\n({act[b]['users']} users)" for b in act])
    ax.set_ylabel("NDCG@10")
    ax.set_title("Test NDCG@10 by how many ratings the user has (train + validation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "ndcg_by_activity.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(range(1, len(als_loss) + 1), als_loss, marker="o", color=COLORS["ALS"])
    ax.set_xlabel("ALS iteration")
    ax.set_ylabel("Weighted squared loss")
    ax.set_title("ALS training loss decreases every iteration")
    fig.tight_layout()
    fig.savefig(out / "als_loss.png", dpi=140)
    plt.close(fig)
