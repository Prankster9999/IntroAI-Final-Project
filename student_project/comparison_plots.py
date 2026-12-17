import numpy as np
import pandas as pd
from matplotlib.figure import Figure

INK = "#18334b"
TEAL = "#007d72"
TITLES = {
    "boosting": "Gradient boosting",
    "forest": "Random forest",
    "logistic": "Logistic regression",
    "average": "Equal averaging",
    "selected_forest": "Forest, 15 features",
    "selected_logistic": "Logistic, 15 features",
    "stack": "Stacking",
    "online_ensemble": "Online",
    "frozen_ensemble": "Frozen",
}


def split_spread(output):
    gaps = pd.read_csv(output / "paired_differences.csv")
    results = pd.read_csv(output / "scores_by_seed.csv")
    fig = Figure(figsize=(12, 5.8))
    fig.subplots_adjust(left=0.34, right=0.97, bottom=0.2, top=0.77, wspace=0.15)
    fig.text(0.035, 0.90, "How did the models compare?", color=INK, weight="bold", size=19)
    fig.text(
        0.035,
        0.84,
        "Each score is the first model's score minus the second's. Positive values favour the first model.",
        color=INK,
    )
    for ax, metric, title in zip(
        fig.subplots(1, 2), ["f1", "roc_auc"], ["F1 change", "ROC-AUC change"]
    ):
        scores = results.pivot(index="seed", columns="model", values=metric)
        labels = []
        ax.axvline(0, color=INK, linewidth=1, zorder=0)
        for i, pair in enumerate(gaps[gaps.metric == metric].itertuples()):
            labels.append(f"{TITLES[pair.model]} vs. {TITLES[pair.baseline]}")
            changes = scores[pair.model] - scores[pair.baseline]
            ax.scatter(changes, np.full(len(changes), i - 0.14), s=26, color="#517eac", alpha=0.55)
            ax.hlines(i + 0.12, pair.ci_low, pair.ci_high, color=TEAL, lw=2.5)
            ax.scatter(pair.mean_change, i + 0.12, color=TEAL, marker="D", s=40)
        ax.set_title(title, color=INK, weight="bold")
        ax.set_yticks(range(len(labels)), labels if metric == "f1" else [])
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.locator_params(axis="x", nbins=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce5ea")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors=INK)
    fig.text(
        0.035,
        0.085,
        "Each blue dot shows one shuffle. Green diamonds mark the mean and the lines show paired 95% bootstrap intervals.",
        color=INK,
    )
    fig.text(
        0.035,
        0.04,
        "I resampled students within each class, kept each student's predictions together and used the same fitted models.",
        color=INK,
        size=9,
    )
    fig.savefig(output / "reliability.png", dpi=180)


def seat_chart(output):
    summary = pd.read_csv(output / "tutoring_budget.csv")
    grid = summary.pivot(index="model", columns="seats", values="identified")
    grid = grid.loc[grid.mean(axis=1).sort_values(ascending=False).index].rename(index=TITLES)
    lottery = summary.groupby("seats").random_expected.first()
    grid.loc["Random allocation"] = lottery
    fig = Figure(figsize=(10, 5.8))
    fig.subplots_adjust(left=0.25, right=0.96, bottom=0.18, top=0.75)
    fig.text(
        0.04, 0.90, "How many students on the list failed maths?", color=INK, weight="bold", size=19
    )
    fig.text(
        0.04,
        0.84,
        "I tried six different list sizes and averaged the counts over ten shuffles.",
        color=INK,
    )
    ax = fig.subplots()
    ax.imshow(grid / lottery, cmap="BuGn", vmin=0.95, vmax=2.65, aspect="auto")
    ax.set_xticks(range(len(grid.columns)), [f"{n} places" for n in grid.columns])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(grid)), grid.index)
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.spines[:].set_visible(False)
    for (row, col), count in np.ndenumerate(grid.to_numpy()):
        shade = "white" if count / lottery.iloc[col] > 2.03 else "#082438"
        weight = "bold" if count == grid.iloc[:, col].max() else "normal"
        ax.text(
            col, row, f"{count:.1f}", ha="center", va="center", color=shade, weight=weight, size=12
        )
    fig.text(
        0.04,
        0.085,
        "Darker cells show a higher ratio to the random count. Bold marks the highest count in each column.",
        color=INK,
    )
    fig.text(
        0.04,
        0.04,
        "Students tied at the cut-off had an equal chance of getting a place. I only simulated who got on the list.",
        color=INK,
        size=9,
    )
    fig.savefig(output / "tutoring_budget.png", dpi=180)


def draw_comparisons(output):
    split_spread(output)
    seat_chart(output)
