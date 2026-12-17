from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import phase2

SPLIT_SEEDS = range(42, 52)
SEATS = (20, 40, 50, 60, 80, 100)
PAIRINGS = [
    ("selected_forest", "forest"),
    ("selected_logistic", "logistic"),
    ("stack", "average"),
    ("stack", "boosting"),
    ("online_ensemble", "frozen_ensemble"),
]


def one_shuffle(seed):
    X, y = phase2.full_dataset()
    offline, _ = phase2.offline_experiment(X, y, seed, keep_rows=True)
    streamed = phase2.online_experiment(X, y, seed, keep_rows=True)
    return offline.drop(columns="fold"), streamed.drop(columns=["run", "batch"])


def draw_rosters(y, draws=2000, seed=phase2.SEED):
    rng = np.random.default_rng(seed)
    rosters = []
    for label in (1, 0):
        pool = np.flatnonzero(y == label)
        if not len(pool):
            raise ValueError("Both classes are needed for ROC-AUC")
        rosters.append(rng.choice(pool, size=(draws, len(pool)), replace=True))
    return np.column_stack(rosters)


def resampled_scores(frame, y, rosters):
    ordered = frame.sort_index(kind="stable")
    visits = len(ordered) // len(y)
    if not visits or not np.array_equal(ordered.index, np.repeat(np.arange(len(y)), visits)):
        raise ValueError("Every student must have the same number of predictions")
    if not np.array_equal(ordered["target"], np.repeat(y, visits)):
        raise ValueError("Student labels and predictions are misaligned")

    positive_rows = np.repeat(y[rosters] == 1, visits, axis=1)
    positives = positive_rows.sum(axis=1)
    negatives = len(frame) - positives
    samples = {}
    for name in ordered.columns.drop("target"):
        by_student = ordered[name].to_numpy().reshape(len(y), visits)
        scores = by_student[rosters].reshape(len(rosters), -1)
        flags = scores >= 0.5
        hits = (flags & positive_rows).sum(axis=1)
        f1 = 2 * hits / (positives + flags.sum(axis=1))
        ranks = pd.DataFrame(scores).rank(axis=1, method="average").to_numpy()
        rank_sum = np.sum(ranks, axis=1, where=positive_rows)
        auc = (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
        samples[name] = {"f1": f1, "roc_auc": auc}
    return samples


def tutoring_yield(risk, target, seats):
    if not 0 < seats <= len(risk):
        raise ValueError("The seat count must fit the student roster")
    cutoff = np.sort(risk)[-seats]
    ahead = risk > cutoff
    tied = risk == cutoff
    open_seats = seats - ahead.sum()
    guaranteed = target[ahead].sum()
    expected_from_ties = open_seats * target[tied].mean()
    return guaranteed + expected_from_ties


def fill_shortlists(offline, capacities=SEATS):
    target = offline["target"].to_numpy()
    at_risk = target.sum()
    rows = []
    for seats in capacities:
        lottery = seats * at_risk / len(target)
        for model in offline.columns.drop("target"):
            risk = offline[model].to_numpy()
            reached = tutoring_yield(risk, target, seats)
            rows.append(
                {
                    "seats": seats,
                    "model": model,
                    "identified": reached,
                    "missed": at_risk - reached,
                    "precision": reached / seats,
                    "recall": reached / at_risk,
                    "random_expected": lottery,
                    "extra_vs_random": reached - lottery,
                    "lift_vs_random": reached / lottery,
                }
            )
    return pd.DataFrame(rows)


def paired_intervals(scorecard, resamples):
    rows = []
    for model, baseline in PAIRINGS:
        for measure in ("f1", "roc_auc"):
            across_splits = scorecard.pivot(index="seed", columns="model", values=measure)
            gap = across_splits[model] - across_splits[baseline]
            paired = []
            for draw in resamples:
                paired.append(draw[model][measure] - draw[baseline][measure])
            lower, upper = np.quantile(np.mean(paired, axis=0), [0.025, 0.975])
            rows.append(
                {
                    "model": model,
                    "baseline": baseline,
                    "metric": measure,
                    "mean_change": gap.mean(),
                    "ci_low": lower,
                    "ci_high": upper,
                    "wins": (gap > 0).sum(),
                    "ties": (gap == 0).sum(),
                    "splits": len(gap),
                }
            )
    return pd.DataFrame(rows)


def collect_comparisons(trials, y, rosters, capacities=SEATS):
    score_rows, resamples, budgets = [], [], []
    for seed, (offline, streamed) in trials:
        paired = {}
        for frame in (offline, streamed):
            models = frame.columns.drop("target")
            scores = phase2.metrics(frame, models)
            score_rows.append(scores.assign(seed=seed))
            paired.update(resampled_scores(frame, y, rosters))
        resamples.append(paired)
        budgets.append(fill_shortlists(offline, capacities).assign(seed=seed))

    scorecard = pd.concat(score_rows, ignore_index=True)
    allocations = pd.concat(budgets, ignore_index=True)
    spread = (
        scorecard.groupby("model")
        .agg(
            repetitions=("seed", "size"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_sd=("roc_auc", "std"),
        )
        .reset_index()
    )
    typical = allocations.drop(columns="seed").groupby(["seats", "model"], as_index=False).mean()
    return {
        "scores_by_seed": scorecard,
        "reliability": spread,
        "paired_differences": paired_intervals(scorecard, resamples),
        "tutoring_by_seed": allocations,
        "tutoring_budget": typical,
    }


def run_comparisons(output):
    from .comparison_plots import draw_comparisons

    _, y = phase2.full_dataset()
    rosters = draw_rosters(y)
    with ProcessPoolExecutor(max_workers=3) as workers:
        trials = zip(SPLIT_SEEDS, workers.map(one_shuffle, SPLIT_SEEDS))
        tables = collect_comparisons(trials, y, rosters)
    output.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.8f")
    draw_comparisons(output)
    print(tables["paired_differences"].round(4).to_string(index=False))
    print(tables["tutoring_budget"].query("seats == 50").round(3).to_string(index=False))


if __name__ == "__main__":
    run_comparisons(phase2.ROOT / "results" / "comparisons")
