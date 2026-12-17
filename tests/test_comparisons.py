import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from student_project import comparisons as study


def test_rosters_keep_class_counts():
    y = np.array([0, 1, 0, 0, 1])
    roster = study.draw_rosters(y, draws=25)
    assert roster.shape == (25, 5)
    np.testing.assert_array_equal(y[roster].sum(axis=1), np.full(25, 2))
    np.testing.assert_array_equal(study.draw_rosters(y, draws=25), roster)
    assert any(len(set(row)) < len(y) for row in roster)


@pytest.mark.parametrize("visits", [1, 4])
def test_paired_scores_follow_students_across_runs(visits):
    y = np.array([0, 1, 1, 0, 1, 0])
    rows = np.tile(np.arange(len(y)), visits)
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "target": y[rows],
            "tied": rng.choice([0.2, 0.5, 0.8], len(rows)),
            "flat": 0.5,
        },
        index=rows,
    ).sample(frac=1, random_state=12)
    rosters = study.draw_rosters(y, draws=12)[:, ::-1]
    actual = study.resampled_scores(frame, y, rosters)
    for i, roster in enumerate(rosters):
        sample = frame.loc[roster]
        for name in ["tied", "flat"]:
            f1 = f1_score(sample.target, sample[name] >= 0.5)
            auc = roc_auc_score(sample.target, sample[name])
            assert actual[name]["f1"][i] == pytest.approx(f1)
            assert actual[name]["roc_auc"][i] == pytest.approx(auc)
    with pytest.raises(ValueError, match="misaligned"):
        study.resampled_scores(frame.assign(target=1 - frame.target), y, rosters)


def test_tutoring_cutoff_lottery_is_independent_of_row_order():
    risk = np.array([0.9, 0.7, 0.7, 0.7, 0.2])
    labels = np.array([1, 1, 0, 1, 0])
    assert study.tutoring_yield(risk, labels, 2) == pytest.approx(1 + 2 / 3)
    assert study.tutoring_yield(risk[::-1], labels[::-1], 2) == pytest.approx(1 + 2 / 3)
    assert study.tutoring_yield(risk, labels, 5) == 3
    for size in [0, 6]:
        with pytest.raises(ValueError):
            study.tutoring_yield(risk, labels, size)


def test_budget_counts_and_random_allocation():
    frame = pd.DataFrame({"target": [1, 0, 0, 1], "ideal": [1, 0, 0, 1], "flat": 0.3})
    table = study.fill_shortlists(frame, [1, 2, 3, 4])
    np.testing.assert_allclose(table.identified + table.missed, 2)
    np.testing.assert_allclose(table.precision * table.seats, table.identified)
    np.testing.assert_allclose(table.recall * 2, table.identified)
    np.testing.assert_allclose(table.random_expected, table.seats / 2)
    np.testing.assert_allclose(table[table.model == "flat"].lift_vs_random, 1)
    np.testing.assert_allclose(table[table.model == "ideal"].identified, [1, 2, 2, 2])


def test_comparison_tables_keep_identical_models_paired():
    y = np.array([0, 1, 1, 0])
    offline = pd.DataFrame(
        {
            "target": y,
            "forest": y,
            "selected_forest": y,
            "logistic": y,
            "selected_logistic": y,
            "boosting": y,
            "stack": y,
            "average": y,
        }
    )
    online = pd.DataFrame({"target": y, "online_ensemble": y, "frozen_ensemble": y})
    trials = [(42, (offline, online)), (43, (offline, online))]
    tables = study.collect_comparisons(trials, y, study.draw_rosters(y, draws=10), [2])
    gaps = tables["paired_differences"]
    assert len(gaps) == 2 * len(study.PAIRINGS)
    assert (gaps[["mean_change", "wins", "ci_low", "ci_high"]] == 0).all().all()
    assert (gaps.ties == 2).all()
    assert (tables["reliability"].f1_sd == 0).all()
    assert len(tables["tutoring_budget"]) == 7
