import numpy as np
import pandas as pd
import pytest

from student_project import phase2
from student_project.student_project import ROOT, load_data


def test_full_dataset():
    X, y = phase2.full_dataset()
    source = load_data(ROOT / "datasets/student-mat.csv")
    assert len(X) == len(source) > len(load_data())
    assert not {"G1", "G2", "G3", "at_risk"}.intersection(X)
    np.testing.assert_array_equal(y, source["G3"] < 10)


def test_metrics_use_probabilities_and_handle_single_class():
    data = pd.DataFrame({"target": [0, 0, 1, 1], "score": [0.1, 0.2, 0.3, 0.5]})
    result = phase2.metrics(data, ["score"]).iloc[0]
    assert result.f1 == pytest.approx(2 / 3)
    assert result.precision == 1
    assert result.recall == 0.5
    assert result.roc_auc == 1
    assert (result.tn, result.fp, result.fn, result.tp) == (2, 0, 1, 1)
    assert np.isnan(phase2.metrics(data.iloc[:2], ["score"]).iloc[0].roc_auc)


def test_stream_predicts_before_learning():
    X, y = phase2.full_dataset()
    base, stream = np.arange(100), np.arange(100, 175)
    result = phase2.online_run(X, y, base, stream, batch_size=20)
    changed = y.copy()
    changed[stream[20:40]] = 1 - changed[stream[20:40]]
    other = phase2.online_run(X, changed, base, stream, batch_size=20)
    frozen = result["frozen_ensemble"]
    online = result["online_ensemble"]
    np.testing.assert_allclose(frozen[:20], online[:20])
    np.testing.assert_allclose(frozen, other["frozen_ensemble"])
    np.testing.assert_allclose(online[:40], other["online_ensemble"][:40])
    assert not np.allclose(online[40:], other["online_ensemble"][40:])
    assert result.groupby("batch").size().tolist() == [20, 20, 20, 15]


def test_feature_selection_uses_training_rows_only():
    X, y = phase2.full_dataset()
    _, train, valid, names = phase2.fit_baselines(X.iloc[:300], y[:300], X.iloc[300:])
    scores, selected = phase2.selected_scores(train, y[:300], valid, names)
    _, other = phase2.selected_scores(train, y[:300], np.zeros_like(valid), names)
    assert len(selected) == 15 < len(names)
    np.testing.assert_array_equal(selected, other)
    assert scores.shape == (len(valid), 2)
    assert scores.ge(0).all().all() and scores.le(1).all().all()


def test_stacking_excludes_each_validation_row(monkeypatch):
    X, y = phase2.full_dataset()
    original = phase2.fit_baselines
    seen = []

    def checked_fit(train, labels, valid):
        assert train.index.intersection(valid.index).empty
        np.testing.assert_array_equal(labels, y[train.index])
        seen.extend(valid.index)
        return original(train, labels, valid)

    monkeypatch.setattr(phase2, "fit_baselines", checked_fit)
    scores = phase2.stack_training_inputs(X, y)
    assert sorted(seen) == list(X.index)
    assert scores.shape == (len(X), 3)
    assert np.all((scores >= 0) & (scores <= 1))


def test_experiment_outputs(tmp_path):
    phase2.run_experiments(tmp_path)
    summary = pd.read_csv(tmp_path / "summary.csv").set_index("model")
    folds = pd.read_csv(tmp_path / "offline_folds.csv")
    features = pd.read_csv(tmp_path / "selected_features.csv")
    runs = pd.read_csv(tmp_path / "online_runs.csv")
    batches = pd.read_csv(tmp_path / "online_batches.csv")
    assert set(summary.index) == {
        "boosting",
        "forest",
        "logistic",
        "selected_forest",
        "selected_logistic",
        "average",
        "stack",
        "frozen_ensemble",
        "online_ensemble",
    }
    assert features.groupby("fold").feature.nunique().tolist() == [15] * 5
    assert folds.groupby("model").fold.nunique().eq(5).all()
    assert runs.groupby("model").run.nunique().eq(5).all()
    assert folds.groupby("model").n.sum().eq(len(phase2.full_dataset()[0])).all()
    counts = ["n", "tp", "tn", "fp", "fn"]
    pd.testing.assert_frame_equal(
        batches.groupby(["run", "model"])[counts].sum(),
        runs.set_index(["run", "model"])[counts].sort_index(),
    )
    pd.testing.assert_frame_equal(
        pd.concat([folds, runs]).groupby("model")[counts].sum(),
        summary[counts].sort_index(),
    )
    for column in ["f1", "roc_auc", "precision", "recall"]:
        assert summary[column].between(0, 1).all()
