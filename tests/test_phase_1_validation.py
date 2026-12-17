import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from student_project import (
    DecisionTree,
    RandomForest,
    compute_correlations,
    load_data,
    preprocess_data,
    summary_stats,
    train_gb_pipeline,
)
from student_project.student_project import ROOT


def test_recursive_tree_and_stopping_conditions():
    X = np.array([[0], [1], [2], [3], [4]])
    y = np.array([0, 1, 1, 1, 0])
    np.testing.assert_array_equal(DecisionTree(2).fit(X, y).predict(X), y)
    for data, labels in [(X, np.ones(5)), (np.ones_like(X), y)]:
        assert DecisionTree().fit(data, labels).tree == 1
    assert DecisionTree(0).fit(X, y).tree == 1
    adjacent = [[np.nextafter(1.0, 0)], [1.0]]
    np.testing.assert_array_equal(DecisionTree().fit(adjacent, [0, 1]).predict(adjacent), [0, 1])


def test_bootstrap_and_majority_vote(monkeypatch):
    X = np.arange(16).reshape(-1, 1)
    y = X[:, 0] % 2
    samples = []
    fit = DecisionTree.fit

    def record(tree, rows, labels):
        samples.append(tuple(rows[:, 0]))
        np.testing.assert_array_equal(rows[:, 0] % 2, labels)
        return fit(tree, rows, labels)

    monkeypatch.setattr(DecisionTree, "fit", record)
    forest = RandomForest(n_estimators=7, sample_size=20).fit(X, y)
    assert len(set(samples)) == 7
    assert all(len(s) == 20 and len(set(s)) < 20 for s in samples)
    votes = np.column_stack([tree.predict(X) for tree in forest.trees])
    counts = np.array([np.bincount(row, minlength=2) for row in votes])
    np.testing.assert_array_equal(forest.predict(X), counts[:, 1] > counts[:, 0])
    np.testing.assert_allclose(forest.predict_proba(X), counts / len(forest.trees))
    forest.fit(X, y)
    assert len(forest.trees) == 7 and samples[:7] == samples[7:]


def test_dataset_statistics():
    df = load_data()
    assert summary_stats() == {
        "mean_G3": df["G3"].mean(),
        "median_absences": df["absences"].median(),
    }
    pd.testing.assert_frame_equal(compute_correlations(), df.corr(numeric_only=True))


def test_nullable_categories_and_boolean_features():
    df = pd.DataFrame(
        {
            "school": pd.Series(["GP", pd.NA, "GP"], dtype="string"),
            "support": [True, False, True],
            "G3": [10, 9, 11],
        }
    )
    result = preprocess_data(df)
    assert result["school_GP"].tolist() == [1, 1, 1]
    assert np.isfinite(result.to_numpy()).all()


def test_preprocessing_replaces_old_target_and_preserves_rows():
    df = pd.DataFrame(
        {
            "G1": [1, 2, 3],
            "G2": [8, 9, 10],
            "G3": [9, 10, 11],
            "at_risk": [0, 1, 1],
            "age": [15, np.nan, 17],
            "school": ["GP", np.nan, "MS"],
            "constant": [5, 5, 5],
        },
        index=[10, 3, 7],
    )
    original = df.copy()
    result = preprocess_data(df)
    pd.testing.assert_frame_equal(original, df)
    assert result.index.equals(df.index)
    assert result["at_risk"].tolist() == [1, 0, 0]
    assert result["age"].tolist() == [0, 0.5, 1]
    assert not {"G1", "G2", "G3"}.intersection(result)
    assert np.isfinite(result.to_numpy()).all()
    assert result.to_numpy().min() >= 0 and result.to_numpy().max() <= 1


def test_pipeline_handles_unseen_data_without_refitting():
    X = pd.DataFrame({"age": [15, 16, 17, 18], "school": ["GP", "MS", "GP", "MS"]})
    model = train_gb_pipeline(X, [0, 1, 1, 0])
    preprocessor = model.named_steps["preprocessor"]
    new = pd.DataFrame({"age": [25, np.nan], "school": ["other", "MS"]})
    assert model.predict(new).shape == (2,)
    np.testing.assert_allclose(preprocessor.transform(new), [[1, 0, 0], [0.5, 0, 1]])
    np.testing.assert_allclose(preprocessor.transform(X)[:, 0], [0, 1 / 3, 2 / 3, 1])


@pytest.mark.parametrize("filename", ["student-mat-mini.csv", "student-mat.csv"])
def test_validation_metrics(filename):
    df = load_data(ROOT / "datasets" / filename)
    y = (df["G3"] < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    train, valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    gb = train_gb_pipeline(train, y_train)
    preprocessor = gb.named_steps["preprocessor"]
    rf = RandomForest(n_estimators=51).fit(preprocessor.transform(train), y_train)
    dummy = f1_score(y_valid, np.full(len(valid), y_train.mode()[0]), zero_division=0)
    print(f"{filename} n={len(valid)} baseline F1={dummy:.3f}")
    scores = {}
    for name, model, data in [("GB", gb, valid), ("RF", rf, preprocessor.transform(valid))]:
        scores[name] = f1_score(y_valid, model.predict(data), zero_division=0)
        auc = roc_auc_score(y_valid, model.predict_proba(data)[:, 1])
        print(f"{name} F1={scores[name]:.3f} ROC-AUC={auc:.3f}")
        assert auc > 0.5
    assert scores["GB"] >= 0.40 or scores["GB"] >= dummy + 0.10
    assert scores["RF"] >= 0.30 or scores["RF"] >= scores["GB"] - 0.15
