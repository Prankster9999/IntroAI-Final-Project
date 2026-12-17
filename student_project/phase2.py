import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .student_project import EXCLUDED, ROOT, RandomForest, load_data, train_gb_pipeline

SEED = 42
STACK_INPUTS = ["boosting", "forest", "logistic"]


def full_dataset():
    df = load_data(ROOT / "datasets/student-mat.csv")
    y = (df["G3"] < 10).astype(int).to_numpy()
    return df.drop(columns=EXCLUDED, errors="ignore"), y


def fit_baselines(train, labels, valid):
    gb = train_gb_pipeline(train, labels)
    transform = gb.named_steps["preprocessor"]
    X = transform.transform(train)
    Z = transform.transform(valid)
    forest = RandomForest(n_estimators=51).fit(X, labels)
    scores = pd.DataFrame(
        {
            "boosting": gb.predict_proba(valid)[:, 1],
            "forest": forest.predict_proba(Z)[:, 1],
        }
    )
    return scores, X, Z, transform.get_feature_names_out()


def logistic_risk(X, y, Z):
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    return model.fit(X, y).predict_proba(Z)[:, 1]


def selected_scores(X, labels, Z, names):
    varying = np.ptp(X, axis=0) > 0
    selector = SelectKBest(f_classif, k=min(15, int(varying.sum())))
    selected = selector.fit_transform(X[:, varying], labels)
    test = selector.transform(Z[:, varying])
    forest = RandomForest(n_estimators=51).fit(selected, labels)
    scores = pd.DataFrame(
        {
            "selected_logistic": logistic_risk(selected, labels, test),
            "selected_forest": forest.predict_proba(test)[:, 1],
        }
    )
    return scores, names[varying][selector.get_support()]


def stack_training_inputs(X, y, seed=SEED):
    predictions = np.empty((len(X), len(STACK_INPUTS)))
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    for train, valid in folds.split(X, y):
        scores, features, test, _ = fit_baselines(X.iloc[train], y[train], X.iloc[valid])
        scores["logistic"] = logistic_risk(features, y[train], test)
        predictions[valid] = scores[STACK_INPUTS].to_numpy()
    return predictions


def offline_experiment(X, y, seed=SEED, *, keep_rows=False):
    predictions = []
    features = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (train, valid) in enumerate(folds.split(X, y), start=1):
        scores, features_train, test, names = fit_baselines(X.iloc[train], y[train], X.iloc[valid])
        scores["logistic"] = logistic_risk(features_train, y[train], test)
        reduced, selected = selected_scores(features_train, y[train], test, names)
        scores = scores.join(reduced)
        scores["average"] = scores[STACK_INPUTS].mean(axis=1)
        inputs = stack_training_inputs(X.iloc[train], y[train], seed)
        scores["stack"] = logistic_risk(inputs, y[train], scores[STACK_INPUTS].to_numpy())
        if keep_rows:
            scores.index = valid
        predictions.append(scores.assign(fold=fold, target=y[valid]))
        features.extend((fold, name) for name in selected)
    return pd.concat(predictions, ignore_index=not keep_rows), pd.DataFrame(
        features, columns=["fold", "feature"]
    )


def online_run(X, y, base, stream, batch_size=32):
    scores, train, incoming, _ = fit_baselines(X.iloc[base], y[base], X.iloc[stream])
    scaler = StandardScaler().fit(train)
    train = scaler.transform(train)
    incoming = scaler.transform(incoming)
    weights = len(base) / (2 * np.bincount(y[base]))
    learner = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=0.01, random_state=SEED)
    learner.partial_fit(train, y[base], classes=[0, 1], sample_weight=weights[y[base]])
    frozen = learner.predict_proba(incoming)[:, 1]
    updated = np.empty(len(stream))
    for start in range(0, len(stream), batch_size):
        batch = slice(start, start + batch_size)
        updated[batch] = learner.predict_proba(incoming[batch])[:, 1]
        labels = y[stream[batch]]
        learner.partial_fit(incoming[batch], labels, sample_weight=weights[labels])
    fixed_sum = scores["boosting"] + scores["forest"]
    return pd.DataFrame(
        {
            "frozen_ensemble": (fixed_sum + frozen) / 3,
            "online_ensemble": (fixed_sum + updated) / 3,
            "batch": np.arange(len(stream)) // batch_size + 1,
            "target": y[stream],
        }
    )


def online_experiment(X, y, seed=SEED, *, keep_rows=False):
    runs = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    for run, (stream, base) in enumerate(folds.split(X, y), start=1):
        starting_rows = rng.permutation(base)
        arrival_order = rng.permutation(stream)
        predictions = online_run(X, y, starting_rows, arrival_order)
        if keep_rows:
            predictions.index = arrival_order
        runs.append(predictions.assign(run=run))
    return pd.concat(runs, ignore_index=not keep_rows)


def metrics(frame, models):
    records = []
    y = frame["target"]
    for name in models:
        scores = frame[name]
        predicted = scores >= 0.5
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        records.append(
            {
                "model": name,
                "n": len(y),
                "f1": f1_score(y, predicted, zero_division=0),
                "roc_auc": roc_auc_score(y, scores) if y.nunique() == 2 else np.nan,
                "precision": precision_score(y, predicted, zero_division=0),
                "recall": recall_score(y, predicted, zero_division=0),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return pd.DataFrame(records)


def scores_by_split(frame, groups, models):
    tables = []
    for values, subset in frame.groupby(groups[0] if len(groups) == 1 else groups):
        if len(groups) == 1:
            values = (values,)
        tables.append(metrics(subset, models).assign(**dict(zip(groups, values))))
    return pd.concat(tables, ignore_index=True)


def run_experiments(output):
    X, y = full_dataset()
    offline, selected = offline_experiment(X, y)
    online = online_experiment(X, y)
    offline_models = offline.columns.drop(["fold", "target"])
    online_models = ["frozen_ensemble", "online_ensemble"]
    summary = pd.concat([metrics(offline, offline_models), metrics(online, online_models)])
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "summary": summary,
        "offline_folds": scores_by_split(offline, ["fold"], offline_models),
        "selected_features": selected,
        "online_runs": scores_by_split(online, ["run"], online_models),
        "online_batches": scores_by_split(online, ["run", "batch"], online_models),
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.8f")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    run_experiments(ROOT / "results")
