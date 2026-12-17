from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = ["G1", "G2", "G3", "at_risk"]


# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    if path is None:
        candidates = [
            ROOT / "student-mat-mini.csv",
            ROOT / "datasets/student-mat-mini.csv",
            ROOT / "datasets/student-mat.csv",
            ROOT / "student-mat.csv",
        ]
        for candidate in candidates:
            if candidate.is_file():
                path = candidate
                break
        else:
            raise FileNotFoundError("No student dataset found")
    with Path(path).open(encoding="utf-8-sig") as source:
        header = source.readline()
    return pd.read_csv(path, sep=";" if ";" in header else ",")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    df = load_data()
    return {"mean_G3": df["G3"].mean(), "median_absences": df["absences"].median()}


def compute_correlations():
    return load_data().corr(numeric_only=True)


def _category_nulls_to_nan(X):
    return X.astype(object).where(X.notna(), np.nan)


def make_preprocessor():
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", MinMaxScaler(clip=True)),
        ]
    )
    categorical = Pipeline(
        [
            (
                "normalize",
                FunctionTransformer(_category_nulls_to_nan, feature_names_out="one-to-one"),
            ),
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, make_column_selector(dtype_include=np.number)),
            ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    )


def preprocess_data(df):
    at_risk = (df["G3"] < 10).astype(int)
    features = df.drop(columns=EXCLUDED, errors="ignore")
    preprocessor = make_preprocessor()
    values = preprocessor.fit_transform(features)
    result = pd.DataFrame(values, columns=preprocessor.get_feature_names_out(), index=df.index)
    result["at_risk"] = at_risk
    return result


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def train_gb_pipeline(X_train, y_train):
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)
    X_train = X_train.drop(columns=EXCLUDED, errors="ignore")
    model = Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            ("classifier", GradientBoostingClassifier(max_depth=1, random_state=42)),
        ]
    )
    labels = np.asarray(y_train, dtype=int)
    weights = len(labels) / (2 * np.bincount(labels)[labels])
    return model.fit(X_train, y_train, classifier__sample_weight=weights)


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _check_tree_inputs(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or not X.size or y.shape != (len(X),):
        raise ValueError("Expected a nonempty feature matrix and one label per row")
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite features and binary labels")
    return X, y.astype(int)


class DecisionTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None
        self._rng = None

    def fit(self, X, y):
        X, y = _check_tree_inputs(X, y)
        self.n_features = X.shape[1]
        self.tree = self._grow_branch(X, y, 0)
        return self

    def _grow_branch(self, X, y, depth):
        positives = y.sum()
        majority = int(positives * 2 > len(y))
        if positives in (0, len(y)) or (self.max_depth is not None and depth >= self.max_depth):
            return majority

        features = np.flatnonzero(np.ptp(X, axis=0) > 0)
        if not len(features):
            return majority
        if self._rng is not None:
            count = min(len(features), int(np.sqrt(self.n_features)))
            features = self._rng.choice(features, size=count, replace=False)

        values = X[:, features]
        order = values.argsort(axis=0)
        sorted_values = np.take_along_axis(values, order, axis=0)
        left_size = np.arange(1, len(y))[:, None]
        right_size = len(y) - left_size
        left_pos = y[order].cumsum(axis=0)[:-1]
        right_pos = positives - left_pos
        gini = left_pos * (1 - left_pos / left_size) + right_pos * (1 - right_pos / right_size)
        gini[sorted_values[:-1] == sorted_values[1:]] = np.inf
        row, col = np.unravel_index(gini.argmin(), gini.shape)
        feature = features[col]
        lower, upper = sorted_values[row : row + 2, col]
        threshold = lower / 2 + upper / 2
        if not lower <= threshold < upper:
            threshold = lower
        left = X[:, feature] <= threshold
        left_branch = self._grow_branch(X[left], y[left], depth + 1)
        right_branch = self._grow_branch(X[~left], y[~left], depth + 1)
        return feature, threshold, left_branch, right_branch

    def predict(self, X):
        if self.tree is None:
            raise ValueError("Fit the tree before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError("Expected the same number of features as in training")
        predictions = np.empty(len(X), dtype=int)
        for i, row in enumerate(X):
            node = self.tree
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            predictions[i] = node
        return predictions


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X, y = _check_tree_inputs(X, y)
        size = len(X) if self.sample_size is None else self.sample_size
        if size < 1 or self.n_estimators < 1:
            raise ValueError("sample_size and n_estimators must be positive")
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            indices = rng.choice(len(X), size=size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree._rng = rng
            tree.fit(X[indices], y[indices])
            self.trees.append(tree)
        return self

    def predict_proba(self, X):
        if not self.trees:
            raise ValueError("Fit the forest before predicting")
        votes = np.mean([tree.predict(X) for tree in self.trees], axis=0)
        return np.column_stack((1 - votes, votes))

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
