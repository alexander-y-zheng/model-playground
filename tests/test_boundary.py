"""Tests for the shared decision boundary (docs/PROJECT_PLAN.md, Section 6, A part 2)."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.database import create_data_tables, get_feature_kinds, load_xy
from src.ml.boundary import GRID_SIZE, MAX_POINTS, _sample_points, compute_decision_boundary

# one plain scikit-learn model per page, so these tests don't depend on teammates' code
MODELS = {
    "logistic": lambda: Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())]),
    "knn": lambda: KNeighborsClassifier(n_neighbors=5),
    "tree": lambda: DecisionTreeClassifier(max_depth=4, random_state=42),
    "naive_bayes": lambda: GaussianNB(),
}


def test_get_feature_kinds(seeded_db):
    """Each feature's kind comes back from the features table, in request order."""
    kinds = get_feature_kinds(["BMI", "Age", "HighBP", "MentHlth"])

    assert kinds == {
        "BMI": "continuous",
        "Age": "ordinal",
        "HighBP": "binary",
        "MentHlth": "count",
    }
    assert list(kinds) == ["BMI", "Age", "HighBP", "MentHlth"]


def test_get_feature_kinds_without_metadata(test_db_path):
    """An empty features table gives a clear error instead of a silent empty result."""
    create_data_tables()

    with pytest.raises(ValueError, match="load_data"):
        get_feature_kinds(["BMI"])

# _fit_boundary(features, model_name) -> boundary dict or None
# loads the features from seeded_db, fits the model on all rows (no split needed in tests)
def _fit_boundary(features, model_name="logistic"):
    """Fit one of MODELS on the seeded test data and compute its decision boundary."""
    X, y = load_xy(features)
    model = MODELS[model_name]().fit(X, y)

    return compute_decision_boundary(model, X, y, features, get_feature_kinds(features))


def _assert_valid_grid(boundary):
    """Check the shape and range shared by every drawable boundary."""
    assert len(boundary["x"]) == GRID_SIZE
    assert len(boundary["y"]) == GRID_SIZE

    # z has one row per y value and one column per x value
    assert len(boundary["z"]) == GRID_SIZE
    assert all(len(row) == GRID_SIZE for row in boundary["z"])

    # every value is a probability
    assert all(0 <= value <= 1 for row in boundary["z"] for value in row)


def test_boundary_for_two_non_binary_features(seeded_db):
    """BMI + Age gives a 60x60 grid of probabilities, with BMI on x and Age on y."""
    boundary = _fit_boundary(["BMI", "Age"])

    assert boundary["x_feature"] == "BMI"
    assert boundary["y_feature"] == "Age"
    _assert_valid_grid(boundary)


def test_boundary_with_three_features_is_none(seeded_db):
    """A flat chart has two axes, so 3 features can't be drawn."""
    assert _fit_boundary(["BMI", "Age", "GenHlth"]) is None


def test_boundary_with_binary_feature_is_none(seeded_db):
    """A 0/1 feature has only two values, so it can't make an axis."""
    assert _fit_boundary(["BMI", "HighBP"]) is None


def test_boundary_with_count_feature(seeded_db):
    """Count features (days in the past 30) are non-binary, so they can be drawn."""
    boundary = _fit_boundary(["BMI", "MentHlth"])

    assert boundary is not None
    _assert_valid_grid(boundary)


@pytest.mark.parametrize("model_name", MODELS)
def test_boundary_works_for_every_model_type(seeded_db, model_name):
    """The same helper works for all four model pages."""
    boundary = _fit_boundary(["BMI", "Age"], model_name)

    assert boundary is not None
    _assert_valid_grid(boundary)


def test_boundary_is_json_serializable(seeded_db):
    """FastAPI must be able to send the result, so it can't contain NumPy types."""
    boundary = _fit_boundary(["BMI", "Age"])

    json.dumps(boundary)


def test_boundary_points(seeded_db):
    """Points carry their true label; with fewer than 400 rows, every row is drawn."""
    X, _ = load_xy(["BMI", "Age"])
    boundary = _fit_boundary(["BMI", "Age"])

    assert len(boundary["points"]) == len(X)
    assert {point["label"] for point in boundary["points"]} <= {0, 1}
    assert all(set(point) == {"x", "y", "label"} for point in boundary["points"])


def test_sample_points_caps_and_repeats():
    """More than 400 rows get sampled down to 400, and the same sample comes back every time."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"BMI": rng.integers(15, 50, 1000), "Age": rng.integers(1, 14, 1000)})
    y = pd.Series(rng.integers(0, 2, 1000))

    first = _sample_points(X, y, ["BMI", "Age"])
    second = _sample_points(X, y, ["BMI", "Age"])

    assert len(first) == MAX_POINTS
    assert first == second


def test_boundary_orientation():
    """If only the x feature matters, z must change across columns but not down rows."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"BMI": rng.integers(15, 50, 500), "Age": rng.integers(1, 14, 500)})

    # the label depends only on BMI (the x feature)
    y = (X["BMI"] > 30).astype(int)

    # a depth-1 tree can only split on BMI, so Age has no effect at all
    model = DecisionTreeClassifier(max_depth=1).fit(X, y)
    kinds = {"BMI": "continuous", "Age": "ordinal"}
    z = compute_decision_boundary(model, X, y, ["BMI", "Age"], kinds)["z"]

    # every row is the same (moving up in Age changes nothing)...
    assert all(row == z[0] for row in z)

    # ...but within a row, low BMI and high BMI get different predictions
    assert z[0][0] != z[0][-1]
