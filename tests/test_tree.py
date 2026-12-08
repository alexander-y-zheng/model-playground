"""Tests for the Decision Tree endpoint and model (Member C, docs/PROJECT_PLAN.md Section 7C)."""

# Imports
import pytest
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.ml.tree import build_model, explain
from src.routes.tree import TreeParams


# --- Endpoint tests -------------------------------------------------------------
VALID_PAYLOAD = {
    "features": ["BMI", "Age"],
    "test_size": 0.2,
    "random_state": 42,
    "params": {"max_depth": 4, "min_samples_leaf": 1, "criterion": "gini"},
}


def payload_with(**params):
    """VALID_PAYLOAD with some tree params changed."""
    return {**VALID_PAYLOAD, "params": {**VALID_PAYLOAD["params"], **params}}


def test_valid_request_passes_validation(client):
    """A valid request passes validation (no 422)."""
    response = client.post("/train/tree", json=VALID_PAYLOAD)
    assert response.status_code != 422


def test_params_default_when_missing(client):
    """Leaving out params uses the defaults instead of failing."""
    payload = {"features": ["BMI", "Age"]}
    response = client.post("/train/tree", json=payload)
    assert response.status_code != 422


@pytest.mark.parametrize(
    "bad_params, field",
    [
        ({"max_depth": 0}, "max_depth"),
        ({"max_depth": 21}, "max_depth"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
        ({"min_samples_leaf": 201}, "min_samples_leaf"),
        ({"criterion": "banana"}, "criterion"),
    ],
)
def test_out_of_range_params_return_422(client, bad_params, field):
    """Each hyperparameter outside its allowed range is rejected with a 422."""
    response = client.post("/train/tree", json=payload_with(**bad_params))
    assert response.status_code == 422
    error_fields = [error["loc"][-1] for error in response.json()["detail"]]
    assert field in error_fields


def test_unknown_feature_returns_422(client):
    """Feature names are checked against the dataset by the shared schema."""
    payload = {**VALID_PAYLOAD, "features": ["BMI", "NotAFeature"]}
    response = client.post("/train/tree", json=payload)
    assert response.status_code == 422

def test_tree_end_to_end(client,seeded_db):
    """A full request to the endpoint returns a valid response."""
    response = client.post("/train/tree", json=payload_with(max_depth=1))
    assert response.status_code == 200
    result = response.json()
    assert result["model_type"] == "tree"
    assert result["model_details"]["n_leaves"] == 2
    assert len(result["model_details"]["depth_curve"]) == 20


# --- Model tests (src/ml/tree.py) -------------------------------------------
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sample_200.csv"
FEATURES = ["BMI", "Age", "GenHlth", "HighBP"]

@pytest.fixture
def split():
    """An 80/20 split of the 200-row fixture."""
    df = pd.read_csv(FIXTURE)
    return train_test_split(df[FEATURES], df["Diabetes_binary"],
                            test_size=0.2, random_state=42, stratify=df["Diabetes_binary"])


def train(split, **params):
    """Fit a tree on the split and return explain()'s output."""
    X_train, X_test, y_train, y_test = split
    model = build_model(TreeParams(**params).model_dump()).fit(X_train, y_train)
    data = {"X_train": X_train, "X_test": X_test, "y_train": y_train,
            "y_test": y_test, "features": FEATURES}
    return explain(model, data)


def test_depth_one_tree_has_two_leaves(split):
    details = train(split, max_depth=1)
    assert details["n_leaves"] == 2
    assert details["actual_depth"] == 1


def test_importances_sum_to_one_and_are_sorted(split):
    importances = train(split)["feature_importances"]
    values = [item["value"] for item in importances]
    assert {item["feature"] for item in importances} == set(FEATURES)
    assert abs(sum(values) - 1) < 0.01
    assert values == sorted(values, reverse=True)


def test_depth_curve_shows_overfitting(split):
    curve = train(split)["depth_curve"]
    assert [point["depth"] for point in curve] == list(range(1, 21))
    assert curve[-1]["train_accuracy"] >= curve[0]["train_accuracy"]
    assert 0 < curve[0]["test_accuracy"] < 1


def test_tree_dot_is_a_graphviz_diagram(split):
    assert train(split)["tree_dot"].startswith("digraph Tree")
