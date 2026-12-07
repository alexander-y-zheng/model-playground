"""Tests for POST /train/logistic (Member A, docs/PROJECT_PLAN.md Section 7A)."""

# imports
import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from src.ml.logistic import MODEL_STEP, SCALER_STEP, THRESHOLDS, build_model, explain
from src.routes.logistic import LogisticParams


# --- Endpoint tests (src/routes/logistic.py) ------------------------------------
VALID_PAYLOAD = {
    "features": ["BMI", "Age"],
    "test_size": 0.2,
    "random_state": 42,
    "params": {"C": 1.0, "penalty": "l2"},
}


def payload_with(**params):
    """VALID_PAYLOAD with some logistic params changed."""
    return {**VALID_PAYLOAD, "params": {**VALID_PAYLOAD["params"], **params}}


def test_valid_request_returns_full_response(client, seeded_db):
    """A valid request trains the model and returns the shared response with logistic details."""
    response = client.post("/train/logistic", json=VALID_PAYLOAD)
    assert response.status_code == 200

    result = response.json()
    assert result["model_type"] == "logistic"
    assert set(result["model_details"]) == {"intercept", "coefficients", "threshold_curve"}

    # BMI + Age are both non-binary, so the shared decision boundary is drawn
    assert result["decision_boundary"] is not None


def test_params_default_when_missing(client, seeded_db):
    """Leaving out params uses the defaults (C = 1, L2) instead of failing."""
    response = client.post("/train/logistic", json={"features": ["BMI", "Age"]})
    assert response.status_code == 200
    assert response.json()["params"] == {"C": 1.0, "penalty": "l2"}


@pytest.mark.parametrize(
    "bad_params, field",
    [
        ({"C": 0}, "C"),                     # the plan's test: C = 0 is not allowed
        ({"C": -1}, "C"),
        ({"C": 101}, "C"),
        ({"penalty": "elasticnet"}, "penalty"),
    ],
)
def test_out_of_range_params_return_422(client, bad_params, field):
    """Each hyperparameter outside its allowed range is rejected with a 422 naming that field."""
    response = client.post("/train/logistic", json=payload_with(**bad_params))
    assert response.status_code == 422

    error_fields = [error["loc"][-1] for error in response.json()["detail"]]
    assert field in error_fields


def test_unknown_feature_returns_422(client):
    """Feature names are checked against the dataset by the shared schema."""
    payload = {**VALID_PAYLOAD, "features": ["BMI", "NotAFeature"]}
    response = client.post("/train/logistic", json=payload)
    assert response.status_code == 422


def test_repeat_request_is_cached(client, seeded_db):
    """The same settings twice: the second answer comes from the cache."""
    first = client.post("/train/logistic", json=VALID_PAYLOAD).json()
    second = client.post("/train/logistic", json=VALID_PAYLOAD).json()

    assert first["cached"] is False
    assert second["cached"] is True
    assert second["metrics"] == first["metrics"]


# --- Model tests (src/ml/logistic.py) -------------------------------------------
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sample_200.csv"
FEATURES = ["BMI", "Age", "GenHlth", "HighBP"]


@pytest.fixture
def split():
    """The 200-row fixture split the same way run_training splits the real data."""
    df = pd.read_csv(FIXTURE)
    return train_test_split(
        df[FEATURES], df["Diabetes_binary"],
        test_size=0.2, random_state=42, stratify=df["Diabetes_binary"],
    )


def train(split, **params):
    """Do run_training's job: build, fit, then explain. Missing params use the defaults."""
    X_train, X_test, y_train, y_test = split
    model = build_model(LogisticParams(**params).model_dump()).fit(X_train, y_train)
    data = {"X_train": X_train, "X_test": X_test, "y_train": y_train,
            "y_test": y_test, "features": FEATURES}
    return explain(model, data)


def test_build_model_returns_unfitted_scaled_pipeline():
    """build_model only writes the recipe: scaler then logistic regression, not trained yet."""
    model = build_model({"C": 0.5, "penalty": "l1"})

    assert list(model.named_steps) == [SCALER_STEP, MODEL_STEP]

    classifier = model.named_steps[MODEL_STEP]
    assert classifier.C == 0.5
    assert classifier.l1_ratio == 1  # "l1" is translated to l1_ratio = 1

    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_one_coefficient_per_feature_sorted_by_size(split):
    """Every selected feature gets exactly one weight, biggest effect first."""
    coefficients = train(split)["coefficients"]

    assert sorted(item["feature"] for item in coefficients) == sorted(FEATURES)

    sizes = [abs(item["value"]) for item in coefficients]
    assert sizes == sorted(sizes, reverse=True)


def test_l1_with_small_c_sets_a_coefficient_to_zero(split):
    """The plan's test: L1 with a small C drops at least one feature (weight exactly 0)."""
    l1_values = [item["value"] for item in train(split, C=0.01, penalty="l1")["coefficients"]]
    assert 0.0 in l1_values

    # L2 with the default C shrinks weights but keeps every feature
    l2_values = [item["value"] for item in train(split, penalty="l2")["coefficients"]]
    assert 0.0 not in l2_values


def test_threshold_curve_covers_every_cutoff(split):
    """One entry per cutoff, and each entry's four counts add up to the test-set size."""
    _, X_test, _, _ = split
    curve = train(split)["threshold_curve"]

    assert [point["threshold"] for point in curve] == THRESHOLDS.tolist()
    for point in curve:
        assert point["tn"] + point["fp"] + point["fn"] + point["tp"] == len(X_test)
        assert 0 <= point["precision"] <= 1
        assert 0 <= point["recall"] <= 1


def test_raising_the_threshold_never_raises_recall(split):
    """A higher cutoff flags fewer people, so recall can only stay the same or fall."""
    recalls = [point["recall"] for point in train(split)["threshold_curve"]]
    assert recalls == sorted(recalls, reverse=True)


def test_explain_output_is_json_serializable(split):
    """FastAPI must be able to send model_details, so it can't contain NumPy types."""
    json.dumps(train(split))
