"""Tests for the KNN model."""

import pandas as pd
import pytest

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pydantic import ValidationError

from src.ml.knn import build_model, explain
from src.routes.knn import KNNTrainRequest


def test_build_model_with_scaling():
    model = build_model({
        "n_neighbors": 5,
        "metric": "euclidean",
        "weights": "uniform",
        "scale": True
    })

    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["scaler"], StandardScaler)
    assert isinstance(model.named_steps["knn"], KNeighborsClassifier)


def test_build_model_without_scaling():
    model = build_model({
        "n_neighbors": 5,
        "metric": "euclidean",
        "weights": "uniform",
        "scale": False
    })

    assert model.named_steps["scaler"] == "passthrough"


def test_build_model_parameters():
    model = build_model({
        "n_neighbors": 7,
        "metric": "manhattan",
        "weights": "distance",
        "scale": True
    })

    knn = model.named_steps["knn"]

    assert knn.n_neighbors == 7
    assert knn.metric == "manhattan"
    assert knn.weights == "distance"


def test_explain_k_curve():
    X_train = pd.DataFrame({
        "BMI": [20, 25, 30, 35, 40, 45],
        "HighBP": [0, 0, 1, 1, 0, 1]
    })
    X_test = pd.DataFrame({
        "BMI": [22, 38],
        "HighBP": [0, 1]
    })
    y_train = pd.Series([0, 0, 1, 1, 0, 1])
    y_test = pd.Series([0, 1])

    params = {
        "n_neighbors": 5,
        "metric": "euclidean",
        "weights": "uniform",
        "scale": True
    }

    model = build_model(params)
    model.fit(X_train, y_train)

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": ["BMI", "HighBP"]
    }

    result = explain(model, data)

    assert len(result["k_curve"]) == 3
    assert [entry["k"] for entry in result["k_curve"]] == [1, 3, 5]


def test_explain_feature_ranges():
    X_train = pd.DataFrame({
        "BMI": [20, 25, 30, 35, 40, 45],
        "HighBP": [0, 0, 1, 1, 0, 1]
    })
    X_test = pd.DataFrame({
        "BMI": [22, 38],
        "HighBP": [0, 1]
    })
    y_train = pd.Series([0, 0, 1, 1, 0, 1])
    y_test = pd.Series([0, 1])

    params = {"n_neighbors": 5, "scale": True}

    model = build_model(params)
    model.fit(X_train, y_train)

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": ["BMI", "HighBP"]
    }

    result = explain(model, data)

    ranges = result["feature_ranges"]
    assert ranges[0] == {"feature": "BMI", "min": 20.0, "max": 45.0}
    assert ranges[1] == {"feature": "HighBP", "min": 0.0, "max": 1.0}


def test_explain_scaling_setting():
    X_train = pd.DataFrame({
        "BMI": [20, 25, 30, 35, 40, 45]
    })
    X_test = pd.DataFrame({
        "BMI": [22, 38]
    })
    y_train = pd.Series([0, 0, 1, 1, 0, 1])
    y_test = pd.Series([0, 1])

    params = {"n_neighbors": 5, "scale": False}

    model = build_model(params)
    model.fit(X_train, y_train)

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": ["BMI"]
    }

    result = explain(model, data)

    assert result["scaled"] is False


def test_explain_full_k_curve():
    X_train = pd.DataFrame({
        "BMI": list(range(50))
    })
    X_test = pd.DataFrame({
        "BMI": [10, 40]
    })
    y_train = pd.Series([0, 1] * 25)
    y_test = pd.Series([0, 1])

    params = {"n_neighbors": 5, "scale": True}

    model = build_model(params)
    model.fit(X_train, y_train)

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": ["BMI"]
    }

    result = explain(model, data)

    assert len(result["k_curve"]) == 25
    assert result["k_curve"][0]["k"] == 1
    assert result["k_curve"][-1]["k"] == 49


def test_knn_request_defaults():
    request = KNNTrainRequest(
        features=["BMI", "HighBP"]
    )

    assert request.params.n_neighbors == 5
    assert request.params.metric == "euclidean"
    assert request.params.weights == "uniform"
    assert request.params.scale is True


def test_knn_request_custom_parameters():
    request = KNNTrainRequest(
        features=["BMI", "Age"],
        params={
            "n_neighbors": 7,
            "metric": "manhattan",
            "weights": "distance",
            "scale": False
        }
    )

    assert request.params.n_neighbors == 7
    assert request.params.metric == "manhattan"
    assert request.params.weights == "distance"
    assert request.params.scale is False


@pytest.mark.parametrize("n_neighbors", [0, 51])
def test_knn_request_invalid_n_neighbors(n_neighbors):
    with pytest.raises(ValidationError):
        KNNTrainRequest(
            features=["BMI"],
            params={"n_neighbors": n_neighbors}
        )


def test_knn_request_invalid_metric():
    with pytest.raises(ValidationError):
        KNNTrainRequest(
            features=["BMI"],
            params={"metric": "cosine"}
        )


def test_knn_request_invalid_weights():
    with pytest.raises(ValidationError):
        KNNTrainRequest(
            features=["BMI"],
            params={"weights": "invalid"}
        )
