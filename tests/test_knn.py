
"""Tests for the KNN model."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.knn import build_model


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
