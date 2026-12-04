"""K-Nearest Neighbors model implementation. Owner: B."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.base import clone


def build_model(params: dict) -> Pipeline:
    """
    Build a KNN classification pipeline.

    Args:
        params: Dictionary containing:
            n_neighbors: Number of nearest neighbors.
            metric: Distance metric (euclidean or manhattan).
            weights: Voting method (uniform or distance).
            scale: Whether to standardize the features.

    Returns:
        A scikit-learn Pipeline containing the preprocessing
        step and KNN classifier.
    """

    n_neighbors = params.get("n_neighbors", 5)
    metric = params.get("metric", "euclidean")
    weights = params.get("weights", "uniform")
    scale = params.get("scale", True)

    scaler = StandardScaler() if scale else "passthrough"

    model = Pipeline([
        ("scaler", scaler),
        ("knn", KNeighborsClassifier(
            n_neighbors=n_neighbors,
            metric=metric,
            weights=weights
        ))
    ])

    return model



def explain(model, data: dict) -> dict:
    """Return KNN-specific details for the model results."""

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    if X_train.empty:
        raise ValueError("X_train cannot be empty.")

    # Evaluate odd k values from 1 through the largest valid value (max 49).
    max_k = min(49, len(X_train))
    k_values = range(1, max_k + 1, 2)

    k_curve = []

    for k in k_values:
        # Copy the model's settings, changing only the number of neighbors.
        curve_model = clone(model)
        curve_model.set_params(knn__n_neighbors=k)
        curve_model.fit(X_train, y_train)

        train_accuracy = accuracy_score(
            y_train, curve_model.predict(X_train)
        )
        test_accuracy = accuracy_score(
            y_test, curve_model.predict(X_test)
        )

        k_curve.append({
            "k": k,
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
        })

    # Record the range of each selected feature.
    feature_ranges = [
        {
            "feature": feature,
            "min": float(X_train[feature].min()),
            "max": float(X_train[feature].max()),
        }
        for feature in X_train.columns
    ]

    return {
        "k_curve": k_curve,
        "scaled": model.named_steps["scaler"] != "passthrough",
        "feature_ranges": feature_ranges,
    }
