"""K-Nearest Neighbors model implementation. Owner: B."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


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



def explain(X_train, X_test, y_train, y_test, params: dict) -> dict:
    """
    Generate KNN-specific explanation data.

    Calculates training and testing accuracy for k values from
    1 through 49 (odd numbers), and records original feature ranges.

    Args:
        X_train: Training feature DataFrame.
        X_test: Testing feature DataFrame.
        y_train: Training target Series.
        y_test: Testing target Series.
        params: Dictionary containing KNN parameters.

    Returns:
        Dictionary containing the k accuracy curve, scaling setting,
        and original feature ranges.
    """

    if len(X_train) == 0:
        raise ValueError("X_train cannot be empty.")

    k_curve = []

    # Only evaluate k values supported by the training dataset.
    max_k = min(49, len(X_train))
    k_values = range(1, max_k + 1, 2)

    for k in k_values:
        # Use the same settings as the selected model,
        # changing only the number of neighbors.
        curve_params = params.copy()
        curve_params["n_neighbors"] = k

        model = build_model(curve_params)
        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        k_curve.append({
            "k": k,
            "train_accuracy": accuracy_score(y_train, train_predictions),
            "test_accuracy": accuracy_score(y_test, test_predictions)
        })

    # Record feature ranges using the original training data.
    feature_ranges = []

    for feature in X_train.columns:
        feature_ranges.append({
            "feature": feature,
            "min": float(X_train[feature].min()),
            "max": float(X_train[feature].max())
        })

    return {
        "k_curve": k_curve,
        "scaled": params.get("scale", True),
        "feature_ranges": feature_ranges
    }

