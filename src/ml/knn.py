
"""K-Nearest Neighbors model implementation. Owner: B."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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
