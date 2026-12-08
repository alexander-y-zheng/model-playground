"""Decision tree model: build_model() and explain(). Owner: C (docs/PROJECT_PLAN.md, Section 7C)."""

# Imports
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier, export_graphviz

# Variable Definitions
CLASS_NAMES = ["No diabetes", "Diabetes"]
DIAGRAM_MAX_DEPTH = 4          # deeper diagrams are unreadable on the page
DEPTH_CURVE = range(1, 21)     # matches the max_depth slider (1-20)
SEED = 42                      # fixed so the same settings always grow the same tree


# Build Model
def build_model(params: dict) -> DecisionTreeClassifier:
    """An unfitted tree from the request params (run_training passes a dict)."""
    return DecisionTreeClassifier(
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        criterion=params["criterion"],
        random_state=SEED,
    )


# Explain Model
def explain(model: DecisionTreeClassifier, data: dict) -> dict:
    """The tree-specific model_details for the response.

    data comes from run_training: {"X_train", "X_test", "y_train", "y_test", "features"}
    """
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    features = list(data["features"])

    # Refit the same tree at every depth (shows overfitting).
    depth_curve = []
    for depth in DEPTH_CURVE:
        tree = clone(model).set_params(max_depth=depth).fit(X_train, y_train)
        depth_curve.append({
            "depth": depth,
            "train_accuracy": round(float(tree.score(X_train, y_train)), 4),
            "test_accuracy": round(float(tree.score(X_test, y_test)), 4),
        })

    importances = sorted(
        ({"feature": f, "value": round(float(v), 4)}
         for f, v in zip(features, model.feature_importances_)),
        key=lambda item: item["value"],
        reverse=True,
    )

    return {
        "tree_dot": export_graphviz(
            model,
            out_file=None,
            max_depth=DIAGRAM_MAX_DEPTH,
            feature_names=features,
            class_names=CLASS_NAMES,
            filled=True,
            rounded=True,
            impurity=False,
            proportion=True,
        ),
        "n_leaves": int(model.get_n_leaves()),
        "actual_depth": int(model.get_depth()),
        "feature_importances": importances,
        "depth_curve": depth_curve,
    }
