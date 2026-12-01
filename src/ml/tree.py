"""Decision tree model: build_model() and explain(). Owner: C (docs/PROJECT_PLAN.md, Section 7C)."""

# Imports 
from sklearn.base import clone 
from sklearn.tree import DecisionTreeClassifier, export_graphviz

# Varaible Definition 
CLASS_NAMES = ["No Diabetes", "Diabetes"]
DIAGRAM_MAX_DEPTH = 4
DEPTH_CURVE = range(1,21)

# Build Model 
def build_model(params, random_state: int = 42) -> DecisionTreeClassifier:
    """Build a decision tree model with the given hyperparameters."""
    return DecisionTreeClassifier(
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        criterion=params.criterion,
        random_state=random_state
    )

# Explain Model
def explain(model: DecisionTreeClassifier, X_train, X_test, y_train, y_test) -> dict:
    """The tree-specific model_details for the response."""
    features = list(X_train.columns)

    # Refit the same tree at every depth (show overfitting). 
    depth_curve = []
    for depth in DEPTH_CURVE:
        tree = clone(model).set_params(max_depth=depth).fit(X_train, y_train)
        depth_curve.append({
            "depth": depth,
            "train_accuracy": round(float(tree.score(X_train, y_train))),
            "test_accuracy": round(float(tree.score(X_test, y_test)))
        })

    importances = sorted(
        ({"feature": f, "value": round(float(v), 4)}
         for f, v in zip(features, model.feature_importances_)),
        key=lambda item: item["value"],
        reverse=True,
    )

    return_dict = {
        "tree_dot": export_graphviz(
            model,
            out_file=None,
            max_depth=DIAGRAM_MAX_DEPTH,
            feature_names=features,
            class_names=CLASS_NAMES,
            filled=True,
            rounded=True,
            impurity=False,
            proportion=True
        ),
        "n_leaves": int(model.get_n_leaves()),
        "actual_depth": int(model.get_depth()),
        "feature_importances": importances,
        "depth_curve": depth_curve
    }

    return return_dict