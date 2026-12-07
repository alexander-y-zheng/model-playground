"""Logistic regression model: build_model() and explain(). Owner: A (docs/PROJECT_PLAN.md, Section 7A)."""


# imports
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# constants
PENALTY_TO_L1_RATIO = {
    "l1": 1,
    "l2": 0,
}
SOLVER = "liblinear"  # supports both L1 and L2 and is fast on a few thousand rows
SEED = 42

# names of the two Pipeline steps, so explain() can pull the model back out
SCALER_STEP = "scaler"
MODEL_STEP = "model"

# cutoffs for the threshold slider: 0.05, 0.10, ..., 0.95 (19 values)
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


# build model
def build_model(params: dict) -> Pipeline:
    """An unfitted scaler -> logistic regression Pipeline from the request params.

    params: {"C": float, "penalty": "l1" | "l2"} (run_training passes a dict).
    Scaling puts every feature in the same units, so the coefficients can be compared.
    """
    classifier = LogisticRegression(
        C=params["C"],
        l1_ratio=PENALTY_TO_L1_RATIO[params["penalty"]],
        solver=SOLVER,
        random_state=SEED,
    )

    return Pipeline([
        (SCALER_STEP, StandardScaler()),
        (MODEL_STEP, classifier),
    ])


# helpers for explain()
def _coefficients(classifier, features):
    """One {"feature", "value"} per feature, biggest effect (positive or negative) first."""
    # coef_ has shape (1, n_features); row 0 lines up with features, in request order
    pairs = [
        {"feature": feature, "value": round(float(weight), 4)}
        for feature, weight in zip(features, classifier.coef_[0])
    ]
    return sorted(pairs, key=lambda item: abs(item["value"]), reverse=True)


def _threshold_curve(model, X_test, y_test):
    """Precision, recall and confusion-matrix counts at each cutoff in THRESHOLDS."""
    # P(diabetes) for every test person; the whole Pipeline scales X_test itself
    probabilities = model.predict_proba(X_test)[:, 1]

    curve = []
    for threshold in THRESHOLDS:
        predictions = (probabilities >= threshold).astype(int)

        # labels=[0, 1] keeps the matrix 2x2 even if every prediction is the same class
        tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

        curve.append({
            "threshold": float(threshold),
            # zero_division=0: if nobody is predicted positive, precision is 0, not a warning
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

    return curve


# explain model
def explain(model: Pipeline, data: dict) -> dict:
    """The logistic regression-specific model_details for the response.

    model: the Pipeline from build_model, already fitted by run_training.
    data comes from run_training: {"X_train", "X_test", "y_train", "y_test", "features"}
    """
    classifier = model.named_steps[MODEL_STEP]

    return {
        "intercept": round(float(classifier.intercept_[0]), 4),
        "coefficients": _coefficients(classifier, list(data["features"])),
        "threshold_curve": _threshold_curve(model, data["X_test"], data["y_test"]),
    }
