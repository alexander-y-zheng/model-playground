"""Shared training pipeline: every /train/<model_type> endpoint calls run_training()."""
import time 

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)
from sklearn.model_selection import train_test_split

from src.cache import get_cached, make_cache_key, set_cached
from src.database import get_feature_kinds, load_xy, save_run
from src.ml.boundary import compute_decision_boundary
from src.schemas import Metrics, TrainResponse

MAX_ROC_POINTS = 100

def downsample_roc(fpr, tpr, max_points=MAX_ROC_POINTS):
    """Keep at most max_points evenly spaced points, always including both ends"""
    if len(fpr) <= max_points:
        return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

    idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
    return {"fpr": fpr[idx].tolist(), "tpr": tpr[idx].tolist()}

def evaluate(model, X_train, y_train, X_test, y_test):
    """Return metrics, confusion matrix and ROC curve for a fitted model"""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = Metrics(
        accuracy=accuracy_score(y_test, y_pred),
        train_accuracy=accuracy_score(y_train, model.predict(X_train)),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, y_prob),
    )

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return metrics, cm, downsample_roc(fpr, tpr)


def run_training(model_type, request, build_model, explain):
    """Train one model and return a TrainResponse. Every /train endpoint calls this."""

    params = request.params.model_dump()

    key = make_cache_key(
        model_type, request.features, params,
        request.test_size, request.random_state,
    )
    cached = get_cached(key)
    if cached is not None:
        cached["cached"] = True
        return TrainResponse(**cached)

    start = time.perf_counter()

    X, y = load_xy(request.features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size = request.test_size,
        random_state= request.random_state,
        stratify=y,
    )
            
    model = build_model(params)
    model.fit(X_train, y_train)

    metrics, cm, roc = evaluate(model, X_train, y_train, X_test, y_test)

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": request.features,
    }
    details = explain(model, data)

    boundary = compute_decision_boundary(
        model, X_train, y_train, request.features, 
        get_feature_kinds(request.features),
    )

    duration_ms = (time.perf_counter() - start) * 1000

    run_id = save_run(
        model_type, request.features, params,
        request.test_size, request.random_state,
        metrics.model_dump(), duration_ms,
    )

    response = TrainResponse(
        run_id=run_id,
        model_type=model_type,
        features=request.features,
        params=params,
        n_train=len(X_train),
        n_test=len(X_test),
        metrics=metrics,
        confusion_matrix=cm,
        roc_curve=roc,
        duration_ms=duration_ms,
        cached=False,
        decision_boundary=boundary,
        model_details=details,
    )

    set_cached(key, response.model_dump())
    return response

