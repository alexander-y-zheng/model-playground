"""Training run history endpoints. Owner: C (docs/PROJECT_PLAN.md, Section 6)."""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from src.database import create_run_tables, get_connection

router = APIRouter(prefix="/runs", tags=["Runs"])

ModelType = Literal["logistic", "knn", "tree", "naive_bayes"]


def _row_to_run(row) -> dict:
    """One training_runs row as JSON-friendly dict."""
    return {
        "run_id": row["run_id"],
        "model_type": row["model_type"],
        "features": json.loads(row["features_json"]),
        "params": json.loads(row["params_json"]),
        "test_size": row["test_size"],
        "random_state": row["random_state"],
        "metrics": json.loads(row["metrics_json"]),
        "duration_ms": row["duration_ms"],
        "created_at": row["created_at"],
    }


@router.get("")
def list_runs(
    model_type: ModelType | None = None,
    limit: int = Query(20, ge=1, le=100),
):
    """Past training runs, newest first, optionally filtered by model type."""
    create_run_tables()  # so an empty database returns [] instead of an error
    sql = "SELECT * FROM training_runs"
    args = []
    if model_type:
        sql += " WHERE model_type = ?"
        args.append(model_type)
    sql += " ORDER BY run_id DESC LIMIT ?"
    args.append(limit)

    connection = get_connection()
    try:
        rows = connection.execute(sql, args).fetchall()
    finally:
        connection.close()
    return [_row_to_run(row) for row in rows]


# Keep /compare above /{run_id}; otherwise FastAPI tries to parse "compare" as a run_id.
@router.get("/compare")
def compare_runs():
    """Side-by-side metrics for several runs (stretch: Compare Models page)."""
    raise HTTPException(status_code=501, detail="Not implemented yet: GET /runs/compare (Member C)")


@router.get("/{run_id}")
def get_run(run_id: int):
    """One run's full settings and metrics."""
    create_run_tables()
    connection = get_connection()
    try:
        row = connection.execute(
            "SELECT * FROM training_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return _row_to_run(row)