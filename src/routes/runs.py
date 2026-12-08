"""Training run history endpoints. Owner: C (docs/PROJECT_PLAN.md, Section 6)."""

import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from src.database import create_run_tables, get_connection

router = APIRouter(prefix="/runs", tags=["Runs"])

ModelType = Literal["logistic", "knn", "tree", "naive_bayes"]
MIN_COMPARE, MAX_COMPARE = 2, 10  # how many runs /runs/compare accepts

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


# Compare runs page (Keep above /{run_id})
@router.get("/compare")
def compare_runs(
    ids: str = Query(..., description="Comma-separated run ids, e.g. 3,7,12", examples=["3,7,12"]),
):
    """Several runs side by side, in the order requested (Compare Models page)."""
    try:
        # dict.fromkeys drops duplicates but keeps the order the user asked for
        run_ids = list(dict.fromkeys(int(part) for part in ids.split(",") if part.strip()))
    except ValueError:
        raise HTTPException(
            status_code=422, detail="ids must be comma-separated whole numbers, e.g. 3,7,12"
        )
    if not MIN_COMPARE <= len(run_ids) <= MAX_COMPARE:
        raise HTTPException(
            status_code=422,
            detail=f"Pick between {MIN_COMPARE} and {MAX_COMPARE} different runs to compare",
        )

    create_run_tables()
    placeholders = ", ".join("?" for _ in run_ids)
    connection = get_connection()
    try:
        rows = connection.execute(
            f"SELECT * FROM training_runs WHERE run_id IN ({placeholders})", run_ids
        ).fetchall()
    finally:
        connection.close()

    runs_by_id = {row["run_id"]: _row_to_run(row) for row in rows}
    missing = [run_id for run_id in run_ids if run_id not in runs_by_id]
    if missing:
        raise HTTPException(
            status_code=404, detail=f"Run(s) not found: {', '.join(map(str, missing))}"
        )
    return [runs_by_id[run_id] for run_id in run_ids]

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
