"""API endpoints for dataset information."""

import logging
from fastapi import APIRouter, HTTPException
from src.database import get_connection, FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Dataset"])


@router.get("/features")
def get_features():
    """Return metadata for all available dataset features."""
    connection = get_connection()
    try:
        sql_statement = """
            SELECT name, label, description, kind, min_value, max_value
            FROM features
            ORDER BY name
        """
        rows = connection.execute(sql_statement).fetchall()
        return [dict(row) for row in rows]
    except Exception:
        logger.exception("Failed to retrieve feature metadata.")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve feature metadata.",
        )
    finally:
        connection.close()


@router.get("/dataset/summary")
def get_dataset_summary():
    """Return dataset size, class balance, and feature means by class."""
    connection = get_connection()
    try:
        row_count_sql = """
            SELECT COUNT(*) AS row_count
            FROM diabetes_sample
        """

        row_count = connection.execute(
            row_count_sql
        ).fetchone()["row_count"]

        if row_count == 0:
            raise HTTPException(
                status_code=404,
                detail="The diabetes dataset is empty.",
            )
        
        class_balance_sql = f"""
            SELECT "{TARGET_COLUMN}", COUNT(*) AS count
            FROM diabetes_sample
            GROUP BY "{TARGET_COLUMN}"
            ORDER BY "{TARGET_COLUMN}"
        """

        class_rows = connection.execute(
            class_balance_sql
        ).fetchall()

        class_balance = {
            str(row[TARGET_COLUMN]): row["count"]
            for row in class_rows
        }

        feature_means_sql = f"""
            SELECT
                "{TARGET_COLUMN}",
                {", ".join(
                    f'AVG("{feature}") AS "{feature}"'
                    for feature in FEATURE_COLUMNS
                )}
            FROM diabetes_sample
            GROUP BY "{TARGET_COLUMN}"
            ORDER BY "{TARGET_COLUMN}"
        """

        mean_rows = connection.execute(
            feature_means_sql
        ).fetchall()
        
        feature_means_by_class = {
            str(row[TARGET_COLUMN]): {
                feature: row[feature]
                for feature in FEATURE_COLUMNS
            }
            for row in mean_rows
        }

        return {
            "row_count": row_count,
            "class_balance": class_balance,
            "feature_means_by_class": feature_means_by_class,
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Failed to retrieve dataset summary.")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve dataset summary.",
        )
    finally:
        connection.close()

