"""SQLite helpers shared by the whole application."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import get_db_path, TARGET_COLUMN


FEATURE_COLUMNS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]


def get_connection(db_path=None):
    """Return a fresh connection with rows accessible by column name."""
    db_path = Path(db_path) if db_path is not None else get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def create_data_tables():
    """
    Create the diabetes_sample and features tables if they do not exist.
    """

    columns_sql = ",\n        ".join(
        f"{column} INTEGER NOT NULL" for column in FEATURE_COLUMNS
    )

    create_sample_sql = f"""
        CREATE TABLE IF NOT EXISTS diabetes_sample (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {columns_sql},
            {TARGET_COLUMN} INTEGER NOT NULL
        )
    """

    create_features_sql = """
        CREATE TABLE IF NOT EXISTS features (
            name TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            description TEXT NOT NULL,
            kind TEXT NOT NULL,
            min_value REAL,
            max_value REAL
        )
    """

    connection = get_connection()

    try:
        connection.execute(create_sample_sql)
        connection.execute(create_features_sql)

        connection.commit()

    except sqlite3.Error:
        connection.rollback()
        raise

    finally:
        connection.close()


def load_xy(features):
    """
    Load selected features and the target column from the database.

    Args:
        features: List of feature column names to load.

    Returns:
        A tuple containing:
            X: DataFrame containing the selected features.
            y: Series containing the target values.
    """

    if not features:
        raise ValueError("At least one feature must be selected.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate features are not allowed.")

    invalid_features = [
        feature for feature in features
        if feature not in FEATURE_COLUMNS
    ]

    if invalid_features:
        raise ValueError(
            f"Invalid features: {invalid_features}"
        )

    selected_columns = ", ".join(
        f'"{feature}"' for feature in features
    )

    sql_statement = f"""
        SELECT {selected_columns}, "{TARGET_COLUMN}"
        FROM diabetes_sample
        ORDER BY id
    """

    connection = get_connection()

    try:
        df = pd.read_sql_query(sql_statement, connection)

        X = df[features].copy()
        y = df[TARGET_COLUMN].copy()

        return X, y

    finally:
        connection.close()

def create_run_tables():
    """Create the training_runs and app_meta tables if they do not exist"""
    create_runs_sql = """
        CREATE TABLE IF NOT EXISTS training_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_type TEXT NOT NULL,
            features_json TEXT NOT NULL,
            params_json TEXT NOT NULL,
            test_size REAL NOT NULL,
            random_state INTEGER NOT NULL,
            metrics_json TEXT NOT NULL,
            duration_ms REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    create_meta_sql = """
        CREATE TABLE IF NOT EXISTS app_meta(
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
            )
            """
    connection = get_connection()

    try:
        connection.execute(create_runs_sql)
        connection.execute(create_meta_sql)
        connection.commit()
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()

def save_run(model_type, features, params, test_size, random_state, 
             metrics, duration_ms):
    """Insert one training run and return its run_id"""

    create_run_tables()

    insert_sql = """
        INSERT INTO training_runs (
            model_type, features_json, params_json, test_size,
            random_state, metrics_json, duration_ms, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """

    values = (
        model_type,
        json.dumps(features),
        json.dumps(params),
        test_size,
        random_state,
        json.dumps(metrics),
        duration_ms,
        datetime.now(timezone.utc).isoformat(),
    )

    connection = get_connection()

    try:
        cursor = connection.execute(insert_sql, values)
        connection.commit()
        return cursor.lastrowid
    
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()

def get_dataset_version():
    """Return the current dataset version (1 if it has never been set)"""
   
    create_run_tables()

    connection = get_connection()

    try:
        row = connection.execute(
            "SELECT value FROM app_meta WHERE key = 'dataset_version'"
        ).fetchone()

        return int(row["value"]) if row else 1
    finally:
        connection.close()

def bump_dataset_version():
    """Increase the dataset version by 1 and return the new value"""

    new_version = get_dataset_version() + 1

    upsert_sql = """
        INSERT INTO app_meta (key, value)
        VALUES ('dataset_version', ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
    """

    connection = get_connection()

    try:
        connection.execute(upsert_sql, (str(new_version),))
        connection.commit()
        return new_version
    
    except sqlite3.Error:
        connection.rollback()
        raise

    finally:
        connection.close()
    
def get_feature_kinds(features):
    """
    Look up the kind of each feature in the features table.

    Args:
        features: List of feature column names.

    Returns:
        Dict mapping each feature to its kind ("binary", "ordinal",
        "count" or "continuous"), in the same order as `features`.
        Example: {"BMI": "continuous", "Age": "ordinal"}
    """

    if not features:
        return {}

    placeholders = ", ".join(["?"] * len(features))

    sql_statement = f"""
        SELECT name, kind
        FROM features
        WHERE name IN ({placeholders})
    """

    connection = get_connection()

    try:
        rows = connection.execute(sql_statement, list(features)).fetchall()

    finally:
        connection.close()

    kinds = {row["name"]: row["kind"] for row in rows}

    missing = [feature for feature in features if feature not in kinds]

    if missing:
        raise ValueError(
            f"No metadata for feature(s): {', '.join(missing)}. "
            "Build the database with: python -m scripts.load_data"
        )

    return {feature: kinds[feature] for feature in features}