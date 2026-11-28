"""Load the diabetes sample CSV and feature metadata into SQLite."""

import logging
import sqlite3

import pandas as pd

from src.config import SAMPLE_CSV_PATH, TARGET_COLUMN
from src.database import (
    FEATURE_COLUMNS,
    create_data_tables,
    get_connection,
)
from data_pipeline import setup_logging


logger = logging.getLogger(__name__)


FEATURE_METADATA = [
    ("HighBP", "High Blood Pressure", "Ever told you have high blood pressure", "binary", 0, 1),
    ("HighChol", "High Cholesterol", "Ever told you have high cholesterol", "binary", 0, 1),
    ("CholCheck", "Cholesterol Check", "Cholesterol checked within the past five years", "binary", 0, 1),
    ("BMI", "Body Mass Index", "Computed from height and weight", "continuous", 12, 98),
    ("Smoker", "Smoker", "Smoked at least 100 cigarettes in your lifetime", "binary", 0, 1),
    ("Stroke", "Stroke", "Ever told you had a stroke", "binary", 0, 1),
    ("HeartDiseaseorAttack", "Heart Disease", "History of coronary heart disease or heart attack", "binary", 0, 1),
    ("PhysActivity", "Physical Activity", "Participated in physical activity outside of work", "binary", 0, 1),
    ("Fruits", "Fruit Consumption", "Consumes fruit at least once per day", "binary", 0, 1),
    ("Veggies", "Vegetable Consumption", "Consumes vegetables at least once per day", "binary", 0, 1),
    ("HvyAlcoholConsump", "Heavy Alcohol Consumption", "Reports heavy alcohol consumption", "binary", 0, 1),
    ("AnyHealthcare", "Health Coverage", "Has any kind of health care coverage", "binary", 0, 1),
    ("NoDocbcCost", "Could Not See Doctor", "Could not see a doctor because of cost", "binary", 0, 1),
    ("GenHlth", "General Health", "Self-reported general health (1 = excellent, 5 = poor)", "ordinal", 1, 5),
    ("MentHlth", "Mental Health Days", "Days mental health was not good in the past 30 days", "count", 0, 30),
    ("PhysHlth", "Physical Health Days", "Days physical health was not good in the past 30 days", "count", 0, 30),
    ("DiffWalk", "Difficulty Walking", "Serious difficulty walking or climbing stairs", "binary", 0, 1),
    ("Sex", "Sex", "Survey-reported sex (0 = female, 1 = male)", "binary", 0, 1),
    ("Age", "Age Category", "Age category (1 = 18-24 through 13 = 80+)", "ordinal", 1, 13),
    ("Education", "Education Level", "Highest education category (1-6)", "ordinal", 1, 6),
    ("Income", "Income Category", "Annual household income category (1-8)", "ordinal", 1, 8),
]


def load_sample():
    """
    Read and validate the diabetes sample CSV.

    Returns:DataFrame containing the 21 features and target column.
    """

    df = pd.read_csv(SAMPLE_CSV_PATH)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required CSV columns: {missing_columns}")
    df = df[required_columns].copy()

    if df.empty:
        raise ValueError("The diabetes sample CSV is empty.")
    
    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{TARGET_COLUMN} must contain only 0 and 1.")
    
    logger.info(f"Loaded diabetes sample: rows={len(df)}, features={len(FEATURE_COLUMNS)}")
    return df


def insert_sample(df):
    """
    Replace the existing diabetes sample with records from a DataFrame.
    """
    connection = get_connection()
    try:
        connection.execute("DELETE FROM diabetes_sample")
        columns = FEATURE_COLUMNS + [TARGET_COLUMN]
        column_names = ", ".join(columns)
        placeholders = ", ".join(["?"] * len(columns))

        sql_statement = f"""
            INSERT INTO diabetes_sample ({column_names})
            VALUES ({placeholders})
        """
        records = df[columns].itertuples(index=False, name=None,)
        connection.executemany(sql_statement, records)
        connection.commit()
        logger.info(f"Inserted diabetes sample: rows={len(df)}")
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def insert_feature_metadata():
    """
    Insert or replace feature descriptions and metadata.
    """
    connection = get_connection()
    try:
        sql_statement = """
            INSERT OR REPLACE INTO features
            (name, label, description, kind, min_value, max_value)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        connection.executemany(sql_statement, FEATURE_METADATA,)
        connection.commit()
        logger.info(f"Inserted feature metadata: rows={len(FEATURE_METADATA)}")
    except sqlite3.Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def main():
    setup_logging()

    logger.info("Starting diabetes database setup.")

    df = load_sample()

    create_data_tables()
    insert_sample(df)
    insert_feature_metadata()

    logger.info("Diabetes database setup completed successfully.")


if __name__ == "__main__":
    main()
