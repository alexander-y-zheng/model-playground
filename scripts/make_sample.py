"""Download, clean, and create a balanced diabetes dataset sample."""

import logging

import pandas as pd
from ucimlrepo import fetch_ucirepo

from data_pipeline import (
    remove_duplicates,
    handle_missing,
    validate_dataframe,
    create_cleaning_report,
    save_data,
    setup_logging,
)
from src.config import SAMPLE_CSV_PATH


logger = logging.getLogger(__name__)

# The 21 input features specified in PROJECT_PLAN.md
FEATURES = [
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

TARGET = "Diabetes_binary"

# Expected valid ranges for the dataset columns.
VALUE_RANGES = {
    "HighBP": (0, 1),
    "HighChol": (0, 1),
    "CholCheck": (0, 1),
    "BMI": (12, 98),
    "Smoker": (0, 1),
    "Stroke": (0, 1),
    "HeartDiseaseorAttack": (0, 1),
    "PhysActivity": (0, 1),
    "Fruits": (0, 1),
    "Veggies": (0, 1),
    "HvyAlcoholConsump": (0, 1),
    "AnyHealthcare": (0, 1),
    "NoDocbcCost": (0, 1),
    "GenHlth": (1, 5),
    "MentHlth": (0, 30),
    "PhysHlth": (0, 30),
    "DiffWalk": (0, 1),
    "Sex": (0, 1),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
    TARGET: (0, 1),
}


def download_dataset():
    """Download the CDC Diabetes Health Indicators dataset from UCI."""

    logger.info("Downloading UCI dataset 891...")

    dataset = fetch_ucirepo(id=891)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Convert the target to a Series.
    if isinstance(y, pd.DataFrame):
        if TARGET in y.columns:
            y = y[TARGET]
        elif y.shape[1] == 1:
            y = y.iloc[:, 0]
            y.name = TARGET
        else:
            raise ValueError(
                f"Expected target column '{TARGET}', "
                f"but received: {list(y.columns)}"
            )

    # Combine features and target into one DataFrame.
    df = X.copy()
    df[TARGET] = y

    logger.info("Downloaded dataset: %s rows, %s columns", *df.shape)

    return df


def clean_dataset(df):
    """Clean and validate the downloaded dataset."""

    logger.info("Starting dataset cleaning...")

    # Remove duplicate rows using the MP1 pipeline.
    df = remove_duplicates(df)

    # Remove rows containing missing values.
    df = handle_missing(df, axis="rows")

    # Ensure all required columns exist and contain numeric values.
    required_columns = FEATURES + [TARGET]
    df = validate_dataframe(
        df,
        required_columns=required_columns,
        numeric_columns=required_columns,
    )

    # Keep only the planned 21 features and target.
    df = df[required_columns].copy()

    # Check that all values fall within their expected ranges.
    for column, (minimum, maximum) in VALUE_RANGES.items():
        valid = df[column].between(minimum, maximum)
        removed = int((~valid).sum())

        if removed:
            logger.warning(
                "Removing %s rows with invalid %s values",
                removed,
                column,
            )

        df = df.loc[valid].copy()

    # Convert survey values to integers.
    df[required_columns] = df[required_columns].astype(int)

    return df


def create_balanced_sample(df):
    """Create a balanced sample of 5,000 rows."""

    logger.info("Creating balanced sample...")

    class_zero = df[df[TARGET] == 0]
    class_one = df[df[TARGET] == 1]

    if len(class_zero) < 2500 or len(class_one) < 2500:
        raise ValueError(
            "Not enough rows in one or both classes to create "
            "a balanced 5,000-row sample. "
            f"Class 0: {len(class_zero)}, Class 1: {len(class_one)}"
        )

    # Select 2,500 observations from each class.
    sample_zero = class_zero.sample(
        n=2500,
        random_state=42,
    )

    sample_one = class_one.sample(
        n=2500,
        random_state=42,
    )

    # Combine and shuffle the two classes.
    sample = pd.concat(
        [sample_zero, sample_one],
        ignore_index=True,
    )

    sample = sample.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    return sample


def main():
    """Run the complete dataset preparation pipeline."""

    setup_logging()

    # 1. Download the original dataset.
    df_before = download_dataset()

    # 2. Clean and validate the data.
    df_clean = clean_dataset(df_before)

    # 3. Generate a balanced sample.
    sample = create_balanced_sample(df_clean)

    # 4. Generate a cleaning report.
    report = create_cleaning_report(df_before, df_clean)

    logger.info("Cleaning report: %s", report)

    # 5. Save the sample CSV.
    save_data(sample, SAMPLE_CSV_PATH)

    logger.info("Dataset successfully created!")
    logger.info("Output: %s", SAMPLE_CSV_PATH)
    logger.info("Rows: %s", len(sample))
    logger.info("Columns: %s", len(sample.columns))
    logger.info(
        "Class balance:\n%s",
        sample[TARGET].value_counts().sort_index(),
    )


if __name__ == "__main__":
    main()
