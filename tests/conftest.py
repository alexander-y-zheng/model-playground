"""Shared pytest fixtures.

Every test gets its own temporary SQLite file, so tests never touch data/app.db.
The seeded_db fixture loads fixtures/sample_200.csv into the temporary database.
Every test also gets an empty cache
"""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
from src.config import DB_PATH_ENV_VAR
from src.database import create_data_tables
from src.cache import clear_cache
from scripts.load_data import insert_sample, insert_feature_metadata


@pytest.fixture
def test_db_path(tmp_path, monkeypatch):
    """Point the app at a fresh temporary database for this test."""

    db_path = tmp_path / "test_app.db"
    monkeypatch.setenv(DB_PATH_ENV_VAR, str(db_path))

    return db_path


@pytest.fixture
def seeded_db(test_db_path):
    """Create and populate a temporary database with 200 sample records."""

    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "sample_200.csv"
    df = pd.read_csv(fixture_path)

    create_data_tables()
    insert_sample(df)
    insert_feature_metadata()

    return test_db_path


@pytest.fixture
def client(test_db_path):
    """A FastAPI TestClient that uses the temporary database."""

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def clear_cache_around_test():
    """Clear the cache before and after each test."""
    clear_cache()
    yield
    clear_cache()