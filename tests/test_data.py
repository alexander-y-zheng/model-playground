"""Tests for the dataset API endpoints."""

from src.database import FEATURE_COLUMNS, create_data_tables


def test_get_features(client, seeded_db):
    """Test that GET /features returns all 21 features."""
    response = client.get("/features")
    assert response.status_code == 200

    data = response.json()
    assert len(data) == 21

    feature_names = [feature["name"] for feature in data]
    assert set(feature_names) == set(FEATURE_COLUMNS)

    for feature in data:
        assert "label" in feature
        assert "description" in feature
        assert "kind" in feature
        assert "min_value" in feature
        assert "max_value" in feature


def test_get_dataset_summary(client, seeded_db):
    """Test the dataset summary response."""
    response = client.get("/dataset/summary")
    assert response.status_code == 200

    data = response.json()
    assert data["row_count"] == 200
    assert sum(data["class_balance"].values()) == 200
    assert set(data["class_balance"].keys()) == {"0", "1"}


def test_summary_feature_means(client, seeded_db):
    """Test that feature means are returned for both classes."""
    response = client.get("/dataset/summary")
    assert response.status_code == 200

    data = response.json()
    means = data["feature_means_by_class"]
    assert set(means.keys()) == {"0", "1"}

    for class_means in means.values():
        assert set(class_means.keys()) == set(FEATURE_COLUMNS)
        for value in class_means.values():
            assert value is not None


def test_empty_dataset_summary(client):
    """Test the summary endpoint when the database has no records."""
    create_data_tables()
    response = client.get("/dataset/summary")
    assert response.status_code == 404
    assert response.json()["detail"] == "The diabetes dataset is empty."
