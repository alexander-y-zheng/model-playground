"""Tests for GET /runs and GET /runs/{run_id} (Member C)."""

from src.database import save_run

METRICS = {"accuracy": 0.7, "train_accuracy": 0.8, "precision": 0.7,
           "recall": 0.7, "f1": 0.7, "roc_auc": 0.75}


def add_run(model_type="tree"):
    return save_run(model_type, ["BMI", "Age"], {"max_depth": 4}, 0.2, 42, METRICS, 12.5)


def test_runs_empty(client):
    response = client.get("/runs")
    assert response.status_code == 200
    assert response.json() == []


def test_runs_newest_first(client):
    ids = [add_run() for _ in range(3)]
    data = client.get("/runs").json()
    assert [run["run_id"] for run in data] == ids[::-1]
    assert data[0]["features"] == ["BMI", "Age"]
    assert data[0]["metrics"]["accuracy"] == 0.7


def test_filter_by_model_type(client):
    add_run("tree")
    add_run("knn")
    data = client.get("/runs", params={"model_type": "knn"}).json()
    assert [run["model_type"] for run in data] == ["knn"]


def test_invalid_model_type_returns_422(client):
    assert client.get("/runs", params={"model_type": "banana"}).status_code == 422


def test_limit(client):
    for _ in range(3):
        add_run()
    assert len(client.get("/runs", params={"limit": 2}).json()) == 2
    assert client.get("/runs", params={"limit": 0}).status_code == 422


def test_get_one_run_and_404(client):
    run_id = add_run()
    assert client.get(f"/runs/{run_id}").json()["run_id"] == run_id
    assert client.get("/runs/99999").status_code == 404