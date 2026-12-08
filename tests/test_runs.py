"""Tests for GET /runs, GET /runs/compare and GET /runs/{run_id} (Member C)."""
import pytest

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


# --- /runs/compare ------------------------------------------------------------

def test_compare_returns_runs_in_requested_order(client):
    first, second, third = add_run("tree"), add_run("knn"), add_run("logistic")
    response = client.get("/runs/compare", params={"ids": f"{third},{first}"})
    assert response.status_code == 200
    data = response.json()
    assert [run["run_id"] for run in data] == [third, first]
    assert data[0]["model_type"] == "logistic"
    assert data[1]["metrics"]["accuracy"] == 0.7


def test_compare_ignores_duplicate_ids(client):
    a, b = add_run(), add_run()
    data = client.get("/runs/compare", params={"ids": f"{a},{b},{a}"}).json()
    assert [run["run_id"] for run in data] == [a, b]


def test_compare_unknown_run_returns_404(client):
    a = add_run()
    response = client.get("/runs/compare", params={"ids": f"{a},99999"})
    assert response.status_code == 404
    assert "99999" in response.json()["detail"]


@pytest.mark.parametrize("ids", ["abc", "1", "", ",".join(str(i) for i in range(1, 12))])
def test_compare_bad_ids_return_422(client, ids):
    """Not numbers, only one run, none, or more than 10."""
    assert client.get("/runs/compare", params={"ids": ids}).status_code == 422


def test_compare_requires_ids(client):
    assert client.get("/runs/compare").status_code == 422
