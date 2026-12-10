"""Tests for POST /train/naive_bayes (Member D)."""

URL = "/train/naive_bayes"


def positive_predictions(body):
    """How many test rows the model predicted as diabetes (FP + TP)."""
    cm = body["confusion_matrix"]
    return cm[0][1] + cm[1][1]


def test_gaussian_returns_learned_distributions(client, seeded_db):
    response = client.post(URL, json={"features": ["BMI", "Age"], "params": {"variant": "gaussian"}})

    assert response.status_code == 200
    details = response.json()["model_details"]
    assert set(details["gaussian"]) == {"BMI", "Age"}
    assert len(details["gaussian"]["BMI"]["mean"]) == 2 
    assert details["bernoulli"] is None


def test_bernoulli_with_binary_features(client, seeded_db):
    features = ["HighBP", "HighChol", "Smoker"]
    response = client.post(URL, json={"features": features, "params": {"variant": "bernoulli"}})

    assert response.status_code == 200
    rows = response.json()["model_details"]["bernoulli"]
    assert [row["feature"] for row in rows] == features
    assert all(0 <= row["p_given_yes"] <= 1 for row in rows)


def test_bernoulli_with_non_binary_feature_is_400(client, seeded_db):
    response = client.post(URL, json={"features": ["BMI", "HighBP"], "params": {"variant": "bernoulli"}})

    assert response.status_code == 400
    removed = response.json()["detail"].split("remove:")[1]
    assert "BMI" in removed
    assert "HighBP" not in removed


def test_prior_out_of_range_is_422(client, seeded_db):
    response = client.post(URL, json={"features": ["BMI"], "params": {"prior_diabetes": 1.5}})

    assert response.status_code == 422


def test_higher_prior_predicts_more_positives(client, seeded_db):
    features = ["BMI", "Age", "HighBP"]
    low = client.post(URL, json={"features": features, "params": {"prior_diabetes": 0.2}}).json()
    high = client.post(URL, json={"features": features, "params": {"prior_diabetes": 0.8}}).json()

    assert positive_predictions(high) >= positive_predictions(low)