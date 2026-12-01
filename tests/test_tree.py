"""Tests for POST /train/tree (Member C, docs/PROJECT_PLAN.md Section 7C)."""

import pytest

VALID_PAYLOAD = {
    "features": ["BMI", "Age"],
    "test_size": 0.2,
    "random_state": 42,
    "params": {"max_depth": 4, "min_samples_leaf": 1, "criterion": "gini"},
}


def payload_with(**params):
    """VALID_PAYLOAD with some tree params changed."""
    return {**VALID_PAYLOAD, "params": {**VALID_PAYLOAD["params"], **params}}


def test_valid_request_passes_validation(client):
    """A valid request isn't rejected (it returns 501 until the pipeline is wired in)."""
    response = client.post("/train/tree", json=VALID_PAYLOAD)
    assert response.status_code != 422


def test_params_default_when_missing(client):
    """Leaving out params uses the defaults instead of failing."""
    payload = {"features": ["BMI", "Age"]}
    response = client.post("/train/tree", json=payload)
    assert response.status_code != 422


@pytest.mark.parametrize(
    "bad_params, field",
    [
        ({"max_depth": 0}, "max_depth"),
        ({"max_depth": 21}, "max_depth"),
        ({"min_samples_leaf": 0}, "min_samples_leaf"),
        ({"min_samples_leaf": 201}, "min_samples_leaf"),
        ({"criterion": "banana"}, "criterion"),
    ],
)
def test_out_of_range_params_return_422(client, bad_params, field):
    """Each hyperparameter outside its allowed range is rejected with a 422."""
    response = client.post("/train/tree", json=payload_with(**bad_params))
    assert response.status_code == 422
    error_fields = [error["loc"][-1] for error in response.json()["detail"]]
    assert field in error_fields


def test_unknown_feature_returns_422(client):
    """Feature names are checked against the dataset by the shared schema."""
    payload = {**VALID_PAYLOAD, "features": ["BMI", "NotAFeature"]}
    response = client.post("/train/tree", json=payload)
    assert response.status_code == 422