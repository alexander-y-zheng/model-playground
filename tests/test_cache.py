"""Test for the training cache """

import pytest
from pydantic import BaseModel
from sklearn.naive_bayes import GaussianNB

from src.cache import clear_cache
from src.database import bump_dataset_version
from src.ml.common import run_training
from src.schemas import TrainRequestBase

class Params(BaseModel):
    var_smoothing: float = 1e-9

class Request(TrainRequestBase):
    params: Params = Params()

def build_model(params):
    return GaussianNB(var_smoothing=params["var_smoothing"])

def explain(model, data):
    return {}

def train(request):
    return run_training("naive_bayes", request, build_model, explain)

@pytest.fixture(autouse=True)
def empty_cache():
    """Start and end every test with an empty cache"""
    clear_cache()
    yield
    clear_cache()

def test_same_request_twice_is_cached(seeded_db):
    request = Request(features=["BMI","Age"])

    first = train(request)
    second = train(request)

    assert first.cached is False
    assert second.cached is True
    assert second.run_id == first.run_id
    assert second.metrics == first.metrics

def test_feature_order_does_not_matter(seeded_db):
    first = train(Request(features=["BMI", "Age"]))
    second = train(Request(features=["Age", "BMI"]))

    assert second.cached is True
    assert second.run_id == first.run_id

def test_changing_params_or_features_is_a_miss(seeded_db):
    base = train(Request(features=["BMI", "Age"]))
    new_params = train(Request(features=["BMI", "Age"], params=Params(var_smoothing=1e-3)))
    new_features = train(Request(features=["BMI", "HighBP"]))

    assert new_params.cached is False
    assert new_features.cached is False
    assert len({base.run_id, new_params.run_id, new_features.run_id}) == 3

def test_bumping_dataset_version_is_a_miss(seeded_db):
    request = Request(features=["BMI", "Age"])
    first = train(request)
    bump_dataset_version()
    second = train(request)

    assert second.cached is False
    assert second.run_id != first.run_id
    