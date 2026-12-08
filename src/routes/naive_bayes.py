"""Naive Bayes training endpoint. Owner: D (docs/PROJECT_PLAN.md, Section 7D)."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.database import get_feature_kinds
from src.ml.common import run_training
from src.ml.naive_bayes import build_model, explain
from src.schemas import TrainResponse, TrainRequestBase

router = APIRouter(prefix="/train", tags=["Naive Bayes"])


class NaiveBayesParams(BaseModel):
    """Naive Bayes hyperparameters, with ranges from the project plan (Section 7D)"""

    variant: Literal["gaussian", "bernoulli"] = Field(
        default="gaussian",
        description="Gaussian works with any feature; Bernoulli only with binary (0/1)"
    )
    var_smoothing: float = Field(
        default=1e-9,
        ge=1e-12,
        le=1e-1,
        description="Gaussian only: small value added to variances for stability"
    )
    alpha: float = Field(
        default=1.0,
        ge=0.01,
        le=10,
        description="Bernoulli only: smoothing so no probability is exactly 0",
    )
    prior_diabetes: float | None = Field(
        default=None,
        ge=0.01,
        le=0.99,
        description="P(diabetes) before seeing any features. Null = learn from the data (about 0.5)."
    )

class NaiveBayesRequest(TrainRequestBase):
    """Body for POST /train/naive_bayes"""

    params: NaiveBayesParams = Field(
        default_factory=NaiveBayesParams,
        description="Naive Bayes hyperparameters.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": ["BMI", "Age"],
                "test_size": 0.2,
                "random_state": 42,
                "params": {
                    "variant": "gaussian",
                    "var_smoothing": 1e-9,
                    "alpha": 1.0,
                    "prior_diabetes": None,
                },
            }
        }
    )

@router.post("/naive_bayes", response_model=TrainResponse)
def train_naive_bayes(request: NaiveBayesRequest) -> TrainResponse:
    """Train Gaussian or Bernoulli Naive Bayes on the chosen features"""

    # Bernoulli model 0/1 features only, so reject anything else with a clear 400
    if request.params.variant == "bernoulli":
        kinds = get_feature_kinds(request.features)
        non_binary = [feature for feature, kind in kinds.items() if kind != "binary"]

        if non_binary:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Bernoulli Naive Bayes only accepts binary features; "
                    f"remove: {','.join(non_binary)}"
                ),
            )
    return run_training("naive_bayes", request, build_model, explain)
