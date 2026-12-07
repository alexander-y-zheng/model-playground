"""Logistic regression training endpoint. Owner: A (docs/PROJECT_PLAN.md, Section 7A)."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from src.ml.common import run_training
from src.ml.logistic import build_model, explain
from src.schemas import TrainRequestBase, TrainResponse


class LogisticParams(BaseModel):
    """Logistic regression hyperparameters, with ranges from the project plan (Section 7A)."""

    C: float = Field(
        default=1.0,
        ge=0.001,
        le=100,
        description="Inverse regularization strength: smaller C shrinks the weights more.",
    )
    penalty: Literal["l1", "l2"] = Field(
        default="l2",
        description="How weights are shrunk: L2 shrinks all of them, L1 can set some to exactly 0.",
    )


class LogisticRequest(TrainRequestBase):
    """Body for POST /train/logistic."""

    params: LogisticParams = Field(
        default_factory=LogisticParams,
        description="Logistic regression hyperparameters.",
    )

    # the example request shown in /docs
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": ["BMI", "Age", "GenHlth", "HighBP"],
                "test_size": 0.2,
                "random_state": 42,
                "params": {"C": 1.0, "penalty": "l2"},
            }
        }
    )


router = APIRouter(prefix="/train", tags=["Logistic Regression"])


@router.post("/logistic", response_model=TrainResponse)
def train_logistic(request: LogisticRequest) -> TrainResponse:
    """Train a logistic regression model and return the shared TrainResponse."""
    return run_training("logistic", request, build_model, explain)
