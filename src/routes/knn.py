"""KNN training endpoint. Owner: B (docs/PROJECT_PLAN.md, Section 7B)."""

from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Literal

from src.ml.common import run_training
from src.ml.knn import build_model, explain
from src.schemas import TrainRequestBase, TrainResponse


class KNNParams(BaseModel):
    n_neighbors: int = Field(default=5, ge=1, le=50)
    metric: Literal["euclidean", "manhattan"] = "euclidean"
    weights: Literal["uniform", "distance"] = "uniform"
    scale: bool = True


class KNNTrainRequest(TrainRequestBase):
    params: KNNParams = Field(default_factory=KNNParams)


router = APIRouter(prefix="/train", tags=["KNN"])


@router.post("/knn", response_model=TrainResponse)
def train_knn(request: KNNTrainRequest):
    return run_training(
        model_type="knn",
        request=request,
        build_model=build_model,
        explain=explain,
    )
