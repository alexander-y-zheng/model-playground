"""KNN training endpoint. Owner: B (docs/PROJECT_PLAN.md, Section 7B)."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.schemas import TrainRequestBase


class KNNParams(BaseModel):
    """KNN-specific hyperparameters."""
    n_neighbors: int = Field(5, ge=1, le=50)
    metric: Literal["euclidean", "manhattan"] = "euclidean"
    weights: Literal["uniform", "distance"] = "uniform"
    scale: bool = True


class KNNTrainRequest(TrainRequestBase):
    """Complete request body for training a KNN model."""
    params: KNNParams = Field(default_factory=KNNParams)


router = APIRouter(prefix="/train", tags=["KNN"])


@router.post("/knn")
def train_knn(request: KNNTrainRequest):
    raise HTTPException(
        status_code=501,
        detail="Not implemented yet: POST /train/knn (Member B)"
    )
