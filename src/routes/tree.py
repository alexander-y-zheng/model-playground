"""Decision tree training endpoint. Owner: C (docs/PROJECT_PLAN.md, Section 7C)."""

# Imports 
from typing import Literal 

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.schemas import TrainRequestBase, TrainResponse 


# Tree Parameters 
class TreeParams(BaseModel):
    """Decision tree hyperparameters for training, with ranges from project plan (Section 7C)."""
    max_depth: int | None = Field(4, ge=1, le=20, description="How many yes/no questions deep the tree can go.")
    min_samples_leaf: int = Field(default=1, ge=1, le=200, description="Minimum number of samples required to be at a leaf node.")
    criterion: Literal["gini", "entropy"] = Field(default="gini", description="The function to measure the quality of a split.")

# Tree Request 
class TreeRequest(TrainRequestBase):
    """ Body for POST /train/tree endpoint. """
    params: TreeParams = Field(default_factory=TreeParams, description="Decision tree hyperparameters for training.")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": ["BMI", "Age", "GenHlth", "HighBP"],
                "test_size": 0.2,
                "random_state": 42,
                "params": {
                    "max_depth": 4,
                    "min_samples_leaf": 1,
                    "criterion": "gini"
                }
            }
        }
    )

router = APIRouter(prefix="/train", tags=["Decision Tree"])

@router.post("/tree", response_model=TrainResponse)
def train_tree(request: TreeRequest) -> TrainResponse:
    """ Train a decision tree model. Owner: C (docs/PROJECT_PLAN.md, Section 7C). """
    # TODO: once D's training pipeline merges, replace this with:
    #   from src.ml.common import run_training
    #   from src.ml.tree import build_model, explain
    #   return run_training("tree", request, build_model, explain)
    raise HTTPException(status_code=501, detail="Not implemented yet: POST /train/tree (Member C)")
