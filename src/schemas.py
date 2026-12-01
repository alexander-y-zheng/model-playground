"""Shared request and response shapes for every /train endpoint.
Each model owner makes their own request class by adding a params field:

    class NaiveBayesRequest(TrainRequestBase):
        params: NaiveBayesParams
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.database import FEATURE_COLUMNS

FEATURE_NAMES: tuple[str, ...] = tuple(FEATURE_COLUMNS)

MODEL_TYPES: tuple[str, ...] = ("logistic", "knn", "tree", "naive_bayes")

class TrainRequestBase(BaseModel):
    features: list[str] = Field(min_length=1)
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    random_state: int = Field(42, ge=0)

    @field_validator("features")
    @classmethod
    def check_features(cls, value: list[str]) -> list[str]:
        unknown = [f for f in value if f not in FEATURE_NAMES]
        if unknown:
            raise ValueError(f"Unknown feature(s): {','.join(unknown)}")
        duplicates = sorted({f for f in value if value.count(f) > 1})
        if duplicates:
            raise ValueError(f"Duplicate feature(s): {','.join(duplicates)}")
        return value

class Metrics(BaseModel):
    accuracy: float    
    train_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float

class TrainResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    run_id: int
    model_type: str
    features: list[str]
    params: dict
    n_train: int 
    n_test: int 
    metrics: Metrics
    confusion_matrix: list[list[int]]
    roc_curve: dict
    duration_ms: float
    cached: bool = False
    decision_boundary: dict | None = None
    model_details: dict = Field(default_factory=dict)
