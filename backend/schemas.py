"""Pydantic schemas for the Stress Language Detection & XAI API."""

from typing import Literal
from pydantic import BaseModel, Field

ModelId = Literal[
    "logistic_regression",
    "svm",
    "multinomial_nb",
    "random_forest",
    "bilstm",
    "distilbert",
]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=4000, description="Social media-style text segment to analyze.")
    model_id: ModelId = Field(default="distilbert", description="Trained model to use for inference.")
    include_explanation: bool = Field(default=True, description="Compute LIME and SHAP word attributions.")
    explanation_method: Literal["both", "lime", "shap", "none"] = Field(default="both")


class AttributionItem(BaseModel):
    token: str
    weight: float


class PredictionResult(BaseModel):
    model_id: str
    display_name: str
    family: str
    predicted_label: int
    predicted_class: str
    probability_stress: float
    probability_no_stress: float
    confidence: float
    uncertainty_entropy: float
    uncertainty_band: str
    latency_ms: float
    preprocessing_applied: str
    cleaned_preview: str
    lime_attributions: list[AttributionItem] | None = None
    shap_attributions: list[AttributionItem] | None = None
    disclaimer: str
    privacy_notice: str
