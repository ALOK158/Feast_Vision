"""Pydantic response models for the inference API."""

from pydantic import BaseModel, Field


class Prediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    filename: str | None
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
