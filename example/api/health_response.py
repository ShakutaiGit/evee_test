"""
Health check response model.
"""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(
        ..., 
        description="Overall health status of the API",
        example="healthy"
    )
    model_loaded: bool = Field(
        ..., 
        description="Whether the AI model is successfully loaded and ready",
        example=True
    )
    config_loaded: bool = Field(
        ..., 
        description="Whether the configuration is successfully loaded",
        example=True
    )
