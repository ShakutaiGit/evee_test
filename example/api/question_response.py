"""
Response model for question answering.
"""

from typing import Dict
from pydantic import BaseModel, Field


class QuestionResponse(BaseModel):
    """Response model for question answering."""
    answer: str = Field(
        ..., 
        description="The generated answer based on the provided context",
        example="France"
    )
    token_usage: Dict[str, int] = Field(
        ..., 
        description="Token usage statistics for the API call",
        example={
            "prompt_tokens": 95,
            "completion_tokens": 8,
            "total_tokens": 103
        }
    )
