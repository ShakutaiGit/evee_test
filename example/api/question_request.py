"""
Request model for question answering.
"""

from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    """Request model for question answering."""
    context: str = Field(
        ..., 
        description="The context text to answer the question from",
        example="The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France. They were descended from Norse (Viking) conquerors and Frankish and Gallo-Roman populations."
    )
    question: str = Field(
        ..., 
        description="The question to answer based on the context",
        example="In what country is Normandy located?"
    )

    @field_validator('context')
    @classmethod
    def validate_context(cls, v: str) -> str:
        """Validate that context is not empty."""
        if not v or not v.strip():
            raise ValueError('Context cannot be empty')
        return v

    @field_validator('question')
    @classmethod
    def validate_question(cls, v: str) -> str:
        """Validate that question is not empty."""
        if not v or not v.strip():
            raise ValueError('Question cannot be empty')
        return v
