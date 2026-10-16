"""Pydantic v2 schemas for request validation and response serialization."""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class TicketCreate(BaseModel):
    """Schema for submitting a new support ticket."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(
        ...,
        min_length=3,
        max_length=200,
        description="Brief summary of the issue (3 to 200 characters).",
        examples=["PostgreSQL database query timeout during checkout"],
    )
    description: str = Field(
        ...,
        min_length=10,
        max_length=5000,
        description="Detailed description of the observed symptom (10 to 5000 characters).",
        examples=["Users report orders are hanging indefinitely when clicking submit payment."],
    )
    error_message: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional terminal log, error message, or stack trace (max 2000 characters).",
        examples=["psycopg2.OperationalError: lock wait timeout exceeded"],
    )

    @field_validator("title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 3:
            raise ValueError("Title must contain at least 3 non-whitespace characters.")
        return stripped

    @field_validator("description")
    @classmethod
    def validate_description(cls, v: str) -> str:
        stripped = v.strip()
        if len(stripped) < 10:
            raise ValueError("Description must contain at least 10 non-whitespace characters.")
        return stripped

    @field_validator("error_message")
    @classmethod
    def validate_error_message(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        stripped = v.strip()
        return stripped if stripped else None


class PredictionResponse(BaseModel):
    """Schema representing probabilistic classification output.

    EXPLICIT DISCLAIMER:
    This output is a statistical model guess, NOT a verified human fact.
    """

    model_config = ConfigDict(from_attributes=True)

    category: str = Field(..., description="Predicted category label.")
    confidence: float = Field(..., description="Calibrated confidence probability (0.0 to 1.0).")
    top3: List[Dict[str, Any]] = Field(
        ..., description="Top 3 predicted categories with associated probabilities."
    )
    model_version: str = Field(..., description="Semantic version of the model that generated this guess.")
    is_guess: bool = Field(
        default=True,
        description="Flag explicitly noting that this inference is a machine learning guess.",
    )


class SourceResponse(BaseModel):
    """Retrieved knowledge base source attached to a ticket."""

    model_config = ConfigDict(from_attributes=True)

    source_id: str
    rank: int
    score: float
    excerpt: Optional[str] = None
    document_title: Optional[str] = None


class SuggestionResponse(BaseModel):
    """Grounded recommendation subject to mandatory human review."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    ticket_id: int
    mode: str
    status: str
    content: Dict[str, Any]
    edited_response: Optional[str] = None
    reviewer_note: Optional[str] = None
    provider_model: Optional[str] = None
    latency_ms: Optional[int] = None
    created_at: datetime
    reviewed_at: Optional[datetime] = None


class SuggestionReviewRequest(BaseModel):
    """Request payload for approving, editing, or rejecting an AI suggestion."""

    model_config = ConfigDict(str_strip_whitespace=True)

    action: str = Field(..., description="'approve', 'edit', or 'reject'")
    edited_response: Optional[str] = Field(
        default=None,
        description="Required when action is 'edit'; minimum 10 characters.",
    )
    reviewer_note: Optional[str] = Field(
        default=None,
        description="Optional rationale or audit notes provided by the human reviewer.",
    )

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        clean = v.lower().strip()
        if clean not in ("approve", "edit", "reject"):
            raise ValueError("action must be one of: 'approve', 'edit', 'reject'.")
        return clean


class FeedbackCreate(BaseModel):
    """Schema for submitting human category verification or correction."""

    model_config = ConfigDict(str_strip_whitespace=True)

    corrected_category: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Ground-truth category verified or corrected by human operator.",
    )
    is_correct: Optional[bool] = Field(
        default=None,
        description="Explicit flag if prediction was correct. Inferred if omitted.",
    )
    note: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional human rationale or diagnostic note.",
    )
    trainable: bool = Field(
        default=True,
        description="Whether this sample is eligible for Phase 8 retraining.",
    )


class FeedbackResponse(BaseModel):
    """Schema representing persisted ground-truth feedback."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    ticket_id: int
    predicted_category: str
    corrected_category: str
    is_correct: bool
    note: Optional[str] = None
    trainable: bool
    created_at: datetime
    updated_at: Optional[datetime] = None



class TicketResponse(BaseModel):
    """Schema for returning ticket details with optional model prediction, retrieved KB sources, and verified feedback."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str
    error_message: Optional[str] = None
    status: str
    created_at: datetime
    prediction: Optional[PredictionResponse] = None
    sources: List[SourceResponse] = []
    suggestion: Optional[SuggestionResponse] = None
    feedback: Optional[FeedbackResponse] = None



class TicketListResponse(BaseModel):
    """Paginated list of support tickets."""

    items: List[TicketResponse]
    total: int
    limit: int
    offset: int


class DocumentResponse(BaseModel):
    """Schema representing an ingested knowledge base document."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    source_id: str
    title: str
    filename: str
    embedding_model: str
    n_chunks: int
    created_at: datetime


class SearchResultResponse(BaseModel):
    """Schema representing a semantic search match."""

    chunk_id: int
    document_title: str
    source_id: str
    excerpt: str
    score: float


class CategoryCount(BaseModel):
    """Real ticket count per category from the database."""

    category: str
    count: int


class StatsResponse(BaseModel):
    """Operational statistics for the overview dashboard."""

    total_tickets: int
    awaiting_review: int
    active_model_version: Optional[str] = None
    category_distribution: List[CategoryCount] = Field(default_factory=list)


class ModelDetailsResponse(BaseModel):
    """Active model metadata and test set evaluation metrics."""

    status: str
    version: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None


class ModelVersionResponse(BaseModel):
    """Schema representing recorded model version in governance history."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    version: str
    status: str
    trained_at: datetime
    n_train: int
    n_feedback: int
    n_test: int
    metrics: Dict[str, Any]
    decision_reason: str
    created_at: datetime


