"""Pydantic v2 models for cases, classification results, and agent outputs."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field

__all__ = [
    "CaseLabel",
    "CaseSchema",
    "ClassificationResult",
    "ValidationResult",
    "EscalationDecision",
    "FinalClassificationResult",
]

_LABEL_DESCRIPTIONS: dict[str, str] = {
    "FOOD_QUALITY": (
        "Complaints about taste, temperature, wrong item, or missing ingredients"
    ),
    "FOOD_SAFETY": (
        "Illness, foreign objects, allergen violations, or health hazards"
    ),
    "REWARDS": (
        "Points balance, redemption failures, or loyalty tier issues"
    ),
    "ACCOUNT": (
        "Login, profile, password, preferences, or account merge issues"
    ),
    "ORDER": (
        "Wrong order, missing items, order not placed, or order status inquiries"
    ),
    "REFUNDS": (
        "Refund not received, partial refund, or refund policy disputes"
    ),
    "DELIVERY": (
        "Late delivery, missing delivery, wrong address, or driver issues"
    ),
    "PAYMENT": (
        "Charge errors, double charges, declined payments, or promo code problems"
    ),
    "CARWASH": (
        "Car wash subscription, vehicle damage, machine malfunction, or billing"
    ),
    "UNKNOWN": (
        "Unable to classify — routed to human review queue"
    ),
}


class CaseLabel(str, Enum):
    """Predefined classification taxonomy for support cases."""

    FOOD_QUALITY = "FOOD_QUALITY"
    FOOD_SAFETY = "FOOD_SAFETY"
    REWARDS = "REWARDS"
    ACCOUNT = "ACCOUNT"
    ORDER = "ORDER"
    REFUNDS = "REFUNDS"
    DELIVERY = "DELIVERY"
    PAYMENT = "PAYMENT"
    CARWASH = "CARWASH"
    UNKNOWN = "UNKNOWN"

    @property
    def description(self) -> str:
        """Human-readable description of the label."""
        return _LABEL_DESCRIPTIONS[self.value]

    @classmethod
    def taxonomy(cls) -> dict[str, str]:
        """Return full label → description mapping for prompt injection."""
        return {label.value: label.description for label in cls}


class CaseSchema(BaseModel):
    """Normalised Salesforce support case."""

    id: str = Field(..., description="Salesforce Case ID (18-char)")
    subject: str = Field(..., description="Case subject line")
    description: str = Field(..., description="Full case description text")
    channel: str = Field(default="Web", description="Origin channel (Web, Phone, Email, Chat)")
    priority: str = Field(default="Medium", description="Case priority (Low / Medium / High / Critical)")
    contact_id: str = Field(..., description="Salesforce Contact ID linked to this case")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    customer_profile: dict | None = Field(
        default=None,
        description="Enriched Headless 360 customer context (loyalty tier, LTV, etc.)",
    )


class ClassificationResult(BaseModel):
    """Output produced by the ClassifierAgent."""

    label: CaseLabel
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    justification: str = Field(..., description="One-sentence reason for the label choice")
    reasoning_trace: str = Field(..., description="Internal chain-of-thought reasoning")
    model_used: str
    provider: str


class ValidationResult(BaseModel):
    """Output produced by the ValidatorAgent."""

    approved: bool
    override_label: CaseLabel | None = None
    escalate: bool = False
    notes: str = ""


class EscalationDecision(BaseModel):
    """Output produced by the EscalationAgent."""

    action: str = Field(
        ...,
        description=(
            "One of: reclassify | route_to_human | request_info"
        ),
    )
    final_label: CaseLabel | None = None
    comment_posted: bool = False


class FinalClassificationResult(BaseModel):
    """Aggregate result returned to the API caller."""

    case_id: str
    final_label: CaseLabel
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    justification: str
    escalated: bool = False
    processing_time_ms: float
    model_used: str
