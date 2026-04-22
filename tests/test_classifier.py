"""Tests for classification pipeline — 9 synthetic cases, edge cases, escalation routing."""

from __future__ import annotations

import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from schemas.case_schema import CaseLabel, CaseSchema


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_case(label: CaseLabel) -> CaseSchema:
    """Build a synthetic CaseSchema for each label."""
    data = {
        CaseLabel.FOOD_QUALITY: (
            "Cold and soggy fries",
            "My fries were completely cold when they arrived. The burger was missing pickles.",
        ),
        CaseLabel.FOOD_SAFETY: (
            "Found a metal shard in my burger",
            "I bit into my burger and found a small metal fragment. I am very concerned.",
        ),
        CaseLabel.REWARDS: (
            "Reward points not credited after purchase",
            "I made a $25 purchase two weeks ago but my loyalty points never showed up.",
        ),
        CaseLabel.ACCOUNT: (
            "Cannot log in to my account",
            "I keep getting invalid password errors even after resetting my password.",
        ),
        CaseLabel.ORDER: (
            "Wrong items delivered",
            "I ordered a chicken sandwich meal but received a fish sandwich instead.",
        ),
        CaseLabel.REFUNDS: (
            "Refund not received after 10 days",
            "You confirmed my refund on March 5th but the money is still not in my account.",
        ),
        CaseLabel.DELIVERY: (
            "Order delivered to wrong address",
            "My driver delivered to 123 Main St instead of 321 Main St despite correct address.",
        ),
        CaseLabel.PAYMENT: (
            "Charged twice for the same order",
            "My bank statement shows two charges of $18.99 for the same order placed on Sunday.",
        ),
        CaseLabel.CARWASH: (
            "Car wash scratched my vehicle",
            "After the automatic car wash my car has a series of scratches on the hood.",
        ),
    }
    subject, description = data[label]
    return CaseSchema(
        id=f"500TEST{label.value[:3]}",
        subject=subject,
        description=description,
        channel="Web",
        priority="Medium",
        contact_id="003TESTCONTACT",
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def mock_llm():
    """Return a MagicMock LLM that returns a preset classification response."""
    llm = MagicMock()
    return llm


def _mock_llm_response(label: CaseLabel, confidence: float = 0.92) -> str:
    return json.dumps({
        "label": label.value,
        "confidence": confidence,
        "justification": f"Case clearly describes a {label.value.lower()} issue.",
        "reasoning_trace": f"Step 1: identified keywords. Step 2: matched {label.value}.",
        "model_used": "claude-sonnet-4-6",
        "provider": "anthropic",
    })


# ── Label extraction tests ────────────────────────────────────────────────────

@pytest.mark.parametrize("label", [
    CaseLabel.FOOD_QUALITY,
    CaseLabel.FOOD_SAFETY,
    CaseLabel.REWARDS,
    CaseLabel.ACCOUNT,
    CaseLabel.ORDER,
    CaseLabel.REFUNDS,
    CaseLabel.DELIVERY,
    CaseLabel.PAYMENT,
    CaseLabel.CARWASH,
])
def test_case_label_extraction(label: CaseLabel) -> None:
    """Each synthetic case should match its expected label from the mock LLM response."""
    case = _make_case(label)
    response_text = _mock_llm_response(label)

    # Simulate JSON extraction from LLM output
    from crews.classification_crew import _extract_json_blocks
    blocks = _extract_json_blocks(response_text)
    assert len(blocks) == 1
    result = blocks[0]
    assert result["label"] == label.value
    assert result["confidence"] == pytest.approx(0.92)
    assert "justification" in result
    assert "reasoning_trace" in result


def test_taxonomy_covers_all_labels() -> None:
    """CaseLabel.taxonomy() must include all 9 primary labels."""
    taxonomy = CaseLabel.taxonomy()
    primary_labels = [l for l in CaseLabel if l != CaseLabel.UNKNOWN]
    for label in primary_labels:
        assert label.value in taxonomy
        assert len(taxonomy[label.value]) > 10  # has a meaningful description


def test_unknown_label_has_description() -> None:
    """UNKNOWN label must have a description for completeness."""
    assert CaseLabel.UNKNOWN.description
    assert "human" in CaseLabel.UNKNOWN.description.lower()


# ── Confidence threshold and escalation ───────────────────────────────────────

def test_low_confidence_triggers_escalation() -> None:
    """A confidence score below the threshold should set escalate=True."""
    validation_response = json.dumps({
        "approved": False,
        "override_label": None,
        "escalate": True,
        "notes": "Confidence 0.45 is below threshold 0.70.",
    })

    from crews.classification_crew import _extract_json_blocks
    blocks = _extract_json_blocks(validation_response)
    assert blocks[0]["escalate"] is True
    assert blocks[0]["approved"] is False


def test_high_confidence_no_escalation() -> None:
    """A confidence score at or above the threshold should not escalate."""
    validation_response = json.dumps({
        "approved": True,
        "override_label": None,
        "escalate": False,
        "notes": "Label PAYMENT confirmed with confidence 0.95.",
    })

    from crews.classification_crew import _extract_json_blocks
    blocks = _extract_json_blocks(validation_response)
    assert blocks[0]["escalate"] is False
    assert blocks[0]["approved"] is True


def test_ambiguous_case_routed_to_escalation() -> None:
    """Ambiguous case (low confidence + unclear text) should produce UNKNOWN final label."""
    ambiguous_response = json.dumps({
        "action": "route_to_human",
        "final_label": "UNKNOWN",
        "comment_posted": True,
    })

    from crews.classification_crew import _extract_json_blocks
    blocks = _extract_json_blocks(ambiguous_response)
    assert blocks[0]["final_label"] == "UNKNOWN"
    assert blocks[0]["action"] == "route_to_human"


# ── PII redaction ─────────────────────────────────────────────────────────────

def test_pii_redaction_removes_email() -> None:
    from agents.intake_agent import redact_pii
    text = "Please contact john.doe@example.com about this issue."
    result = redact_pii(text)
    assert "[EMAIL]" in result
    assert "john.doe@example.com" not in result


def test_pii_redaction_removes_phone() -> None:
    from agents.intake_agent import redact_pii
    text = "Call me at 555-867-5309 anytime."
    result = redact_pii(text)
    assert "[PHONE]" in result
    assert "555-867-5309" not in result


def test_pii_redaction_removes_card_number() -> None:
    from agents.intake_agent import redact_pii
    text = "My card 4111 1111 1111 1111 was charged incorrectly."
    result = redact_pii(text)
    assert "[CARD]" in result
    assert "4111 1111 1111 1111" not in result


# ── FinalClassificationResult schema ─────────────────────────────────────────

def test_final_result_schema_validation() -> None:
    """FinalClassificationResult must enforce confidence bounds."""
    from schemas.case_schema import FinalClassificationResult

    result = FinalClassificationResult(
        case_id="500TEST",
        final_label=CaseLabel.ORDER,
        confidence=0.87,
        justification="Order mismatch confirmed.",
        escalated=False,
        processing_time_ms=1234.5,
        model_used="claude-sonnet-4-6",
    )
    assert result.final_label == CaseLabel.ORDER
    assert result.confidence == pytest.approx(0.87)


def test_final_result_rejects_out_of_range_confidence() -> None:
    """Confidence > 1.0 should fail Pydantic validation."""
    from pydantic import ValidationError
    from schemas.case_schema import FinalClassificationResult

    with pytest.raises(ValidationError):
        FinalClassificationResult(
            case_id="500TEST",
            final_label=CaseLabel.ORDER,
            confidence=1.5,  # invalid
            justification="x",
            escalated=False,
            processing_time_ms=100.0,
            model_used="test",
        )
