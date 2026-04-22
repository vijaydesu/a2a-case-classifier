"""A2A Agent Card definitions — capability advertisement per the A2A spec (JSON-RPC 2.0).

Each card is served at /.well-known/agent.json and at /a2a/agents/{name}/agent.json
so that remote orchestrators can discover capabilities without prior configuration.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CLASSIFICATION_CREW_CARD",
    "INTAKE_AGENT_CARD",
    "CLASSIFIER_AGENT_CARD",
    "VALIDATOR_AGENT_CARD",
    "ESCALATION_AGENT_CARD",
    "get_card",
]

_BASE_URL_PLACEHOLDER = "{base_url}"  # substituted at serve time


def _card(
    name: str,
    description: str,
    skills: list[dict[str, Any]],
    path: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "name": name,
        "description": description,
        "url": f"{_BASE_URL_PLACEHOLDER}{path}",
        "capabilities": {
            "streaming": True,       # SSE streaming supported
            "push_notifications": False,
            "state_transition_history": False,
        },
        "authentication": {
            "schemes": ["Bearer"],
        },
        "default_input_modes": ["application/json"],
        "default_output_modes": ["application/json"],
        "skills": skills,
    }


CLASSIFICATION_CREW_CARD: dict[str, Any] = _card(
    name="a2a-case-classifier",
    description=(
        "End-to-end Salesforce support case classification system. "
        "Accepts a Salesforce Case ID and returns the final classification label, "
        "confidence score, justification, and escalation status."
    ),
    path="/a2a/agents/classification-crew",
    skills=[
        {
            "id": "classify_case",
            "name": "Classify Support Case",
            "description": (
                "Classify a Salesforce support case into one of 9 predefined categories: "
                "FOOD_QUALITY, FOOD_SAFETY, REWARDS, ACCOUNT, ORDER, REFUNDS, "
                "DELIVERY, PAYMENT, CARWASH. Returns label + confidence + justification."
            ),
            "tags": ["classification", "salesforce", "support"],
            "examples": [
                "Classify case 5001000000ABCDEF",
                '{"case_id": "5001000000ABCDEF"}',
            ],
            "input_schema": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "description": "Salesforce 18-char Case ID"},
                    "llm_provider": {
                        "type": "string",
                        "description": "Optional LLM provider override",
                        "enum": ["anthropic", "openai", "azure_openai", "gemini", "bedrock", "ollama"],
                    },
                },
                "required": ["case_id"],
            },
            "output_schema": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "final_label": {"type": "string"},
                    "confidence": {"type": "number"},
                    "justification": {"type": "string"},
                    "escalated": {"type": "boolean"},
                    "processing_time_ms": {"type": "number"},
                    "model_used": {"type": "string"},
                },
            },
        }
    ],
)

INTAKE_AGENT_CARD: dict[str, Any] = _card(
    name="a2a-intake-agent",
    description=(
        "Fetches and normalises a Salesforce Case, strips PII, and enriches "
        "with Headless 360 customer profile data."
    ),
    path="/a2a/agents/intake",
    skills=[
        {
            "id": "intake_case",
            "name": "Intake and Normalise Case",
            "description": "Fetch, PII-redact, and enrich a Salesforce support case.",
            "tags": ["intake", "salesforce", "pii"],
            "input_schema": {
                "type": "object",
                "properties": {"case_id": {"type": "string"}},
                "required": ["case_id"],
            },
        }
    ],
)

CLASSIFIER_AGENT_CARD: dict[str, Any] = _card(
    name="a2a-classifier-agent",
    description=(
        "Assigns one of 9 predefined labels to a normalised support case "
        "using chain-of-thought reasoning."
    ),
    path="/a2a/agents/classifier",
    skills=[
        {
            "id": "classify",
            "name": "Classify Case",
            "description": "Return label, confidence, justification, and reasoning trace.",
            "tags": ["classification", "llm"],
            "input_schema": {
                "type": "object",
                "properties": {
                    "case": {"type": "object", "description": "Normalised CaseSchema JSON"},
                },
                "required": ["case"],
            },
        }
    ],
)

VALIDATOR_AGENT_CARD: dict[str, Any] = _card(
    name="a2a-validator-agent",
    description="Independently validates a classification result and flags escalations.",
    path="/a2a/agents/validator",
    skills=[
        {
            "id": "validate",
            "name": "Validate Classification",
            "description": "Approve or flag a ClassificationResult for escalation.",
            "tags": ["validation", "quality-assurance"],
            "input_schema": {
                "type": "object",
                "properties": {
                    "case": {"type": "object"},
                    "classification": {"type": "object"},
                },
                "required": ["case", "classification"],
            },
        }
    ],
)

ESCALATION_AGENT_CARD: dict[str, Any] = _card(
    name="a2a-escalation-agent",
    description="Handles ambiguous cases: reclassifies, routes to human, or requests more info.",
    path="/a2a/agents/escalation",
    skills=[
        {
            "id": "escalate",
            "name": "Escalate Case",
            "description": "Determine escalation action and optionally post a Salesforce comment.",
            "tags": ["escalation", "salesforce"],
            "input_schema": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "validation_notes": {"type": "string"},
                },
                "required": ["case_id"],
            },
        }
    ],
)

_CARD_REGISTRY: dict[str, dict[str, Any]] = {
    "classification-crew": CLASSIFICATION_CREW_CARD,
    "intake": INTAKE_AGENT_CARD,
    "classifier": CLASSIFIER_AGENT_CARD,
    "validator": VALIDATOR_AGENT_CARD,
    "escalation": ESCALATION_AGENT_CARD,
}


def get_card(agent_name: str, base_url: str) -> dict[str, Any]:
    """Return the Agent Card for the given agent, with base_url substituted."""
    import copy
    import json

    card = copy.deepcopy(_CARD_REGISTRY[agent_name])
    # Replace placeholder in url field
    card["url"] = card["url"].replace(_BASE_URL_PLACEHOLDER, base_url)
    return card
