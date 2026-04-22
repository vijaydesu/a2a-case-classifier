"""IntakeAgent — normalises raw Salesforce payloads and strips PII."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import structlog
import yaml
from crewai import Agent
from langchain_core.language_models.chat_models import BaseChatModel

from tools.case_enrichment_tool import CaseEnrichmentTool
from tools.salesforce_tool import SalesforceHeadless360Tool

log = structlog.get_logger(__name__)

__all__ = ["build_intake_agent", "redact_pii"]

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)+\b"), "[CUSTOMER]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"), "[CARD]"),
]


def redact_pii(text: str) -> str:
    """Replace personally identifiable information with safe placeholders."""
    for pattern, replacement in _PII_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _load_prompts() -> dict[str, Any]:
    prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
    with prompts_path.open() as f:
        return yaml.safe_load(f)


def build_intake_agent(
    llm: BaseChatModel,
    sf_tool: SalesforceHeadless360Tool,
    enrichment_tool: CaseEnrichmentTool,
) -> Agent:
    """Construct and return the IntakeAgent CrewAI instance."""
    prompts = _load_prompts()
    cfg = prompts["intake_agent"]

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[sf_tool, enrichment_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
    )
