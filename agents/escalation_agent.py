"""EscalationAgent — handles ambiguous or low-confidence cases."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from crewai import Agent
from langchain_core.language_models.chat_models import BaseChatModel

from tools.salesforce_tool import SalesforceHeadless360Tool

__all__ = ["build_escalation_agent"]


def _load_prompts() -> dict[str, Any]:
    prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
    with prompts_path.open() as f:
        return yaml.safe_load(f)


def build_escalation_agent(
    llm: BaseChatModel,
    sf_tool: SalesforceHeadless360Tool,
) -> Agent:
    """Construct and return the EscalationAgent CrewAI instance."""
    prompts = _load_prompts()
    cfg = prompts["escalation_agent"]

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[sf_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
    )
