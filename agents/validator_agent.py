"""ValidatorAgent — independently re-evaluates classification and flags escalations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from crewai import Agent
from langchain_core.language_models.chat_models import BaseChatModel

__all__ = ["build_validator_agent"]


def _load_prompts() -> dict[str, Any]:
    prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
    with prompts_path.open() as f:
        return yaml.safe_load(f)


def build_validator_agent(llm: BaseChatModel) -> Agent:
    """Construct and return the ValidatorAgent CrewAI instance."""
    prompts = _load_prompts()
    cfg = prompts["validator_agent"]

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        tools=[],  # pure reasoning
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
    )
