"""ClassifierAgent — core classification logic with chain-of-thought reasoning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from crewai import Agent
from langchain_core.language_models.chat_models import BaseChatModel

from schemas.case_schema import CaseLabel

__all__ = ["build_classifier_agent", "build_taxonomy_prompt"]


def _load_prompts() -> dict[str, Any]:
    prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
    with prompts_path.open() as f:
        return yaml.safe_load(f)


def build_taxonomy_prompt() -> str:
    """Render taxonomy into a numbered list suitable for prompt injection."""
    lines = ["Available classification labels:"]
    for i, (label, desc) in enumerate(CaseLabel.taxonomy().items(), 1):
        if label != "UNKNOWN":
            lines.append(f"  {i}. {label} — {desc}")
    lines.append(
        "\n  UNKNOWN — use only when no label fits with confidence ≥ 0.50"
    )
    return "\n".join(lines)


def build_classifier_agent(llm: BaseChatModel) -> Agent:
    """Construct and return the ClassifierAgent CrewAI instance."""
    prompts = _load_prompts()
    cfg = prompts["classifier_agent"]
    taxonomy_str = build_taxonomy_prompt()

    # Inject taxonomy into goal and backstory templates
    goal = cfg["goal"].replace("{taxonomy}", taxonomy_str)
    backstory = cfg["backstory"].replace("{taxonomy}", taxonomy_str)

    return Agent(
        role=cfg["role"],
        goal=goal,
        backstory=backstory,
        tools=[],  # pure reasoning — no external calls
        llm=llm,
        verbose=True,
        allow_delegation=False,
        memory=True,
    )
