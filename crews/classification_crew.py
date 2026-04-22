"""ClassificationCrew — orchestrates all agents via CrewAI sequential process."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import structlog
import yaml
from crewai import Crew, Process, Task
from langchain_core.language_models.chat_models import BaseChatModel

from agents.classifier_agent import build_classifier_agent
from agents.escalation_agent import build_escalation_agent
from agents.intake_agent import build_intake_agent, redact_pii
from agents.validator_agent import build_validator_agent
from exceptions import ClassificationError
from llm.provider_factory import LLMProviderFactory
from schemas.case_schema import CaseLabel, FinalClassificationResult
from schemas.config_schema import get_settings
from tools.case_enrichment_tool import CaseEnrichmentTool
from tools.label_writer_tool import LabelWriterTool
from tools.salesforce_tool import SalesforceHeadless360Tool

log = structlog.get_logger(__name__)

__all__ = ["ClassificationCrew"]


def _load_prompts() -> dict[str, Any]:
    prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
    with prompts_path.open() as f:
        return yaml.safe_load(f)


class ClassificationCrew:
    """End-to-end classification pipeline: intake → classify → validate → (escalate)."""

    def __init__(self, llm_provider: str | None = None) -> None:
        self.settings = get_settings()
        self.llm: BaseChatModel = LLMProviderFactory.create(llm_provider)
        self._prompts = _load_prompts()

        # Build Salesforce tool (singleton shared across agents)
        self._sf_tool = SalesforceHeadless360Tool(
            client_id=self.settings.sf_client_id or "",
            client_secret=self.settings.sf_client_secret or "",
            instance_url=self.settings.sf_instance_url or "",
            api_version=self.settings.sf_api_version,
        )
        self._enrichment_tool = CaseEnrichmentTool(sf_tool=self._sf_tool)
        self._label_writer = LabelWriterTool(sf_tool=self._sf_tool)

        # Build agents
        self._intake_agent = build_intake_agent(
            self.llm, self._sf_tool, self._enrichment_tool
        )
        self._classifier_agent = build_classifier_agent(self.llm)
        self._validator_agent = build_validator_agent(self.llm)
        self._escalation_agent = build_escalation_agent(self.llm, self._sf_tool)

        log.info("classification_crew.initialized", provider=llm_provider)

    # ── Public API ───────────────────────────────────────────────────────────

    def run(self, case_id: str) -> FinalClassificationResult:
        """Execute the full classification pipeline for a single case.

        Steps:
          1. IntakeAgent — fetch & normalise case, strip PII
          2. ClassifierAgent — classify with chain-of-thought
          3. ValidatorAgent — validate and confidence-check
          4. EscalationAgent (conditional) — handle ambiguous cases
          5. LabelWriterTool — persist result to Salesforce
        """
        start_ms = time.monotonic() * 1000
        log.info("classification_crew.run_start", case_id=case_id)

        task_prompts = self._prompts["tasks"]

        # ── Task 1: Intake ───────────────────────────────────────────────────
        intake_task = Task(
            description=task_prompts["intake"]["description"].replace("{case_id}", case_id),
            expected_output=task_prompts["intake"]["expected_output"],
            agent=self._intake_agent,
        )

        # ── Task 2: Classification ───────────────────────────────────────────
        classifier_task = Task(
            description=task_prompts["classify"]["description"],
            expected_output=task_prompts["classify"]["expected_output"],
            agent=self._classifier_agent,
            context=[intake_task],
        )

        # ── Task 3: Validation ───────────────────────────────────────────────
        validator_task = Task(
            description=task_prompts["validate"]["description"].replace(
                "{confidence_threshold}", str(self.settings.confidence_threshold)
            ),
            expected_output=task_prompts["validate"]["expected_output"],
            agent=self._validator_agent,
            context=[intake_task, classifier_task],
        )

        # Run main sequential crew
        main_crew = Crew(
            agents=[self._intake_agent, self._classifier_agent, self._validator_agent],
            tasks=[intake_task, classifier_task, validator_task],
            process=Process.sequential,
            memory=True,
            verbose=True,
        )

        main_result = main_crew.kickoff()

        # ── Parse main result ────────────────────────────────────────────────
        classification, validation = self._parse_main_result(main_result)
        escalated = False
        final_label = classification.get("label", "UNKNOWN")
        final_confidence = classification.get("confidence", 0.0)
        final_justification = classification.get("justification", "")
        model_used = classification.get("model_used", "unknown")

        # ── Task 4: Escalation (conditional) ─────────────────────────────────
        if validation.get("escalate", False):
            escalated = True
            escalation_result = self._run_escalation(
                case_id=case_id,
                intake_summary=str(main_result),
                validation_notes=validation.get("notes", ""),
            )
            if escalation_result.get("final_label"):
                final_label = escalation_result["final_label"]
            else:
                final_label = "UNKNOWN"
            log.info(
                "classification_crew.escalated",
                case_id=case_id,
                action=escalation_result.get("action"),
            )

        # Override label if validator disagreed
        if not escalated and validation.get("override_label"):
            final_label = validation["override_label"]

        # ── Write back to Salesforce ─────────────────────────────────────────
        try:
            import asyncio

            asyncio.get_event_loop().run_until_complete(
                self._sf_tool.update_case_label(
                    case_id=case_id,
                    label=CaseLabel(final_label),
                    confidence=final_confidence,
                    justification=final_justification,
                    model_used=model_used,
                )
            )
        except Exception as exc:
            log.error("classification_crew.label_write_failed", case_id=case_id, error=str(exc))

        elapsed_ms = time.monotonic() * 1000 - start_ms
        result = FinalClassificationResult(
            case_id=case_id,
            final_label=CaseLabel(final_label),
            confidence=final_confidence,
            justification=final_justification,
            escalated=escalated,
            processing_time_ms=round(elapsed_ms, 2),
            model_used=model_used,
        )
        log.info(
            "classification_crew.run_complete",
            case_id=case_id,
            label=result.final_label.value,
            confidence=result.confidence,
            elapsed_ms=result.processing_time_ms,
        )
        return result

    # ── Private helpers ──────────────────────────────────────────────────────

    def _run_escalation(
        self,
        case_id: str,
        intake_summary: str,
        validation_notes: str,
    ) -> dict[str, Any]:
        task_prompts = self._prompts["tasks"]
        escalation_task = Task(
            description=task_prompts["escalate"]["description"]
            .replace("{case_id}", case_id)
            .replace("{validation_notes}", validation_notes),
            expected_output=task_prompts["escalate"]["expected_output"],
            agent=self._escalation_agent,
        )
        escalation_crew = Crew(
            agents=[self._escalation_agent],
            tasks=[escalation_task],
            process=Process.sequential,
            verbose=True,
        )
        result = escalation_crew.kickoff()
        return self._extract_json(str(result))

    @staticmethod
    def _parse_main_result(raw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Best-effort JSON extraction from CrewAI output string."""
        text = str(raw)
        # Try to find JSON blocks inside the output
        classification: dict[str, Any] = {}
        validation: dict[str, Any] = {}
        for block in _extract_json_blocks(text):
            if "label" in block and "confidence" in block:
                classification = block
            if "approved" in block:
                validation = block
        return classification, validation

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        for block in _extract_json_blocks(text):
            return block
        return {}


def _extract_json_blocks(text: str) -> list[dict[str, Any]]:
    """Extract all valid JSON objects from a free-text LLM output."""
    import re

    results: list[dict[str, Any]] = []
    for match in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            results.append(json.loads(match.group()))
        except json.JSONDecodeError:
            pass
    return results
