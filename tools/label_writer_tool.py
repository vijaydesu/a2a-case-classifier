"""Label writer tool — persists the final classification back to Salesforce."""

from __future__ import annotations

import json

import structlog
from langchain_core.tools import BaseTool

from schemas.case_schema import CaseLabel
from tools.salesforce_tool import SalesforceHeadless360Tool

log = structlog.get_logger(__name__)

__all__ = ["LabelWriterTool"]


class LabelWriterTool(BaseTool):
    """Writes the classification label and metadata to the Salesforce Case object."""

    name: str = "label_writer"
    description: str = (
        "Writes classification_label, confidence, justification, timestamp, and "
        "model_used back to the Salesforce Case object custom fields. "
        "Input: JSON with case_id, label, confidence, justification, model_used."
    )

    sf_tool: SalesforceHeadless360Tool

    def _run(self, tool_input: str) -> str:  # type: ignore[override]
        import asyncio

        return asyncio.get_event_loop().run_until_complete(self._arun(tool_input))

    async def _arun(self, tool_input: str) -> str:  # type: ignore[override]
        data = json.loads(tool_input)
        ok = await self.sf_tool.update_case_label(
            case_id=data["case_id"],
            label=CaseLabel(data["label"]),
            confidence=float(data["confidence"]),
            justification=data["justification"],
            model_used=data.get("model_used", "unknown"),
        )
        log.info(
            "label_writer.written",
            case_id=data["case_id"],
            label=data["label"],
            ok=ok,
        )
        return json.dumps({"success": ok})
