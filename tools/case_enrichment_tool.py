"""Case enrichment tool — pulls extra context (order history, customer profile) for classification."""

from __future__ import annotations

import json

import structlog
from langchain_core.tools import BaseTool

from tools.salesforce_tool import SalesforceHeadless360Tool

log = structlog.get_logger(__name__)

__all__ = ["CaseEnrichmentTool"]


class CaseEnrichmentTool(BaseTool):
    """Enriches a CaseSchema with Salesforce Headless 360 customer context."""

    name: str = "case_enrichment"
    description: str = (
        "Fetches loyalty tier, order history count, and lifetime value for a "
        "given contact_id to enrich case classification context. "
        "Input: JSON with 'contact_id' field."
    )

    sf_tool: SalesforceHeadless360Tool

    def _run(self, tool_input: str) -> str:  # type: ignore[override]
        import asyncio

        return asyncio.get_event_loop().run_until_complete(self._arun(tool_input))

    async def _arun(self, tool_input: str) -> str:  # type: ignore[override]
        data = json.loads(tool_input)
        contact_id: str = data["contact_id"]

        profile = await self.sf_tool.get_customer_profile(contact_id)
        log.info(
            "case_enrichment.profile_fetched",
            contact_id=contact_id,
            has_loyalty=bool(profile.get("loyalty_tier")),
        )
        return json.dumps(profile)
