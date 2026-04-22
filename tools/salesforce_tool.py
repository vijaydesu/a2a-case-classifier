"""Salesforce Headless 360 connector — OAuth 2.0, REST API, exponential backoff."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, ClassVar

import httpx
import structlog
from langchain_core.tools import BaseTool
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from exceptions import SalesforceAPIError, TokenRefreshError
from schemas.case_schema import CaseLabel, CaseSchema

log = structlog.get_logger(__name__)

__all__ = ["SalesforceHeadless360Tool"]


def _is_5xx(exc: BaseException) -> bool:
    return isinstance(exc, SalesforceAPIError) and exc.status_code is not None and exc.status_code >= 500


class _TokenCache:
    access_token: str | None = None
    expires_at: float = 0.0

    def is_valid(self) -> bool:
        return self.access_token is not None and time.time() < self.expires_at - 30


class SalesforceHeadless360Tool(BaseTool):
    """LangChain tool wrapping the Salesforce REST API and Headless 360 endpoints."""

    name: str = "salesforce_headless_360"
    description: str = (
        "Reads and writes Salesforce Case objects and fetches Headless 360 "
        "unified customer profiles. Input: JSON with action and parameters."
    )

    # Injected via constructor — not pydantic fields that require env at class load
    client_id: str
    client_secret: str
    instance_url: str
    api_version: str = "v59.0"

    _cache: ClassVar[_TokenCache] = _TokenCache()

    # ── Public tool interface ────────────────────────────────────────────────

    def _run(self, tool_input: str) -> str:  # type: ignore[override]
        """Sync shim — always prefer arun in async contexts."""
        import asyncio

        return asyncio.get_event_loop().run_until_complete(self._arun(tool_input))

    async def _arun(self, tool_input: str) -> str:  # type: ignore[override]
        """Dispatch tool_input JSON to the appropriate method."""
        import json

        data = json.loads(tool_input)
        action = data.get("action")
        match action:
            case "get_case":
                case = await self.get_case(data["case_id"])
                return case.model_dump_json()
            case "update_case_label":
                ok = await self.update_case_label(
                    data["case_id"],
                    CaseLabel(data["label"]),
                    data["confidence"],
                    data["justification"],
                    data.get("model_used", "unknown"),
                )
                return str(ok)
            case "search_similar_cases":
                cases = await self.search_similar_cases(data["subject"], data.get("top_k", 5))
                return f"[{', '.join(c.model_dump_json() for c in cases)}]"
            case "get_customer_profile":
                profile = await self.get_customer_profile(data["contact_id"])
                return str(profile)
            case _:
                raise ValueError(f"Unknown action: {action}")

    # ── Auth ─────────────────────────────────────────────────────────────────

    async def _get_token(self) -> str:
        if self._cache.is_valid():
            return self._cache.access_token  # type: ignore[return-value]
        return await self._refresh_token()

    async def _refresh_token(self) -> str:
        url = f"{self.instance_url}/services/oauth2/token"
        payload = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(url, data=payload)
        if resp.status_code != 200:
            raise TokenRefreshError(
                f"Token refresh failed: {resp.text}", status_code=resp.status_code
            )
        body = resp.json()
        self._cache.access_token = body["access_token"]
        self._cache.expires_at = time.time() + int(body.get("expires_in", 7200))
        log.info("salesforce.token_refreshed")
        return self._cache.access_token  # type: ignore[return-value]

    # ── REST helpers ─────────────────────────────────────────────────────────

    @retry(
        retry=retry_if_exception(_is_5xx),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _get(self, path: str) -> dict[str, Any]:
        token = await self._get_token()
        url = f"{self.instance_url}/services/data/{self.api_version}/{path}"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url, headers={"Authorization": f"Bearer {token}"})
        if resp.status_code == 401:
            # Token may have been revoked externally — force refresh once
            await self._refresh_token()
            return await self._get(path)
        if not resp.is_success:
            raise SalesforceAPIError(resp.text, status_code=resp.status_code)
        return resp.json()  # type: ignore[return-value]

    @retry(
        retry=retry_if_exception(_is_5xx),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def _patch(self, path: str, body: dict[str, Any]) -> bool:
        token = await self._get_token()
        url = f"{self.instance_url}/services/data/{self.api_version}/{path}"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.patch(
                url,
                json=body,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
        if not resp.is_success:
            raise SalesforceAPIError(resp.text, status_code=resp.status_code)
        return True

    async def _query(self, soql: str) -> list[dict[str, Any]]:
        token = await self._get_token()
        url = f"{self.instance_url}/services/data/{self.api_version}/query"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                url,
                params={"q": soql},
                headers={"Authorization": f"Bearer {token}"},
            )
        if not resp.is_success:
            raise SalesforceAPIError(resp.text, status_code=resp.status_code)
        return resp.json().get("records", [])  # type: ignore[return-value]

    # ── Public methods ───────────────────────────────────────────────────────

    async def get_case(self, case_id: str) -> CaseSchema:
        """Fetch a Salesforce Case and map it to CaseSchema."""
        fields = "Id,Subject,Description,Origin,Priority,ContactId,CreatedDate"
        data = await self._get(f"sobjects/Case/{case_id}?fields={fields}")
        return CaseSchema(
            id=data["Id"],
            subject=data.get("Subject") or "",
            description=data.get("Description") or "",
            channel=data.get("Origin", "Web"),
            priority=data.get("Priority", "Medium"),
            contact_id=data.get("ContactId") or "",
            created_at=datetime.fromisoformat(
                data["CreatedDate"].replace("Z", "+00:00")
            ),
        )

    async def update_case_label(
        self,
        case_id: str,
        label: CaseLabel,
        confidence: float,
        justification: str,
        model_used: str = "unknown",
    ) -> bool:
        """Write classification results back to Salesforce custom fields."""
        body = {
            "Classification_Label__c": label.value,
            "Classification_Confidence__c": round(confidence, 4),
            "Classification_Justification__c": justification[:255],
            "Classification_Timestamp__c": datetime.now(timezone.utc).isoformat(),
            "Classification_Model__c": model_used[:80],
        }
        await self._patch(f"sobjects/Case/{case_id}", body)
        log.info("salesforce.case_label_written", case_id=case_id, label=label.value)
        return True

    async def search_similar_cases(
        self, subject: str, top_k: int = 5
    ) -> list[CaseSchema]:
        """SOSL search for similar closed cases to provide few-shot context."""
        safe_subject = subject.replace("'", "\\'")[:100]
        sosl = (
            f"FIND {{{safe_subject}}} IN ALL FIELDS "
            f"RETURNING Case(Id, Subject, Description, Origin, Priority, ContactId, CreatedDate "
            f"WHERE IsClosed = true) LIMIT {top_k}"
        )
        token = await self._get_token()
        url = f"{self.instance_url}/services/data/{self.api_version}/search"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(
                url,
                params={"q": sosl},
                headers={"Authorization": f"Bearer {token}"},
            )
        if not resp.is_success:
            log.warning("salesforce.sosl_failed", status=resp.status_code)
            return []

        records = resp.json().get("searchRecords", [])
        cases: list[CaseSchema] = []
        for r in records[:top_k]:
            try:
                cases.append(
                    CaseSchema(
                        id=r["Id"],
                        subject=r.get("Subject") or "",
                        description=r.get("Description") or "",
                        channel=r.get("Origin", "Web"),
                        priority=r.get("Priority", "Medium"),
                        contact_id=r.get("ContactId") or "",
                        created_at=datetime.fromisoformat(
                            r["CreatedDate"].replace("Z", "+00:00")
                        ),
                    )
                )
            except Exception:
                pass
        return cases

    async def get_customer_profile(self, contact_id: str) -> dict[str, Any]:
        """Fetch unified Headless 360 customer profile for enrichment context."""
        soql = (
            f"SELECT Id, Name, Loyalty_Tier__c, Order_History_Count__c, "
            f"Lifetime_Value__c FROM Contact WHERE Id = '{contact_id}' LIMIT 1"
        )
        records = await self._query(soql)
        if not records:
            return {}
        r = records[0]
        return {
            "loyalty_tier": r.get("Loyalty_Tier__c"),
            "order_history_count": r.get("Order_History_Count__c"),
            "lifetime_value": r.get("Lifetime_Value__c"),
        }

    async def post_case_comment(self, case_id: str, body: str) -> bool:
        """Post a comment on a Salesforce Case asking for more information."""
        token = await self._get_token()
        url = (
            f"{self.instance_url}/services/data/{self.api_version}/sobjects/CaseComment"
        )
        payload = {"ParentId": case_id, "CommentBody": body, "IsPublished": True}
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
        if not resp.is_success:
            raise SalesforceAPIError(resp.text, status_code=resp.status_code)
        return True
