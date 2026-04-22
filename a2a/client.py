"""A2A client — call remote A2A agents via JSON-RPC 2.0.

Use this to delegate tasks to remote specialist agents that implement the A2A spec,
including Salesforce Agentforce agents and other third-party A2A-compliant services.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, AsyncGenerator

import httpx
import structlog

log = structlog.get_logger(__name__)

__all__ = ["A2AClient"]


class A2AClient:
    """Lightweight async A2A JSON-RPC 2.0 client.

    Supports:
      - tasks/send (synchronous round-trip)
      - tasks/sendSubscribe (SSE streaming)
      - Agent Card discovery

    Usage:
        async with A2AClient("https://remote-agent.example.com/a2a/agents/some-agent") as client:
            result = await client.send_task({"case_id": "500ABC"})
    """

    def __init__(
        self,
        agent_url: str,
        bearer_token: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._url = agent_url.rstrip("/")
        self._headers: dict[str, str] = {"Content-Type": "application/json"}
        if bearer_token:
            self._headers["Authorization"] = f"Bearer {bearer_token}"
        self._timeout = timeout
        self._http: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "A2AClient":
        self._http = httpx.AsyncClient(headers=self._headers, timeout=self._timeout)
        return self

    async def __aexit__(self, *_: Any) -> None:
        if self._http:
            await self._http.aclose()

    # ── Discovery ─────────────────────────────────────────────────────────────

    async def get_agent_card(self) -> dict[str, Any]:
        """Fetch the remote agent's capability card."""
        assert self._http
        resp = await self._http.get(f"{self._url}/agent.json")
        resp.raise_for_status()
        return resp.json()  # type: ignore[return-value]

    # ── tasks/send ────────────────────────────────────────────────────────────

    async def send_task(
        self,
        data: dict[str, Any],
        task_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a task synchronously and return the result artifact data."""
        assert self._http
        rpc_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "method": "tasks/send",
            "params": {
                "id": task_id or str(uuid.uuid4()),
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": data}],
                },
                **({"metadata": metadata} if metadata else {}),
            },
        }

        log.info("a2a_client.send_task", url=self._url, task_id=payload["params"]["id"])
        resp = await self._http.post(self._url, json=payload)
        resp.raise_for_status()
        body = resp.json()

        if "error" in body:
            raise RuntimeError(
                f"A2A error {body['error']['code']}: {body['error']['message']}"
            )

        artifacts = body.get("result", {}).get("artifacts", [])
        if artifacts:
            parts = artifacts[0].get("parts", [])
            for part in parts:
                if part.get("type") == "data":
                    return part["data"]  # type: ignore[return-value]
        return body.get("result", {})

    # ── tasks/sendSubscribe (SSE streaming) ───────────────────────────────────

    async def stream_task(
        self,
        data: dict[str, Any],
        task_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Stream task updates via SSE. Yields each event dict."""
        assert self._http
        rpc_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "method": "tasks/sendSubscribe",
            "params": {
                "id": task_id or str(uuid.uuid4()),
                "message": {
                    "role": "user",
                    "parts": [{"type": "data", "data": data}],
                },
            },
        }

        async with self._http.stream("POST", self._url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if raw:
                        try:
                            event = json.loads(raw)
                            yield event.get("params", event)
                        except json.JSONDecodeError:
                            log.warning("a2a_client.sse_parse_error", raw=raw)

    # ── tasks/get ─────────────────────────────────────────────────────────────

    async def get_task(self, task_id: str) -> dict[str, Any]:
        """Poll the status of a previously submitted task."""
        assert self._http
        rpc_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "method": "tasks/get",
            "params": {"id": task_id},
        }
        resp = await self._http.post(self._url, json=payload)
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            raise RuntimeError(body["error"]["message"])
        return body.get("result", {})
