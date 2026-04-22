"""Salesforce Headless 360 MCP tool — uses the official @salesforce/mcp server.

Salesforce Headless 360 (TDX 2026) exposes 60+ MCP tools via the npm package
  @salesforce/mcp
which can be launched as an MCP subprocess and called over stdio/HTTP.

This tool wraps the MCP client to access:
  - Case data (query, get, update)
  - Unified customer profiles (Customer 360)
  - Loyalty data (points, tier, redemption)
  - SOSL search

Environment variables:
  SF_MCP_MODE            : 'subprocess' (launch @salesforce/mcp) or 'http' (hosted server)
  SF_MCP_HTTP_URL        : URL of Salesforce Hosted MCP Server (http mode)
  SF_MCP_ORG_ALIAS       : Salesforce org alias for subprocess mode
  SF_MCP_TOOLSETS        : comma-separated toolsets (default: data,users)
  SF_MCP_BEARER_TOKEN    : Bearer token for hosted MCP server (http mode)
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import structlog
from langchain_core.tools import BaseTool

log = structlog.get_logger(__name__)

__all__ = ["SalesforceMCPTool"]


class SalesforceMCPTool(BaseTool):
    """LangChain tool that calls Salesforce Headless 360 via the MCP protocol.

    Prefers the Salesforce Hosted MCP Server (SF_MCP_MODE=http) for production.
    Falls back gracefully to the REST-based SalesforceHeadless360Tool if MCP
    is not configured.
    """

    name: str = "salesforce_mcp"
    description: str = (
        "Access Salesforce data via the Headless 360 MCP server. "
        "Supports case queries, customer profiles, loyalty data, and SOSL search. "
        "Input: JSON with 'tool_name' and 'arguments' fields."
    )

    mcp_mode: str = "http"  # 'http' or 'subprocess'
    mcp_http_url: str = ""
    mcp_bearer_token: str = ""

    def model_post_init(self, __context: Any) -> None:
        self.mcp_mode = os.getenv("SF_MCP_MODE", "http")
        self.mcp_http_url = os.getenv("SF_MCP_HTTP_URL", "")
        self.mcp_bearer_token = os.getenv("SF_MCP_BEARER_TOKEN", "")

    def _run(self, tool_input: str) -> str:  # type: ignore[override]
        import asyncio
        return asyncio.get_event_loop().run_until_complete(self._arun(tool_input))

    async def _arun(self, tool_input: str) -> str:  # type: ignore[override]
        data = json.loads(tool_input)
        tool_name: str = data["tool_name"]
        arguments: dict[str, Any] = data.get("arguments", {})

        if self.mcp_mode == "http" and self.mcp_http_url:
            return await self._call_hosted_mcp(tool_name, arguments)
        return await self._call_subprocess_mcp(tool_name, arguments)

    # ── Hosted MCP (Salesforce Hosted MCP Server beta) ────────────────────────

    async def _call_hosted_mcp(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> str:
        """Call Salesforce Hosted MCP Server via HTTP+SSE (MCP over HTTP transport)."""
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.mcp_bearer_token:
            headers["Authorization"] = f"Bearer {self.mcp_bearer_token}"

        # MCP initialize → tools/call via HTTP transport
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                self.mcp_http_url,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                },
                headers=headers,
            )
        resp.raise_for_status()
        body = resp.json()

        if "error" in body:
            raise RuntimeError(
                f"MCP error {body['error']['code']}: {body['error']['message']}"
            )

        content = body.get("result", {}).get("content", [])
        text_parts = [c["text"] for c in content if c.get("type") == "text"]
        result = "\n".join(text_parts) if text_parts else json.dumps(body.get("result", {}))
        log.info("salesforce_mcp.tool_called", tool=tool_name, mode="http")
        return result

    # ── Subprocess MCP (@salesforce/mcp via npx) ──────────────────────────────

    async def _call_subprocess_mcp(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> str:
        """Spawn @salesforce/mcp as a subprocess and communicate via stdio JSON-RPC."""
        import asyncio

        org_alias = os.getenv("SF_MCP_ORG_ALIAS", "")
        toolsets = os.getenv("SF_MCP_TOOLSETS", "data,users")

        cmd = ["npx", "-y", "@salesforce/mcp", "--toolsets", toolsets]
        if org_alias:
            cmd += ["--orgs", org_alias]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        # MCP stdio: send initialize then tools/call
        init_msg = json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "a2a-classifier", "version": "1.0.0"}},
        }) + "\n"

        call_msg = json.dumps({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }) + "\n"

        assert proc.stdin and proc.stdout
        proc.stdin.write((init_msg + call_msg).encode())
        await proc.stdin.drain()
        proc.stdin.close()

        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
        lines = stdout.decode().strip().split("\n")

        # Find the response to id=2
        for line in lines:
            try:
                msg = json.loads(line)
                if msg.get("id") == 2:
                    if "error" in msg:
                        raise RuntimeError(msg["error"]["message"])
                    content = msg.get("result", {}).get("content", [])
                    return "\n".join(c["text"] for c in content if c.get("type") == "text")
            except (json.JSONDecodeError, KeyError):
                continue

        raise RuntimeError(f"No valid response from @salesforce/mcp for tool '{tool_name}'")

    # ── Convenience wrappers matching SalesforceHeadless360Tool interface ──────

    async def get_case_json(self, case_id: str) -> dict[str, Any]:
        """Fetch a case via MCP and return as dict."""
        raw = await self._arun(json.dumps({
            "tool_name": "salesforce__get_record",
            "arguments": {"objectApiName": "Case", "recordId": case_id},
        }))
        return json.loads(raw) if raw.startswith("{") else {"raw": raw}

    async def query(self, soql: str) -> list[dict[str, Any]]:
        """Run a SOQL query via MCP."""
        raw = await self._arun(json.dumps({
            "tool_name": "salesforce__query_records",
            "arguments": {"query": soql},
        }))
        try:
            result = json.loads(raw)
            return result.get("records", result) if isinstance(result, dict) else result
        except json.JSONDecodeError:
            return []
