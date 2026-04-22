"""A2A JSON-RPC 2.0 server — exposes ClassificationCrew as A2A-compliant agents.

Implements the Agent2Agent protocol spec (Linux Foundation):
  https://github.com/a2aproject/A2A

Endpoints:
  POST /a2a/agents/{agent_name}          — JSON-RPC 2.0 task dispatch
  GET  /a2a/agents/{agent_name}/agent.json — Agent Card (capability advertisement)
  GET  /.well-known/agent.json           — Root agent card (ClassificationCrew)

Supported JSON-RPC methods (per A2A spec):
  tasks/send       — Send a task synchronously, returns final result
  tasks/sendSubscribe — Send a task and stream SSE events
  tasks/get        — Get task status by task_id
  tasks/cancel     — Cancel an in-progress task
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncGenerator

import structlog
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from a2a.agent_cards import get_card
from crews.classification_crew import ClassificationCrew

log = structlog.get_logger(__name__)

router = APIRouter(prefix="/a2a", tags=["A2A"])

# ── In-memory task store (replace with Redis for multi-process deployments) ──
_tasks: dict[str, dict[str, Any]] = {}


# ── Agent Card endpoints ──────────────────────────────────────────────────────

@router.get("/agents/{agent_name}/agent.json")
async def agent_card(agent_name: str, request: Request) -> JSONResponse:
    """Serve the Agent Card for a specific agent."""
    base_url = str(request.base_url).rstrip("/")
    try:
        card = get_card(agent_name, base_url)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_name}' not found")
    return JSONResponse(card)


# ── JSON-RPC 2.0 dispatcher ───────────────────────────────────────────────────

@router.post("/agents/{agent_name}")
async def a2a_dispatch(agent_name: str, request: Request) -> Any:
    """Main A2A JSON-RPC 2.0 endpoint — routes to the appropriate handler."""
    try:
        body = await request.json()
    except Exception:
        return _error_response(None, -32700, "Parse error")

    rpc_id = body.get("id")
    method = body.get("method", "")
    params = body.get("params", {})

    if body.get("jsonrpc") != "2.0":
        return _error_response(rpc_id, -32600, "Invalid Request: jsonrpc must be '2.0'")

    log.info("a2a.dispatch", agent=agent_name, method=method, rpc_id=rpc_id)

    match method:
        case "tasks/send":
            return await _handle_tasks_send(rpc_id, agent_name, params)
        case "tasks/sendSubscribe":
            return await _handle_tasks_send_subscribe(agent_name, params)
        case "tasks/get":
            return _handle_tasks_get(rpc_id, params)
        case "tasks/cancel":
            return _handle_tasks_cancel(rpc_id, params)
        case _:
            return _error_response(rpc_id, -32601, f"Method not found: {method}")


# ── tasks/send — synchronous ──────────────────────────────────────────────────

async def _handle_tasks_send(
    rpc_id: str | None,
    agent_name: str,
    params: dict[str, Any],
) -> JSONResponse:
    task_id = params.get("id") or str(uuid.uuid4())
    message = params.get("message", {})
    task_input = _extract_input(message)

    task_record: dict[str, Any] = {
        "id": task_id,
        "status": {"state": "working"},
        "artifacts": [],
        "created_at": time.time(),
    }
    _tasks[task_id] = task_record

    try:
        result = await _run_agent(agent_name, task_input)
        task_record["status"] = {"state": "completed"}
        task_record["artifacts"] = [
            {
                "parts": [{"type": "data", "data": result}],
                "index": 0,
            }
        ]
        return _ok_response(rpc_id, {"id": task_id, "status": task_record["status"], "artifacts": task_record["artifacts"]})
    except Exception as exc:
        log.error("a2a.task_failed", task_id=task_id, error=str(exc))
        task_record["status"] = {"state": "failed", "message": {"role": "agent", "parts": [{"type": "text", "text": str(exc)}]}}
        return _error_response(rpc_id, -32000, str(exc))


# ── tasks/sendSubscribe — SSE streaming ──────────────────────────────────────

async def _handle_tasks_send_subscribe(
    agent_name: str,
    params: dict[str, Any],
) -> StreamingResponse:
    task_id = params.get("id") or str(uuid.uuid4())
    message = params.get("message", {})
    task_input = _extract_input(message)

    async def event_stream() -> AsyncGenerator[str, None]:
        # Working status event
        yield _sse_event({
            "jsonrpc": "2.0",
            "method": "tasks/update",
            "params": {"id": task_id, "status": {"state": "working"}, "final": False},
        })

        try:
            result = await _run_agent(agent_name, task_input)
            yield _sse_event({
                "jsonrpc": "2.0",
                "method": "tasks/update",
                "params": {
                    "id": task_id,
                    "status": {"state": "completed"},
                    "artifact": {"parts": [{"type": "data", "data": result}], "index": 0},
                    "final": True,
                },
            })
        except Exception as exc:
            yield _sse_event({
                "jsonrpc": "2.0",
                "method": "tasks/update",
                "params": {
                    "id": task_id,
                    "status": {"state": "failed", "message": {"role": "agent", "parts": [{"type": "text", "text": str(exc)}]}},
                    "final": True,
                },
            })

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── tasks/get ─────────────────────────────────────────────────────────────────

def _handle_tasks_get(rpc_id: str | None, params: dict[str, Any]) -> JSONResponse:
    task_id = params.get("id")
    task = _tasks.get(task_id)  # type: ignore[arg-type]
    if not task:
        return _error_response(rpc_id, -32001, f"Task '{task_id}' not found")
    return _ok_response(rpc_id, task)


# ── tasks/cancel ──────────────────────────────────────────────────────────────

def _handle_tasks_cancel(rpc_id: str | None, params: dict[str, Any]) -> JSONResponse:
    task_id = params.get("id")
    task = _tasks.get(task_id)  # type: ignore[arg-type]
    if not task:
        return _error_response(rpc_id, -32001, f"Task '{task_id}' not found")
    task["status"] = {"state": "canceled"}
    return _ok_response(rpc_id, {"id": task_id, "status": task["status"]})


# ── Agent execution router ────────────────────────────────────────────────────

async def _run_agent(agent_name: str, task_input: dict[str, Any]) -> dict[str, Any]:
    """Route A2A task to the appropriate agent/crew and return result dict."""
    match agent_name:
        case "classification-crew":
            case_id: str = task_input["case_id"]
            provider: str | None = task_input.get("llm_provider")
            crew = ClassificationCrew(llm_provider=provider)
            result = await asyncio.get_event_loop().run_in_executor(None, crew.run, case_id)
            return result.model_dump()

        case "intake" | "classifier" | "validator" | "escalation":
            # Individual agent delegation — run via the full crew for now
            # (individual agent endpoints useful for remote orchestrators)
            case_id = task_input.get("case_id", "")
            if not case_id:
                raise ValueError("case_id is required")
            crew = ClassificationCrew()
            result = await asyncio.get_event_loop().run_in_executor(None, crew.run, case_id)
            return result.model_dump()

        case _:
            raise ValueError(f"Unknown agent: {agent_name}")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_input(message: dict[str, Any]) -> dict[str, Any]:
    """Extract structured input from an A2A message parts list."""
    for part in message.get("parts", []):
        if part.get("type") == "data":
            return part.get("data", {})
        if part.get("type") == "text":
            try:
                return json.loads(part["text"])
            except (json.JSONDecodeError, KeyError):
                return {"raw_text": part.get("text", "")}
    return {}


def _ok_response(rpc_id: str | None, result: Any) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": rpc_id, "result": result})


def _error_response(rpc_id: str | None, code: int, message: str) -> JSONResponse:
    return JSONResponse(
        {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": code, "message": message}},
        status_code=200,  # JSON-RPC errors always return HTTP 200
    )


def _sse_event(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"
