# A2A Case Classification System — Claude Code Guide

## Project overview

Production-ready Agent-to-Agent support case classification system built with:
- **CrewAI** for multi-agent orchestration
- **LangChain** for LLM abstraction and tool integration
- **FastAPI** for the webhook/REST API
- **Salesforce Headless 360** for case retrieval and label write-back
- **Langfuse + Langsmith** for observability

## Directory map

```
a2a-case-classifier/
├── a2a/            # A2A protocol layer (Linux Foundation spec, JSON-RPC 2.0)
│   ├── agent_cards.py   # Capability advertisement cards for all 5 agents
│   ├── server.py        # JSON-RPC 2.0 FastAPI router (tasks/send, SSE, get, cancel)
│   └── client.py        # Async A2A client for calling remote agents
├── agents/         # CrewAI agent factory functions (load prompts from YAML)
├── crews/          # ClassificationCrew orchestrator
├── tools/          # LangChain BaseTool implementations
│   ├── salesforce_tool.py      # Direct OAuth 2.0 REST (always available)
│   ├── salesforce_mcp_tool.py  # Headless 360 MCP (preferred, SF_MCP_HTTP_URL)
│   ├── case_enrichment_tool.py
│   └── label_writer_tool.py
├── llm/            # LLMProviderFactory — plug-and-play for 6 LLM backends
├── schemas/        # Pydantic v2 models (CaseLabel, CaseSchema, results)
├── api/            # FastAPI app (A2A routes, webhook, /classify, /health, /labels)
├── config/         # settings.yaml + prompts.yaml (no hardcoded strings in Python)
├── observability/  # Langfuse callbacks + Langsmith bootstrap
├── tests/          # pytest suite (includes test_a2a.py)
└── exceptions.py   # Custom typed exceptions
```

## Key invariants

- **No hardcoded strings in Python** — all agent role/goal/backstory strings live in `config/prompts.yaml`
- **No hardcoded secrets** — every key/URL lives in `.env` (see `.env.example`)
- **No print()** — use `structlog` for all logging
- **All I/O is async** — Salesforce calls use `httpx` + `async/await`
- **Pydantic v2** — all data models; use `model_dump()` not `.dict()`

## Running the API

```bash
cp .env.example .env   # fill in your values
pip install -r requirements.txt
uvicorn api.main:app --reload --port 8000
```

## Running tests

```bash
pytest tests/ -v
```

## Switching LLM provider

Set `LLM_PROVIDER` in `.env` (no code changes needed):
```bash
LLM_PROVIDER=azure_openai   # or openai | anthropic | gemini | bedrock | ollama
```

## Adding a new classification label

1. `schemas/case_schema.py` — add member to `CaseLabel` enum + entry in `_LABEL_DESCRIPTIONS`
2. `config/prompts.yaml` — update the `{taxonomy}` block rendered in classifier/validator prompts
3. `tests/test_classifier.py` — add a synthetic case for the new label

## Custom exceptions

Always raise from `exceptions.py`:
- `ConfigurationError(missing_vars, provider)` — missing env vars
- `SalesforceAPIError(message, status_code)` — REST failures
- `TokenRefreshError` — OAuth flow failures
- `ClassificationError` — pipeline failures
- `ValidationError` — validator agent failures
- `EscalationError` — escalation failures

## Observability

| Platform   | Enable                                          | Dashboard               |
|------------|-------------------------------------------------|-------------------------|
| Langfuse   | Set `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` | cloud.langfuse.com    |
| Langsmith  | Set `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` | smith.langchain.com |
| Prometheus | Auto-exposed at `/metrics`                      | Grafana                 |

## A2A protocol endpoints

| Path | Method | Description |
|------|--------|-------------|
| `/.well-known/agent.json` | GET | Root Agent Card (ClassificationCrew capability advertisement) |
| `/a2a/agents/{name}/agent.json` | GET | Per-agent Agent Card |
| `/a2a/agents/{name}` | POST | JSON-RPC 2.0 — `tasks/send`, `tasks/sendSubscribe` (SSE), `tasks/get`, `tasks/cancel` |

Supported agent names: `classification-crew`, `intake`, `classifier`, `validator`, `escalation`

### Call from another A2A agent (Python)
```python
from a2a.client import A2AClient

async with A2AClient("https://your-api/a2a/agents/classification-crew") as client:
    result = await client.send_task({"case_id": "500ABC..."})
```

## Salesforce Headless 360 connectivity

Two modes — set `SF_MCP_MODE` in `.env`:

| Mode | Tool class | When to use |
|------|-----------|-------------|
| `http` | `SalesforceMCPTool` | Salesforce Hosted MCP Server is provisioned |
| `subprocess` | `SalesforceMCPTool` | `@salesforce/mcp` available via `npx` locally |
| _(fallback)_ | `SalesforceHeadless360Tool` | No MCP configured — raw OAuth 2.0 REST |

## Salesforce custom fields required on Case object

| Field API Name                    | Type          | Length |
|-----------------------------------|---------------|--------|
| `Classification_Label__c`         | Text          | 50     |
| `Classification_Confidence__c`    | Number        | 5,4    |
| `Classification_Justification__c` | Text          | 255    |
| `Classification_Timestamp__c`     | DateTime      | —      |
| `Classification_Model__c`         | Text          | 80     |

## Code style

- Python 3.11+, full type annotations
- `ruff` for linting (`pyproject.toml` config)
- `mypy --strict` compatible
- `structlog` for JSON-structured logging
- Every module has a module-level docstring
- Every `__init__.py` defines `__all__`
