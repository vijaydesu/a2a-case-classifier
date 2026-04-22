"""FastAPI application — webhook endpoint, direct classify API, health, and metrics."""

from __future__ import annotations

import hashlib
import hmac
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram
from pydantic import BaseModel

from a2a.agent_cards import get_card
from a2a.server import router as a2a_router
from crews.classification_crew import ClassificationCrew
from observability.callbacks import configure_langsmith
from schemas.case_schema import CaseLabel, FinalClassificationResult
from schemas.config_schema import get_settings

log = structlog.get_logger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────

classification_requests_total = Counter(
    "classification_requests_total",
    "Total number of classification requests",
    ["provider", "label", "escalated"],
)

classification_duration_seconds = Histogram(
    "classification_duration_seconds",
    "Classification pipeline duration in seconds",
    ["provider"],
)

classification_label_distribution = Counter(
    "classification_label_distribution",
    "Distribution of assigned classification labels",
    ["label", "provider"],
)

# ── App lifecycle ─────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup: configure observability. Shutdown: flush buffers."""
    configure_langsmith()
    settings = get_settings()
    log.info("app.startup", provider=settings.llm_provider, version=settings.app_version)
    yield
    log.info("app.shutdown")


app = FastAPI(
    title="A2A Case Classification API",
    description="Agent-to-Agent support case classifier powered by LangChain + CrewAI",
    version=get_settings().app_version,
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)

# Mount A2A JSON-RPC 2.0 router
app.include_router(a2a_router)

# ── Request schemas ───────────────────────────────────────────────────────────


class ClassifyRequest(BaseModel):
    case_id: str
    llm_provider: str | None = None


class WebhookPayload(BaseModel):
    case_id: str | None = None
    # Salesforce Outbound Message wraps case ID under various keys
    sObjectId: str | None = None  # noqa: N815
    Id: str | None = None  # noqa: N815


# ── Middleware: structlog correlation ID ─────────────────────────────────────


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
    structlog.contextvars.bind_contextvars(correlation_id=correlation_id)
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = correlation_id
    structlog.contextvars.unbind_contextvars("correlation_id")
    return response


# ── Helpers ───────────────────────────────────────────────────────────────────


def _verify_hmac(body: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(f"sha256={expected}", signature)


def _run_classification(case_id: str, provider: str | None) -> FinalClassificationResult:
    settings = get_settings()
    effective_provider = provider or settings.llm_provider
    crew = ClassificationCrew(llm_provider=effective_provider)
    start = time.monotonic()
    result = crew.run(case_id)
    elapsed = time.monotonic() - start

    classification_requests_total.labels(
        provider=effective_provider,
        label=result.final_label.value,
        escalated=str(result.escalated),
    ).inc()
    classification_duration_seconds.labels(provider=effective_provider).observe(elapsed)
    classification_label_distribution.labels(
        label=result.final_label.value,
        provider=effective_provider,
    ).inc()

    return result


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/.well-known/agent.json")
async def root_agent_card(request: Request) -> JSONResponse:
    """Serve the root A2A Agent Card for the ClassificationCrew (A2A spec discovery)."""
    base_url = str(request.base_url).rstrip("/")
    return JSONResponse(get_card("classification-crew", base_url))


@app.get("/health")
async def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "version": settings.app_version,
    }


@app.get("/labels")
async def labels() -> dict:
    """Return the full classification taxonomy with descriptions."""
    return {
        "labels": [
            {"key": label.value, "description": label.description}
            for label in CaseLabel
            if label != CaseLabel.UNKNOWN
        ],
        "fallback": {"key": CaseLabel.UNKNOWN.value, "description": CaseLabel.UNKNOWN.description},
    }


@app.post("/classify", response_model=FinalClassificationResult)
async def classify(req: ClassifyRequest) -> FinalClassificationResult:
    """Synchronously classify a case by ID."""
    log.info("api.classify.request", case_id=req.case_id, provider=req.llm_provider)
    try:
        result = _run_classification(req.case_id, req.llm_provider)
    except Exception as exc:
        log.error("api.classify.error", case_id=req.case_id, error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return result


@app.post("/webhook/case", status_code=status.HTTP_202_ACCEPTED)
async def webhook_case(
    request: Request,
    background_tasks: BackgroundTasks,
    x_signature_256: str | None = Header(default=None, alias="X-Signature-256"),
) -> JSONResponse:
    """Accept Salesforce Outbound Message / Platform Event payload.

    Validates HMAC-SHA256 signature and enqueues classification as a background task.
    """
    body = await request.body()
    settings = get_settings()

    if settings.sf_webhook_secret:
        if not x_signature_256 or not _verify_hmac(body, x_signature_256, settings.sf_webhook_secret):
            log.warning("api.webhook.invalid_signature")
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

    try:
        import json

        payload_data = json.loads(body)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    case_id = (
        payload_data.get("case_id")
        or payload_data.get("sObjectId")
        or payload_data.get("Id")
    )
    if not case_id:
        raise HTTPException(status_code=422, detail="Missing case_id in payload")

    background_tasks.add_task(_run_classification, case_id, None)
    log.info("api.webhook.enqueued", case_id=case_id)

    return JSONResponse(
        status_code=202,
        content={"status": "accepted", "case_id": case_id},
    )
