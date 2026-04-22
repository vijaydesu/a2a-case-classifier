# A2A Case Classification System

Production-ready Agent-to-Agent (A2A) support case classifier powered by **LangChain**, **CrewAI**, and **Salesforce Headless 360**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                       Salesforce Headless 360                           │
│  (Case Object, Outbound Message / Platform Event, Unified Profile)      │
└────────────────────────────┬────────────────────────────────────────────┘
                             │  HMAC-SHA256 signed webhook
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         FastAPI (api/main.py)                           │
│  POST /webhook/case  ─►  BackgroundTask                                 │
│  POST /classify      ─►  synchronous                                    │
│  GET  /health  /labels  /metrics                                        │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    ClassificationCrew (CrewAI)                          │
│                                                                         │
│  ┌─────────────┐   ┌──────────────────┐   ┌──────────────────┐         │
│  │ IntakeAgent │──►│ ClassifierAgent  │──►│ ValidatorAgent   │         │
│  │             │   │ (chain-of-thought│   │ (confidence ≥    │         │
│  │ fetch case  │   │  + taxonomy)     │   │  threshold?)     │         │
│  │ enrich PII  │   │                  │   │                  │         │
│  └─────────────┘   └──────────────────┘   └────────┬─────────┘         │
│                                                    │ escalate=True?     │
│                                                    ▼                    │
│                                          ┌──────────────────┐           │
│                                          │ EscalationAgent  │           │
│                                          │ reclassify /     │           │
│                                          │ route_to_human / │           │
│                                          │ request_info     │           │
│                                          └──────────────────┘           │
└────────────────────────────┬────────────────────────────────────────────┘
                             │  LabelWriterTool
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              Salesforce Case Update (PATCH sobjects/Case)               │
│  Classification_Label__c · Classification_Confidence__c                 │
│  Classification_Justification__c · Classification_Timestamp__c          │
└─────────────────────────────────────────────────────────────────────────┘

Observability: Langfuse ◄──── LangChain Callbacks ────► Langsmith
Metrics:       Prometheus /metrics ────────────────────► Grafana
```

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/your-org/a2a-case-classifier
cd a2a-case-classifier

# 2. Configure environment
cp .env.example .env
# Edit .env — fill in ANTHROPIC_API_KEY and SF_* credentials at minimum

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the API server
uvicorn api.main:app --reload --port 8000

# 5. Test it
curl http://localhost:8000/health
curl http://localhost:8000/labels
```

---

## Switching LLM provider

Change `LLM_PROVIDER` in `.env` — zero code changes required:

```bash
# Anthropic Claude (default)
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-6

# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o

# Azure OpenAI
LLM_PROVIDER=azure_openai
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://myresource.openai.azure.com
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o-deploy
AZURE_OPENAI_API_VERSION=2024-02-01

# Google Gemini
LLM_PROVIDER=gemini
GOOGLE_API_KEY=AIza...
GEMINI_MODEL=gemini-1.5-pro

# AWS Bedrock
LLM_PROVIDER=bedrock
AWS_ACCESS_KEY_ID=AKIA...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=anthropic.claude-3-5-sonnet-20241022-v2:0

# Ollama (local)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
```

---

## Classification taxonomy

| Label          | Description                                                        |
|----------------|--------------------------------------------------------------------|
| `FOOD_QUALITY` | Complaints about taste, temperature, wrong item, missing ingredients |
| `FOOD_SAFETY`  | Illness, foreign objects, allergen violations, health hazards       |
| `REWARDS`      | Points balance, redemption failures, loyalty tier issues            |
| `ACCOUNT`      | Login, profile, password, preferences, account merges               |
| `ORDER`        | Wrong order, missing items, order not placed, order status          |
| `REFUNDS`      | Refund not received, partial refund, refund policy disputes         |
| `DELIVERY`     | Late delivery, missing delivery, wrong address, driver issues       |
| `PAYMENT`      | Charge errors, double charges, declined payments, promo codes       |
| `CARWASH`      | Car wash subscription, vehicle damage, machine malfunction, billing |
| `UNKNOWN`      | Unable to classify — routed to human review queue                   |

---

## Salesforce setup checklist

### 1. Custom fields on Case object

| Field API Name                    | Type     | Length |
|-----------------------------------|----------|--------|
| `Classification_Label__c`         | Text     | 50     |
| `Classification_Confidence__c`    | Number   | 5,4    |
| `Classification_Justification__c` | Text     | 255    |
| `Classification_Timestamp__c`     | DateTime | —      |
| `Classification_Model__c`         | Text     | 80     |
| `Loyalty_Tier__c` (on Contact)    | Text     | 50     |
| `Order_History_Count__c` (on Contact) | Number | 18,0 |
| `Lifetime_Value__c` (on Contact)  | Currency | 18,2   |

### 2. Connected App (OAuth 2.0 Client Credentials)

1. Setup → App Manager → New Connected App
2. Enable OAuth Settings
3. Scopes: `api`, `refresh_token`
4. Enable **Client Credentials Flow**
5. Copy **Consumer Key** → `SF_CLIENT_ID`
6. Copy **Consumer Secret** → `SF_CLIENT_SECRET`

### 3. Outbound Message / Platform Event webhook

**Option A — Outbound Message:**
- Setup → Workflow Rules → new rule on Case object
- Add Outbound Message action → endpoint: `https://your-api/webhook/case`
- Copy the generated secret → `SF_WEBHOOK_SECRET`

**Option B — Platform Event:**
- Create Platform Event `Case_Classified__e`
- Use Flow Builder to publish event on Case creation
- Subscribe from your API with the webhook endpoint

---

## Adding a new classification label

Only **3 files** need to change:

1. **`schemas/case_schema.py`** — add `NEW_LABEL = "NEW_LABEL"` to `CaseLabel` enum and its description to `_LABEL_DESCRIPTIONS`
2. **`config/prompts.yaml`** — no edit needed (taxonomy is injected dynamically from the enum)
3. **`tests/test_classifier.py`** — add a synthetic case to `_make_case()` and the parametrize list

---

## Observability

### Langfuse

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

Traces appear automatically in the Langfuse dashboard under your project.

### Langsmith

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=a2a-case-classifier
```

### Prometheus + Grafana

Metrics are exposed at `GET /metrics`.

Sample Grafana queries:

```promql
# Request rate by label
rate(classification_label_distribution_total[5m])

# P95 classification latency
histogram_quantile(0.95, rate(classification_duration_seconds_bucket[5m]))

# Escalation rate
sum(rate(classification_requests_total{escalated="True"}[5m]))
/ sum(rate(classification_requests_total[5m]))
```

---

## Running tests

```bash
# Full suite
pytest tests/ -v

# Single file
pytest tests/test_llm_factory.py -v
pytest tests/test_tools.py -v
pytest tests/test_classifier.py -v
```

---

## API reference

| Method | Path             | Description                                      |
|--------|------------------|--------------------------------------------------|
| POST   | `/webhook/case`  | Salesforce webhook — HMAC validated, async 202   |
| POST   | `/classify`      | Synchronous classify by case_id                  |
| GET    | `/health`        | Health check with provider and version           |
| GET    | `/labels`        | Full taxonomy with descriptions                  |
| GET    | `/metrics`       | Prometheus metrics endpoint                      |

### POST /classify example

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"case_id": "5001000000ABCDEF", "llm_provider": "anthropic"}'
```

```json
{
  "case_id": "5001000000ABCDEF",
  "final_label": "ORDER",
  "confidence": 0.94,
  "justification": "Customer reports a missing item in their delivery order.",
  "escalated": false,
  "processing_time_ms": 2134.5,
  "model_used": "claude-sonnet-4-6"
}
```
