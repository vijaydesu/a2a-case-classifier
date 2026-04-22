# /classify — Classify a single Salesforce case

Classify a single support case by Salesforce Case ID.

**Usage:** `/classify <case_id> [provider]`

## What this does

1. Calls `POST /classify` on the local FastAPI server
2. Displays the final label, confidence, justification, and whether escalation occurred

## Steps

```bash
# Ensure API server is running
if ! curl -sf http://localhost:8000/health > /dev/null; then
  echo "Starting API server..."
  uvicorn api.main:app --port 8000 &
  sleep 2
fi

CASE_ID="${1:-500TESTCASE001}"
PROVIDER="${2:-}"

PAYLOAD="{\"case_id\": \"$CASE_ID\""
if [ -n "$PROVIDER" ]; then
  PAYLOAD="$PAYLOAD, \"llm_provider\": \"$PROVIDER\""
fi
PAYLOAD="$PAYLOAD}"

echo "Classifying case: $CASE_ID"
curl -s -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d "$PAYLOAD" | python -m json.tool
```

## Example

```
/classify 5001000000ABCDEF anthropic
```

Expected output shape:
```json
{
  "case_id": "5001000000ABCDEF",
  "final_label": "ORDER",
  "confidence": 0.94,
  "justification": "Customer reports a missing item in their order.",
  "escalated": false,
  "processing_time_ms": 2134.5,
  "model_used": "claude-sonnet-4-6"
}
```
