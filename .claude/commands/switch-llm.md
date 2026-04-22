# /switch-llm — Switch the active LLM provider

Switch the active LLM provider by updating the `.env` file.

**Usage:** `/switch-llm <provider>`

Supported providers: `anthropic` | `openai` | `azure_openai` | `gemini` | `bedrock` | `ollama`

## Steps

Read the current `.env` file and update `LLM_PROVIDER`.

```bash
PROVIDER="${1:-anthropic}"
VALID="anthropic openai azure_openai gemini bedrock ollama"

if ! echo "$VALID" | grep -qw "$PROVIDER"; then
  echo "ERROR: Unknown provider '$PROVIDER'. Valid: $VALID"
  exit 1
fi

ENV_FILE="/Users/vijaydesu/salesforcea2a/a2a-case-classifier/.env"
if [ -f "$ENV_FILE" ]; then
  sed -i.bak "s/^LLM_PROVIDER=.*/LLM_PROVIDER=$PROVIDER/" "$ENV_FILE"
  echo "Switched LLM_PROVIDER to: $PROVIDER"
  echo "Verify with: grep LLM_PROVIDER $ENV_FILE"
else
  echo "No .env file found. Copy .env.example first:"
  echo "  cp .env.example .env"
fi
```

## Required env vars per provider

| Provider       | Required env vars                                                              |
|----------------|--------------------------------------------------------------------------------|
| `anthropic`    | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`                                        |
| `openai`       | `OPENAI_API_KEY`, `OPENAI_MODEL`                                              |
| `azure_openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT_NAME`, `AZURE_OPENAI_API_VERSION` |
| `gemini`       | `GOOGLE_API_KEY`, `GEMINI_MODEL`                                              |
| `bedrock`      | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `BEDROCK_MODEL_ID` |
| `ollama`       | `OLLAMA_BASE_URL`, `OLLAMA_MODEL`                                             |
