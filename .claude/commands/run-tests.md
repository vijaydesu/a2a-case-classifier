# /run-tests — Run the full test suite

Run all pytest tests with verbose output and coverage summary.

## Steps

```bash
cd /Users/vijaydesu/salesforcea2a/a2a-case-classifier

echo "=== Running A2A Case Classifier tests ==="
python -m pytest tests/ -v --tb=short 2>&1

echo ""
echo "=== Ruff linting ==="
python -m ruff check . --select E,F,I 2>&1 || true
```

## Specific test files

- `tests/test_llm_factory.py` — LLM provider factory across all 6 providers
- `tests/test_tools.py` — Salesforce REST calls, token refresh, retry logic
- `tests/test_classifier.py` — 9 synthetic cases + PII redaction + escalation

## Run a single file

```bash
pytest tests/test_llm_factory.py -v
```
