# /add-label — Add a new classification label to the taxonomy

Guides you through the exact files to update when adding a new case category.

**Usage:** `/add-label <LABEL_NAME> "<description>"`

## Files to update (in order)

### 1. `schemas/case_schema.py`

Add the new member to `CaseLabel` enum:
```python
NEW_LABEL = "NEW_LABEL"
```

Add its description to `_LABEL_DESCRIPTIONS`:
```python
"NEW_LABEL": "Your description of what this label covers",
```

### 2. `config/prompts.yaml`

The `{taxonomy}` placeholder in agent prompts is populated dynamically from
`CaseLabel.taxonomy()` — no manual YAML edit needed for the prompts themselves.

However, update any static examples in the `backstory` fields if relevant.

### 3. `tests/test_classifier.py`

Add a synthetic case to the `_make_case()` fixture:
```python
CaseLabel.NEW_LABEL: (
    "Subject line for new label",
    "Description text that clearly maps to the new label.",
),
```

Add the label to the `@pytest.mark.parametrize` decorator.

### 4. Verify

```bash
python -c "from schemas.case_schema import CaseLabel; print(CaseLabel.taxonomy())"
pytest tests/test_classifier.py -v
```
