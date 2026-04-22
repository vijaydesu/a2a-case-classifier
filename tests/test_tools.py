"""Tests for SalesforceHeadless360Tool — REST calls, token refresh, retry on 503."""

from __future__ import annotations

import json
import time

import httpx
import pytest
import pytest_asyncio

from exceptions import SalesforceAPIError, TokenRefreshError
from tools.salesforce_tool import SalesforceHeadless360Tool, _TokenCache


@pytest.fixture
def sf_tool() -> SalesforceHeadless360Tool:
    return SalesforceHeadless360Tool(
        client_id="test-client-id",
        client_secret="test-client-secret",
        instance_url="https://test.salesforce.com",
        api_version="v59.0",
    )


@pytest.fixture(autouse=True)
def reset_token_cache(sf_tool: SalesforceHeadless360Tool) -> None:
    """Reset shared token cache before each test."""
    sf_tool._cache.access_token = None
    sf_tool._cache.expires_at = 0.0


# ── Token refresh ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_token_refresh_success(sf_tool, respx_mock) -> None:
    """Successful token refresh should populate the cache."""
    respx_mock.post("https://test.salesforce.com/services/oauth2/token").mock(
        return_value=httpx.Response(
            200,
            json={"access_token": "my-token-123", "expires_in": 7200},
        )
    )
    token = await sf_tool._refresh_token()
    assert token == "my-token-123"
    assert sf_tool._cache.access_token == "my-token-123"
    assert sf_tool._cache.expires_at > time.time()


@pytest.mark.asyncio
async def test_token_refresh_failure_raises(sf_tool, respx_mock) -> None:
    """A non-200 response on token refresh should raise TokenRefreshError."""
    respx_mock.post("https://test.salesforce.com/services/oauth2/token").mock(
        return_value=httpx.Response(401, text="invalid_client")
    )
    with pytest.raises(TokenRefreshError) as exc_info:
        await sf_tool._refresh_token()
    assert exc_info.value.status_code == 401


@pytest.mark.asyncio
async def test_cached_token_not_refreshed(sf_tool, respx_mock) -> None:
    """A valid cached token should not trigger a refresh call."""
    sf_tool._cache.access_token = "cached-token"
    sf_tool._cache.expires_at = time.time() + 3600
    token = await sf_tool._get_token()
    assert token == "cached-token"
    # No HTTP calls should have been made
    assert len(respx_mock.calls) == 0


# ── get_case ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_case_maps_fields(sf_tool, respx_mock) -> None:
    """get_case should map Salesforce REST response to CaseSchema."""
    sf_tool._cache.access_token = "token"
    sf_tool._cache.expires_at = time.time() + 3600

    case_id = "5001000000TESTAA"
    respx_mock.get(
        f"https://test.salesforce.com/services/data/v59.0/sobjects/Case/{case_id}"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "Id": case_id,
                "Subject": "Missing item in my order",
                "Description": "I ordered a burger but it was not in the bag.",
                "Origin": "Web",
                "Priority": "High",
                "ContactId": "003000000CONTACT",
                "CreatedDate": "2024-01-15T10:30:00.000Z",
            },
        )
    )

    case = await sf_tool.get_case(case_id)
    assert case.id == case_id
    assert case.subject == "Missing item in my order"
    assert case.priority == "High"
    assert case.contact_id == "003000000CONTACT"


@pytest.mark.asyncio
async def test_get_case_raises_on_404(sf_tool, respx_mock) -> None:
    """A 404 response should raise SalesforceAPIError."""
    sf_tool._cache.access_token = "token"
    sf_tool._cache.expires_at = time.time() + 3600

    respx_mock.get(
        "https://test.salesforce.com/services/data/v59.0/sobjects/Case/NOTEXIST"
    ).mock(return_value=httpx.Response(404, text="NOT_FOUND"))

    with pytest.raises(SalesforceAPIError) as exc_info:
        await sf_tool.get_case("NOTEXIST")
    assert exc_info.value.status_code == 404


# ── update_case_label ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_update_case_label_sends_patch(sf_tool, respx_mock) -> None:
    """update_case_label should PATCH the case with all classification fields."""
    from schemas.case_schema import CaseLabel

    sf_tool._cache.access_token = "token"
    sf_tool._cache.expires_at = time.time() + 3600

    case_id = "500TEST01"
    patch_route = respx_mock.patch(
        f"https://test.salesforce.com/services/data/v59.0/sobjects/Case/{case_id}"
    ).mock(return_value=httpx.Response(204))

    ok = await sf_tool.update_case_label(
        case_id=case_id,
        label=CaseLabel.ORDER,
        confidence=0.92,
        justification="Customer reports a missing item.",
        model_used="claude-sonnet-4-6",
    )

    assert ok is True
    assert patch_route.called
    sent_body = json.loads(patch_route.calls[0].request.content)
    assert sent_body["Classification_Label__c"] == "ORDER"
    assert sent_body["Classification_Confidence__c"] == pytest.approx(0.92)


# ── Retry on 503 ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_retry_on_503(sf_tool, respx_mock) -> None:
    """_get should retry up to 3 times on 5xx errors before giving up."""
    sf_tool._cache.access_token = "token"
    sf_tool._cache.expires_at = time.time() + 3600

    # All attempts return 503
    respx_mock.get(
        "https://test.salesforce.com/services/data/v59.0/sobjects/Case/RETRY_TEST"
    ).mock(
        side_effect=[
            httpx.Response(503, text="Service Unavailable"),
            httpx.Response(503, text="Service Unavailable"),
            httpx.Response(503, text="Service Unavailable"),
        ]
    )

    with pytest.raises(SalesforceAPIError) as exc_info:
        await sf_tool._get("sobjects/Case/RETRY_TEST")
    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_retry_succeeds_on_third_attempt(sf_tool, respx_mock) -> None:
    """_get should succeed when a retry attempt returns 200."""
    sf_tool._cache.access_token = "token"
    sf_tool._cache.expires_at = time.time() + 3600

    respx_mock.get(
        "https://test.salesforce.com/services/data/v59.0/test-path"
    ).mock(
        side_effect=[
            httpx.Response(503, text="Temporarily unavailable"),
            httpx.Response(200, json={"result": "ok"}),
        ]
    )

    result = await sf_tool._get("test-path")
    assert result["result"] == "ok"
