"""Plain-language network errors (proxy block pages must never reach the user as raw HTML)."""

import httpx

from trustdesk import connectivity
from trustdesk.connectivity import check_service, friendly_error

ZSCALER_PAGE = (
    '<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 4.01 Transitional//EN"><html><head>'
    "<title>Internet Security by Zscaler</title></head><body>blocked</body></html>"
)


class FakeStatusError(Exception):
    """Shaped like anthropic.PermissionDeniedError: message + response.request.url."""

    def __init__(self, message, url):
        super().__init__(message)
        self.response = httpx.Response(403, request=httpx.Request("POST", url))


def test_zscaler_block_page_becomes_readable_message():
    msg = friendly_error(FakeStatusError(ZSCALER_PAGE, "https://api.anthropic.com/v1/messages"))
    assert "Zscaler" in msg and "api.anthropic.com" in msg
    assert "<html" not in msg.lower()


def test_certificate_error_message():
    exc = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed",
                             request=httpx.Request("GET", "https://api.pinecone.io/indexes"))
    msg = friendly_error(exc)
    assert "truststore" in msg and "api.pinecone.io" in msg


def test_unknown_error_is_short_and_has_no_html():
    msg = friendly_error(RuntimeError("<b>boom</b>\nsecond line"))
    assert msg == "RuntimeError: boom"


def test_check_service_detects_block(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(403, text=ZSCALER_PAGE, headers={"server": "Zscaler/6.2"}))
    s = check_service("Anthropic (LLM)", connectivity.SERVICE_ENDPOINTS["Anthropic (LLM)"])
    assert s.state == "blocked" and not s.ok


def test_check_service_ok_on_401(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(401, json={"error": "no key"}))
    assert check_service("Anthropic (LLM)", "https://api.anthropic.com").ok


def test_check_service_unreachable(monkeypatch):
    def boom(url, timeout):
        raise httpx.ConnectError("Connection refused", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", boom)
    assert check_service("Tavily (web search)", "https://api.tavily.com").state == "unreachable"
