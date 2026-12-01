"""Network diagnostics: explain connection problems in plain language.

Corporate proxies (e.g. Zscaler) answer blocked requests with an HTML "block
page". Without this module the user would see that raw HTML as the error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Endpoint per service that answers quickly without an API key
# (401/200 = reachable; a proxy block page = blocked).
SERVICE_ENDPOINTS = {
    "Anthropic (LLM)": "https://api.anthropic.com/v1/models",
    "Pinecone (vector DB)": "https://api.pinecone.io/indexes",
    "Tavily (web search)": "https://api.tavily.com",
}

_PROXY_MARKERS = ("zscaler", "internet security by", "blocked by your organization", "access denied by policy")


def _host_of(exc: BaseException) -> str:
    for obj in (getattr(exc, "request", None), getattr(getattr(exc, "response", None), "request", None)):
        url = getattr(obj, "url", None)
        host = getattr(url, "host", None)
        if host:
            return str(host)
    return "an external service"


def _proxy_name(text: str) -> str | None:
    low = text.lower()
    if not any(m in low for m in _PROXY_MARKERS):
        return None
    return "Zscaler" if "zscaler" in low else "your company's web proxy"


def friendly_error(exc: BaseException) -> str:
    """Turn any exception from Anthropic / Pinecone / Tavily into a short, actionable message."""
    text = str(exc)
    low = text.lower()
    host = _host_of(exc)

    proxy = _proxy_name(text)
    if proxy:
        return (
            f"Your company network ({proxy}) is blocking TrustDesk from reaching **{host}**. "
            f"This is a network policy, not a bug in TrustDesk. Ask IT to allow `{host}`, "
            "or run TrustDesk on a network without this restriction."
        )
    if "certificate_verify_failed" in low or "certificate verify failed" in low:
        return (
            f"The secure connection to **{host}** was rejected because its certificate is not trusted. "
            "Make sure `truststore` is installed (`pip install -r requirements.txt`) so Python uses the "
            "Windows certificate store."
        )
    if "invalid api key" in low or "invalid_api_key" in low or "401" in low and "unauthorized" in low:
        return f"The API key for **{host}** was rejected. Check the key in your `.env` file and restart the app."
    if "rate limit" in low or "429" in low:
        return f"**{host}** is rate-limiting requests (too many in a short time). Wait a minute and try again."
    if "connection" in low or "timed out" in low or "timeout" in low:
        return f"Could not connect to **{host}**. Check your internet connection or proxy settings."

    first_line = re.sub(r"<[^>]+>", " ", text).strip().splitlines()[0] if text.strip() else exc.__class__.__name__
    return f"{exc.__class__.__name__}: {first_line.strip()[:300]}"


@dataclass
class ServiceStatus:
    name: str
    url: str
    state: str          # "ok" | "blocked" | "unreachable"
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.state == "ok"


def check_service(name: str, url: str, timeout: float = 8.0) -> ServiceStatus:
    import httpx

    try:
        r = httpx.get(url, timeout=timeout)
    except Exception as exc:
        return ServiceStatus(name, url, "unreachable", friendly_error(exc))
    proxy = _proxy_name(r.text[:5000] + " " + r.headers.get("server", ""))
    if proxy:
        return ServiceStatus(name, url, "blocked", f"Blocked by {proxy}")
    return ServiceStatus(name, url, "ok", f"HTTP {r.status_code}")


def check_services(names: list[str] | None = None) -> list[ServiceStatus]:
    selected = names or list(SERVICE_ENDPOINTS)
    return [check_service(n, SERVICE_ENDPOINTS[n]) for n in selected]
