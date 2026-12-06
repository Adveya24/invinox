"""Offline URL inspection, defanging, shortener detection, and active-content stripping.

Never performs HTTP/DNS lookups or executes HTML/JavaScript.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import urlsplit


URL_RE = re.compile(r"\b(?:https?|ftp)://[^\s<>\"')]+", re.IGNORECASE)
SHORTENER_HOSTS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rb.gy",
    "cutt.ly",
    "shorturl.at",
    "lnkd.in",
    "s.id",
}
SUSPICIOUS_URL_TERMS_RE = re.compile(
    r"(?i)(?:login|verify|kyc|update-account|secure-bank|otp|claim|reward|phish|wallet-verify)"
)
SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]*>[\s\S]*?</script>", re.IGNORECASE)
ACTIVE_SCHEME_RE = re.compile(r"(?i)\b(?:javascript|vbscript|data:text/html)\s*:")
EVENT_HANDLER_RE = re.compile(r"(?i)\bon(?:click|load|error|mouseover|submit|focus)\s*=\s*(['\"]).*?\1")


@dataclass(frozen=True)
class URLSafetyResult:
    text: str
    urls_found: int
    urls_defanged: int
    shorteners_detected: int
    active_content_stripped: int
    suspicious_reasons: tuple[str, ...]


def defang_url(url: str) -> str:
    """Convert an active URL string into an inert, non-clickable representation."""
    defanged = re.sub(r"^https://", "hxxps://", url, flags=re.IGNORECASE)
    defanged = re.sub(r"^http://", "hxxp://", defanged, flags=re.IGNORECASE)
    defanged = re.sub(r"^ftp://", "fxp://", defanged, flags=re.IGNORECASE)
    if "://" in defanged:
        scheme, rest = defanged.split("://", 1)
        if "/" in rest:
            host, path = rest.split("/", 1)
            return f"{scheme}://{host.replace('.', '[.]')}/{path}"
        return f"{scheme}://{rest.replace('.', '[.]')}"
    return defanged.replace(".", "[.]")


def inspect_and_sanitize_urls(
    text: str,
    *,
    defang_all_urls: bool = False,
    defang_suspicious: bool = True,
    strip_active_content: bool = True,
) -> URLSafetyResult:
    """Sanitize active HTML/JS payloads and defang suspicious or shortened URLs."""
    reasons: set[str] = set()
    active_stripped = 0
    cleaned = text

    if strip_active_content:
        cleaned, n1 = SCRIPT_BLOCK_RE.subn(" [STRIPPED_SCRIPT] ", cleaned)
        cleaned, n2 = ACTIVE_SCHEME_RE.subn("[STRIPPED_ACTIVE_URI]:", cleaned)
        cleaned, n3 = EVENT_HANDLER_RE.subn("[STRIPPED_EVENT_HANDLER]", cleaned)
        active_stripped = n1 + n2 + n3
        if active_stripped > 0:
            reasons.add("active_html_or_js_stripped")

    urls_found = 0
    urls_defanged = 0
    shorteners = 0

    def _replace_url(match: re.Match[str]) -> str:
        nonlocal urls_found, urls_defanged, shorteners
        raw_url = match.group(0)
        urls_found += 1
        parsed = urlsplit(raw_url)
        host = (parsed.hostname or "").casefold()
        is_shortener = host in SHORTENER_HOSTS
        is_ip_host = bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host))
        has_userinfo = "@" in (parsed.netloc or "")
        is_suspicious_path = bool(SUSPICIOUS_URL_TERMS_RE.search(raw_url))

        if is_shortener:
            shorteners += 1
            reasons.add("url_shortener_detected")
        if is_ip_host:
            reasons.add("ip_literal_url")
        if has_userinfo:
            reasons.add("url_with_userinfo")
        if is_suspicious_path:
            reasons.add("suspicious_url_keywords")

        if defang_all_urls or (
            defang_suspicious and (is_shortener or is_ip_host or has_userinfo or is_suspicious_path)
        ):
            urls_defanged += 1
            return defang_url(raw_url)
        return raw_url

    cleaned = URL_RE.sub(_replace_url, cleaned)
    return URLSafetyResult(
        text=cleaned,
        urls_found=urls_found,
        urls_defanged=urls_defanged,
        shorteners_detected=shorteners,
        active_content_stripped=active_stripped,
        suspicious_reasons=tuple(sorted(reasons)),
    )
