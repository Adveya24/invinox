"""Pluggable PII and secret detection interfaces and contextual validators.

Regex and checksum-based scanning is a necessary baseline layer, NOT complete
PII protection. Implement ``PrivacyDetector`` to plug in stronger local NER/DLP
models without invoking paid cloud DLP services or uploading dataset text.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import ipaddress
import re
from typing import Iterable


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_valid_verhoeff(digits: str) -> bool:
    """Validate 12-digit Aadhaar checksum using the Verhoeff algorithm."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in {"0", "1"}:
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def is_valid_luhn(digits: str) -> bool:
    """Validate payment card numbers using the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


@dataclass(frozen=True)
class PrivacyFinding:
    """Detected sensitive span without retaining the raw sensitive substring."""

    category: str
    start: int
    end: int
    marker: str
    severity: str
    reason: str
    confidence: float = 0.9


class PrivacyDetector(ABC):
    """Abstract detector interface for local or future offline NER/DLP systems."""

    @abstractmethod
    def detect(self, text: str) -> list[PrivacyFinding]:
        """Return non-overlapping or raw findings inside ``text``."""


class CompositePrivacyDetector(PrivacyDetector):
    """Combines multiple ``PrivacyDetector`` implementations."""

    def __init__(self, detectors: Iterable[PrivacyDetector]):
        self.detectors = list(detectors)

    def detect(self, text: str) -> list[PrivacyFinding]:
        findings: list[PrivacyFinding] = []
        for detector in self.detectors:
            findings.extend(detector.detect(text))
        return _resolve_overlaps(findings)


def _resolve_overlaps(findings: list[PrivacyFinding]) -> list[PrivacyFinding]:
    severity_rank = {"high": 3, "medium": 2, "low": 1}
    ordered = sorted(
        findings,
        key=lambda f: (f.start, -severity_rank.get(f.severity, 0), -(f.end - f.start)),
    )
    accepted: list[PrivacyFinding] = []
    for item in ordered:
        if item.start >= item.end:
            continue
        if any(not (item.end <= prev.start or item.start >= prev.end) for prev in accepted):
            continue
        accepted.append(item)
    return sorted(accepted, key=lambda f: f.start)


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b")
INDIAN_MOBILE_E164_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?|0?91[\s-])[6-9]\d{4}[\s-]?\d{5}(?!\d)")
CONTEXT_PHONE_RE = re.compile(
    r"(?i)\b(?:phone|mobile|mob|cell|tel|call|whatsapp|contact)\s*(?:no\.?|number|:)?\s*"
    r"((?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3,5}\)?[\s-]?)?\d{3,5}[\s-]?\d{4,5})\b"
)
AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
PAN_RE = re.compile(r"\b([A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z])\b")
IFSC_RE = re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b")
BANK_ACCOUNT_CONTEXT_RE = re.compile(
    r"(?i)\b(?:bank\s+account|account\s+no\.?|account\s+number|a/c\s*no\.?|acct\s*no\.?|savings\s+account)\s*[:#-]?\s*"
    r"(\d{9,18})\b"
)
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(\d{4}(?:[\s-]?\d{4}){2,3}\d{0,3})(?!\d)")
IPV4_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("bearer_jwt_or_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{20,}\b")),
    (
        "inline_credential_assignment",
        re.compile(r"(?i)\b(?:password|passwd|api_key|apikey|secret_key|access_token|client_secret)\s*[:=]\s*['\"]?([^\s'\",;]{6,})['\"]?"),
    ),
)
PRIVATE_URL_RE = re.compile(
    r"https?://[^\s<>\"']*?(?:@|\?(?:[^\s<>\"']*?&)?(?:token|auth|access_token|api_key|apikey|sig|signature|session|sessionid|password|secret)=)[^\s<>\"']*",
    re.IGNORECASE,
)

AADHAAR_CONTEXT_RE = re.compile(r"(?i)\b(?:aadhaar|aadhar|uidai|uid)\b")
BANK_OR_CARD_CONTEXT_RE = re.compile(r"(?i)\b(?:card|visa|mastercard|rupay|amex|credit|debit|cvv|payment)\b")
VERSION_CONTEXT_RE = re.compile(r"(?i)\b(?:v|version|release|rel|ipv4|model)\s*$")


class RegexContextualPrivacyDetector(PrivacyDetector):
    """Contextual regex + checksum PII/secret detector (local, zero-network)."""

    def __init__(self, extra_patterns: dict[str, tuple[re.Pattern[str], str, str]] | None = None):
        self.extra_patterns = extra_patterns or {}

    def detect(self, text: str) -> list[PrivacyFinding]:
        if not text:
            return []
        findings: list[PrivacyFinding] = []

        for match in PRIVATE_URL_RE.finditer(text):
            findings.append(
                PrivacyFinding(
                    category="private_url",
                    start=match.start(),
                    end=match.end(),
                    marker="[REDACTED_PRIVATE_URL]",
                    severity="high",
                    reason="url_with_credentials_or_auth_query",
                )
            )

        for reason, pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                findings.append(
                    PrivacyFinding(
                        category="secret",
                        start=match.start(),
                        end=match.end(),
                        marker="[REDACTED_SECRET]",
                        severity="high",
                        reason=reason,
                    )
                )

        for match in EMAIL_RE.finditer(text):
            findings.append(
                PrivacyFinding(
                    category="email",
                    start=match.start(),
                    end=match.end(),
                    marker="[REDACTED_EMAIL]",
                    severity="medium",
                    reason="email_address",
                )
            )

        for match in INDIAN_MOBILE_E164_RE.finditer(text):
            findings.append(
                PrivacyFinding(
                    category="phone",
                    start=match.start(),
                    end=match.end(),
                    marker="[REDACTED_PHONE]",
                    severity="medium",
                    reason="indian_mobile_number",
                )
            )

        for match in CONTEXT_PHONE_RE.finditer(text):
            start, end = match.span(1)
            digits = re.sub(r"\D", "", match.group(1))
            if 7 <= len(digits) <= 15:
                findings.append(
                    PrivacyFinding(
                        category="phone",
                        start=start,
                        end=end,
                        marker="[REDACTED_PHONE]",
                        severity="medium",
                        reason="contextual_phone_number",
                    )
                )

        for match in AADHAAR_CANDIDATE_RE.finditer(text):
            digits = re.sub(r"\D", "", match.group(1))
            window = text[max(0, match.start() - 40):min(len(text), match.end() + 40)]
            if is_valid_verhoeff(digits) and (AADHAAR_CONTEXT_RE.search(window) or " " in match.group(1) or "-" in match.group(1)):
                findings.append(
                    PrivacyFinding(
                        category="aadhaar",
                        start=match.start(1),
                        end=match.end(1),
                        marker="[REDACTED_GOV_ID]",
                        severity="high",
                        reason="aadhaar_verhoeff_match",
                    )
                )

        for match in PAN_RE.finditer(text):
            findings.append(
                PrivacyFinding(
                    category="pan",
                    start=match.start(1),
                    end=match.end(1),
                    marker="[REDACTED_GOV_ID]",
                    severity="high",
                    reason="indian_pan_pattern",
                )
            )

        for match in IFSC_RE.finditer(text):
            window = text[max(0, match.start() - 32):min(len(text), match.end() + 32)]
            if re.search(r"(?i)\b(?:ifsc|bank|branch|neft|rtgs|imps|account)\b", window):
                findings.append(
                    PrivacyFinding(
                        category="ifsc",
                        start=match.start(1),
                        end=match.end(1),
                        marker="[REDACTED_FINANCIAL_ID]",
                        severity="medium",
                        reason="indian_ifsc_code",
                    )
                )

        for match in BANK_ACCOUNT_CONTEXT_RE.finditer(text):
            findings.append(
                PrivacyFinding(
                    category="bank_account",
                    start=match.start(1),
                    end=match.end(1),
                    marker="[REDACTED_FINANCIAL_ID]",
                    severity="high",
                    reason="contextual_bank_account_number",
                )
            )

        for match in CARD_CANDIDATE_RE.finditer(text):
            raw = match.group(1)
            digits = re.sub(r"\D", "", raw)
            window = text[max(0, match.start() - 32):min(len(text), match.end() + 32)]
            if is_valid_luhn(digits) and (
                BANK_OR_CARD_CONTEXT_RE.search(window) or " " in raw or "-" in raw
            ):
                findings.append(
                    PrivacyFinding(
                        category="payment_card",
                        start=match.start(1),
                        end=match.end(1),
                        marker="[REDACTED_CARD]",
                        severity="high",
                        reason="luhn_validated_card_number",
                    )
                )

        for match in IPV4_RE.finditer(text):
            candidate = match.group(1)
            prefix = text[max(0, match.start() - 16):match.start()]
            if VERSION_CONTEXT_RE.search(prefix) and not re.search(r"(?i)ipv4", prefix):
                continue
            try:
                ip_obj = ipaddress.IPv4Address(candidate)
            except ValueError:
                continue
            if ip_obj.is_unspecified or ip_obj.is_loopback:
                continue
            findings.append(
                PrivacyFinding(
                    category="ip_address",
                    start=match.start(1),
                    end=match.end(1),
                    marker="[REDACTED_IP]",
                    severity="low",
                    reason="ipv4_address",
                )
            )

        for name, (pattern, marker, severity) in self.extra_patterns.items():
            for match in pattern.finditer(text):
                findings.append(
                    PrivacyFinding(
                        category=name,
                        start=match.start(),
                        end=match.end(),
                        marker=marker,
                        severity=severity,
                        reason=f"custom_pattern:{name}",
                    )
                )

        return _resolve_overlaps(findings)
