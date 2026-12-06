"""Multi-stage privacy screening, deterministic redaction, quarantine, and audit logging."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from data.privacy.detectors import (
    PrivacyDetector,
    PrivacyFinding,
    RegexContextualPrivacyDetector,
)
from data.privacy.urls import inspect_and_sanitize_urls


@dataclass(frozen=True)
class PrivacyConfig:
    """Configuration for offline privacy screening and quarantine thresholds."""

    quarantine_finding_threshold: int = 5
    quarantine_high_severity_threshold: int = 2
    quarantine_on_secret: bool = True
    quarantine_on_active_script: bool = True
    redact_in_place: bool = True
    defang_all_urls: bool = False
    defang_suspicious_urls: bool = True
    strip_active_content: bool = True


def _apply_redactions(text: str, findings: list[PrivacyFinding]) -> str:
    if not findings:
        return text
    pieces: list[str] = []
    cursor = 0
    for item in findings:
        pieces.append(text[cursor:item.start])
        pieces.append(item.marker)
        cursor = item.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def screen_text(
    text: str,
    *,
    detector: PrivacyDetector | None = None,
    config: PrivacyConfig | None = None,
) -> dict[str, Any]:
    """Screen a single text string and return sanitized text plus structured audit data.

    Never stores original sensitive values in the audit output.
    """
    cfg = config or PrivacyConfig()
    active_detector = detector or RegexContextualPrivacyDetector()

    url_result = inspect_and_sanitize_urls(
        text,
        defang_all_urls=cfg.defang_all_urls,
        defang_suspicious=cfg.defang_suspicious_urls,
        strip_active_content=cfg.strip_active_content,
    )
    findings = active_detector.detect(url_result.text)
    redacted_text = (
        _apply_redactions(url_result.text, findings)
        if cfg.redact_in_place
        else url_result.text
    )

    category_counts = Counter(item.category for item in findings)
    severity_counts = Counter(item.severity for item in findings)
    reasons = sorted({item.reason for item in findings} | set(url_result.suspicious_reasons))

    high_count = severity_counts.get("high", 0)
    quarantine = False
    quarantine_reasons: list[str] = []
    if cfg.quarantine_on_secret and category_counts.get("secret", 0) > 0:
        quarantine = True
        quarantine_reasons.append("contains_secret_or_credential")
    if cfg.quarantine_on_active_script and url_result.active_content_stripped > 0:
        quarantine = True
        quarantine_reasons.append("contains_active_html_or_script")
    if high_count >= cfg.quarantine_high_severity_threshold:
        quarantine = True
        quarantine_reasons.append("high_severity_pii_threshold_exceeded")
    if len(findings) >= cfg.quarantine_finding_threshold:
        quarantine = True
        quarantine_reasons.append("total_pii_finding_threshold_exceeded")

    action = "quarantined" if quarantine else ("redacted" if findings or url_result.urls_defanged else "kept")
    return {
        "action": action,
        "text": redacted_text,
        "audit": {
            "findings_count": len(findings),
            "category_counts": dict(sorted(category_counts.items())),
            "severity_counts": dict(sorted(severity_counts.items())),
            "reasons": reasons,
            "quarantine_reasons": quarantine_reasons,
            "urls_found": url_result.urls_found,
            "urls_defanged": url_result.urls_defanged,
            "shorteners_detected": url_result.shorteners_detected,
            "active_content_stripped": url_result.active_content_stripped,
            "detector": type(active_detector).__name__,
            "limitation_note": (
                "Regex/checksum scanning reduces obvious PII and secret leakage but is not "
                "exhaustive; pair with domain review and stronger local NER when available."
            ),
        },
    }


def screen_record(
    record: dict[str, Any],
    *,
    detector: PrivacyDetector | None = None,
    config: PrivacyConfig | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Screen one canonical Invinox record without mutating the caller's dict."""
    if not isinstance(record, dict) or not isinstance(record.get("text"), str):
        raise ValueError("Record must be a dictionary with a string 'text' field")

    result = screen_text(record["text"], detector=detector, config=config)
    source = dict(record.get("source") or {})
    audit = dict(result["audit"])
    audit["dataset_id"] = source.get("dataset_id")
    audit["record_id"] = source.get("record_id")
    audit["action"] = result["action"]

    out_record = {
        "text": result["text"],
        "labels": dict(record.get("labels") or {}),
        "source": {
            **source,
            "privacy_screened": True,
            "privacy_action": result["action"],
            "privacy_findings_count": audit["findings_count"],
        },
    }
    return result["action"], out_record, audit


def screen_jsonl_stream(
    input_path: str | Path,
    output_path: str | Path,
    quarantine_path: str | Path,
    audit_path: str | Path,
    *,
    detector: PrivacyDetector | None = None,
    config: PrivacyConfig | None = None,
) -> dict[str, Any]:
    """Stream canonical JSONL through privacy screening, redaction, and quarantine."""
    src = Path(input_path)
    out = Path(output_path)
    quar = Path(quarantine_path)
    aud = Path(audit_path)
    if not src.is_file():
        raise FileNotFoundError(src)
    for target in (out, quar, aud):
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)

    out_tmp = out.with_name(out.name + ".partial")
    quar_tmp = quar.with_name(quar.name + ".partial")
    aud_tmp = aud.with_name(aud.name + ".partial")

    summary: dict[str, Any] = {
        "input_records": 0,
        "kept": 0,
        "redacted": 0,
        "quarantined": 0,
        "malformed": 0,
        "total_findings": 0,
        "category_counts": {},
        "urls_defanged": 0,
        "active_content_stripped": 0,
        "output": str(out),
        "quarantine": str(quar),
        "audit": str(aud),
    }
    cat_totals: Counter[str] = Counter()

    try:
        with src.open("r", encoding="utf-8", errors="replace") as f_in, \
             out_tmp.open("x", encoding="utf-8", newline="") as f_out, \
             quar_tmp.open("x", encoding="utf-8", newline="") as f_quar, \
             aud_tmp.open("x", encoding="utf-8", newline="") as f_aud:
            for line in f_in:
                if not line.strip():
                    continue
                summary["input_records"] += 1
                try:
                    rec = json.loads(line)
                    action, out_rec, audit_entry = screen_record(rec, detector=detector, config=config)
                except (json.JSONDecodeError, ValueError):
                    summary["malformed"] += 1
                    continue

                summary[action] += 1
                summary["total_findings"] += audit_entry["findings_count"]
                summary["urls_defanged"] += audit_entry["urls_defanged"]
                summary["active_content_stripped"] += audit_entry["active_content_stripped"]
                for cat, cnt in audit_entry["category_counts"].items():
                    cat_totals[cat] += cnt

                f_aud.write(json.dumps(audit_entry, ensure_ascii=False, sort_keys=True) + "\n")
                if action == "quarantined":
                    # Never write unredacted text into quarantine unless redact_in_place=False.
                    f_quar.write(json.dumps(out_rec, ensure_ascii=False, sort_keys=True) + "\n")
                else:
                    f_out.write(json.dumps(out_rec, ensure_ascii=False, sort_keys=True) + "\n")

        os.replace(out_tmp, out)
        os.replace(quar_tmp, quar)
        os.replace(aud_tmp, aud)
    except Exception:
        for tmp in (out_tmp, quar_tmp, aud_tmp):
            tmp.unlink(missing_ok=True)
        raise

    summary["category_counts"] = dict(sorted(cat_totals.items()))
    return summary
