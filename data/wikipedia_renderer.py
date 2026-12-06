"""Conservative AST-based MediaWiki wikitext renderer for Invinox.

Transforms canonical records produced by ``iter_wikipedia_xml`` (tagged with
``text_state == "raw_wikitext"``) into training-ready plain text records
(tagged with ``text_state == "rendered_plain_text"``).

Uses ``mwparserfromhell`` for AST parsing rather than regex brace stripping.
Limitations are documented in docs/data_preparation.md and docs/source_adapters.md.
No network requests or template-module execution occur.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable


SUPPORTED_CONTENT_MODELS = {"wikitext", "unknown", ""}
MAX_WIKITEXT_AST_DEPTH = 64

REDIRECT_RE = re.compile(
    r"^\s*#(?:REDIRECT|पुनर्निर्देशन|पुर्ननिर्देशन|अनुशीर्षक)\b",
    re.IGNORECASE,
)
MAGIC_WORD_RE = re.compile(r"__[A-Z0-9_]+__")
INTERWIKI_PREFIX_RE = re.compile(r"^(?:[a-z]{2,3}(?:-[a-z0-9]+)*|simple):.+")
RESIDUAL_MARKUP_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("residual_template_markup", re.compile(r"\{\{|\}\}")),
    ("residual_table_markup", re.compile(r"\{\||\|\}")),
    ("residual_wikilink_markup", re.compile(r"\[\[|\]\]")),
    ("residual_ref_markup", re.compile(r"</?ref\b", re.IGNORECASE)),
    ("residual_comment_markup", re.compile(r"<!--|-->")),
    (
        "residual_html_or_tag_markup",
        re.compile(
            r"</?(?:references|gallery|math|chem|ce|table|tr|td|th|caption|"
            r"div|span|script|style|syntaxhighlight|source|imagemap|timeline|"
            r"score|templatedata|noinclude|onlyinclude|includeonly|nowiki)\b",
            re.IGNORECASE,
        ),
    ),
    ("residual_heading_markup", re.compile(r"(?m)^\s*={2,}\s*[^=\n]+$")),
)
INFOBOX_DEBRIS_LINE_RE = re.compile(r"^\s*\|\s*[^|=\n]{1,40}\s*=")


class _WikitextNestingError(ValueError):
    """Internal sentinel raised when AST nesting exceeds MAX_WIKITEXT_AST_DEPTH."""

# Case-folded namespace prefixes (English, Hindi, Marathi, and common Wikimedia namespaces)
# that represent media, categories, templates, or navigation metadata rather than article prose.
NON_PROSE_NAMESPACES = {
    "file",
    "image",
    "media",
    "category",
    "template",
    "special",
    "wikipedia",
    "help",
    "portal",
    "module",
    "draft",
    "talk",
    "user",
    "mediawiki",
    "timedtext",
    # Hindi Wikipedia namespaces
    "चित्र",
    "फाइल",
    "मीडिया",
    "श्रेणी",
    "साचा",
    "विकिपीडिया",
    "विशेष",
    "सहायता",
    "प्रवेशद्वार",
    "सदस्य",
    "वार्ता",
    # Marathi Wikipedia namespaces
    "वर्ग",
    "मदत",
    "दालन",
    "चर्चा",
    "सदस्य चर्चा",
    "विकिपीडिया चर्चा",
}

DROP_TAGS = {
    "ref",
    "references",
    "table",
    "gallery",
    "imagemap",
    "timeline",
    "score",
    "templatedata",
    "indicator",
    "style",
    "script",
    "syntaxhighlight",
    "source",
    "math",
    "chem",
    "ce",
    "noinclude",
    "onlyinclude",
}

BLOCK_TAGS = {"p", "div", "blockquote", "poem", "center"}
INLINE_TAGS = {"b", "i", "u", "s", "strong", "em", "small", "big", "sub", "sup", "span", "q", "cite", "code", "nowiki", "includeonly"}
LIST_TAGS = {"li", "dd", "dt"}
BREAK_TAGS = {"br", "hr"}


@dataclass(frozen=True)
class RenderResult:
    """Outcome of rendering a single Wikipedia wikitext document."""

    accepted: bool
    text: str
    transformations_applied: tuple[str, ...]
    rejection_reason: str | None = None


def _load_mwparserfromhell():
    try:
        import mwparserfromhell
    except ImportError as exc:
        raise RuntimeError(
            "Wikipedia wikitext rendering requires mwparserfromhell. Install it with "
            "python -m pip install -r requirements-wikipedia.txt."
        ) from exc
    return mwparserfromhell


def _is_non_prose_wikilink(target: str, has_display_text: bool) -> bool:
    cleaned = target.lstrip(":").strip()
    if ":" not in cleaned:
        return False
    prefix = cleaned.split(":", 1)[0].strip().casefold()
    if prefix in NON_PROSE_NAMESPACES:
        return True
    if not has_display_text and not target.startswith(":") and INTERWIKI_PREFIX_RE.match(cleaned):
        return True
    return False


def _render_wikilink_title(target: str) -> str:
    cleaned = target.lstrip(":").strip()
    if "#" in cleaned:
        base, fragment = cleaned.split("#", 1)
        return base.strip() or fragment.strip()
    return cleaned


def _render_nodes(
    nodes: list[Any],
    mwp: Any,
    applied: set[str],
    *,
    depth: int = 0,
) -> str:
    if depth > MAX_WIKITEXT_AST_DEPTH:
        raise _WikitextNestingError("Wikitext AST nesting exceeds safe limit")
    parts: list[str] = []
    for node in nodes:
        if isinstance(node, mwp.nodes.Text):
            text = MAGIC_WORD_RE.sub("", node.value)
            if text != node.value:
                applied.add("removed_magic_words")
            parts.append(text)
        elif isinstance(node, mwp.nodes.Comment):
            applied.add("removed_comments")
        elif isinstance(node, mwp.nodes.Template):
            applied.add("removed_templates")
        elif isinstance(node, mwp.nodes.Argument):
            applied.add("removed_template_arguments")
        elif isinstance(node, mwp.nodes.HTMLEntity):
            decoded = node.normalize().replace("\xa0", " ")
            applied.add("decoded_html_entities")
            parts.append(decoded)
        elif isinstance(node, mwp.nodes.Heading):
            heading_text = _render_nodes(node.title.nodes, mwp, applied, depth=depth + 1).strip()
            if heading_text:
                applied.add("rendered_headings")
                parts.append(f"\n\n{heading_text}\n\n")
        elif isinstance(node, mwp.nodes.Wikilink):
            target = str(node.title)
            has_display = node.text is not None
            if _is_non_prose_wikilink(target, has_display):
                applied.add("removed_category_and_media_links")
                continue
            if node.text is not None:
                display = _render_nodes(node.text.nodes, mwp, applied, depth=depth + 1).strip()
                if display:
                    applied.add("rendered_wikilinks")
                    parts.append(display)
                else:
                    # Pipe trick such as [[Title (qualifier)|]]
                    fallback = re.sub(r"\s*\([^)]*\)\s*$", "", _render_wikilink_title(target)).strip()
                    if fallback:
                        applied.add("rendered_wikilinks")
                        parts.append(fallback)
            else:
                rendered_title = _render_wikilink_title(target)
                if rendered_title:
                    applied.add("rendered_wikilinks")
                    parts.append(rendered_title)
        elif isinstance(node, mwp.nodes.ExternalLink):
            if node.brackets and node.title is not None:
                label = _render_nodes(node.title.nodes, mwp, applied, depth=depth + 1).strip()
                if label:
                    applied.add("rendered_external_links")
                    parts.append(label)
            else:
                applied.add("removed_bare_external_links")
        elif isinstance(node, mwp.nodes.Tag):
            tag_name = str(node.tag).strip().casefold()
            if tag_name in {"ref", "references"}:
                applied.add("removed_references")
            elif tag_name == "table":
                applied.add("removed_tables")
            elif tag_name in DROP_TAGS:
                applied.add("removed_non_prose_tags")
            elif tag_name in LIST_TAGS:
                applied.add("rendered_lists")
                inner = _render_nodes(node.contents.nodes, mwp, applied, depth=depth + 1).strip()
                if inner:
                    parts.append(f"\n{inner}\n")
                else:
                    parts.append("\n")
            elif tag_name in BREAK_TAGS:
                applied.add("normalized_line_breaks")
                parts.append("\n")
            elif tag_name in BLOCK_TAGS:
                inner = _render_nodes(node.contents.nodes, mwp, applied, depth=depth + 1).strip()
                if inner:
                    applied.add("rendered_block_tags")
                    parts.append(f"\n\n{inner}\n\n")
            else:
                if tag_name in INLINE_TAGS:
                    applied.add("stripped_inline_markup")
                else:
                    applied.add("stripped_other_tags")
                parts.append(_render_nodes(node.contents.nodes, mwp, applied, depth=depth + 1))
    return "".join(parts)


def _normalize_rendered_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _validate_rendered_text(text: str, min_chars: int) -> str | None:
    if not text:
        return "empty_after_rendering"
    if REDIRECT_RE.match(text):
        return "redirect_stub"
    for reason, pattern in RESIDUAL_MARKUP_CHECKS:
        if pattern.search(text):
            return reason
    debris_lines = sum(1 for line in text.splitlines() if INFOBOX_DEBRIS_LINE_RE.match(line))
    if debris_lines >= 2:
        return "residual_template_parameters"
    if len(text) < min_chars:
        return "rendered_text_too_short"
    alphanumeric = sum(char.isalnum() for char in text)
    if alphanumeric / max(len(text), 1) < 0.25:
        return "low_alphanumeric_ratio"
    if re.search(r"(.)\1{80,}", text):
        return "excessive_repeated_character"
    return None


def render_wikitext(wikitext: str, *, min_chars: int = 40) -> RenderResult:
    """Safely render raw MediaWiki wikitext into conservative plain text."""
    if not isinstance(wikitext, str) or not wikitext.strip():
        return RenderResult(False, "", (), "empty_raw_wikitext")
    if REDIRECT_RE.match(wikitext):
        return RenderResult(False, "", (), "redirect_stub")
    if isinstance(min_chars, bool) or not isinstance(min_chars, int) or min_chars < 1:
        raise ValueError("min_chars must be a positive integer")

    mwp = _load_mwparserfromhell()
    applied: set[str] = {"parsed_wikitext_ast"}
    try:
        wikicode = mwp.parse(wikitext)
        raw_rendered = _render_nodes(wikicode.nodes, mwp, applied, depth=0)
    except (_WikitextNestingError, RecursionError):
        return RenderResult(False, "", tuple(sorted(applied)), "excessive_wikitext_nesting")
    cleaned = _normalize_rendered_whitespace(raw_rendered)
    applied.add("normalized_whitespace")

    rejection = _validate_rendered_text(cleaned, min_chars=min_chars)
    if rejection is not None:
        return RenderResult(False, "", tuple(sorted(applied)), rejection)
    return RenderResult(True, cleaned, tuple(sorted(applied)), None)


def _validate_source_version_arg(source_version: str | None) -> str | None:
    if source_version is None:
        return None
    if not isinstance(source_version, str) or not source_version.strip():
        raise ValueError("source_version must be a non-empty string when provided")
    return source_version.strip()


def render_wikipedia_record(
    record: dict[str, Any],
    *,
    min_chars: int = 40,
    source_version: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Transform one raw Wikipedia canonical record into a training-ready record.

    Returns ``(rendered_record, None)`` on success or ``(None, reason)`` if rejected.
    """
    expected_version = _validate_source_version_arg(source_version)
    if not isinstance(record, dict):
        return None, "record_not_object"
    source = record.get("source")
    if not isinstance(source, dict):
        return None, "missing_source_metadata"
    if source.get("dataset_id") != "wikipedia-dumps":
        return None, "source_dataset_id_mismatch"
    if expected_version is not None and source.get("version") != expected_version:
        return None, "source_version_mismatch"
    if source.get("text_state") != "raw_wikitext":
        return None, "expected_raw_wikitext_state"

    required_provenance = ("page_id", "revision_id", "page_title", "language", "version", "license_id")
    if any(not str(source.get(field) or "").strip() for field in required_provenance):
        return None, "missing_wikipedia_provenance"

    content_model = str(source.get("content_model") or "").strip().casefold()
    if content_model not in SUPPORTED_CONTENT_MODELS:
        return None, "unsupported_content_model"

    raw_text = record.get("text")
    if not isinstance(raw_text, str):
        return None, "missing_raw_text"

    result = render_wikitext(raw_text, min_chars=min_chars)
    if not result.accepted:
        return None, result.rejection_reason

    new_source = dict(source)
    new_source["text_state"] = "rendered_plain_text"
    new_source["transformations_applied"] = list(result.transformations_applied)
    new_source["renderer"] = "invinox_wikipedia_mwparserfromhell_v1"

    return {
        "text": result.text,
        "labels": {},
        "source": new_source,
    }, None


def render_wikipedia_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    min_chars: int = 40,
    source_version: str | None = None,
) -> dict[str, Any]:
    """Stream raw_wikitext Wikipedia JSONL into training-ready rendered JSONL atomically."""
    expected_version = _validate_source_version_arg(source_version)
    source_path = Path(input_path)
    destination = Path(output_path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)

    stats: dict[str, Any] = {
        "dataset_id": "wikipedia-dumps",
        "source_version": expected_version,
        "input_records": 0,
        "rendered_accepted": 0,
        "rejected": 0,
        "malformed": 0,
        "rejection_reasons": {},
        "language_counts": {},
        "renderer": "invinox_wikipedia_mwparserfromhell_v1",
        "min_chars": min_chars,
        "output": str(destination),
    }
    reject_reasons: Counter[str] = Counter()
    languages: Counter[str] = Counter()

    try:
        with source_path.open("r", encoding="utf-8", errors="replace") as src, \
             temporary.open("x", encoding="utf-8", newline="") as dst:
            for line in src:
                if not line.strip():
                    continue
                stats["input_records"] += 1
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    stats["malformed"] += 1
                    continue

                rendered, reason = render_wikipedia_record(
                    raw,
                    min_chars=min_chars,
                    source_version=expected_version,
                )
                if reason is not None or rendered is None:
                    stats["rejected"] += 1
                    reject_reasons[reason or "render_failed"] += 1
                    continue

                dst.write(json.dumps(rendered, ensure_ascii=False, sort_keys=True) + "\n")
                stats["rendered_accepted"] += 1
                languages[str(rendered["source"]["language"])] += 1

        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    stats["rejection_reasons"] = dict(sorted(reject_reasons.items()))
    stats["language_counts"] = dict(sorted(languages.items()))
    summary_path = destination.with_suffix(".render_summary.json")
    summary_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    stats["summary_path"] = str(summary_path)
    return stats


def iter_rendered_wikipedia_records(
    records: Iterable[dict[str, Any]],
    *,
    min_chars: int = 40,
    source_version: str | None = None,
):
    """Yield successfully rendered Wikipedia records from an in-memory/stream iterable."""
    expected_version = _validate_source_version_arg(source_version)
    for record in records:
        rendered, reason = render_wikipedia_record(
            record,
            min_chars=min_chars,
            source_version=expected_version,
        )
        if reason is None and rendered is not None:
            yield rendered
