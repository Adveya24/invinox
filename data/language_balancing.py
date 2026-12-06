"""Language and source balancing with natural-distribution preservation.

Computes configurable sampling weights (temperature / alpha-exponent or explicit
source/language overrides) while preserving natural document/token counts and
keeping validation/test split metrics strictly unresampled.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Iterable

from data.language_id import LanguageDetector, detect_language


@dataclass(frozen=True)
class BalancingConfig:
    """Sampling schedule and weighting rules for multilingual corpora."""

    alpha: float = 0.5  # p_i^alpha smoothing (1.0 = natural, 0.0 = uniform, 0.5 = sqrt upsampling)
    min_weight: float = 0.1
    max_upsample_factor: float = 5.0
    language_weight_overrides: dict[str, float] = field(default_factory=dict)
    source_weight_overrides: dict[str, float] = field(default_factory=dict)
    include_unknown_in_training: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError("alpha must be in [0.0, 1.0]")
        if self.min_weight <= 0 or self.max_upsample_factor < 1.0:
            raise ValueError("Invalid weight or upsample bounds")


def _approx_token_count(text: str) -> int:
    # Fast language-neutral proxy when tokenizer is not yet attached; real tokenizer
    # counts are measured separately in tokenized_shards.
    return max(1, len(text.split()))


def compute_language_balancing_report(
    jsonl_paths: Iterable[str | Path],
    *,
    config: BalancingConfig | None = None,
    detector: LanguageDetector | None = None,
) -> dict[str, Any]:
    """Scan prepared/deduped JSONL splits and compute natural vs balanced distributions."""
    cfg = config or BalancingConfig()
    paths = [Path(p) for p in jsonl_paths]
    if not paths:
        raise ValueError("At least one JSONL path is required")

    docs_per_lang: Counter[str] = Counter()
    tokens_per_lang: Counter[str] = Counter()
    sources_per_lang: dict[str, set[str]] = defaultdict(set)
    split_lang_docs: dict[str, Counter[str]] = defaultdict(Counter)
    docs_per_source: Counter[str] = Counter()
    tokens_per_source: Counter[str] = Counter()
    mixed_docs = 0
    total_docs = 0
    total_tokens = 0

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        split_name = path.stem if path.stem in {"train", "validation", "test"} else "unspecified"
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                source = rec.get("source") or {}
                ds_id = str(source.get("dataset_id") or "unknown_source")
                pred = detect_language(text, detector=detector)
                declared_lang = source.get("language")
                # Keep declared language when detector is low-confidence ONLY if explicitly
                # provided by a language-isolated split; otherwise mark unknown.
                lang = pred.language if pred.language != "unknown" else (
                    str(declared_lang) if declared_lang and pred.status == "low_confidence" else "unknown"
                )
                toks = int(source.get("token_count") or _approx_token_count(text))

                total_docs += 1
                total_tokens += toks
                docs_per_lang[lang] += 1
                tokens_per_lang[lang] += toks
                sources_per_lang[lang].add(ds_id)
                split_lang_docs[split_name][lang] += 1
                docs_per_source[ds_id] += 1
                tokens_per_source[ds_id] += toks
                if pred.is_mixed:
                    mixed_docs += 1

    unknown_docs = docs_per_lang.get("unknown", 0)
    unknown_fraction = unknown_docs / max(total_docs, 1)

    # Compute temperature-smoothed training weights over train (or all if unspecified) tokens.
    train_langs = {
        lang: tokens_per_lang[lang]
        for lang in docs_per_lang
        if cfg.include_unknown_in_training or lang != "unknown"
    }
    sum_tokens = max(sum(train_langs.values()), 1)
    natural_probs = {lang: cnt / sum_tokens for lang, cnt in train_langs.items()}

    raw_smoothed: dict[str, float] = {}
    for lang, prob in natural_probs.items():
        if prob <= 0:
            continue
        smoothed = prob ** cfg.alpha
        override = cfg.language_weight_overrides.get(lang, 1.0)
        raw_smoothed[lang] = max(cfg.min_weight * prob, smoothed * override)

    norm_denom = sum(raw_smoothed.values()) or 1.0
    target_probs = {lang: val / norm_denom for lang, val in raw_smoothed.items()}

    sampling_multipliers: dict[str, float] = {}
    effective_expected: dict[str, float] = {}
    for lang, nat_p in natural_probs.items():
        tgt_p = target_probs.get(lang, 0.0)
        mult = min(cfg.max_upsample_factor, tgt_p / max(nat_p, 1e-12))
        sampling_multipliers[lang] = round(mult, 4)
        effective_expected[lang] = nat_p * mult

    eff_total = sum(effective_expected.values()) or 1.0
    effective_distribution = {
        lang: round(val / eff_total, 6)
        for lang, val in sorted(effective_expected.items())
    }

    return {
        "total_documents": total_docs,
        "total_tokens_estimated": total_tokens,
        "mixed_language_documents": mixed_docs,
        "unknown_language_fraction": round(unknown_fraction, 6),
        "natural_documents_per_language": dict(sorted(docs_per_lang.items())),
        "natural_tokens_per_language": dict(sorted(tokens_per_lang.items())),
        "sources_per_language": {k: sorted(v) for k, v in sorted(sources_per_lang.items())},
        "natural_documents_per_source": dict(sorted(docs_per_source.items())),
        "natural_tokens_per_source": dict(sorted(tokens_per_source.items())),
        "split_distributions_unresampled": {
            split: dict(sorted(counter.items()))
            for split, counter in sorted(split_lang_docs.items())
        },
        "sampling_schedule": {
            "alpha": cfg.alpha,
            "max_upsample_factor": cfg.max_upsample_factor,
            "language_weight_overrides": cfg.language_weight_overrides,
            "source_weight_overrides": cfg.source_weight_overrides,
        },
        "sampling_multipliers": sampling_multipliers,
        "effective_expected_training_distribution": effective_distribution,
    }


def sample_balanced_training_records(
    records: Iterable[dict[str, Any]],
    report: dict[str, Any],
    *,
    config: BalancingConfig | None = None,
) -> list[dict[str, Any]]:
    """Apply integer + probabilistic deterministic resampling for training records only.

    Validation and test records must never pass through this function.
    """
    cfg = config or BalancingConfig()
    rng = random.Random(cfg.seed)
    multipliers = report.get("sampling_multipliers", {})
    source_overrides = cfg.source_weight_overrides
    sampled: list[dict[str, Any]] = []

    for rec in records:
        source = rec.get("source") or {}
        lang = str(source.get("detected_language") or source.get("language") or "unknown")
        ds_id = str(source.get("dataset_id") or "")
        weight = float(multipliers.get(lang, 1.0)) * float(source_overrides.get(ds_id, 1.0))
        whole = int(weight)
        frac = weight - whole
        copies = whole + (1 if rng.random() < frac else 0)
        for _ in range(copies):
            sampled.append(rec)

    rng.shuffle(sampled)
    return sampled
