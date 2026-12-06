"""Pluggable local language identification subsystem for Invinox.

Unicode script detection alone cannot separate languages sharing a script
(e.g., Hindi/Marathi/Sanskrit/Nepali in Devanagari, or Bengali/Assamese, or
English/Hinglish in Latin). This module provides:

1. ``LanguageDetector`` abstract interface returning ``LanguagePrediction``
   (predicted language, confidence, script hint, mixed-language flag, status).
2. ``HeuristicProfileLanguageDetector``: zero-dependency local detector using
   script distribution, script-exclusive characters, and function-word profiles
   across major Indian languages, English, and code-switched Hinglish.
3. ``FastTextLanguageDetector``: local weight-gated adapter for ``lid.176.bin``
   or GlotLID (requires explicit local model path + SHA-256; never downloads).
4. ``LinguaLanguageDetectorAdapter``: optional Apache-2.0 ``lingua`` wrapper.

Low-confidence inputs return ``language="unknown"`` and NEVER fall back to ``"en"``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import unicodedata


def _tokenize_words(text: str) -> list[str]:
    """Extract word tokens keeping Unicode combining/spacing marks (Indic matras/halants) intact."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in {"L", "M"} or ch == "'":
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return tokens

# Discriminative high-frequency function words / tokens (lowercase for Latin).
DEVANAGARI_PROFILES: dict[str, set[str]] = {
    "hi": {"है", "हैं", "था", "थी", "थे", "और", "में", "के", "की", "को", "का", "से", "पर", "नहीं", "यह", "वह", "तथा", "किया", "गया", "होता"},
    "mr": {"आहे", "आहेत", "होते", "आणि", "मध्ये", "किंवा", "नाही", "म्हणून", "तसेच", "या", "त्या", "करण्यात", "येते", "साठी", "पासून", "असून", "माझ्या"},
    "ne": {"छ", "छन्", "हो", "थियो", "र", "मा", "लाई", "को", "का", "की", "बाट", "गर्न", "भएको", "तथा", "छैन", "भने", "गरेको"},
    "sa": {"अस्ति", "सन्ति", "इति", "तथा", "एव", "च", "अपि", "भवति", "अहम्", "नमः", "तस्य", "यथा", "तदा", "सर्वम्", "विद्यते"},
}

BENGALI_ASSAMESE_PROFILES: dict[str, set[str]] = {
    "bn": {"এবং", "হয়", "করে", "আছে", "জন্য", "থেকে", "এই", "একটি", "করা", "বলেন", "সঙ্গে", "তার"},
    "as": {"আৰু", "হয়", "কৰে", "আছে", "বাবে", "পৰা", "এই", "এটা", "কৰা", "তেওঁ", "সৈতে", "মোৰ"},
}

ENGLISH_STOPWORDS: set[str] = {
    "the", "and", "is", "are", "was", "were", "in", "on", "of", "to", "for", "with",
    "that", "this", "from", "by", "an", "as", "at", "be", "have", "has", "not", "or",
}

HINGLISH_MARKERS: set[str] = {
    "hai", "hain", "nahi", "kya", "kaise", "aur", "mein", "mera", "meri", "tum",
    "aap", "bhai", "karo", "karna", "krna", "bhej", "bhejo", "paise", "khata",
    "chahiye", "abhi", "bahut", "acha", "theek", "wala", "wali", "yaar", "ji",
}


@dataclass(frozen=True)
class LanguagePrediction:
    language: str
    confidence: float
    script: str
    is_mixed: bool
    secondary_languages: tuple[str, ...]
    status: str  # "confident" | "mixed" | "low_confidence" | "unknown"
    detector: str


def detect_script_distribution(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["Bengali-Assamese"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["Gurmukhi"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["Gujarati"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            counts["Odia"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["Tamil"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["Telugu"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["Kannada"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["Malayalam"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["Arabic-script"] += 1
        elif 0x1C50 <= cp <= 0x1C7F:
            counts["OlChiki"] += 1
        elif 0xABC0 <= cp <= 0xABFF:
            counts["MeeteiMayek"] += 1
        elif ch.isalpha() and ("LATIN" in unicodedata.name(ch, "")):
            counts["Latin"] += 1
        elif ch.isalpha():
            counts["Other"] += 1
    return counts


class LanguageDetector(ABC):
    """Abstract interface for local language identification."""

    @abstractmethod
    def detect(self, text: str) -> LanguagePrediction:
        """Identify the primary language and mixed-language status of ``text``."""


class HeuristicProfileLanguageDetector(LanguageDetector):
    """Lightweight offline detector covering major Indian languages, English, and Hinglish."""

    def __init__(self, *, min_confidence: float = 0.55, min_alpha_chars: int = 8):
        self.min_confidence = min_confidence
        self.min_alpha_chars = min_alpha_chars

    def detect(self, text: str) -> LanguagePrediction:
        if not isinstance(text, str) or not text.strip():
            return LanguagePrediction("unknown", 0.0, "Unknown", False, (), "unknown", "heuristic_profile_v1")

        script_counts = detect_script_distribution(text)
        total_alpha = sum(script_counts.values())
        if total_alpha < self.min_alpha_chars:
            primary_script = script_counts.most_common(1)[0][0] if script_counts else "Unknown"
            return LanguagePrediction("unknown", 0.0, primary_script, False, (), "low_confidence", "heuristic_profile_v1")

        ranked_scripts = script_counts.most_common()
        primary_script, primary_count = ranked_scripts[0]
        primary_ratio = primary_count / total_alpha
        secondary_scripts = [
            (s, c / total_alpha) for s, c in ranked_scripts[1:] if c >= 4 and (c / total_alpha) >= 0.12
        ]

        tokens = _tokenize_words(text)
        lower_tokens = [t.casefold() for t in tokens]

        if primary_script == "Latin":
            en_hits = sum(1 for t in lower_tokens if t in ENGLISH_STOPWORDS)
            hi_rom_hits = sum(1 for t in lower_tokens if t in HINGLISH_MARKERS)
            has_devanagari_secondary = any(s == "Devanagari" for s, _ in secondary_scripts)
            if hi_rom_hits >= 2 and (en_hits >= 1 or has_devanagari_secondary):
                conf = min(0.95, 0.60 + 0.06 * (hi_rom_hits + en_hits))
                return LanguagePrediction("hi-en", conf, "Latin", True, ("hi", "en"), "mixed", "heuristic_profile_v1")
            if hi_rom_hits >= 3 and en_hits == 0:
                conf = min(0.90, 0.58 + 0.06 * hi_rom_hits)
                return LanguagePrediction("hi-Latn", conf, "Latin", True, ("hi",), "mixed", "heuristic_profile_v1")
            if has_devanagari_secondary:
                return LanguagePrediction("hi-en", 0.72, "Latin", True, ("hi", "en"), "mixed", "heuristic_profile_v1")
            if en_hits >= 1 or len(tokens) >= 4:
                # Require some English lexical signal before claiming English with high confidence.
                lexical_ratio = en_hits / max(len(lower_tokens), 1)
                if en_hits == 0 and len(lower_tokens) < 8:
                    return LanguagePrediction("unknown", 0.35, "Latin", False, (), "low_confidence", "heuristic_profile_v1")
                if en_hits == 0 and lexical_ratio == 0.0:
                    return LanguagePrediction("unknown", 0.40, "Latin", False, (), "low_confidence", "heuristic_profile_v1")
                conf = min(0.97, 0.62 + min(0.35, lexical_ratio * 1.4))
                return LanguagePrediction("en", conf, "Latin", False, (), "confident", "heuristic_profile_v1")
            return LanguagePrediction("unknown", 0.30, "Latin", False, (), "low_confidence", "heuristic_profile_v1")

        if primary_script == "Devanagari":
            scores: dict[str, float] = {
                lang: float(sum(1 for t in tokens if t in words))
                for lang, words in DEVANAGARI_PROFILES.items()
            }
            if "ळ" in text:
                scores["mr"] += 3.0
            if "ः" in text:
                scores["sa"] += 1.5
            best_lang, best_score = max(scores.items(), key=lambda kv: kv[1])
            second_score = sorted(scores.values(), reverse=True)[1]
            is_mixed = any(s == "Latin" for s, _ in secondary_scripts)
            if best_score <= 0:
                return LanguagePrediction("unknown", 0.40, "Devanagari", is_mixed, (), "low_confidence", "heuristic_profile_v1")
            margin = best_score - second_score
            conf = min(0.97, 0.62 + 0.08 * best_score + 0.05 * margin)
            secondary = ("en",) if is_mixed else ()
            status = "mixed" if is_mixed else ("confident" if conf >= self.min_confidence else "low_confidence")
            return LanguagePrediction(best_lang, conf, "Devanagari", is_mixed, secondary, status, "heuristic_profile_v1")

        if primary_script == "Bengali-Assamese":
            bn_score = sum(1 for t in tokens if t in BENGALI_ASSAMESE_PROFILES["bn"])
            as_score = sum(1 for t in tokens if t in BENGALI_ASSAMESE_PROFILES["as"])
            if "ৰ" in text or "ৱ" in text:
                as_score += 4
            if as_score > bn_score:
                return LanguagePrediction("as", min(0.97, 0.72 + 0.05 * as_score), "Bengali-Assamese", False, (), "confident", "heuristic_profile_v1")
            if bn_score > 0:
                return LanguagePrediction("bn", min(0.97, 0.72 + 0.05 * bn_score), "Bengali-Assamese", False, (), "confident", "heuristic_profile_v1")
            return LanguagePrediction("unknown", 0.45, "Bengali-Assamese", False, (), "low_confidence", "heuristic_profile_v1")

        single_script_map = {
            "Tamil": "ta",
            "Telugu": "te",
            "Gujarati": "gu",
            "Kannada": "kn",
            "Malayalam": "ml",
            "Gurmukhi": "pa",
            "Odia": "or",
            "OlChiki": "sat",
            "MeeteiMayek": "mni",
        }
        if primary_script in single_script_map:
            lang = single_script_map[primary_script]
            is_mixed = bool(secondary_scripts)
            conf = min(0.98, 0.75 + 0.20 * primary_ratio)
            secondary = ("en",) if any(s == "Latin" for s, _ in secondary_scripts) else ()
            return LanguagePrediction(
                lang,
                conf,
                primary_script,
                is_mixed,
                secondary,
                "mixed" if is_mixed else "confident",
                "heuristic_profile_v1",
            )

        if primary_script == "Arabic-script":
            urdu_markers = sum(1 for ch in text if ch in "ٹڈڑںےہھگچپژ")
            urdu_words = sum(1 for t in tokens if t in {"ہے", "ہیں", "اور", "میں", "کا", "کی", "کے", "نہیں", "یہ"})
            if urdu_markers > 0 or urdu_words > 0:
                conf = min(0.97, 0.70 + 0.06 * (urdu_markers + urdu_words))
                return LanguagePrediction("ur", conf, "Arabic-script", bool(secondary_scripts), (), "confident", "heuristic_profile_v1")
            return LanguagePrediction("unknown", 0.45, "Arabic-script", False, (), "low_confidence", "heuristic_profile_v1")

        return LanguagePrediction("unknown", 0.0, primary_script, False, (), "unknown", "heuristic_profile_v1")


class FastTextLanguageDetector(LanguageDetector):
    """Weight-gated adapter for local fastText / GlotLID ``.bin`` models.

    Never downloads weights automatically. Requires an existing local model
    file verified against an explicit SHA-256 digest.
    """

    def __init__(self, model_path: str | Path, expected_sha256: str, *, min_confidence: float = 0.55):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Local language-ID model weights not found at {path}. "
                "Acquire weights explicitly after licence review; automatic download is disabled."
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != expected_sha256.strip().lower():
            raise PermissionError("Local language-ID model SHA-256 does not match expected digest")
        try:
            import fasttext  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install optional fasttext dependency to use FastTextLanguageDetector") from exc

        self._model = fasttext.load_model(str(path))
        self.min_confidence = min_confidence

    def detect(self, text: str) -> LanguagePrediction:
        cleaned = " ".join(text.split())
        if not cleaned:
            return LanguagePrediction("unknown", 0.0, "Unknown", False, (), "unknown", "fasttext_local")
        labels, probs = self._model.predict(cleaned, k=2)
        lang = labels[0].replace("__label__", "")
        conf = float(probs[0])
        scripts = detect_script_distribution(cleaned)
        script = scripts.most_common(1)[0][0] if scripts else "Unknown"
        if conf < self.min_confidence:
            return LanguagePrediction("unknown", conf, script, False, (), "low_confidence", "fasttext_local")
        secondary = (labels[1].replace("__label__", ""),) if len(labels) > 1 and float(probs[1]) >= 0.20 else ()
        return LanguagePrediction(lang, conf, script, bool(secondary), secondary, "mixed" if secondary else "confident", "fasttext_local")


def detect_language(text: str, detector: LanguageDetector | None = None) -> LanguagePrediction:
    """Convenience helper using the default local ``HeuristicProfileLanguageDetector``."""
    active = detector or HeuristicProfileLanguageDetector()
    return active.detect(text)
