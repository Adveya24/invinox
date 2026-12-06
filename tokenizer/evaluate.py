"""Tokenizer evaluation and fertility reporting for Invinox."""
from __future__ import annotations

from typing import Any

from tokenizers import Tokenizer

from tokenizer.build import SPECIAL_TOKENS


DEFAULT_EVAL_SAMPLES: dict[str, list[str]] = {
    "en": [
        "Invinox is an independently developed 3.087B parameter language model.",
        "Transformers compute causal attention over 4096-token context windows.",
    ],
    "hi": [
        "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है।",
    ],
    "mr": [
        "मराठी ही भारतातील एक समृद्ध आणि प्राचीन भाषा आहे.",
    ],
    "bn": [
        "বাংলা ভাষা ও সাহিত্য অত্যন্ত সমৃদ্ধ এবং প্রাচীন।",
    ],
    "ta": [
        "தமிழ் மொழி மிகவும் தொன்மையான பாரம்பரியத்தைக் கொண்டுள்ளது.",
    ],
    "te": [
        "తెలుగు భాష ద్రావిడ భాషా కుటుంబానికి చెందినది.",
    ],
    "ur": [
        "اردو زبان کی تاریخ برصغیر میں بہت قدیم ہے۔",
    ],
    "hi-en": [
        "Bhai aaj meeting 5pm par hai, please review the report aur send karna.",
    ],
    "code": [
        "def forward(input_ids):\n    return logits[:, :-1, :].contiguous()",
    ],
    "emoji_special": [
        "Alert: status OK ✅ 🚀 — currency ₹1,250 & €40 (v1.0)!",
    ],
    "whitespace_punctuation": [
        "Hello,\tworld!   Line two...\n\n\"Quoted\" — dash; [brackets] {braces}",
    ],
}


def evaluate_tokenizer(
    tokenizer: Tokenizer,
    samples_by_category: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Verify round-trip encoding, special tokens, ID bounds, and token fertility."""
    samples = samples_by_category or DEFAULT_EVAL_SAMPLES
    vocab_size = tokenizer.get_vocab_size()

    special_token_ids = {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}
    missing_special = [tok for tok, tid in special_token_ids.items() if tid is None]
    distinct_special = len({tid for tid in special_token_ids.values() if tid is not None}) == len(SPECIAL_TOKENS)

    bos_id = special_token_ids.get("<bos>")
    eos_id = special_token_ids.get("<eos>")

    fertility_by_category: dict[str, dict[str, Any]] = {}
    round_trip_failures: list[dict[str, str]] = []
    out_of_bounds_ids: int = 0
    unk_id = special_token_ids.get("<unk>")
    unk_occurrences = 0

    for category, texts in sorted(samples.items()):
        total_tokens = 0
        total_words = 0
        total_chars = 0
        total_bytes = 0
        passed = 0

        for sample in texts:
            enc = tokenizer.encode(sample)
            ids = enc.ids
            if any(tid < 0 or tid >= vocab_size for tid in ids):
                out_of_bounds_ids += 1
            if unk_id is not None:
                unk_occurrences += sum(1 for tid in ids if tid == unk_id)

            # Strip leading <bos> and trailing <eos> when counting content fertility.
            content_ids = list(ids)
            if content_ids and content_ids[0] == bos_id:
                content_ids = content_ids[1:]
            if content_ids and content_ids[-1] == eos_id:
                content_ids = content_ids[:-1]

            decoded = tokenizer.decode(ids, skip_special_tokens=True)
            # ByteLevel pre-tokenizer with add_prefix_space=True may prepend a single leading space.
            normalized_decoded = decoded[1:] if decoded.startswith(" ") and not sample.startswith(" ") else decoded
            if normalized_decoded == sample:
                passed += 1
            else:
                round_trip_failures.append({"category": category, "expected_len": str(len(sample)), "decoded_len": str(len(decoded))})

            total_tokens += len(content_ids)
            total_words += max(1, len(sample.split()))
            total_chars += max(1, len(sample))
            total_bytes += max(1, len(sample.encode("utf-8")))

        fertility_by_category[category] = {
            "samples": len(texts),
            "round_trip_passed": passed,
            "content_tokens": total_tokens,
            "tokens_per_word": round(total_tokens / max(total_words, 1), 4),
            "chars_per_token": round(total_chars / max(total_tokens, 1), 4),
            "tokens_per_utf8_byte": round(total_tokens / max(total_bytes, 1), 4),
        }

    # Test malformed / replacement char handling explicitly without raising.
    malformed_sample = "broken\ufffdutf8\x00null"
    malformed_ids = tokenizer.encode(malformed_sample).ids
    malformed_bounds_ok = all(0 <= tid < vocab_size for tid in malformed_ids)

    return {
        "vocab_size": vocab_size,
        "special_token_ids": special_token_ids,
        "missing_special_tokens": missing_special,
        "distinct_special_tokens": distinct_special,
        "id_bounds_valid": out_of_bounds_ids == 0 and malformed_bounds_ok,
        "unk_occurrences_on_byte_bpe": unk_occurrences,
        "round_trip_failures": round_trip_failures,
        "all_round_trips_passed": len(round_trip_failures) == 0,
        "fertility_by_category": fertility_by_category,
    }
