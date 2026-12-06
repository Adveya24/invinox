# Language Identification

**Module:** `data/language_id.py`, **Tests:** `tests/test_language_id_and_balancing.py`

## Architecture

- `LanguageDetector` interface returning `LanguagePrediction(language, confidence, script, is_mixed, secondary_languages, status, detector)`.
- **`HeuristicProfileLanguageDetector` (built-in, zero external weights):** Combines Unicode script distributions, script-exclusive characters (e.g., Assamese `ৰ`/`ৱ`, Marathi `ळ`, Sanskrit visarga `ः`, Urdu Nastaliq letters), and Unicode-matra-preserving word profiles to separate:
  - Devanagari: Hindi (`hi`), Marathi (`mr`), Nepali (`ne`), Sanskrit (`sa`)
  - Bengali-Assamese: Bengali (`bn`), Assamese (`as`)
  - Other Indic scripts: Tamil (`ta`), Telugu (`te`), Gujarati (`gu`), Kannada (`kn`), Malayalam (`ml`), Punjabi (`pa`), Odia (`or`), Santali (`sat`), Manipuri (`mni`), Urdu (`ur`)
  - English (`en`) and **code-switched Hinglish (`hi-en` / `hi-Latn`, `is_mixed=True`)**.
- **Low-confidence safeguard:** Uncertain or noisy inputs return `language="unknown"` (`status="low_confidence"`), **never silently coerced to `"en"`**.
- **`FastTextLanguageDetector`:** Weight-gated local adapter for `lid.176.bin` (CC BY-SA 3.0) or GlotLID (Apache 2.0 + notices). Requires an existing local model file verified against `expected_sha256`; automatic downloads are disabled.
- **Optional `lingua-language-detector` (Apache 2.0):** Can be plugged via `LanguageDetector` without external weight downloads.
