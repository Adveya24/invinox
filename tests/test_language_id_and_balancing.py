import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.language_balancing import (
    BalancingConfig,
    compute_language_balancing_report,
    sample_balanced_training_records,
)
from data.language_id import (
    FastTextLanguageDetector,
    HeuristicProfileLanguageDetector,
    detect_language,
)
from scripts.analyze_languages import main as analyze_languages_main


class LanguageIDAndBalancingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_detects_indic_languages_english_hinglish_and_unknown(self):
        samples = {
            "hi": "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है और यह विकास का मुख्य आधार है।",
            "mr": "मराठी ही भारतातील एक समृद्ध भाषा असून ती प्रामुख्याने महाराष्ट्र राज्यात बोलली जाते आणि तिचे साहित्य मोठे आहे.",
            "ne": "नेपालको इतिहास र संस्कृति अत्यन्त समृद्ध छ र यहाँ अनेक भाषाहरू बोलिन्छन्।",
            "sa": "भारतदेशस्य संस्कृतिः अतीव प्राचीना अस्ति इति सर्वे विद्वांसः वदन्ति तथा च वेदाः अस्य आधारः सन्ति।",
            "bn": "বাংলা ভাষা এবং সাহিত্য অত্যন্ত সমৃদ্ধ এবং এটি বহু মানুষের মাতৃভাষা।",
            "as": "অসমীয়া ভাষা আৰু সাহিত্য অতি চহকী আৰু ই অসমৰ ৰাজ্যিক ভাষা হয়।",
            "ta": "தமிழ் மொழி மிகவும் தொன்மையானதும் வளமானதும் ஆகும்.",
            "te": "తెలుగు భాష ద్రావిడ భాషా కుటుంబానికి చెందిన మధురమైన భాష.",
            "gu": "ગુજરાતી ભાષા અને સાહિત্য ભારતની સમૃદ્ધ સાંস্কৃতিক પરંপராનો એક ભાગ છે.",
            "kn": "ಕನ್ನಡ ಭಾಷೆಯು ದಕ್ಷಿಣ ಭಾರತದ ಪ್ರಮುಖ ಮತ್ತು ಪ್ರಾಚೀನ ಭಾಷೆಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ.",
            "ml": "മലയാളം കേരളത്തിലെ പ്രധാനപ്പെട്ട ദ്രാവിഡ ഭാഷയാണ്.",
            "pa": "ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਭਾਰਤ ਅਤੇ ਪਾਕਿਸਤਾਨ ਵਿੱਚ ਬੋਲੀ ਜਾਣ ਵਾਲੀ ਪ੍ਰਮੁੱਖ ਭਾਸ਼ਾ ਹੈ।",
            "or": "ଓଡ଼ିଆ ଭାଷା ଭାରତର ଏକ ପ୍ରାଚୀନ ଶାସ୍ତ୍ରୀୟ ଭାଷା ଅଟେ।",
            "ur": "اردو زبان کی تاریخ برصغیر میں بہت قدیم ہے اور اس کا ادب نہایت وسیع ہے۔",
            "en": "The transformer architecture uses multi-head attention and feed-forward layers to model sequence data.",
        }
        detector = HeuristicProfileLanguageDetector()
        for expected_lang, text in samples.items():
            pred = detector.detect(text)
            self.assertEqual(pred.language, expected_lang, f"Failed for {expected_lang}: {pred}")
            self.assertGreaterEqual(pred.confidence, 0.55)

        hinglish = detect_language("Bhai aaj meeting kya time hai, please send the report aur paise bhi.")
        self.assertEqual(hinglish.language, "hi-en")
        self.assertTrue(hinglish.is_mixed)
        self.assertEqual(hinglish.status, "mixed")

        # Low-confidence / unknown inputs must NEVER silently become English.
        unknown = detect_language("12345 ??? !!!")
        self.assertEqual(unknown.language, "unknown")
        self.assertEqual(unknown.status, "low_confidence")

        gibberish_latin = detect_language("zxqv plmk jnbt")
        self.assertEqual(gibberish_latin.language, "unknown")
        self.assertNotEqual(gibberish_latin.language, "en")

    def test_fasttext_gate_requires_local_verified_weights_and_never_downloads(self):
        with self.assertRaises(FileNotFoundError):
            FastTextLanguageDetector(self.root / "missing_lid.176.bin", "0" * 64)

    def test_language_balancing_preserves_natural_counts_and_val_test_distributions(self):
        train_file = self.root / "train.jsonl"
        val_file = self.root / "validation.jsonl"
        en_text = "This is a standard English educational sentence about physics and chemistry with many words."
        ta_text = "தமிழ் இலக்கியம் மிகவும் தொன்மையான பாரம்பரியத்தைக் கொண்டுள்ளது மற்றும் பண்பாட்டில் முக்கியமானது."

        train_rows = [
            {"text": en_text, "labels": {}, "source": {"dataset_id": "fineweb-edu", "record_id": f"e{i}"}}
            for i in range(10)
        ] + [
            {"text": ta_text, "labels": {}, "source": {"dataset_id": "indiccorp-v2", "record_id": "t1"}}
        ]
        val_rows = [
            {"text": en_text, "labels": {}, "source": {"dataset_id": "fineweb-edu", "record_id": "ve1"}},
            {"text": ta_text, "labels": {}, "source": {"dataset_id": "indiccorp-v2", "record_id": "vt1"}},
        ]
        train_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
        val_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

        cfg = BalancingConfig(alpha=0.5, max_upsample_factor=4.0)
        report = compute_language_balancing_report([train_file, val_file], config=cfg)

        self.assertEqual(report["natural_documents_per_language"], {"en": 11, "ta": 2})
        self.assertGreater(report["sampling_multipliers"]["ta"], report["sampling_multipliers"]["en"])
        self.assertEqual(report["split_distributions_unresampled"]["validation"], {"en": 1, "ta": 1})
        self.assertGreater(
            report["effective_expected_training_distribution"]["ta"],
            2.0 / 13.0,
        )

        # Sampled training set upsamples Tamil while keeping validation separate.
        tagged_train = []
        for r in train_rows:
            lang = "en" if r["source"]["dataset_id"] == "fineweb-edu" else "ta"
            tagged_train.append({**r, "source": {**r["source"], "detected_language": lang}})
        sampled = sample_balanced_training_records(tagged_train, report, config=cfg)
        self.assertGreaterEqual(len(sampled), len(tagged_train))

        with patch(
            "sys.argv",
            [
                "analyze_languages.py",
                "--dataset-id",
                "indiccorp-v2",
                "--input",
                str(train_file),
                "--output",
                str(self.root / "report.json"),
            ],
        ):
            with self.assertRaises(PermissionError):
                analyze_languages_main()


if __name__ == "__main__":
    unittest.main()
