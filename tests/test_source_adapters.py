import unittest

from data.source_adapters import (
    ADAPTERS,
    get_adapter,
    list_adapters,
    normalize_text_record,
    validate_source_record,
)


EXPECTED_DATASETS = {
    "fineweb-edu",
    "wikipedia-dumps",
    "indiccorp-v2",
    "uci-sms-spam",
    "phishing-email-curated",
    "cisa-kev",
    "nist-nvd",
    "data-gov-in",
    "world-bank-open-data",
    "openstax",
    "project-gutenberg",
}


class SourceAdapterTests(unittest.TestCase):
    def test_all_eleven_registry_adapters_exist(self):
        self.assertEqual(set(ADAPTERS), EXPECTED_DATASETS)
        self.assertEqual(len(list_adapters()), 11)

    def test_unknown_adapter_fails_clearly(self):
        with self.assertRaises(KeyError):
            get_adapter("unknown-dataset")

    def test_fineweb_text_record_validates_and_normalizes(self):
        record = {"text": "A sufficiently long educational sentence.", "url": "https://example.org"}
        valid, errors = validate_source_record("fineweb-edu", record)
        self.assertTrue(valid, errors)
        result = normalize_text_record(
            "fineweb-edu",
            record,
            {"source_url": "https://example.org", "version": "commit:abc123", "license_id": "ODC-By"},
        )
        self.assertEqual(result["text"], record["text"])
        self.assertEqual(result["source"]["dataset_id"], "fineweb-edu")

    def test_sms_requires_text_and_label(self):
        valid, errors = validate_source_record(
            "uci-sms-spam", {"label": "spam", "text": "Claim your reward"}
        )
        self.assertTrue(valid, errors)
        valid, errors = validate_source_record(
            "uci-sms-spam", {"text": "Missing class label"}
        )
        self.assertFalse(valid)
        self.assertTrue(any("label" in item for item in errors))

    def test_phishing_requires_a_class_label(self):
        valid, errors = validate_source_record(
            "phishing-email-curated", {"body": "Suspicious email body", "class": "phishing"}
        )
        self.assertTrue(valid, errors)

    def test_cisa_requires_vulnerability_identity_description_and_date(self):
        record = {
            "cveID": "CVE-2026-12345",
            "shortDescription": "Example vulnerability description",
            "dateAdded": "2026-01-01",
        }
        valid, errors = validate_source_record("cisa-kev", record)
        self.assertTrue(valid, errors)

    def test_structured_retrieval_is_not_flattened_to_pretraining(self):
        with self.assertRaises(ValueError):
            normalize_text_record(
                "nist-nvd",
                {"cve": {"id": "CVE-2026-12345"}},
                {"source_url": "https://nvd.nist.gov"},
            )

    def test_invalid_record_shape_is_rejected(self):
        valid, errors = validate_source_record("fineweb-edu", "not an object")
        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_pretraining_roles_and_retrieval_roles_are_separate(self):
        self.assertTrue(get_adapter("fineweb-edu").pretraining_candidate)
        self.assertTrue(get_adapter("indiccorp-v2").pretraining_candidate)
        self.assertTrue(get_adapter("nist-nvd").structured_retrieval_only)
        self.assertTrue(get_adapter("world-bank-open-data").structured_retrieval_only)

    def test_pipeline_categories_and_holds_cover_all_eleven_sources(self):
        categories = {dataset_id: get_adapter(dataset_id).pipeline_category for dataset_id in EXPECTED_DATASETS}
        self.assertEqual(
            categories,
            {
                "fineweb-edu": "general_pretraining",
                "wikipedia-dumps": "general_pretraining",
                "indiccorp-v2": "general_pretraining",
                "uci-sms-spam": "specialist_classification",
                "phishing-email-curated": "specialist_classification",
                "cisa-kev": "structured_retrieval",
                "nist-nvd": "structured_retrieval",
                "data-gov-in": "structured_retrieval",
                "world-bank-open-data": "structured_retrieval",
                "openstax": "conditional_reference",
                "project-gutenberg": "conditional_reference",
            },
        )
        self.assertTrue(get_adapter("phishing-email-curated").privacy_hold)
        self.assertTrue(get_adapter("openstax").rights_hold)
        self.assertTrue(get_adapter("project-gutenberg").rights_hold)

        valid_gov, errors_gov = validate_source_record("data-gov-in", {"resource_id": "res-123"})
        self.assertTrue(valid_gov, errors_gov)
        invalid_gov, _ = validate_source_record("data-gov-in", {"title": "missing id"})
        self.assertFalse(invalid_gov)

        valid_wb, errors_wb = validate_source_record("world-bank-open-data", {"indicator_id": "NY.GDP.MKTP.CD"})
        self.assertTrue(valid_wb, errors_wb)
        invalid_wb, _ = validate_source_record("world-bank-open-data", {"value": 100})
        self.assertFalse(invalid_wb)


if __name__ == "__main__":
    unittest.main()
