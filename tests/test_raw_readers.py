import bz2
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.raw_readers import (
    iter_uci_sms_tsv,
    iter_wikipedia_xml,
    write_canonical_jsonl,
)
from scripts.read_dataset import main as read_dataset_main


SMS_METADATA = {
    "version": "synthetic-uci-fixture-v1",
    "license_id": "TEST-ONLY",
    "source_url": "https://example.invalid/uci-fixture",
    "terms_url": "https://example.invalid/terms",
}

WIKI_METADATA = {
    "version": "synthetic-wikimedia-fixture-v1",
    "license_id": "TEST-ONLY",
    "source_url": "https://example.invalid/wikipedia-fixture",
    "terms_url": "https://example.invalid/terms",
}


class RawReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_uci_tsv_reads_ham_spam_and_preserves_tabs_in_message(self):
        source = self.root / "SMSSpamCollection"
        source.write_text(
            "ham\tHello there\n"
            "spam\tClaim your prize\tcode 123\n",
            encoding="utf-8",
        )

        rows = list(iter_uci_sms_tsv(source, SMS_METADATA))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["labels"], {"class": "ham"})
        self.assertEqual(rows[0]["text"], "Hello there")
        self.assertEqual(rows[1]["labels"], {"class": "spam"})
        self.assertEqual(rows[1]["text"], "Claim your prize\tcode 123")
        self.assertEqual(rows[1]["source"]["record_id"], "line:2")
        self.assertEqual(rows[0]["source"]["version"], SMS_METADATA["version"])
        self.assertEqual(rows[0]["source"]["language"], "en")

    def test_uci_tsv_rejects_unknown_label_without_logging_message(self):
        source = self.root / "bad.tsv"
        source.write_text("junk\tprivate message body\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Unsupported UCI SMS label at line 1"):
            list(iter_uci_sms_tsv(source, SMS_METADATA))

    def test_uci_tsv_rejects_malformed_row(self):
        source = self.root / "bad.tsv"
        source.write_text("no-separator-here\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "expected a tab separator"):
            list(iter_uci_sms_tsv(source, SMS_METADATA))

    def test_uci_tsv_requires_immutable_metadata(self):
        source = self.root / "empty.tsv"
        source.write_text("", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "version"):
            list(iter_uci_sms_tsv(source, {"license_id": "TEST"}))

    def test_wikipedia_xml_uses_latest_revision_and_skips_non_main_and_redirects(self):
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page>
    <title>Example Article</title><ns>0</ns><id>10</id>
    <revision><id>100</id><model>wikitext</model><text>Old version</text></revision>
    <revision><id>101</id><model>wikitext</model><text>Latest version</text></revision>
  </page>
  <page>
    <title>Talk:Example Article</title><ns>1</ns><id>11</id>
    <revision><id>102</id><text>Talk page text</text></revision>
  </page>
  <page>
    <title>Redirect Page</title><ns>0</ns><id>12</id>
    <redirect title="Example Article"/>
    <revision><id>103</id><text>#REDIRECT [[Example Article]]</text></revision>
  </page>
</mediawiki>
"""
        source = self.root / "enwiki.xml"
        source.write_text(xml, encoding="utf-8")

        rows = list(iter_wikipedia_xml(source, WIKI_METADATA, wiki_code="enwiki"))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], "Latest version")
        self.assertEqual(rows[0]["labels"], {})
        self.assertEqual(rows[0]["source"]["record_id"], "10:101")
        self.assertEqual(rows[0]["source"]["page_title"], "Example Article")
        self.assertEqual(rows[0]["source"]["page_namespace"], 0)
        self.assertEqual(rows[0]["source"]["language"], "en")
        self.assertEqual(
            rows[0]["source"]["source_url"],
            "https://en.wikipedia.org/wiki/Example_Article",
        )

    def test_wikipedia_xml_supports_main_slot_and_bzip2(self):
        xml = b"""<mediawiki>
  <page><title>Slot Article</title><ns>0</ns><id>20</id>
    <revision><id>201</id><slots><slot role="main">
      <model>wikitext</model><text>Slot based content</text>
    </slot></slots></revision>
  </page>
</mediawiki>"""
        source = self.root / "enwiki.xml.bz2"
        source.write_bytes(bz2.compress(xml))

        rows = list(iter_wikipedia_xml(source, WIKI_METADATA, wiki_code="enwiki"))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], "Slot based content")
        self.assertEqual(rows[0]["source"]["content_model"], "wikitext")
        self.assertEqual(rows[0]["source"]["text_state"], "raw_wikitext")

    def test_wikipedia_options_can_include_non_main_namespace_and_redirects(self):
        source = self.root / "enwiki.xml"
        source.write_text(
            """<mediawiki>
<page><title>Talk:Example</title><ns>1</ns><id>1</id>
<revision><id>2</id><text>Talk text</text></revision></page>
<page><title>Redirect</title><ns>0</ns><id>3</id><redirect title="Target"/>
<revision><id>4</id><text>Redirect text</text></revision></page>
</mediawiki>""",
            encoding="utf-8",
        )

        rows = list(
            iter_wikipedia_xml(
                source,
                WIKI_METADATA,
                wiki_code="enwiki",
                include_non_main_namespace=True,
                include_redirects=True,
            )
        )
        self.assertEqual([row["source"]["page_id"] for row in rows], ["1", "3"])

    def test_wikipedia_rejects_invalid_wiki_code_and_page_limit(self):
        source = self.root / "enwiki.xml"
        source.write_text("<mediawiki/>", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "wiki_code"):
            list(iter_wikipedia_xml(source, WIKI_METADATA, wiki_code="en"))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            list(iter_wikipedia_xml(source, WIKI_METADATA, wiki_code="enwiki", max_pages=0))

    def test_canonical_jsonl_writer_is_atomic_and_does_not_overwrite(self):
        output = self.root / "canonical.jsonl"
        records = list(
            iter_uci_sms_tsv(
                self._write_sms_fixture(),
                SMS_METADATA,
            )
        )
        count = write_canonical_jsonl(records, output)
        self.assertEqual(count, 2)
        parsed = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(parsed), 2)
        self.assertFalse(output.with_name(output.name + ".partial").exists())
        with self.assertRaises(FileExistsError):
            write_canonical_jsonl(records, output)

    def _write_sms_fixture(self):
        source = self.root / "writer-fixture.tsv"
        source.write_text("ham\tHello\nspam\tOffer\n", encoding="utf-8")
        return source

    def test_reader_cli_checks_registry_before_opening_input(self):
        with patch(
            "sys.argv",
            [
                "read_dataset.py",
                "--dataset-id",
                "uci-sms-spam",
                "--input",
                str(self.root / "does-not-exist.tsv"),
                "--manifest",
                str(self.root / "does-not-exist-manifest.json"),
                "--output",
                str(self.root / "out.jsonl"),
            ],
        ):
            with self.assertRaises(PermissionError):
                read_dataset_main()

    def test_reader_cli_accepts_approved_fixture_with_verified_manifest_for_uci_and_wikipedia(self):
        tsv = self.root / "SMSSpamCollection"
        tsv.write_text("ham\tSynthetic test message\n", encoding="utf-8")
        tsv_bytes = tsv.read_bytes()
        manifest_path = self.root / "sms-manifest.json"
        manifest_path.write_text(
            json.dumps({
                "schema_version": 1,
                "dataset_id": "uci-sms-spam",
                "source_version": SMS_METADATA["version"],
                "source_file_selection": "SMSSpamCollection",
                "files": [{
                    "path": "SMSSpamCollection",
                    "size_bytes": len(tsv_bytes),
                    "sha256": hashlib.sha256(tsv_bytes).hexdigest(),
                }],
            }) + "\n",
            encoding="utf-8",
        )
        approved_sms = {
            "id": "uci-sms-spam",
            "source_version_pin": SMS_METADATA["version"],
            "source_file_selection": "SMSSpamCollection",
            "source_url": SMS_METADATA["source_url"],
            "terms_url": SMS_METADATA["terms_url"],
            "license_id": SMS_METADATA["license_id"],
            "files_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }
        out_sms = self.root / "sms.canonical.jsonl"
        with patch("scripts.read_dataset.require_ingestion_authorized", return_value=approved_sms):
            with patch(
                "sys.argv",
                [
                    "read_dataset.py",
                    "--dataset-id",
                    "uci-sms-spam",
                    "--input",
                    str(tsv),
                    "--manifest",
                    str(manifest_path),
                    "--output",
                    str(out_sms),
                ],
            ):
                read_dataset_main()
        sms_rows = [json.loads(line) for line in out_sms.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(sms_rows), 1)
        self.assertEqual(sms_rows[0]["labels"], {"class": "ham"})

        xml_path = self.root / "hiwiki.xml"
        xml_path.write_text(
            "<mediawiki><page><title>भारत</title><ns>0</ns><id>1</id>"
            "<revision><id>2</id><model>wikitext</model><text>'''भारत'''</text></revision>"
            "</page></mediawiki>",
            encoding="utf-8",
        )
        xml_bytes = xml_path.read_bytes()
        wiki_manifest = self.root / "wiki-manifest.json"
        wiki_manifest.write_text(
            json.dumps({
                "schema_version": 1,
                "dataset_id": "wikipedia-dumps",
                "source_version": WIKI_METADATA["version"],
                "source_file_selection": "hiwiki.xml",
                "files": [{
                    "path": "hiwiki.xml",
                    "size_bytes": len(xml_bytes),
                    "sha256": hashlib.sha256(xml_bytes).hexdigest(),
                }],
            }) + "\n",
            encoding="utf-8",
        )
        approved_wiki = {
            "id": "wikipedia-dumps",
            "source_version_pin": WIKI_METADATA["version"],
            "source_file_selection": "hiwiki.xml",
            "source_url": WIKI_METADATA["source_url"],
            "terms_url": WIKI_METADATA["terms_url"],
            "license_id": WIKI_METADATA["license_id"],
            "files_manifest_sha256": hashlib.sha256(wiki_manifest.read_bytes()).hexdigest(),
        }
        out_wiki = self.root / "hiwiki.canonical.jsonl"
        with patch("scripts.read_dataset.require_ingestion_authorized", return_value=approved_wiki):
            with patch(
                "sys.argv",
                [
                    "read_dataset.py",
                    "--dataset-id",
                    "wikipedia-dumps",
                    "--wiki-code",
                    "hiwiki",
                    "--input",
                    str(xml_path),
                    "--manifest",
                    str(wiki_manifest),
                    "--output",
                    str(out_wiki),
                ],
            ):
                read_dataset_main()
        wiki_rows = [json.loads(line) for line in out_wiki.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(wiki_rows), 1)
        self.assertEqual(wiki_rows[0]["source"]["text_state"], "raw_wikitext")
        self.assertEqual(wiki_rows[0]["source"]["language"], "hi")


if __name__ == "__main__":
    unittest.main()
