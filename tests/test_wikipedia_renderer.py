import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MWP_AVAILABLE = importlib.util.find_spec("mwparserfromhell") is not None

from data.preparation import prepare_normalized_jsonl
from data.raw_readers import iter_wikipedia_xml, write_canonical_jsonl
from data.wikipedia_renderer import (
    render_wikipedia_jsonl,
    render_wikipedia_record,
    render_wikitext,
)
from scripts.render_wikipedia import main as render_wikipedia_main


WIKI_METADATA = {
    "version": "synthetic-wikimedia-fixture-20261201",
    "license_id": "CC BY-SA 4.0 and GFDL (synthetic test fixture)",
    "source_url": "https://example.invalid/wikimedia",
    "terms_url": "https://example.invalid/terms",
}


@unittest.skipUnless(MWP_AVAILABLE, "Install requirements-wikipedia.txt for Wikipedia AST renderer tests")
class WikipediaRendererTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_renders_english_hindi_and_marathi_xml_to_training_ready_text(self):
        en_xml = """<?xml version="1.0" encoding="UTF-8"?>
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page>
    <title>Photosynthesis</title><ns>0</ns><id>101</id>
    <revision><id>9001</id><model>wikitext</model><text>{{Short description|Biological process}}
{{Infobox biological process
| name = Photosynthesis
| image = Leaf.svg
}}
'''Photosynthesis''' is a biological [[biochemistry|biochemical]] process used by [[plant]]s and [[algae]] to convert light energy into chemical energy.&lt;ref name="campbell"&gt;{{cite book|title=Biology|year=2020}}&lt;/ref&gt;

== Mechanism ==
In oxygenic photosynthesis, water and carbon dioxide produce carbohydrates&amp;mdash;specifically glucose&amp;nbsp;molecules&amp;mdash;and oxygen.&lt;ref&gt;{{cite journal|title=Light reactions}}&lt;/ref&gt;
* Light-dependent reactions occur in thylakoid membranes.
* The [[Calvin cycle]] fixes carbon in the stroma.

{| class="wikitable"
|-
! Stage !! Location
|-
| Light reaction || Thylakoid
|}

[[File:Photosynthesis.svg|thumb|Diagram]]
[[Category:Biochemistry]]
[[hi:प्रकाश संश्लेषण]]
{{Navbox|title=Metabolism|list1=[[Respiration]]}}
&lt;!-- internal editor note --&gt;
__NOTOC__
</text></revision>
  </page>
</mediawiki>"""

        hi_xml = """<?xml version="1.0" encoding="UTF-8"?>
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page>
    <title>प्रकाश संश्लेषण</title><ns>0</ns><id>202</id>
    <revision><id>9002</id><model>wikitext</model><text>{{ज्ञानसंदूक|नाम=प्रकाश संश्लेषण}}
'''प्रकाश संश्लेषण''' वह जैव-रासायनिक प्रक्रिया है जिसके द्वारा हरे [[पौधे]] सूर्य के प्रकाश की ऊर्जा का उपयोग करके भोजन बनाते हैं।&lt;ref&gt;{{cite web|url=https://example.invalid}}&lt;/ref&gt;

== प्रक्रिया ==
इस प्रक्रिया में कार्बन डाइऑक्साइड और जल मिलकर [[ग्लूकोज़]] तथा ऑक्सीजन का निर्माण करते हैं।
[[चित्र:Leaf_hi.png|thumb|पत्ती]]
[[श्रेणी:जीव विज्ञान]]
[[mr:प्रकाशसंश्लेषण]]
</text></revision>
  </page>
</mediawiki>"""

        mr_xml = """<?xml version="1.0" encoding="UTF-8"?>
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page>
    <title>प्रकाशसंश्लेषण</title><ns>0</ns><id>303</id>
    <revision><id>9003</id><model>wikitext</model><text>{{माहितीचौकट|नाव=प्रकाशसंश्लेषण}}
'''प्रकाशसंश्लेषण''' ही अशी रासायनिक प्रक्रिया आहे ज्याद्वारे हिरव्या [[वनस्पती]] सूर्यप्रकाशाच्या मदतीने अन्न तयार करतात.&lt;ref&gt;{{संदर्भ|शीर्षक=वनस्पतीशास्त्र}}&lt;/ref&gt;

== महत्त्व ==
पृथ्वीवरील सर्व सजीवांसाठी [[ऑक्सिजन]] आणि अन्नाचा हा मुख्य स्रोत आहे.
[[फाइल:Marathi_leaf.png|thumb|चित्र]]
[[वर्ग:जीवशास्त्र]]
[[en:Photosynthesis]]
</text></revision>
  </page>
</mediawiki>"""

        en_path = self.root / "enwiki.xml"
        hi_path = self.root / "hiwiki.xml"
        mr_path = self.root / "mrwiki.xml"
        en_path.write_text(en_xml, encoding="utf-8")
        hi_path.write_text(hi_xml, encoding="utf-8")
        mr_path.write_text(mr_xml, encoding="utf-8")

        raw_records = (
            list(iter_wikipedia_xml(en_path, WIKI_METADATA, wiki_code="enwiki"))
            + list(iter_wikipedia_xml(hi_path, WIKI_METADATA, wiki_code="hiwiki"))
            + list(iter_wikipedia_xml(mr_path, WIKI_METADATA, wiki_code="mrwiki"))
        )
        self.assertEqual(len(raw_records), 3)
        for rec in raw_records:
            self.assertEqual(rec["source"]["text_state"], "raw_wikitext")

        raw_jsonl = self.root / "wiki.raw.jsonl"
        write_canonical_jsonl(raw_records, raw_jsonl)

        # Raw wikitext MUST still be rejected by preparation engine.
        rejected_prep = prepare_normalized_jsonl(
            raw_jsonl,
            self.root / "prep-raw",
            "wikipedia-dumps",
            "pretraining",
            source_version=WIKI_METADATA["version"],
        )
        self.assertEqual(rejected_prep["accepted_unique"], 0)
        self.assertEqual(rejected_prep["rejection_reasons"]["source_text_not_training_ready"], 3)

        # Render raw wikitext into training-ready text.
        rendered_jsonl = self.root / "wiki.rendered.jsonl"
        render_stats = render_wikipedia_jsonl(raw_jsonl, rendered_jsonl, min_chars=40)
        self.assertEqual(render_stats["input_records"], 3)
        self.assertEqual(render_stats["rendered_accepted"], 3)
        self.assertEqual(render_stats["rejected"], 0)
        self.assertEqual(render_stats["language_counts"], {"en": 1, "hi": 1, "mr": 1})

        rendered_rows = [
            json.loads(line) for line in rendered_jsonl.read_text(encoding="utf-8").splitlines()
        ]
        by_lang = {row["source"]["language"]: row for row in rendered_rows}

        en_row = by_lang["en"]
        self.assertEqual(en_row["source"]["page_title"], "Photosynthesis")
        self.assertEqual(en_row["source"]["page_id"], "101")
        self.assertEqual(en_row["source"]["revision_id"], "9001")
        self.assertEqual(en_row["source"]["license_id"], WIKI_METADATA["license_id"])
        self.assertEqual(en_row["source"]["text_state"], "rendered_plain_text")
        self.assertIn("Mechanism", en_row["text"])
        self.assertIn("biochemical process used by plants and algae", en_row["text"])
        self.assertIn("Calvin cycle", en_row["text"])
        self.assertIn("—specifically glucose molecules—", en_row["text"])
        for forbidden in (
            "Infobox", "Navbox", "Short description", "campbell",
            "wikitable", "Thylakoid", "Biochemistry", "Diagram",
            "internal editor note", "__NOTOC__", "{{", "[[", "<ref",
        ):
            self.assertNotIn(forbidden, en_row["text"])
        self.assertIn("removed_templates", en_row["source"]["transformations_applied"])
        self.assertIn("removed_references", en_row["source"]["transformations_applied"])
        self.assertIn("removed_tables", en_row["source"]["transformations_applied"])
        self.assertIn("rendered_headings", en_row["source"]["transformations_applied"])
        self.assertIn("rendered_wikilinks", en_row["source"]["transformations_applied"])

        hi_row = by_lang["hi"]
        self.assertEqual(hi_row["source"]["page_id"], "202")
        self.assertEqual(hi_row["source"]["revision_id"], "9002")
        self.assertIn("प्रकाश संश्लेषण वह जैव-रासायनिक प्रक्रिया है", hi_row["text"])
        self.assertIn("ग्लूकोज़", hi_row["text"])
        self.assertNotIn("ज्ञानसंदूक", hi_row["text"])
        self.assertNotIn("श्रेणी", hi_row["text"])

        mr_row = by_lang["mr"]
        self.assertEqual(mr_row["source"]["page_id"], "303")
        self.assertEqual(mr_row["source"]["revision_id"], "9003")
        self.assertIn("प्रकाशसंश्लेषण ही अशी रासायनिक प्रक्रिया आहे", mr_row["text"])
        self.assertIn("ऑक्सिजन", mr_row["text"])
        self.assertNotIn("माहितीचौकट", mr_row["text"])
        self.assertNotIn("वर्ग", mr_row["text"])

        # Rendered JSONL enters preparation cleanly.
        prep_stats = prepare_normalized_jsonl(
            rendered_jsonl,
            self.root / "prep-rendered",
            "wikipedia-dumps",
            "pretraining",
            source_version=WIKI_METADATA["version"],
        )
        self.assertEqual(prep_stats["accepted_unique"], 3)
        self.assertEqual(prep_stats["language_counts"], {"en": 1, "hi": 1, "mr": 1})
        self.assertEqual(prep_stats["script_counts"], {"Devanagari": 2, "Latin": 1})

    def test_rejects_malformed_suspicious_and_non_wikitext_records(self):
        # Unclosed template / residual markup
        bad_template = render_wikitext(
            "This article has broken {{unclosed template syntax inside sufficient text length."
        )
        self.assertFalse(bad_template.accepted)
        self.assertEqual(bad_template.rejection_reason, "residual_template_markup")

        bad_link = render_wikitext(
            "Broken [[wikilink remains unclosed across a sufficiently long text paragraph."
        )
        self.assertFalse(bad_link.accepted)
        self.assertEqual(bad_link.rejection_reason, "residual_wikilink_markup")

        redirect = render_wikitext("#REDIRECT [[Target Page]] with trailing text")
        self.assertFalse(redirect.accepted)
        self.assertEqual(redirect.rejection_reason, "redirect_stub")

        template_only = render_wikitext("{{Infobox|a=1|b=2}}{{Navbox|x=y}}[[Category:Test]]")
        self.assertFalse(template_only.accepted)
        self.assertEqual(template_only.rejection_reason, "empty_after_rendering")

        debris = render_wikitext(
            "Summary title\n| population = 123456\n| area = 7890 square kilometers of land\n| capital = Example"
        )
        self.assertFalse(debris.accepted)
        self.assertEqual(debris.rejection_reason, "residual_template_parameters")

        css_record = {
            "text": ".infobox { color: red; } /* long enough stylesheet body for testing */",
            "labels": {},
            "source": {
                "dataset_id": "wikipedia-dumps",
                "record_id": "1:2",
                "page_id": "1",
                "revision_id": "2",
                "page_title": "MediaWiki:Common.css",
                "language": "en",
                "version": WIKI_METADATA["version"],
                "license_id": WIKI_METADATA["license_id"],
                "content_model": "css",
                "text_state": "raw_wikitext",
            },
        }
        rendered, reason = render_wikipedia_record(css_record)
        self.assertIsNone(rendered)
        self.assertEqual(reason, "unsupported_content_model")

        unclosed_div = render_wikitext(
            'Valid prose <div class="navbox">broken unclosed div tag with enough characters here.'
        )
        self.assertFalse(unclosed_div.accepted)
        self.assertEqual(unclosed_div.rejection_reason, "residual_html_or_tag_markup")

        unclosed_gallery = render_wikitext(
            "Valid prose <gallery>File:A.jpg|Caption without closing gallery tag and enough text."
        )
        self.assertFalse(unclosed_gallery.accepted)
        self.assertEqual(unclosed_gallery.rejection_reason, "residual_html_or_tag_markup")

        unclosed_heading = render_wikitext(
            "== Broken heading\nValid paragraph text that is long enough to satisfy minimum length."
        )
        self.assertFalse(unclosed_heading.accepted)
        self.assertEqual(unclosed_heading.rejection_reason, "residual_heading_markup")

        deep_nested = "[[a|" * 70 + "core text" + "]]" * 70
        nested_result = render_wikitext(deep_nested, min_chars=5)
        self.assertFalse(nested_result.accepted)
        self.assertEqual(nested_result.rejection_reason, "excessive_wikitext_nesting")

        mismatched_version = {
            "text": "'''Pune''' is a major city in [[Maharashtra]], [[India]], known for education and research.",
            "labels": {},
            "source": {
                "dataset_id": "wikipedia-dumps",
                "record_id": "55:550",
                "page_id": "55",
                "revision_id": "550",
                "page_title": "Pune",
                "language": "en",
                "version": "different-dump-date",
                "license_id": WIKI_METADATA["license_id"],
                "content_model": "wikitext",
                "text_state": "raw_wikitext",
            },
        }
        rendered_v, reason_v = render_wikipedia_record(
            mismatched_version,
            source_version=WIKI_METADATA["version"],
        )
        self.assertIsNone(rendered_v)
        self.assertEqual(reason_v, "source_version_mismatch")

    def test_render_wikipedia_cli_checks_registry_gate_before_reading(self):
        raw_jsonl = self.root / "raw.jsonl"
        out_jsonl = self.root / "rendered.jsonl"
        with patch(
            "sys.argv",
            [
                "render_wikipedia.py",
                "--input",
                str(raw_jsonl),
                "--output",
                str(out_jsonl),
            ],
        ):
            with self.assertRaises(PermissionError):
                render_wikipedia_main()
        self.assertFalse(out_jsonl.exists())

        raw_record = {
            "text": "'''Pune''' is a major city in [[Maharashtra]], [[India]], known for education and research.",
            "labels": {},
            "source": {
                "dataset_id": "wikipedia-dumps",
                "record_id": "55:550",
                "page_id": "55",
                "revision_id": "550",
                "page_title": "Pune",
                "language": "en",
                "version": WIKI_METADATA["version"],
                "license_id": WIKI_METADATA["license_id"],
                "content_model": "wikitext",
                "text_state": "raw_wikitext",
            },
        }
        write_canonical_jsonl([raw_record], raw_jsonl)
        approved_item = {
            "id": "wikipedia-dumps",
            "source_version_pin": WIKI_METADATA["version"],
        }
        with patch("scripts.render_wikipedia.require_ingestion_authorized", return_value=approved_item):
            with patch(
                "sys.argv",
                [
                    "render_wikipedia.py",
                    "--input",
                    str(raw_jsonl),
                    "--output",
                    str(out_jsonl),
                ],
            ):
                render_wikipedia_main()

        rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"]["text_state"], "rendered_plain_text")

        # Mismatched source version in input JSONL must be rejected by the CLI.
        bad_raw = self.root / "bad_version.jsonl"
        bad_out = self.root / "bad_rendered.jsonl"
        bad_record = dict(raw_record)
        bad_record["source"] = dict(raw_record["source"], version="stale-dump-20250101")
        write_canonical_jsonl([bad_record], bad_raw)
        with patch("scripts.render_wikipedia.require_ingestion_authorized", return_value=approved_item):
            with patch(
                "sys.argv",
                [
                    "render_wikipedia.py",
                    "--input",
                    str(bad_raw),
                    "--output",
                    str(bad_out),
                ],
            ):
                render_wikipedia_main()
        self.assertEqual(bad_out.read_text(encoding="utf-8"), "")
        summary = json.loads(bad_out.with_suffix(".render_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["rejection_reasons"], {"source_version_mismatch": 1})


if __name__ == "__main__":
    unittest.main()
