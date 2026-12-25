"""Unit tests for ts_tools (run: python -m unittest test_ts_tools -v, from this folder)."""

import json
import os
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

import ts_tools

SAMPLE_TS = """<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE TS>
<TS version="2.1" language="vi" sourcelanguage="en">
<context>
    <name>qSlicerMainWindow</name>
    <message>
        <source>&amp;File</source>
        <translation type="unfinished"></translation>
    </message>
    <message>
        <source>Loaded %1 of %2 files</source>
        <translation type="unfinished"></translation>
    </message>
</context>
<context>
    <name>SegmentEditorEffects.SegmentEditorThresholdEffect</name>
    <message>
        <source>&lt;b&gt;Threshold&lt;/b&gt; for {name}</source>
        <comment>effect</comment>
        <translation type="unfinished"></translation>
    </message>
    <message numerus="yes">
        <source>%n segment(s)</source>
        <translation type="unfinished"><numerusform></numerusform></translation>
    </message>
</context>
<context>
    <name>qSlicerLoadableModuleTemplateModule</name>
    <message>
        <source>Template text</source>
        <translation>Đã có sẵn</translation>
    </message>
</context>
</TS>
"""


class TierTests(unittest.TestCase):
    def test_main_window_is_tier_one(self):
        self.assertEqual(ts_tools.tier_of("qSlicerMainWindow"), "t1_giao_dien")

    def test_segment_editor_effect_is_tumour_tier(self):
        self.assertEqual(ts_tools.tier_of("SegmentEditorEffects.SegmentEditorThresholdEffect"), "t2_u_nao")

    def test_templates_are_developer_tier(self):
        self.assertEqual(ts_tools.tier_of("qSlicerLoadableModuleTemplateModule"), "t4_lap_trinh")

    def test_unknown_context_falls_back(self):
        self.assertEqual(ts_tools.tier_of("Endoscopy"), "t3_khac")

    def test_segment_editor_is_translated_before_cli_help(self):
        self.assertLess(ts_tools.sub_priority("SegmentEditorEffects.SegmentEditorThresholdEffect"),
                        ts_tools.sub_priority("qSlicerVolumesModuleWidget"))
        self.assertLess(ts_tools.sub_priority("qSlicerVolumesModuleWidget"),
                        ts_tools.sub_priority("CLI_BRAINSFit"))
        self.assertLess(ts_tools.sub_priority("qSlicerSequencesModuleWidget"),
                        ts_tools.sub_priority("CLI_BRAINSFit"))


class PlaceholderTests(unittest.TestCase):
    def test_clean_translation_passes(self):
        self.assertEqual(ts_tools.placeholder_problems("Loaded %1 of %2 files", "Đã nạp %1/%2 tệp"), [])

    def test_missing_percent_placeholder_is_rejected(self):
        self.assertTrue(ts_tools.placeholder_problems("Loaded %1 of %2 files", "Đã nạp %1 tệp"))

    def test_lost_accelerator_is_rejected(self):
        self.assertTrue(ts_tools.placeholder_problems("&File", "Tệp"))

    def test_double_ampersand_is_not_an_accelerator(self):
        self.assertEqual(ts_tools.placeholder_problems("R&&D", "Nghiên cứu"), [])

    def test_html_tags_must_match(self):
        self.assertTrue(ts_tools.placeholder_problems("<b>Threshold</b>", "Ngưỡng"))
        self.assertEqual(ts_tools.placeholder_problems("<b>Threshold</b>", "<b>Ngưỡng</b>"), [])

    def test_python_format_fields_must_match(self):
        self.assertTrue(ts_tools.placeholder_problems("for {name}", "cho {ten}"))

    def test_empty_translation_is_rejected(self):
        self.assertTrue(ts_tools.placeholder_problems("Apply", "  "))


class SplitBuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="ts_tools_test_")
        self.ts = os.path.join(self.tmp, "in.ts")
        with open(self.ts, "w", encoding="utf-8") as fh:
            fh.write(SAMPLE_TS)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _ids(self):
        _tree, msgs = ts_tools.read_messages(self.ts)
        return {m["src"]: m["id"] for m in msgs}

    def test_split_writes_every_message_once_by_tier(self):
        out = os.path.join(self.tmp, "can_dich")
        counts = ts_tools.split(self.ts, out)
        self.assertEqual(counts, {"t1_giao_dien": 2, "t2_u_nao": 2, "t3_khac": 0, "t4_lap_trinh": 1})
        with open(os.path.join(out, "t2_u_nao_01.json"), encoding="utf-8") as fh:
            chunk = json.load(fh)
        self.assertEqual(chunk[0]["src"], "<b>Threshold</b> for {name}")
        self.assertEqual(chunk[0]["cmt"], "effect")
        self.assertTrue(chunk[1]["numerus"])

    def test_build_writes_good_translations_and_rejects_bad_ones(self):
        ids = self._ids()
        ban = os.path.join(self.tmp, "ban_dich")
        os.makedirs(ban)
        with open(os.path.join(ban, "t1.json"), "w", encoding="utf-8") as fh:
            json.dump({
                ids["&File"]: "&Tệp",
                ids["Loaded %1 of %2 files"]: "Đã nạp %1 tệp",  # drops %2 -> rejected
                ids["<b>Threshold</b> for {name}"]: "<b>Ngưỡng</b> cho {name}",
                ids["%n segment(s)"]: ["%n phân đoạn"],
            }, fh, ensure_ascii=False)
        out = os.path.join(self.tmp, "out.ts")
        report = ts_tools.build(self.ts, ban, out)

        self.assertEqual(report["total"], 5)
        self.assertEqual(report["translated"], 4)  # 3 new + 1 already done upstream
        self.assertEqual([r["src"] for r in report["rejected"]], ["Loaded %1 of %2 files"])

        root = ET.parse(out).getroot()
        got = {}
        for msg in root.iter("message"):
            tr = msg.find("translation")
            forms = [f.text for f in tr.findall("numerusform")]
            got[msg.findtext("source")] = (forms or tr.text, tr.get("type"))
        self.assertEqual(got["&File"], ("&Tệp", None))
        self.assertEqual(got["Loaded %1 of %2 files"][1], "unfinished")
        self.assertEqual(got["<b>Threshold</b> for {name}"], ("<b>Ngưỡng</b> cho {name}", None))
        self.assertEqual(got["%n segment(s)"], (["%n phân đoạn"], None))
        with open(out, encoding="utf-8") as fh:
            self.assertTrue(fh.read().startswith('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE TS>'))

    def test_conflicting_translations_across_files_fail(self):
        ids = self._ids()
        ban = os.path.join(self.tmp, "ban_dich")
        os.makedirs(ban)
        for name, text in (("a.json", "&Tệp"), ("b.json", "&Tập tin")):
            with open(os.path.join(ban, name), "w", encoding="utf-8") as fh:
                json.dump({ids["&File"]: text}, fh, ensure_ascii=False)
        with self.assertRaises(ValueError):
            ts_tools.load_translations(ban)


if __name__ == "__main__":
    unittest.main()
