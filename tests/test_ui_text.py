"""Unit tests for TramUNaoLib.ui_text (Vietnamese / English panel translation).

Runs under plain Python without Slicer/VTK:

    python -m unittest discover -s tests -t tests -v
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TramUNao"))

from TramUNaoLib import series_roles  # noqa: E402
from TramUNaoLib import ui_text  # noqa: E402
from TramUNaoLib import ui_text_en  # noqa: E402


class FakeWidget:
    """Minimal stand-in for QLabel/QPushButton to test set_text and translate_tree without Qt."""

    def __init__(self, text="", kind="QLabel", tooltip="", parent=None):
        self._text = text
        self._kind = kind
        self._tooltip = tooltip
        self._parent = parent
        self._children = []
        self._items = []
        self._props = {}
        self.objectName = ""
        if parent is not None:
            parent._children.append(self)

    def parent(self):
        return self._parent

    def inherits(self, cls):
        return cls == self._kind

    def isWindow(self):
        return False

    def className(self):
        return self._kind

    def findChildren(self, _cls):
        out = []
        for child in self._children:
            out.append(child)
            out.extend(child.findChildren(_cls))
        return out

    @property
    def count(self):
        return len(self._items)

    def itemText(self, idx):
        return self._items[idx]

    def setItemText(self, idx, text):
        self._items[idx] = text

    @property
    def text(self):
        return self._text

    def setText(self, text):
        self._text = text

    @property
    def toolTip(self):
        return self._tooltip

    def setToolTip(self, text):
        self._tooltip = text

    def property(self, key):
        return self._props.get(key)

    def setProperty(self, key, val):
        self._props[key] = val


class DictionaryIntegrityTests(unittest.TestCase):
    def test_english_entries_have_no_vietnamese_letters(self):
        bad = {k: v for k, v in ui_text_en.EN.items() if ui_text.has_vietnamese(v)}
        self.assertEqual(bad, {})

    def test_english_patterns_have_no_vietnamese_and_matching_slots(self):
        field_re = re.compile(r"\{[^{}]*\}")
        for entry in ui_text_en.EN_PATTERNS:
            vi, en = entry[0], entry[1]
            self.assertFalse(ui_text.has_vietnamese(en), f"Vietnamese left in pattern: {en!r}")
            self.assertEqual(
                len(field_re.findall(vi)),
                len(field_re.findall(en)),
                f"Slot count mismatch: {vi!r} vs {en!r}",
            )

    def test_every_series_role_label_translates(self):
        for role, label in series_roles.ROLE_LABELS.items():
            translated = ui_text.tr(label, "en")
            self.assertFalse(ui_text.has_vietnamese(translated), f"Untranslated role {role}: {translated!r}")


class DynamicDataPreservationTests(unittest.TestCase):
    def setUp(self):
        ui_text.reset_language()

    def tearDown(self):
        ui_text.reset_language()

    def test_filename_with_vietnamese_or_dots_is_not_corrupted(self):
        self.assertEqual(
            ui_text.tr("Đã lưu ảnh: Ảnh 3D", "en"),
            "Picture saved: Ảnh 3D",
        )
        self.assertEqual(
            ui_text.tr("Đã lưu ảnh: Ảnh 3D 2026-12-25.png", "en"),
            "Picture saved: Ảnh 3D 2026-12-25.png",
        )
        self.assertEqual(
            ui_text.tr("Đã lưu ảnh: C:/Dr. Smith/case | 1.png", "en"),
            "Picture saved: C:/Dr. Smith/case | 1.png",
        )
        self.assertEqual(
            ui_text.tr("Đã lưu video 10 giây: C:/Dr. Smith/Video xoay 3D 2026.mp4", "en"),
            "Saved a 10 s video: C:/Dr. Smith/Video xoay 3D 2026.mp4",
        )

    def test_known_comma_lists_still_translate_while_arbitrary_series_names_do_not(self):
        self.assertEqual(
            ui_text.tr("Các lớp: da đầu, xương sọ, vỏ não.", "en"),
            "Layers: scalp, skull, cortex.",
        )
        self.assertEqual(
            ui_text.tr(
                "AI xong sau 66 s: U ngấm thuốc, Hoại tử. Kiểm tra lại từng lát, sửa bằng Chỉnh tay. "
                "Lưu ý: dùng T1 trước tiêm thay cho T1 có thuốc; chuỗi đã dùng: AX T1, Khác.",
                "en",
            ),
            "AI finished in 66 s: Enhancing tumor, Necrosis. Check every slice; correct with Manual edit. "
            "Note: used T1 pre-contrast instead of T1 contrast; series used: AX T1, Khác.",
        )

    def test_series_name_with_comma_is_not_split_and_translated(self):
        self.assertEqual(
            ui_text.tr("Đã tạo T1, Khác.", "en"),
            "Created T1, Khác.",
        )

    def test_tr_fmt_preserves_raw_values_and_translates_marked_values(self):
        out = ui_text.tr_fmt(
            "Đã lưu ảnh: {name}",
            name="Ảnh 3D 2026.png",
            lang="en",
        )
        self.assertEqual(out, "Picture saved: Ảnh 3D 2026.png")

        part_out = ui_text.tr_fmt(
            "Đang dựng: {part} (có thể mất vài phút)...",
            part=ui_text.T("Mạch máu, vỏ não, sọ"),
            lang="en",
        )
        self.assertEqual(part_out, "Building: Vessels, cortex, skull (may take a few minutes)...")

        part_vi = ui_text.tr_fmt(
            "Đang dựng: {part} (có thể mất vài phút)...",
            part=ui_text.T("Mạch máu, vỏ não, sọ"),
            lang="vi",
        )
        self.assertEqual(part_vi, "Đang dựng: Mạch máu, vỏ não, sọ (có thể mất vài phút)...")

    def test_context_distinguishes_play_from_run(self):
        self.assertEqual(ui_text.tr("Chạy", "en"), "Run")
        self.assertEqual(ui_text.tr("Chạy", "en", context="play"), "Play")
        self.assertEqual(ui_text.tr("Chạy", "vi", context="play"), "Chạy")

    def test_cortex_source_built_from_white_matter_is_english(self):
        # Seen on the MRHead sample (2026-12-25): the source is two pieces joined by a comma,
        # and the second piece came out in Vietnamese.
        for source in ("T1 quanh vỏ não của script 00", "T1 trong mặt nạ não HD-BET"):
            shown = ui_text.tr_fmt("Vỏ não dựng từ {source}.", source=ui_text.T(source + ", dựng từ chất trắng"),
                                   lang="en")
            self.assertFalse(ui_text.has_vietnamese(shown), shown)
            self.assertTrue(shown.endswith(", built from the white matter."), shown)

    def test_all_hcp842_tracts_both_sides_translate_to_english(self):
        labels = [
            "Bó vỏ-tủy trái (Vận động)", "Bó vỏ-tủy phải (Vận động)",
            "Bó vỏ-tủy trái (Đối chứng)", "Bó vỏ-tủy phải (Đối chứng)",
            "Bó cung trái (Ngôn ngữ dorsal)", "Bó cung phải (Ngôn ngữ dorsal)",
            "Bó dọc trên trái", "Bó dọc trên phải",
            "Bó trán-chẩm dưới trái (Ngôn ngữ)", "Bó trán-chẩm dưới phải (Ngôn ngữ)",
            "Bó dọc dưới trái", "Bó dọc dưới phải",
            "Tia thị trái (Thị giác)", "Tia thị phải (Thị giác)",
            "Bó dọc giữa trái", "Bó dọc giữa phải",
            "Bó chẩm dọc trái", "Bó chẩm dọc phải",
            "Bó móc trái", "Bó móc phải",
            "Bó đai trái (Cingulum)", "Bó đai phải (Cingulum)",
            "Thể chai (Liên bán cầu)",
            "Động mạch (TOF-MRA)", "Tĩnh mạch / Mạch ngấm (T1+C)",
            "Mạch máu nội sọ", "Hệ thống não thất",
        ]
        for lbl in labels:
            en = ui_text.tr(lbl, "en")
            self.assertFalse(ui_text.has_vietnamese(en), f"Untranslated tract/structure: {lbl!r} -> {en!r}")

    def test_open_skull_look_strings_translate_to_english(self):
        self.assertEqual(ui_text.tr("Mở vòm sọ", "en"), "Open skull")
        msg = ui_text.tr_fmt(
            "Mở vòm sọ tại Z = {z} mm (kéo thanh Z ở Ánh sáng & Góc nhìn để nâng/hạ).",
            z="+18.5",
            lang="en",
        )
        self.assertFalse(ui_text.has_vietnamese(msg), msg)

    def test_composed_surgical_and_ai_messages(self):
        self.assertEqual(
            ui_text.tr("Nằm ngửa · nâng bàn 15° · xoay trái 30° · cúi 10°", "en"),
            "Supine · bed up 15° · turned left 30° · chin down 10°",
        )
        self.assertEqual(
            ui_text.tr_fmt("Gợi ý tư thế: đường từ u ra da lệch trục đứng {deg}°. "
                           "Hợp với u vòm sọ; đường mổ khác chỉnh tay.", deg="4.2", lang="en"),
            "Suggested pose: tumor-to-skin axis 4.2° from vertical. Suits convexity tumors; "
            "adjust by hand for other approaches.",
        )
        self.assertEqual(
            ui_text.tr("Nằm ngửa · xoay trái 30° · cúi 10°", "en"),
            "Supine · turned left 30° · chin down 10°",
        )
        self.assertEqual(
            ui_text.tr("Mở tới vỏ não", "en"),
            "To cortex",
        )
        self.assertEqual(
            ui_text.tr("Bút gọt: 3 nhát", "en"),
            "Carving pen: 3 cuts",
        )
        self.assertEqual(
            ui_text.tr("Xanh", "en"),
            "Green",
        )

    def test_widget_set_text_round_trips_both_plain_and_formatted(self):
        ui_text.set_language("en", save=False)
        lbl = FakeWidget()
        ui_text.set_text(lbl, "Đã lưu ảnh: {name}", name="Ảnh 3D 01.png")
        self.assertEqual(lbl.text, "Picture saved: Ảnh 3D 01.png")

        ui_text.set_language("vi", save=False)
        ui_text.translate_tree(lbl)
        self.assertEqual(lbl.text, "Đã lưu ảnh: Ảnh 3D 01.png")

        ui_text.set_language("en", save=False)
        ui_text.translate_tree(lbl)
        self.assertEqual(lbl.text, "Picture saved: Ảnh 3D 01.png")

        btn = FakeWidget("Chạy", kind="QAbstractButton")
        ui_text.set_context(btn, "play")
        ui_text.translate_tree(btn, "en")
        self.assertEqual(btn.text, "Play")
        ui_text.translate_tree(btn, "vi")
        self.assertEqual(btn.text, "Chạy")

    def test_mrml_node_combo_inner_combobox_is_skipped(self):
        mrml_combo = FakeWidget(kind="qMRMLNodeComboBox")
        inner = FakeWidget(kind="QComboBox", parent=mrml_combo)
        inner._items = ["U não", "Khác"]
        ui_text.translate_tree(mrml_combo, "en")
        self.assertEqual(inner._items, ["U não", "Khác"])
        self.assertEqual(ui_text.visible_texts(mrml_combo), [])


if __name__ == "__main__":
    unittest.main()
