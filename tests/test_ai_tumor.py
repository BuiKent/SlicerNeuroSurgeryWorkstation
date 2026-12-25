"""Unit tests for TramUNaoLib.ai_tumor (run from this folder: python -m unittest test_ai_tumor -v)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TramUNao"))

from TramUNaoLib import ai_tumor as ai  # noqa: E402

# Inputs exactly as MONAIAuto3DSeg Resources/Models.json lists them for the BraTS models.
BRATS_INPUTS = [
    {"title": "Input T2F volume", "namePattern": "*t2f*"},
    {"title": "Input T1C volume", "namePattern": "*t1c*"},
    {"title": "Input T1N volume", "namePattern": "*t1n*"},
    {"title": "Input T2W volume", "namePattern": "*t2w*"},
]


class ModelIdTests(unittest.TestCase):
    def test_picks_current_version_not_deprecated(self):
        models = [
            {"id": "brats-gli-v1.0.0", "deprecated": False},
            {"id": "brats-gli-v0.9.0", "deprecated": True},
            {"id": "brats-men-v1.0.0", "deprecated": False},
        ]
        self.assertEqual(ai.model_id(models, "brats-gli"), "brats-gli-v1.0.0")
        self.assertEqual(ai.model_id(models, "brats-men"), "brats-men-v1.0.0")
        self.assertIsNone(ai.model_id(models, "brats-met"))

    def test_every_tumor_model_has_a_prefix(self):
        keys = [k for k, _label, _prefix in ai.TUMOR_MODELS]
        self.assertEqual(keys[0], "GLI")
        self.assertEqual(len(keys), len(set(keys)))


class PlanInputsTests(unittest.TestCase):
    def test_brats_inputs_map_to_roles_in_order(self):
        self.assertEqual([ai.role_for_input(i) for i in BRATS_INPUTS], ["FLAIR", "T1C", "T1", "T2"])

    def test_full_protocol_uses_every_series(self):
        plan = ai.plan_inputs(BRATS_INPUTS, ["T1C", "T1", "T2", "FLAIR", "DTI"])
        self.assertEqual(plan, [("FLAIR", "FLAIR"), ("T1C", "T1C"), ("T1", "T1"), ("T2", "T2")])
        self.assertEqual(ai.substitutions(plan), [])
        self.assertEqual(ai.missing_roles(plan), [])

    def test_missing_t2_and_t1_use_stand_ins(self):
        plan = ai.plan_inputs(BRATS_INPUTS, ["T1C", "FLAIR"])
        self.assertEqual(ai.substitutions(plan), [("T1", "T1C"), ("T2", "FLAIR")])
        self.assertEqual(ai.missing_roles(plan), [])

    def test_only_t1c_cannot_run(self):
        plan = ai.plan_inputs(BRATS_INPUTS, ["T1C"])
        self.assertEqual(ai.missing_roles(plan), ["FLAIR", "T2"])


class ComparisonTests(unittest.TestCase):
    def test_extent_of_resection(self):
        self.assertAlmostEqual(ai.extent_of_resection(27.12, 0.0), 100.0)
        self.assertAlmostEqual(ai.extent_of_resection(20.0, 1.0), 95.0)
        self.assertAlmostEqual(ai.extent_of_resection(10.0, 12.0), -20.0)  # growth is shown, not hidden
        self.assertIsNone(ai.extent_of_resection(0.0, 1.0))
        self.assertIsNone(ai.extent_of_resection(None, 1.0))

    def test_order_examinations_oldest_first(self):
        exams = [("20261022", "b"), ("", "x"), ("20261019", "a")]
        self.assertEqual([p for _d, p in ai.order_examinations(exams)], ["a", "b", "x"])

    def test_display_date(self):
        self.assertEqual(ai.display_date("20261019"), "19/10/2026")
        self.assertEqual(ai.display_date(""), "")
        self.assertEqual(ai.display_date("Lần chụp này"), "Lần chụp này")


class TargetTests(unittest.TestCase):
    def test_brats_label_values(self):
        self.assertEqual(ai.target_for_ai_segment(1), "Hoại tử")
        self.assertEqual(ai.target_for_ai_segment(2), "Phù quanh u")
        self.assertEqual(ai.target_for_ai_segment(3), "U ngấm thuốc")

    def test_names_when_label_value_unknown(self):
        self.assertEqual(ai.target_for_ai_segment(0, "Edema"), "Phù quanh u")
        self.assertEqual(ai.target_for_ai_segment(0, "Necrosis"), "Hoại tử")
        self.assertEqual(ai.target_for_ai_segment(0, "Neoplasm, Primary"), "U ngấm thuốc")
        self.assertIsNone(ai.target_for_ai_segment(0, "brain"))


if __name__ == "__main__":
    unittest.main()
