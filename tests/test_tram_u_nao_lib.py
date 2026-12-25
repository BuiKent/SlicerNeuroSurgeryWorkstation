"""Unit tests for TramUNaoLib (run from this folder: python -m unittest test_tram_u_nao_lib -v).

Kept outside TramUNao\\ on purpose: Slicer loads every .py in a module path as a module.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "TramUNao"))

from TramUNaoLib import measurements as ms  # noqa: E402
from TramUNaoLib import series_roles as sr  # noqa: E402

IDENTITY = np.eye(4)


def spacing_matrix(sx, sy, sz):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


class GuessRoleTests(unittest.TestCase):
    def check(self, name, expected, modality="MR"):
        self.assertEqual(sr.guess_role(name, modality), expected, name)

    def test_real_ge_series_names(self):
        self.check("3D AX T1 BRAVO +C", "T1C")
        self.check("3D AX T1 BRAVO", "T1")
        self.check("Ax T2 FLAIR FS", "FLAIR")
        self.check("AX SWAN", "SWI")
        self.check("3D TOF", "TOF")

    def test_flair_wins_over_t2(self):
        self.check("T2_FLAIR_TRA", "FLAIR")

    def test_t2_star_is_susceptibility_not_t2(self):
        self.check("AX T2* GRE", "SWI")

    def test_plain_t2(self):
        self.check("Ax T2 FSE", "T2")

    def test_contrast_markers(self):
        for name in ("T1 FS POST GAD", "MPRAGE_GD", "T1 SE + C", "t1_tse_tra_ce", "T1W_3D_TFE c+"):
            self.check(name, "T1C")

    def test_diffusion_family(self):
        self.check("DTI 32 dir", "DTI")
        self.check("Apparent Diffusion Coefficient (mm2/s)", "ADC")
        self.check("Ax DWI b1000", "DWI")
        self.check("3D AX T1 BRAVO - as dwi volume", "DWI")

    def test_perfusion(self):
        self.check("PERF DSC", "PERF")

    def test_names_from_the_case_archive(self):
        # Series descriptions read from the 46 tumour cases on this machine (2026-12-01).
        for name in ("3D AX T1 BRAVO C-", "3D AX T1 BRAVO C -", "T1 PRE", "T1 without contrast"):
            self.check(name, "T1")
        for name in ("3D AX T1 BRAVO C", "3D AX T1 BRAVO C+", "3D AX T1 BRAVO + C", "3D Ax T1 BRAVO+c",
                     "Ax T1 3D BRAVO 3mm+C", "t1_gre_fsp_3d_tra_fs+c", "Sag T1 SE FC +C",
                     "Stereotaxy AX t1_mprage_iso_1.0 +C", "t1_mprage_tra_p2_iso_1.0 + C"):
            self.check(name, "T1C")
        self.check("Sag T1 FLAIR", "T1")
        self.check("Ax T2 FLAIR FS +C", "FLAIR")
        self.check("t2_tirm_tra_dark-fluid_320", "FLAIR")
        self.check("t2_space_dark-fluid_tra", "FLAIR")
        # Siemens susceptibility series (archive, 2026-12-03): was read as T2.
        self.check("t2_swi3d_tra_p2", "SWI")
        self.check("SWI_Images", "SWI")

    def test_brats_file_names(self):
        # Names of the MONAIAuto3DSeg BraTS sample series.
        self.check("BraTS-GLI-00001-000-t1c", "T1C")
        self.check("BraTS-GLI-00001-000-t1n", "T1")
        self.check("BraTS-GLI-00001-000-t2f", "FLAIR")
        self.check("BraTS-GLI-00001-000-t2w", "T2")

    def test_ct_by_modality(self):
        self.check("Head 5mm", "CT", modality="CT")
        self.check("CTA Willis", "CTA", modality="CT")

    def test_unknown(self):
        self.check("Localizer", "KHAC")

    def test_every_role_has_a_label(self):
        for role, _pattern in sr._MR_RULES:
            self.assertIn(role, sr.ROLE_LABELS)

    def test_best_volume_prefers_largest(self):
        candidates = [("a", "T1C", 100), ("b", "T1C", 5000), ("c", "FLAIR", 9000)]
        self.assertEqual(sr.best_volume_for_role(candidates, "T1C"), "b")
        self.assertIsNone(sr.best_volume_for_role(candidates, "DTI"))


class MeasurementTests(unittest.TestCase):
    def test_volume_of_cube(self):
        mask = np.zeros((20, 20, 20), dtype=np.uint8)
        mask[5:15, 5:15, 5:15] = 1  # 1000 voxels
        self.assertAlmostEqual(ms.volume_ml(mask, spacing_matrix(0.5, 0.5, 1.0)), 1000 * 0.25 / 1000)

    def test_empty_mask(self):
        mask = np.zeros((5, 5, 5))
        self.assertEqual(ms.volume_ml(mask, IDENTITY), 0.0)
        self.assertEqual(ms.axial_bidimensional_mm(mask, IDENTITY), (0.0, 0.0, None))
        self.assertEqual(ms.max_diameter_3d_mm(mask, IDENTITY), 0.0)

    def test_axial_rectangle_diameters(self):
        # 1 mm voxels, rectangle 21 x 11 voxels on one axial slice (k = 4).
        mask = np.zeros((10, 40, 40), dtype=np.uint8)
        mask[4, 10:21, 5:26] = 1
        d1, d2, s = ms.axial_bidimensional_mm(mask, IDENTITY)
        self.assertEqual(s, 4)
        self.assertAlmostEqual(d1, np.hypot(20, 10) + 1, places=6)  # diagonal
        self.assertGreater(d2, 0)
        self.assertLess(d2, d1)

    def test_axial_line_is_long_and_one_voxel_wide(self):
        mask = np.zeros((3, 30, 30), dtype=np.uint8)
        mask[1, 15, 2:27] = 1  # 25 voxels along i
        d1, d2, _ = ms.axial_bidimensional_mm(mask, spacing_matrix(0.5, 0.5, 3.0))
        self.assertAlmostEqual(d1, 24 * 0.5 + 0.5)
        self.assertAlmostEqual(d2, 0.5)

    def test_axial_picks_slice_with_largest_diameter(self):
        mask = np.zeros((6, 30, 30), dtype=np.uint8)
        mask[1, 10:13, 10:13] = 1
        mask[3, 5:25, 14] = 1
        _d1, _d2, s = ms.axial_bidimensional_mm(mask, IDENTITY)
        self.assertEqual(s, 3)

    def test_axial_axis_follows_patient_superior_for_sagittal_acquisition(self):
        # Volume whose i axis points along S: the "axial" slices are i = const.
        m = np.zeros((4, 4))
        m[2, 0] = 1.0  # i -> S
        m[0, 1] = 1.0  # j -> R
        m[1, 2] = 1.0  # k -> A
        m[3, 3] = 1.0
        self.assertEqual(ms._axial_axis(m), 0)

    def test_3d_diameter_of_cube_is_space_diagonal(self):
        mask = np.zeros((12, 12, 12), dtype=np.uint8)
        mask[1:11, 1:11, 1:11] = 1
        d = ms.max_diameter_3d_mm(mask, IDENTITY)
        self.assertAlmostEqual(d, np.sqrt(3) * 9 + 1, places=6)

    def test_surface_points_of_solid_cube(self):
        mask = np.zeros((7, 7, 7), dtype=bool)
        mask[1:6, 1:6, 1:6] = True  # 125 voxels, 27 interior
        self.assertEqual(int(ms.surface_points(mask).sum()), 125 - 27)

    def test_hull_of_square(self):
        pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
        hull = ms.convex_hull_2d(pts)
        self.assertEqual(len(hull), 4)

    def test_summarize_keys(self):
        mask = np.zeros((5, 5, 5), dtype=np.uint8)
        mask[2, 2, 2] = 1
        out = ms.summarize(mask, IDENTITY)
        self.assertEqual(set(out), {"volume_ml", "axial_d1_mm", "axial_d2_mm", "axial_product_mm2", "axial_slice", "max_3d_mm"})
        self.assertAlmostEqual(out["volume_ml"], 0.001)
        self.assertAlmostEqual(out["axial_d1_mm"], 1.0)
        self.assertAlmostEqual(out["max_3d_mm"], 1.0)

    def test_diameter_lines_match_the_table(self):
        # Lines drawn on screen must be as long as the D1 / D2 numbers in the table.
        mask = np.zeros((10, 40, 40), dtype=np.uint8)
        mask[4, 10:21, 5:26] = 1
        d1, d2, s = ms.axial_bidimensional_mm(mask, spacing_matrix(0.5, 0.5, 2.0))
        lines = ms.axial_diameter_lines(mask, spacing_matrix(0.5, 0.5, 2.0))
        self.assertEqual(lines["slice"], s)
        length = lambda line: float(np.linalg.norm(np.subtract(line[1], line[0])))  # noqa: E731
        self.assertAlmostEqual(length(lines["d1"]), d1, places=6)
        self.assertAlmostEqual(length(lines["d2"]), d2, places=6)
        # D2 is perpendicular to D1 and both lie on the measured slice (S = 4 x 2 mm).
        u = np.subtract(lines["d1"][1], lines["d1"][0])
        v = np.subtract(lines["d2"][1], lines["d2"][0])
        self.assertAlmostEqual(float(np.dot(u, v)), 0.0, places=6)
        for point in lines["d1"] + lines["d2"]:
            self.assertAlmostEqual(point[2], 8.0)

    def test_diameter_lines_of_empty_and_single_voxel(self):
        self.assertIsNone(ms.axial_diameter_lines(np.zeros((3, 3, 3)), IDENTITY))
        mask = np.zeros((3, 3, 3))
        mask[1, 1, 1] = 1
        lines = ms.axial_diameter_lines(mask, IDENTITY)
        self.assertAlmostEqual(float(np.linalg.norm(np.subtract(*lines["d1"]))), 1.0)

    def test_specks_do_not_stretch_the_diameters(self):
        # A 10 x 10 x 10 mm lesion plus one stray voxel 60 mm away on the same slice:
        # the volume counts the speck, the diameters do not (AI necrosis, 2026-12-03).
        mask = np.zeros((20, 80, 80), dtype=np.uint8)
        mask[5:15, 10:20, 10:20] = 1
        clean = ms.summarize(mask, IDENTITY)
        mask[10, 15, 75] = 1
        noisy = ms.summarize(mask, IDENTITY)
        self.assertAlmostEqual(noisy["volume_ml"], clean["volume_ml"] + 0.001)
        self.assertAlmostEqual(noisy["axial_d1_mm"], clean["axial_d1_mm"])
        self.assertAlmostEqual(noisy["max_3d_mm"], clean["max_3d_mm"])

    def test_lesion_made_only_of_specks_is_still_measured(self):
        mask = np.zeros((10, 40, 40), dtype=np.uint8)
        mask[5, 5, 5] = 1
        mask[5, 5, 6] = 1  # the larger piece (2 voxels)
        mask[5, 30, 30] = 1
        out = ms.summarize(mask, IDENTITY)
        self.assertAlmostEqual(out["axial_d1_mm"], 2.0)

    def test_two_real_lesions_both_count(self):
        # Multifocal disease: two 1 ml pieces are both kept.
        mask = np.zeros((20, 60, 60), dtype=np.uint8)
        mask[5:15, 5:15, 5:15] = 1
        mask[5:15, 5:15, 40:50] = 1
        d1 = ms.summarize(mask, IDENTITY)["axial_d1_mm"]
        self.assertGreater(d1, 45.0)

    def test_bad_matrix_rejected(self):
        with self.assertRaises(ValueError):
            ms.voxel_volume_mm3(np.eye(3))


if __name__ == "__main__":
    unittest.main()
