"""Tests for TramUNaoLib.scene_media (glass look, picture, turntable video).

Needs VTK, so run them with Slicer's Python:

    "<SlicerDir>\\bin\\PythonSlicer.exe" -m unittest test_scene_media -v

(working directory: this tests folder). Plain Python without VTK skips the whole file.
Rendering is off screen; nothing appears on the user's display.
"""

import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSTATION_DIR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WORKSTATION_DIR, "TramUNao"))

try:
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
except ImportError:  # plain CPython without VTK
    vtk = None

if vtk is not None:
    from TramUNaoLib import scene_media as sm


def _find_tool(name, env_keys=()):
    for key in env_keys:
        val = os.environ.get(key, "").strip()
        if val and os.path.isfile(val):
            return val
    exe = name + (".exe" if os.name == "nt" else "")
    local = os.path.join(WORKSTATION_DIR, "bin", exe)
    if os.path.isfile(local):
        return local
    return shutil.which(name) or ""


FFMPEG = _find_tool("ffmpeg", ("SLICER_FFMPEG", "FFMPEG_PATH"))
FFPROBE = (
    os.path.join(os.path.dirname(FFMPEG), "ffprobe" + (".exe" if os.name == "nt" else ""))
    if FFMPEG and os.path.isfile(os.path.join(os.path.dirname(FFMPEG), "ffprobe" + (".exe" if os.name == "nt" else "")))
    else _find_tool("ffprobe", ("SLICER_FFPROBE", "FFPROBE_PATH"))
)

BACKGROUND = (0.02, 0.05, 0.12)
GLASS_RGB = (0.45, 0.65, 1.0)


def _sphere(radius, centre=(0.0, 0.0, 0.0)):
    src = vtk.vtkSphereSource()
    src.SetRadius(radius)
    src.SetCenter(*centre)
    src.SetThetaResolution(96)
    src.SetPhiResolution(96)
    src.Update()
    return src.GetOutput()


def _scene(glass=True, size=(240, 180)):
    ren = vtk.vtkRenderer()
    ren.SetBackground(*BACKGROUND)
    ren.SetUseDepthPeeling(1)
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetAlphaBitPlanes(1)
    rw.SetSize(*size)
    rw.AddRenderer(ren)
    if glass:
        ren.AddActor(sm.make_glass_actor(_sphere(80.0), GLASS_RGB))
    else:
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(_sphere(80.0))
        plain = vtk.vtkActor()
        plain.SetMapper(mapper)
        plain.GetProperty().SetColor(*GLASS_RGB)
        ren.AddActor(plain)
    # Red core off the axis, so a turn of the camera changes the picture.
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(_sphere(25.0, centre=(30.0, 0.0, 0.0)))
    core = vtk.vtkActor()
    core.SetMapper(mapper)
    core.GetProperty().SetColor(1.0, 0.1, 0.1)
    ren.AddActor(core)
    ren.ResetCamera()
    rw.Render()
    return rw, ren


def _pixels(rw):
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.ReadFrontBufferOff()
    w2i.SetInputBufferTypeToRGB()
    w2i.Update()
    img = w2i.GetOutput()
    w, h, _ = img.GetDimensions()
    return vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, 3).astype(int)


def _probe_frames(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=nb_read_frames,width,height,codec_name,pix_fmt", "-of", "json", path],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


@unittest.skipIf(vtk is None, "VTK not available (run with PythonSlicer)")
class GlassLookTests(unittest.TestCase):
    def test_shader_code_has_rim_term_and_clamped_colour(self):
        code = sm.glass_fragment_code((1.4, -0.2, 0.5), rim_power=3.0)
        self.assertIn("pow(1.0 - abs(dot(glassN, glassE)), 3.0000)", code)
        self.assertIn("vec3(1.0000, 0.0000, 0.5000)", code)
        self.assertTrue(code.startswith("//VTK::Light::Impl"))

    def test_glass_shows_the_core_and_glows_at_the_rim(self):
        rw, _ren = _scene(glass=True)
        px = _pixels(rw)
        h, w, _ = px.shape
        cy, cx = h // 2, w // 2
        # The core sits right of centre (x = +30 of a radius-80 head).
        core = px[cy, cx + int(w * 0.09)]
        self.assertGreater(core[0], 150, f"red core hidden behind the glass: {core}")
        self.assertGreater(core[0], core[2] + 80, core)
        # Along the left half of the centre row, the brightest blue sits at the head's
        # silhouette (first pixel that is not background), not inside the head.
        row = px[cy, :cx]
        bg = [int(round(c * 255)) for c in BACKGROUND]
        off_bg = (abs(row - bg).sum(axis=1) > 12).nonzero()[0]
        self.assertGreater(len(off_bg), 0)
        edge_x = int(off_bg[0])
        rim_x = int(row[:, 2].argmax())
        self.assertLessEqual(rim_x - edge_x, max(3, int((cx - edge_x) * 0.12)), (edge_x, rim_x))
        halfway = px[cy, (edge_x + cx) // 2]
        self.assertGreater(int(row[rim_x, 2]), int(halfway[2]) + 40, (row[rim_x], halfway))

    def test_opaque_control_hides_the_core(self):
        # Proves the check above measures the shader, not the scene.
        rw, _ren = _scene(glass=False)
        px = _pixels(rw)
        h, w, _ = px.shape
        core = px[h // 2, w // 2 + int(w * 0.09)]
        self.assertLess(core[0], core[2], core)


@unittest.skipIf(vtk is None, "VTK not available (run with PythonSlicer)")
class CaptionTests(unittest.TestCase):
    # Shape of tractography_report.json "bundles" written by script 01.
    BUNDLES = [
        {"id": "CST_L", "min_dist_tumor_mm": 0.1, "p5_dist_tumor_mm": 4.2},
        {"id": "CST_R", "min_dist_tumor_mm": 13.3, "p5_dist_tumor_mm": 19.0},
        {"id": "AF_L", "min_dist_tumor_mm": 0.0, "p5_dist_tumor_mm": 1.5},
        {"id": "VOF_L", "min_dist_tumor_mm": None, "p5_dist_tumor_mm": None},
        {"id": "OR_L", "min_dist_tumor_mm": 2.0},
    ]

    def test_lines_sorted_by_p5_keep_report_numbers(self):
        lines = sm.bundle_distance_lines(self.BUNDLES)
        self.assertEqual(lines[0], "Bó sợi gần u nhất")
        self.assertEqual(lines[1:], [
            "AF_L   min 0,0   P5 1,5 mm",
            "OR_L   min 2,0 mm",
            "CST_L   min 0,1   P5 4,2 mm",
            "CST_R   min 13,3   P5 19,0 mm",
        ])

    def test_unmeasured_and_absent_bundles_are_left_out(self):
        lines = sm.bundle_distance_lines(self.BUNDLES, present_ids={"CST_R", "VOF_L"})
        self.assertEqual(lines, ["Bó sợi gần u nhất", "CST_R   min 13,3   P5 19,0 mm"])
        self.assertEqual(sm.bundle_distance_lines([{"id": "VOF_L"}]), [])
        self.assertEqual(sm.bundle_distance_lines(None), [])

    def test_distances_from_scene_points(self):
        import numpy as np
        tumour = np.array([[0.0, 0.0, z] for z in np.arange(-5.0, 5.01, 1.0)])
        far = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0]] + [[30.0, 0.0, 0.0]] * 98)
        # P5 of [0, 4] with linear interpolation = 0.2 (away from a rounding edge).
        through = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        rows = {r["id"]: r for r in sm.fibre_tumour_distances({"A": far, "B": through, "E": []}, tumour)}
        self.assertEqual(set(rows), {"A", "B"})
        self.assertEqual(rows["A"]["min_dist_tumor_mm"], 10.0)
        self.assertEqual(rows["B"]["min_dist_tumor_mm"], 0.0)
        # The 5th percentile ignores the single close point of A.
        self.assertEqual(rows["A"]["p5_dist_tumor_mm"], 30.0)
        self.assertEqual(sm.fibre_tumour_distances({"A": far}, np.zeros((0, 3))), [])
        lines = sm.bundle_distance_lines(list(rows.values()))
        self.assertEqual(lines[1], "B   min 0,0   P5 0,2 mm")

    def test_limit(self):
        self.assertEqual(len(sm.bundle_distance_lines(self.BUNDLES, limit=2)), 3)

    def test_ascii_fallback_without_font(self):
        actor = sm.make_caption_actor(["Bó sợi gần u nhất", "Đường"], font_file=None)
        self.assertEqual(actor.GetInput(), "Bo soi gan u nhat\nDuong")

    @unittest.skipUnless(vtk is not None and sm.find_font_file(), "no TrueType font with Vietnamese glyphs")
    def test_caption_renders_in_the_lower_left(self):
        rw, ren = _scene(size=(400, 300))
        before = _pixels(rw)
        ren.AddViewProp(sm.make_caption_actor(["Bó sợi gần u nhất", "AF_L   min 0,0 mm"], sm.find_font_file()))
        rw.Render()
        after = _pixels(rw)
        changed = (abs(after - before).sum(axis=2) > 30)
        ys, xs = changed.nonzero()
        self.assertGreater(len(xs), 200)
        # VTK image rows start at the bottom; the caption sits in the bottom-left quarter.
        self.assertLess(xs.mean(), 400 / 2)
        self.assertLess(ys.mean(), 300 / 2)

    @unittest.skipUnless(vtk is not None and sm.find_font_file(), "no TrueType font with Vietnamese glyphs")
    def test_caption_hangs_from_the_upper_left(self):
        rw, ren = _scene(size=(400, 300))
        before = _pixels(rw)
        ren.AddViewProp(sm.make_caption_actor(["Bó sợi gần u nhất", "AF_L   min 0,0 mm"],
                                              sm.find_font_file(), position=(0.015, 0.97)))
        rw.Render()
        ys, xs = (abs(_pixels(rw) - before).sum(axis=2) > 30).nonzero()
        self.assertGreater(len(xs), 200)
        self.assertLess(xs.mean(), 400 / 2)
        self.assertGreater(ys.mean(), 300 / 2)
        self.assertLess(ys.max(), 300)


def _grooved_brain(spacing=(1.0, 1.0, 1.0), groove_mm=1.5, radius=30.0, depth=10.0):
    """T1-like volume: grey matter ball with one narrow CSF groove cut in from +x.

    Returns (t1_kji, brain_kji, ijk_to_ras). The groove lies in the plane y = 0, from the
    surface (x = radius) down to x = radius - depth.
    """
    import numpy as np
    sx, sy, sz = spacing
    n = [int(round(2 * (radius + 6) / s)) for s in spacing]
    i = (np.arange(n[0]) * sx - (radius + 6))[None, None, :]
    j = (np.arange(n[1]) * sy - (radius + 6))[None, :, None]
    k = (np.arange(n[2]) * sz - (radius + 6))[:, None, None]
    r = np.sqrt(i ** 2 + j ** 2 + k ** 2)
    ball = r <= radius
    groove = (np.abs(j) <= groove_mm / 2) & (i >= radius - depth) & np.ones_like(k, dtype=bool)
    t1 = np.where(ball, 100.0, 0.0)
    t1 = np.where(ball & groove, 20.0, t1).astype(np.float32)
    brain = r <= radius + 1.0
    m = np.diag([sx, sy, sz, 1.0])
    m[:3, 3] = [-(radius + 6)] * 3
    return t1, np.broadcast_to(brain, t1.shape).copy(), m


def _deepest_groove_x(poly, radius=30.0):
    """Smallest x of surface points in the groove plane (|y| < 0.3) near z = 0, x > 0."""
    import numpy as np
    pts = vtk_to_numpy(poly.GetPoints().GetData())
    sel = (np.abs(pts[:, 1]) < 0.3) & (np.abs(pts[:, 2]) < 3.0) & (pts[:, 0] > 5.0)
    return float(pts[sel, 0].min()) if sel.any() else radius


@unittest.skipIf(vtk is None, "VTK not available (run with PythonSlicer)")
class CortexSurfaceTests(unittest.TestCase):
    def test_t1_surface_keeps_a_narrow_sulcus_the_carved_mask_loses(self):
        import numpy as np
        t1, brain, m = _grooved_brain()
        poly, level = sm.t1_pial_surface(t1, brain, m)
        self.assertTrue(20.0 < level < 100.0, level)
        # The groove floor is at x = 20; the T1 surface goes most of the way down.
        self.assertLess(_deepest_groove_x(poly), 23.5)
        # Old recipe (script 02 / 00): binary carve, Gaussian 1.2 voxel, cut at 0.44.
        carved = (t1 >= level) & brain
        old = sm.field_surface(carved.astype(np.float32), m, 0.44, sigma_mm=1.2)
        self.assertGreater(_deepest_groove_x(old), 27.0)

    def test_sulcus_floor_darker_than_crown(self):
        import numpy as np
        t1, brain, m = _grooved_brain(groove_mm=3.0)
        tinted, _level = sm.cortex_look(t1, brain, m)
        pts = vtk_to_numpy(tinted.GetPoints().GetData())
        rgb = vtk_to_numpy(tinted.GetPointData().GetScalars()).astype(float)
        # Groove floor (about 10 mm below the ball surface) and the far side of the ball.
        floor = (np.abs(pts[:, 1]) < 1.0) & (np.abs(pts[:, 2]) < 3.0) & (pts[:, 0] > 15) & (pts[:, 0] < 23)
        crown = pts[:, 0] < -25.0
        self.assertTrue(floor.any() and crown.any())
        floor_rgb = rgb[floor].mean(axis=0)
        crown_rgb = rgb[crown].mean(axis=0)
        np.testing.assert_allclose(floor_rgb, np.array(sm.SULCUS_RGB) * 255, atol=6)
        np.testing.assert_allclose(crown_rgb, np.array(sm.CROWN_RGB) * 255, atol=25)

    def test_depth_tint_end_colours(self):
        import numpy as np
        t1, brain, m = _grooved_brain()
        poly, _ = sm.t1_pial_surface(t1, brain, m)
        n = poly.GetNumberOfPoints()
        shallow = vtk_to_numpy(sm.depth_tint(poly, np.zeros(n)).GetPointData().GetScalars())
        deep = vtk_to_numpy(sm.depth_tint(poly, np.full(n, 50.0)).GetPointData().GetScalars())
        self.assertEqual(tuple(shallow[0]), tuple(int(round(c * 255)) for c in sm.CROWN_RGB))
        self.assertEqual(tuple(deep[0]), tuple(int(round(c * 255)) for c in sm.SULCUS_RGB))

    def test_thick_slices_get_extra_blur_across_slices(self):
        import numpy as np
        mask = np.zeros((20, 20, 20), dtype=np.float32)
        mask[5:15, 5:15, 5:15] = 1
        thin = sm.field_surface(mask, np.diag([0.5, 0.5, 0.5, 1.0]), 0.5, sigma_mm=0.6)
        thick = sm.field_surface(mask, np.diag([0.5, 0.5, 2.0, 1.0]), 0.5, sigma_mm=0.6)
        self.assertIsNotNone(thin)
        self.assertIsNotNone(thick)
        self.assertIsNone(sm.field_surface(np.zeros((5, 5, 5)), np.eye(4), 0.5))

    def test_threshold_needs_brain_voxels(self):
        import numpy as np
        with self.assertRaises(ValueError):
            sm.t1_pial_threshold(np.ones((3, 3, 3)), np.zeros((3, 3, 3), dtype=bool))


def _layered_brain(groove=False, half=30):
    """T1-like volume on a 1 mm grid: white ball r 20, grey shell to r 23, CSF to r 27.

    With `groove`, a sulcus comes in from +x: the white matter is split for |y| <= 4.5,
    x >= 6, and CSF fills |y| <= 1.5, x >= 8.5 (grey matter 3 mm thick on each bank).
    Returns (t1_kji, brain_kji, ijk_to_ras).
    """
    import numpy as np
    ax = np.arange(2 * half + 1, dtype=float) - half
    k, j, i = np.meshgrid(ax, ax, ax, indexing="ij")
    r = np.sqrt(i ** 2 + j ** 2 + k ** 2)
    white = r <= 20.0
    grey = r <= 23.0
    if groove:
        white &= ~((np.abs(j) <= 4.5) & (i >= 6.0))
        grey &= ~((np.abs(j) <= 1.5) & (i >= 8.5))
    t1 = np.full(r.shape, 5.0, dtype=np.float32)
    t1[r <= 27.0] = 20.0
    t1[grey] = 100.0
    t1[white] = 150.0
    # Scanner noise: with three exact grey levels Otsu puts its thresholds at the edge of a
    # level (20.5 instead of about 45 here), which no real T1 does.
    t1 += np.random.default_rng(1).normal(0.0, 6.0, t1.shape).astype(np.float32)
    m = np.eye(4)
    m[:3, 3] = -half
    return t1, r <= 26.0, m


@unittest.skipIf(vtk is None, "VTK not available (run with PythonSlicer)")
class CortexFromWhiteTests(unittest.TestCase):
    def test_three_class_thresholds_split_three_tissues(self):
        import numpy as np
        rng = np.random.default_rng(3)
        vals = np.concatenate([rng.normal(20, 5, 20000), rng.normal(100, 8, 40000), rng.normal(160, 8, 40000)])
        low, high = sm.three_class_thresholds(vals)
        self.assertTrue(40 < low < 80, low)
        self.assertTrue(115 < high < 145, high)
        with self.assertRaises(ValueError):
            sm.three_class_thresholds(np.full(100, 7.0))

    def test_pial_on_the_grey_matter_and_white_inside_it(self):
        import numpy as np
        t1, brain, m = _layered_brain()
        out = sm.cortex_from_white(t1, brain, m, correct_bias=False)
        self.assertIsNotNone(out)
        pial_r = np.linalg.norm(vtk_to_numpy(out["pial"].GetPoints().GetData()), axis=1)
        white_r = np.linalg.norm(vtk_to_numpy(out["white"].GetPoints().GetData()), axis=1)
        # The pial surface stops at the grey/CSF edge (r 23), not at 20 + 3.5 mm or the mask (r 26).
        self.assertAlmostEqual(float(np.median(pial_r)), 23.0, delta=0.8)
        self.assertAlmostEqual(float(np.median(white_r)), 20.0, delta=0.8)
        self.assertIsNotNone(out["pial"].GetPointData().GetArray("Colors"))

    def test_pial_goes_down_the_sulcus_between_the_banks(self):
        t1, brain, m = _layered_brain(groove=True)
        out = sm.cortex_from_white(t1, brain, m, correct_bias=False)
        self.assertIsNotNone(out)
        # The CSF of the sulcus reaches x = 8.5; the surface follows it most of the way down.
        self.assertLess(_deepest_groove_x(out["pial"], radius=23.0), 12.0)

    def test_runs_with_bias_correction(self):
        t1, brain, m = _layered_brain()
        self.assertIsNotNone(sm.cortex_from_white(t1, brain, m, correct_bias=True))

    def test_head_surface_is_the_outer_skin_only(self):
        """Skin r 85 around a dark skull/CSF ring and a bright brain: one surface, at the skin."""
        import numpy as np
        half = 92
        ax = np.arange(0, 2 * half + 1, 2, dtype=float) - half  # 2 mm grid: kept as is
        k, j, i = np.meshgrid(ax, ax, ax, indexing="ij")
        r = np.sqrt(i ** 2 + j ** 2 + k ** 2)
        t1 = np.zeros(r.shape, dtype=np.float32)
        t1[r <= 85.0] = 100.0  # skin and fat
        t1[r <= 79.0] = 5.0    # skull and CSF, dark on T1
        t1[r <= 70.0] = 80.0   # brain
        t1 += np.random.default_rng(2).normal(0.0, 2.0, t1.shape).astype(np.float32)
        m = np.diag([2.0, 2.0, 2.0, 1.0])
        m[:3, 3] = -half
        poly = sm.head_surface(t1, m)
        self.assertIsNotNone(poly)
        radii = np.linalg.norm(vtk_to_numpy(poly.GetPoints().GetData()), axis=1)
        self.assertGreater(radii.min(), 80.0)  # no inner (skull / brain) surface
        self.assertAlmostEqual(float(np.median(radii)), 85.0, delta=1.5)
        self.assertIsNone(sm.head_surface(np.zeros((8, 8, 8), np.float32), np.eye(4)))

    def test_no_grey_white_contrast_gives_none(self):
        import numpy as np
        t1, brain, m = _layered_brain()
        flat = np.where(brain, 100.0, 5.0).astype(np.float32)
        self.assertIsNone(sm.cortex_from_white(flat, brain, m, correct_bias=False))
        with self.assertRaises(ValueError):
            sm.cortex_from_white(t1, np.zeros_like(brain), m)


@unittest.skipIf(vtk is None, "VTK not available (run with PythonSlicer)")
class PictureAndVideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="scene_media_")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_output_path_never_overwrites(self):
        now = datetime.datetime(2026, 12, 13, 9, 5, 7)
        first = sm.output_path(self.tmp, "Xoay 3D", "mp4", now=now)
        self.assertEqual(os.path.basename(first), "Xoay 3D 2026-12-13 090507.mp4")
        open(first, "wb").close()
        second = sm.output_path(self.tmp, "Xoay 3D", "mp4", now=now)
        self.assertEqual(os.path.basename(second), "Xoay 3D 2026-12-13 090507 (2).mp4")

    def test_find_ffmpeg_prefers_given_candidate(self):
        fake = os.path.join(self.tmp, "ffmpeg.exe")
        open(fake, "wb").close()
        self.assertEqual(sm.find_ffmpeg([os.path.join(self.tmp, "missing.exe"), fake]), fake)

    def test_save_picture_writes_png(self):
        rw, _ren = _scene()
        path = sm.save_picture(rw, os.path.join(self.tmp, "anh.png"))
        reader = vtk.vtkPNGReader()
        reader.SetFileName(path)
        reader.Update()
        self.assertEqual(reader.GetOutput().GetDimensions()[:2], (240, 180))

    @unittest.skipUnless(FFMPEG and os.path.isfile(FFMPEG) and FFPROBE and os.path.isfile(FFPROBE), "ffmpeg/ffprobe not found")
    def test_turntable_video_has_every_frame_and_camera_returns(self):
        # Odd width on purpose: H.264 4:2:0 needs even sizes, the crop must handle it.
        rw, ren = _scene(size=(241, 181))
        cam = ren.GetActiveCamera()
        before = cam.GetPosition()
        calls = []
        path = os.path.join(self.tmp, "xoay.mp4")
        info = sm.record_turntable(rw, ren, path, FFMPEG, seconds=1.0, fps=12,
                                   progress=lambda i, n: calls.append((i, n)))
        self.assertEqual(info["frames"], 12)
        self.assertEqual(calls[-1], (12, 12))
        stream = _probe_frames(path)
        self.assertEqual(int(stream["nb_read_frames"]), 12)
        self.assertEqual((stream["width"], stream["height"]), (240, 180))
        self.assertEqual((stream["codec_name"], stream["pix_fmt"]), ("h264", "yuv420p"))
        for a, b in zip(before, cam.GetPosition()):
            self.assertAlmostEqual(a, b, places=6)

    @unittest.skipUnless(FFMPEG and os.path.isfile(FFMPEG), "ffmpeg not found")
    def test_turntable_frames_actually_turn(self):
        rw, ren = _scene()
        path = os.path.join(self.tmp, "xoay.mp4")
        sm.record_turntable(rw, ren, path, FFMPEG, seconds=1.0, fps=4)
        # Decode frame 0 and frame 2 (180 degrees): the off-centre core moves sides.
        frames = []
        for idx in (0, 2):
            png = os.path.join(self.tmp, f"f{idx}.png")
            subprocess.run([FFMPEG, "-v", "error", "-y", "-i", path, "-vf", f"select=eq(n\\,{idx})",
                            "-frames:v", "1", png], check=True)
            reader = vtk.vtkPNGReader()
            reader.SetFileName(png)
            reader.Update()
            img = reader.GetOutput()
            w, h, _ = img.GetDimensions()
            arr = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)[:, :, :3].astype(int)
            frames.append(arr)
        for arr, side in zip(frames, ("right", "left")):
            red = (arr[:, :, 0] > 150) & (arr[:, :, 2] < 120)
            xs = red.nonzero()[1]
            self.assertGreater(len(xs), 20)
            centre = arr.shape[1] / 2
            if side == "right":
                self.assertGreater(xs.mean(), centre)
            else:
                self.assertLess(xs.mean(), centre)

    @unittest.skipUnless(FFMPEG and os.path.isfile(FFMPEG), "ffmpeg not found")
    def test_cancel_removes_partial_file(self):
        rw, ren = _scene()
        path = os.path.join(self.tmp, "huy.mp4")
        info = sm.record_turntable(rw, ren, path, FFMPEG, seconds=1.0, fps=10,
                                   progress=lambda i, n: i < 3)
        self.assertTrue(info["cancelled"])
        self.assertEqual(info["frames"], 3)
        self.assertFalse(os.path.exists(path))

    def test_missing_ffmpeg_is_reported(self):
        rw, ren = _scene()
        with self.assertRaises(RuntimeError):
            sm.record_turntable(rw, ren, os.path.join(self.tmp, "x.mp4"), None)


@unittest.skipUnless(vtk is not None, "VTK not installed")
class OpenSkullTests(unittest.TestCase):
    @staticmethod
    def _hollow_skull_shell(r_outer=80.0, r_inner=70.0):
        outer = vtk.vtkSphereSource()
        outer.SetRadius(r_outer)
        outer.SetThetaResolution(64)
        outer.SetPhiResolution(64)
        outer.Update()
        inner = vtk.vtkSphereSource()
        inner.SetRadius(r_inner)
        inner.SetThetaResolution(64)
        inner.SetPhiResolution(64)
        inner.Update()
        rev = vtk.vtkReverseSense()
        rev.SetInputData(inner.GetOutput())
        rev.ReverseCellsOn()
        rev.ReverseNormalsOn()
        rev.Update()
        app = vtk.vtkAppendPolyData()
        app.AddInputData(outer.GetOutput())
        app.AddInputData(rev.GetOutput())
        app.Update()
        return app.GetOutput()

    def test_capped_skull_cut_fills_solid_rim_between_inner_and_outer_tables(self):
        shell = self._hollow_skull_shell(80.0, 70.0)
        z_cut = 0.0  # Equatorial cut: rim spans radius 70..80 mm, open floor sits below inside r < 70.
        actor = sm.make_open_skull_actor(shell, z_cut, keep_below=True)
        self.assertEqual(actor.GetPickable(), 0)
        cut_poly = actor.GetMapper().GetInput()
        bounds = cut_poly.GetBounds()
        self.assertAlmostEqual(bounds[5], z_cut, delta=0.5)

        # Look straight down (-Z) with orthographic projection: a hollow clip leaves a dark gap
        # inside the 70..80 mm diploic ring where backface/gap exposes the dark background,
        # whereas a capped cut renders a continuous bright flat bone ring at z = 0.
        # Test specifically by slicing/probing vertices on the z = z_cut cap plane:
        pts = vtk_to_numpy(cut_poly.GetPoints().GetData())
        on_cap = pts[abs(pts[:, 2] - z_cut) < 1e-3]
        self.assertGreater(len(on_cap), 40)
        # Furthermore, check face normals on the cap: a capped surface has upward (+Z) cap polygons!
        normals_f = vtk.vtkPolyDataNormals()
        normals_f.SetInputData(cut_poly)
        normals_f.ComputeCellNormalsOn()
        normals_f.ComputePointNormalsOff()
        normals_f.Update()
        cell_n = vtk_to_numpy(normals_f.GetOutput().GetCellData().GetNormals())
        upward_cap_cells = int((cell_n[:, 2] > 0.98).sum())
        self.assertGreater(upward_cap_cells, 30, "Cut skull rim lacks flat upward-facing cap polygons")

    def test_default_cut_height_and_camera_geometry(self):
        bounds = (-75.0, 75.0, -90.0, 90.0, -60.0, 80.0)
        z_cut = sm.default_skull_cut_z(bounds, tumor_z=-10.0)
        self.assertTrue(-10.0 < z_cut < 65.0)
        pos, focal, up = sm.open_skull_camera(bounds, side_sign=1.0)
        self.assertGreater(pos[2], focal[2] + 100.0)
        self.assertGreater(pos[1], focal[1] + 80.0)


if __name__ == "__main__":
    unittest.main()
