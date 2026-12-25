"""Tests for TramUNaoLib.surgery_3d (carving pen, layer opening, operating position).

Needs VTK and scipy, so run them with Slicer's Python (working directory: this folder):

    "%LOCALAPPDATA%\\slicer.org\\3D Slicer 5.12.4\\bin\\PythonSlicer.exe" -m unittest test_surgery_3d -v

Plain Python without VTK skips the whole file. Rendering is off screen.
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "TramUNao"))

try:
    import numpy as np
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
except ImportError:  # plain CPython without VTK
    vtk = None

if vtk is not None:
    from TramUNaoLib import surgery_3d as s3

# Nested spheres standing in for the head: scalp, skull, cortex, white matter.
RADII = {"scalp": 90.0, "skull": 84.0, "cortex": 74.0, "white": 60.0}
ENTRY = (0.0, 0.0, 95.0)
TARGET = (0.0, 0.0, 20.0)


def _sphere(radius, res=120):
    src = vtk.vtkSphereSource()
    src.SetRadius(radius)
    src.SetThetaResolution(res)
    src.SetPhiResolution(res)
    src.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(src.GetOutput())
    return out


def _points(poly):
    return vtk_to_numpy(poly.GetPoints().GetData())


def _head():
    cut = s3.SurgicalCut()
    for key in s3.LAYER_ORDER:
        cut.add_layer(s3.CutLayer(key, _sphere(RADII[key])))
    return cut


def _render_centre_rgb(cut, extra=()):
    """Colour of the centre pixel, camera on the entry side looking at the target."""
    ren = vtk.vtkRenderer()
    ren.SetBackground(0.0, 0.0, 0.0)
    for actor in list(cut.actors()) + list(extra):
        ren.AddActor(actor)
    light = vtk.vtkLight()
    light.SetLightTypeToHeadlight()
    ren.AddLight(light)
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(120, 120)
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(0.0, 0.0, 400.0)
    cam.SetFocalPoint(0.0, 0.0, 0.0)
    cam.SetViewUp(0.0, 1.0, 0.0)
    ren.ResetCameraClippingRange()
    rw.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.Update()
    img = vtk_to_numpy(w2i.GetOutput().GetPointData().GetScalars()).reshape(120, 120, 3)
    rw.Finalize()
    return img[60, 60].astype(float) / 255.0


@unittest.skipIf(vtk is None, "needs VTK (run with PythonSlicer)")
class WindowFieldTest(unittest.TestCase):
    def test_inside_the_cylinder_up_to_the_target_is_negative(self):
        pts = np.array([
            [0.0, 0.0, 60.0],   # on the axis, between entry and target
            [5.0, 0.0, 90.0],   # inside the radius, near the entry
            [0.0, 0.0, 10.0],   # on the axis but beyond the target
            [15.0, 0.0, 60.0],  # outside the radius
        ])
        d = s3.window_distance(pts, ENTRY, TARGET, 10.0)
        self.assertLess(d[0], 0)
        self.assertLess(d[1], 0)
        self.assertGreater(d[2], 0)
        self.assertGreater(d[3], 0)
        self.assertAlmostEqual(d[3], 5.0, places=6)

    def test_entry_equal_to_target_is_refused(self):
        with self.assertRaises(ValueError):
            s3.window_distance(np.zeros((1, 3)), TARGET, TARGET, 10.0)


@unittest.skipIf(vtk is None, "needs VTK (run with PythonSlicer)")
class PenTest(unittest.TestCase):
    def test_a_ball_removes_the_surface_inside_it_only(self):
        layer = s3.CutLayer("scalp", _sphere(90.0))
        before = layer.kept_points()
        centre = (0.0, 0.0, 90.0)
        layer.add_ball(centre, 10.0)
        self.assertTrue(layer.update())
        pts = _points(layer.surface())
        dist = np.linalg.norm(pts - np.array(centre), axis=1)
        # Clipped exactly on the ball (new points are made on the cut edge), nothing inside it.
        self.assertGreater(dist.min(), 10.0 - 0.05)
        self.assertLess(dist.min(), 10.0 + 0.5)
        # Far side untouched.
        self.assertTrue((pts[:, 2] < -89.0).any())
        self.assertLess(len(pts), before)

    def test_undo_brings_the_surface_back(self):
        cut = _head()
        full = {k: layer.kept_points() for k, layer in cut.layers.items()}
        cut.begin_stroke()
        cut.carve((0.0, 0.0, 90.0), 12.0)
        cut.begin_stroke()
        cut.carve((0.0, 90.0, 0.0), 12.0)
        cut.update()
        self.assertLess(cut.layers["scalp"].kept_points(), full["scalp"])
        self.assertTrue(cut.undo())
        cut.update()
        pts = _points(cut.layers["scalp"].surface())
        # The first stroke is still cut, the second is back.
        self.assertFalse((np.linalg.norm(pts - [0, 0, 90], axis=1) < 11.9).any())
        self.assertTrue((np.linalg.norm(pts - [0, 90, 0], axis=1) < 3.0).any())
        self.assertTrue(cut.undo())
        cut.update()
        self.assertEqual(cut.layers["scalp"].kept_points(), full["scalp"])
        self.assertFalse(cut.undo())

    def test_point_colours_survive_the_cut(self):
        poly = _sphere(50.0)
        rgb = np.tile(np.array([[200, 40, 40]], np.uint8), (poly.GetNumberOfPoints(), 1))
        arr = numpy_to_vtk(rgb, deep=True)
        arr.SetName(s3.COLOR_ARRAY)
        poly.GetPointData().SetScalars(arr)
        layer = s3.CutLayer("cortex", poly)
        layer.add_ball((0.0, 0.0, 50.0), 8.0)
        layer.update()
        # Both parts drawn (whole triangles and the clipped edge) keep the colours.
        for part in (layer.kept, layer.edge, layer.surface()):
            out = part.GetPointData().GetArray(s3.COLOR_ARRAY)
            self.assertIsNotNone(out)
            self.assertEqual(out.GetNumberOfTuples(), part.GetNumberOfPoints())
        self.assertGreater(layer.edge.GetNumberOfCells(), 0)
        np.testing.assert_array_equal(
            vtk_to_numpy(layer.edge.GetPointData().GetArray(s3.COLOR_ARRAY))[0], [200, 40, 40])

    def test_only_changed_layers_are_rebuilt_and_a_click_is_fast(self):
        """A 360 000-point layer: a click must not re-clip the whole surface (2026-12-24)."""
        import time
        layer = s3.CutLayer("cortex", _sphere(80.0, res=600))
        self.assertGreater(layer.base.GetNumberOfPoints(), 300_000)
        polys_before = layer.kept.GetPolys()
        self.assertFalse(layer.update())  # nothing changed: nothing rebuilt
        self.assertIs(layer.kept.GetPolys(), polys_before)
        t0 = time.perf_counter()
        layer.add_ball((0.0, 0.0, 80.0), 8.0)
        layer.update()
        seconds = time.perf_counter() - t0
        self.assertLess(seconds, 0.5, seconds)
        self.assertGreater(layer.edge.GetNumberOfCells(), 0)

    def test_each_click_at_the_same_spot_digs_one_layer_deeper(self):
        """The pen picks the visible surface, so clicking again reaches the next layer."""
        cut = _head()
        picker = s3.make_picker(cut.actors())  # the viewer's own picker
        ren = vtk.vtkRenderer()
        for actor in cut.actors():
            ren.AddActor(actor)
        rw = vtk.vtkRenderWindow()
        rw.SetOffScreenRendering(1)
        rw.SetSize(200, 200)
        rw.AddRenderer(ren)
        cam = ren.GetActiveCamera()
        cam.SetPosition(0.0, 0.0, 400.0)
        cam.SetFocalPoint(0.0, 0.0, 0.0)
        cam.SetViewUp(0.0, 1.0, 0.0)
        ren.ResetCameraClippingRange()
        hit_radii = []
        hit_keys = []
        for _click in range(4):
            rw.Render()
            p, actor = s3.pick(picker, ren, 100, 100)
            self.assertIsNotNone(p)
            hit_radii.append(float(np.linalg.norm(p)))
            hit_keys.append(cut.layer_of_actor(actor))
            cut.begin_stroke()
            cut.carve(p, 7.0, hit_keys[-1])
            cut.update()
        rw.Finalize()
        self.assertEqual(hit_keys, list(s3.LAYER_ORDER))
        for got, key in zip(hit_radii, s3.LAYER_ORDER):
            self.assertAlmostEqual(got, RADII[key], delta=1.0, msg=f"click on {key}: {hit_radii}")

    def test_a_click_on_the_scalp_leaves_the_skull_whole(self):
        cut = _head()
        cut.begin_stroke()
        cut.carve((0.0, 0.0, 90.0), 12.0, "scalp")
        cut.update()
        self.assertTrue(cut.layers["scalp"].is_cut)
        self.assertFalse(cut.layers["skull"].is_cut)
        # Undo rebuilds with the same depth limit.
        cut.begin_stroke()
        cut.carve((0.0, 90.0, 0.0), 12.0, "scalp")
        cut.undo()
        cut.update()
        self.assertTrue(cut.layers["scalp"].is_cut)
        self.assertFalse(cut.layers["skull"].is_cut)


@unittest.skipIf(vtk is None, "needs VTK (run with PythonSlicer)")
class OpeningTest(unittest.TestCase):
    def test_levels_open_the_outer_layers_only(self):
        cut = _head()
        cut.set_opening(1, ENTRY, TARGET, window_mm=30.0)
        cut.update()
        self.assertTrue(cut.layers["scalp"].is_cut)
        self.assertFalse(cut.layers["skull"].is_cut)
        self.assertEqual(cut.opened_label(), "Mở tới da đầu")
        cut.set_opening(3)
        cut.update()
        self.assertTrue(cut.layers["cortex"].is_cut)
        self.assertFalse(cut.layers["white"].is_cut)
        cut.set_opening(0)
        cut.update()
        self.assertFalse(any(layer.is_cut for layer in cut.ordered()))
        self.assertEqual(cut.opened_label(), "Nguyên vẹn")

    def test_deeper_windows_are_narrower(self):
        cut = _head()
        cut.set_opening(4, ENTRY, TARGET, window_mm=30.0)
        cut.update()
        hole = []
        for key in s3.LAYER_ORDER:
            pts = _points(cut.layers[key].surface())
            top = pts[pts[:, 2] > 0]
            hole.append(float(np.linalg.norm(top[:, :2], axis=1).min()))
        self.assertEqual(hole, sorted(hole, reverse=True), hole)
        self.assertAlmostEqual(hole[0], 30.0, delta=0.5)

    def test_what_the_camera_sees_changes_layer_by_layer(self):
        tumour = vtk.vtkActor()
        mapper = vtk.vtkPolyDataMapper()
        src = vtk.vtkSphereSource()
        src.SetRadius(15.0)
        src.SetCenter(*TARGET)
        mapper.SetInputConnection(src.GetOutputPort())
        tumour.SetMapper(mapper)
        tumour.GetProperty().SetColor(1.0, 0.0, 0.0)
        cut = _head()
        seen = []
        for level in range(5):
            cut.set_opening(level, ENTRY, TARGET, window_mm=30.0)
            cut.update()
            seen.append(_render_centre_rgb(cut, extra=[tumour]))
        scalp, skull, cortex, white, tumour_rgb = seen
        # Each level shows a different colour at the centre; the last one is the red tumour.
        for a, b in zip(seen, seen[1:]):
            self.assertGreater(np.abs(a - b).max(), 0.03, seen)
        self.assertGreater(tumour_rgb[0], 0.5)
        self.assertLess(tumour_rgb[1], 0.2)


@unittest.skipIf(vtk is None, "needs VTK (run with PythonSlicer)")
class PositionTest(unittest.TestCase):
    def test_supine_surgeon_looks_down_from_the_head_end(self):
        pos, up, ceiling = s3.surgical_camera("supine", (0, 0, 0), 100.0)
        self.assertGreater(pos[1], 0)   # above the face
        self.assertGreater(pos[2], 0)   # on the vertex side
        self.assertLess(up[2], 0)       # the feet are at the top of the picture
        np.testing.assert_allclose(ceiling, [0, 1, 0], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(pos)), 100.0, places=6)

    def test_turning_the_face_left_puts_the_right_side_up(self):
        _pos, _up, ceiling = s3.surgical_camera("supine", (0, 0, 0), 100.0, turn_deg=90.0)
        np.testing.assert_allclose(ceiling, [1, 0, 0], atol=1e-9)
        _pos, _up, ceiling = s3.surgical_camera("supine", (0, 0, 0), 100.0, turn_deg=-90.0)
        np.testing.assert_allclose(ceiling, [-1, 0, 0], atol=1e-9)

    def test_chin_down_brings_the_vertex_up(self):
        _pos, _up, ceiling = s3.surgical_camera("supine", (0, 0, 0), 100.0, flex_deg=30.0)
        self.assertAlmostEqual(ceiling[2], np.sin(np.radians(30.0)), places=9)

    def test_tilt_to_the_left_shoulder(self):
        head_s_in_body = s3.head_rotation(tilt_deg=20.0) @ np.array([0.0, 0.0, 1.0])
        self.assertLess(head_s_in_body[0], 0)  # the vertex moves to the patient's left

    def test_other_positions(self):
        _pos, _up, ceiling = s3.surgical_camera("prone", (0, 0, 0), 100.0)
        np.testing.assert_allclose(ceiling, [0, -1, 0], atol=1e-9)
        _pos, _up, ceiling = s3.surgical_camera("lateral_left", (0, 0, 0), 100.0)
        np.testing.assert_allclose(ceiling, [1, 0, 0], atol=1e-9)
        pos, _up, ceiling = s3.surgical_camera("sitting", (0, 0, 0), 100.0)
        np.testing.assert_allclose(ceiling, [0, 0, 1], atol=1e-9)
        self.assertLess(pos[1], 0)  # the surgeon stands behind the head
        with self.assertRaises(ValueError):
            s3.surgical_camera("standing", (0, 0, 0), 100.0)

    def test_pose_label(self):
        self.assertEqual(s3.pose_label("supine"), "Nằm ngửa")
        self.assertEqual(s3.pose_label("supine", 30, 10, 0), "Nằm ngửa · xoay trái 30° · cúi 10°")
        self.assertEqual(s3.pose_label("prone", -45, -15, 10),
                         "Nằm sấp · xoay phải 45° · ngửa 15° · nghiêng trái 10°")

    def test_fit_distance_keeps_the_whole_head_in_view(self):
        pts = _points(_sphere(90.0))
        focal = np.array([0.0, 50.0, 70.0])  # a target near the vertex, off the centre
        d = s3.fit_distance(pts, focal, 30.0)
        pos, _up, _ceiling = s3.surgical_camera("supine", focal, d)
        # Every point lies inside the 30 degree view cone around camera -> focal.
        axis = (focal - pos) / np.linalg.norm(focal - pos)
        rel = pts - pos
        angle = np.degrees(np.arccos(np.clip(rel @ axis / np.linalg.norm(rel, axis=1), -1, 1)))
        self.assertLess(angle.max(), 15.0)
        with self.assertRaises(ValueError):
            s3.fit_distance(np.zeros((0, 3)), focal, 30.0)

    def test_nearest_entry(self):
        pts = _points(_sphere(90.0))
        entry = s3.nearest_entry(pts, (0.0, 30.0, 0.0))
        self.assertGreater(entry[1], 89.0)


@unittest.skipIf(vtk is None, "needs VTK (run with PythonSlicer)")
class SurgicalStageTest(unittest.TestCase):
    def _world_points(self, actor):
        poly = actor.GetMapper().GetInput()
        pts = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
        mat = actor.GetUserMatrix()
        if mat is None:
            return pts
        m = np.array([[mat.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=float)
        return pts @ m[:3, :3].T + m[:3, 3][None, :]

    def test_all_five_positions_build_unpickable_table_and_body(self):
        head = _sphere(90.0, res=48)
        stage = s3.SurgicalStage(_points(head))
        self.assertEqual(len(stage.actors()), 10)
        for actor in stage.actors():
            self.assertEqual(actor.GetPickable(), 0)
        for pos_key in s3.POSITION_KEYS:
            stage.set_pose(pos_key, 0.0, 0.0, 0.0, 15.0)
            self.assertGreater(stage.drape_actor.GetMapper().GetInput().GetNumberOfPoints(), 100)
            self.assertGreater(stage.pad_actor.GetMapper().GetInput().GetNumberOfPoints(), 20)
            self.assertGreater(stage.neck_actor.GetMapper().GetInput().GetNumberOfPoints(), 50)
            self.assertGreater(stage.clamp_actor.GetMapper().GetInput().GetNumberOfPoints(), 20)
            self.assertGreater(stage.floor_actor.GetMapper().GetInput().GetNumberOfPoints(), 4)

    def test_table_pad_sits_on_the_dependent_side_for_each_position(self):
        head = _sphere(90.0, res=40)
        stage = s3.SurgicalStage(_points(head))
        # Supine: table pad below back (-y)
        stage.set_pose("supine")
        pad = self._world_points(stage.pad_actor)
        self.assertLess(pad[:, 1].mean(), -100.0)
        # Prone: table pad below chest (+y)
        stage.set_pose("prone")
        pad = self._world_points(stage.pad_actor)
        self.assertGreater(pad[:, 1].mean(), 120.0)
        # Lateral left: patient lies on left side (-x), table pad below -x
        stage.set_pose("lateral_left")
        pad = self._world_points(stage.pad_actor)
        self.assertLess(pad[:, 0].mean(), -200.0)
        # Lateral right: patient lies on right side (+x), table pad below +x
        stage.set_pose("lateral_right")
        pad = self._world_points(stage.pad_actor)
        self.assertGreater(pad[:, 0].mean(), 200.0)
        # Sitting: legs extend forward (+y) and backrest behind (-y)
        stage.set_pose("sitting")
        drape = self._world_points(stage.drape_actor)
        self.assertGreater(drape[:, 1].max(), 300.0)
        self.assertLess(drape[:, 2].min(), -700.0)

    def test_head_rotation_keeps_neck_attached_and_moves_table_in_head_space(self):
        head = _sphere(90.0, res=40)
        stage = s3.SurgicalStage(_points(head))
        stage.set_pose("supine", 0.0, 0.0, 0.0)
        pad0 = self._world_points(stage.pad_actor)
        stage.set_pose("supine", turn_deg=45.0, flex_deg=25.0, tilt_deg=-15.0)
        pad1 = self._world_points(stage.pad_actor)
        self.assertGreater(float(np.linalg.norm(pad1.mean(axis=0) - pad0.mean(axis=0))), 200.0)
        # Neck top ring stays anchored inside the base of the head even under extreme rotation.
        neck_pts = self._world_points(stage.neck_actor)
        dist_to_top = np.linalg.norm(neck_pts - stage.frame["neck_top"][None, :], axis=1).min()
        self.assertLess(dist_to_top, stage.frame["neck_rx"] + 15.0)

    def test_overview_camera_renders_head_body_and_table_in_every_position(self):
        head = _sphere(90.0, res=40)
        head_actor = vtk.vtkActor()
        hm = vtk.vtkPolyDataMapper()
        hm.SetInputData(head)
        head_actor.SetMapper(hm)
        head_actor.GetProperty().SetColor(*s3.LAYER_RGB["scalp"])
        stage = s3.SurgicalStage(_points(head))

        ren = vtk.vtkRenderer()
        ren.SetBackground(0.0, 0.0, 0.0)
        ren.AddActor(head_actor)
        for actor in stage.actors():
            ren.AddActor(actor)
        light = vtk.vtkLight()
        light.SetLightTypeToHeadlight()
        ren.AddLight(light)
        rw = vtk.vtkRenderWindow()
        rw.SetOffScreenRendering(1)
        rw.SetSize(320, 200)
        rw.AddRenderer(ren)
        cam = ren.GetActiveCamera()

        for pos_key in s3.POSITION_KEYS:
            stage.set_pose(pos_key, turn_deg=20.0, flex_deg=10.0, tilt_deg=0.0)
            cpos, cfocal, cup = s3.overview_camera(
                pos_key, stage.overview_points_head(), view_angle_deg=cam.GetViewAngle(),
                aspect=320.0 / 200.0, turn_deg=20.0, flex_deg=10.0, tilt_deg=0.0,
            )
            cam.SetPosition(*cpos)
            cam.SetFocalPoint(*cfocal)
            cam.SetViewUp(*cup)
            ren.ResetCameraClippingRange()
            rw.Render()
            w2i = vtk.vtkWindowToImageFilter()
            w2i.SetInput(rw)
            w2i.SetInputBufferTypeToRGB()
            w2i.ReadFrontBufferOff()
            w2i.Update()
            img = vtk_to_numpy(w2i.GetOutput().GetPointData().GetScalars()).reshape(200, 320, 3)
            lit = (img.sum(axis=2) > 20)
            # Substantial visible scene and clean dark margins around the border (not clipped off).
            self.assertGreater(int(lit.sum()), 3000, f"{pos_key}: scene too small or missing")
            border_lit = lit[0, :].mean() + lit[-1, :].mean() + lit[:, 0].mean() + lit[:, -1].mean()
            self.assertLess(border_lit, 0.08, f"{pos_key}: stage clipped by viewport border ({border_lit:.3f})")
        rw.Finalize()

    def test_bed_elevation_tilts_tabletop_while_keeping_pedestal_flat_on_floor(self):
        head = _sphere(90.0, res=40)
        stage = s3.SurgicalStage(_points(head))
        stage.set_pose("supine", 0.0, 0.0, 0.0, bed_deg=25.0)
        _pos, _up, ceiling_h = s3.surgical_camera("supine", (0, 0, 0), 400.0, bed_deg=25.0)
        # Head end (+z) now has a positive component along the room ceiling (elevated above feet).
        self.assertAlmostEqual(float(ceiling_h[2]), np.sin(np.radians(25.0)), places=6)
        # Tabletop pad is tilted relative to floor: head end of pad sits higher along ceiling_h than foot end.
        pad = self._world_points(stage.pad_actor)
        head_pad_h = float((pad[pad[:, 2] > -400.0] @ ceiling_h).mean())
        foot_pad_h = float((pad[pad[:, 2] < -900.0] @ ceiling_h).mean())
        self.assertGreater(head_pad_h - foot_pad_h, 250.0)
        # Floor actor stays strictly perpendicular to ceiling_h (zero tilt across its whole span).
        floor_pts = self._world_points(stage.floor_actor)
        floor_h = floor_pts @ ceiling_h
        self.assertLess(float(floor_h.max() - floor_h.min()), 20.0)

    def test_suggest_pose_puts_lesion_near_apex_within_safe_neck_limits(self):
        cases = [
            ("right_frontal", (45.0, 75.0, 30.0), (0.0, 0.0, 0.0), {"supine"}),
            ("left_temporal", (-82.0, 5.0, 10.0), (0.0, 0.0, 0.0), {"lateral_right"}),
            ("right_retrosigmoid", (65.0, -55.0, -10.0), (0.0, 0.0, 0.0), {"lateral_left", "prone"}),
            ("midline_occipital", (0.0, -85.0, -15.0), (0.0, 0.0, 0.0), {"prone"}),
            ("left_parasagittal_vertex", (-25.0, 20.0, 82.0), (0.0, 0.0, 0.0), {"supine"}),
        ]
        for name, entry, target, allowed_pos in cases:
            rec = s3.suggest_pose_for_target(entry, target, bed_deg=15.0)
            self.assertIn(rec["position"], allowed_pos, f"{name}: got {rec}")
            self.assertLessEqual(abs(rec["turn_deg"]), 60)
            self.assertTrue(-25 <= rec["flex_deg"] <= 30)
            self.assertLessEqual(abs(rec["tilt_deg"]), 20)
            # Verify geometrically that the outward axis actually aligns near ceiling zenith.
            _p, _u, ceil_h = s3.surgical_camera(
                rec["position"], target, 400.0,
                rec["turn_deg"], rec["flex_deg"], rec["tilt_deg"], bed_deg=rec["bed_deg"],
            )
            u_h = np.asarray(entry, float) - np.asarray(target, float)
            u_h /= np.linalg.norm(u_h)
            actual_deg = np.degrees(np.arccos(np.clip(float(u_h @ ceil_h), -1.0, 1.0)))
            self.assertAlmostEqual(actual_deg, rec["zenith_angle_deg"], delta=0.2)
            self.assertLess(actual_deg, 25.0, f"{name}: too far from apex ({actual_deg:.1f} deg, {rec})")

    def test_approach_presets_have_valid_positions_and_pose_labels(self):
        self.assertEqual(s3.pose_label("supine", 30, -15, 5, bed_deg=15),
                         "Nằm ngửa · nâng bàn 15° · xoay trái 30° · ngửa 15° · nghiêng trái 5°")
        self.assertEqual(s3.pose_label("sitting", 0, 25, 0, bed_deg=20), "Ngồi · cúi 25°")
        for key, _lbl, pos_key, trn, flx, tlt, bed in s3.APPROACH_PRESETS[1:]:
            self.assertIn(pos_key, s3.POSITION_KEYS, key)
            pos, up, ceil = s3.surgical_camera(pos_key, (0, 0, 0), 300.0, trn, flx, tlt, bed_deg=bed)
            self.assertAlmostEqual(float(np.linalg.norm(pos)), 300.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(up)), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(ceil)), 1.0, places=5)


def _vessel(x, depth_z, radius=1.5, half_len=40.0):
    """Surface points of a straight vessel along y, crossing x at height depth_z."""
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ys = np.linspace(-half_len, half_len, 81)
    ring = np.stack([x + radius * np.cos(angles), np.zeros_like(angles), depth_z + radius * np.sin(angles)], 1)
    return np.concatenate([ring + np.array([0.0, y, 0.0]) for y in ys])


@unittest.skipIf(vtk is None, "needs VTK (run with PythonSlicer)")
class CustomPathTest(unittest.TestCase):
    """Entry at z 95, target at z 20 on the z axis: depth from the entry is 95 - z."""

    def test_segment_distance_measures_to_the_nearest_end_beyond_the_path(self):
        pts = [(4.0, 0.0, 60.0), (0.0, 3.0, 10.0), (0.0, 0.0, 100.0)]
        dist, depth = s3.segment_distance(pts, ENTRY, TARGET)
        np.testing.assert_allclose(dist, [4.0, np.hypot(3.0, 10.0), 5.0], atol=1e-9)
        np.testing.assert_allclose(depth, [35.0, 75.0, 0.0], atol=1e-9)
        with self.assertRaises(ValueError):
            s3.segment_distance(pts, ENTRY, ENTRY)

    def test_clearance_reports_inside_near_and_clear_with_depth(self):
        structures = {
            "Động mạch": _vessel(x=3.0, depth_z=50.0),   # surface 1.5 mm from the axis
            "Tĩnh mạch": _vessel(x=9.5, depth_z=70.0),   # surface 8 mm from the axis
            "Bó vỏ-tủy": _vessel(x=30.0, depth_z=40.0),
            "Rỗng": np.zeros((0, 3)),
            "Thiếu": None,
        }
        rows = s3.corridor_clearance(ENTRY, TARGET, 10.0, structures)
        self.assertEqual([r["name"] for r in rows], ["Động mạch", "Tĩnh mạch", "Bó vỏ-tủy"])
        artery, vein, tract = rows
        self.assertEqual(artery["status"], "inside")
        self.assertAlmostEqual(artery["clearance_mm"], -3.5, places=1)
        self.assertAlmostEqual(artery["depth_mm"], 45.0, places=1)
        self.assertEqual(vein["status"], "near")
        self.assertAlmostEqual(vein["clearance_mm"], 3.0, places=1)
        self.assertAlmostEqual(vein["depth_mm"], 25.0, places=1)
        self.assertEqual(tract["status"], "clear")
        self.assertEqual(s3.path_status(rows), "inside")
        self.assertEqual(s3.path_status(rows[1:]), "near")
        self.assertEqual(s3.path_status([]), "clear")
        # A narrower corridor moves the artery out of the tube.
        narrow = s3.corridor_clearance(ENTRY, TARGET, 2.0, {"Động mạch": structures["Động mạch"]})
        self.assertEqual(narrow[0]["status"], "near")

    def test_corridor_tube_has_the_diameter_and_length(self):
        poly = s3.corridor_polydata(ENTRY, TARGET, 10.0)
        x0, x1, y0, y1, z0, z1 = poly.GetBounds()
        self.assertAlmostEqual(x1 - x0, 10.0, delta=0.1)
        self.assertAlmostEqual(y1 - y0, 10.0, delta=0.1)
        self.assertAlmostEqual(z1 - z0, 75.0, delta=0.1)
        actor = s3.corridor_actor(ENTRY, TARGET, 10.0, status="inside")
        self.assertEqual(actor.GetPickable(), 0)
        self.assertEqual(tuple(round(c, 2) for c in actor.GetProperty().GetColor()), s3.PATH_RGB["inside"])
        self.assertAlmostEqual(s3.path_length_mm(ENTRY, TARGET), 75.0)

    def test_path_view_looks_down_the_path_from_outside(self):
        pos, focal, up = s3.path_view_camera(ENTRY, TARGET, back_mm=100.0)
        np.testing.assert_allclose(pos, (0.0, 0.0, 195.0), atol=1e-9)
        np.testing.assert_allclose(focal, TARGET, atol=1e-9)
        self.assertAlmostEqual(float(np.dot(up, pos - focal)), 0.0, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(up)), 1.0, places=9)

    def test_corridor_clearance_aabb_prefilter_matches_bruteforce_on_large_cloud(self):
        rng = np.random.default_rng(42)
        entry = np.array([40.0, 25.0, 80.0])
        target = np.array([5.0, -10.0, 15.0])
        cloud_near = rng.uniform(-90.0, 90.0, size=(50000, 3))
        # Inject one exact closest point NOT on a stride boundary so only the full scan finds it.
        cloud_near[137] = np.array([22.5, 7.5, 47.5]) + np.array([3.2, 0.0, 0.0])
        cloud_far = rng.uniform(-120.0, -40.0, size=(20000, 3))
        structures = {"Near": cloud_near, "Far": cloud_far}
        rows = s3.corridor_clearance(entry, target, 10.0, structures)
        by_name = {r["name"]: r for r in rows}
        for name, pts in structures.items():
            d, dep = s3.segment_distance(pts, entry, target)
            idx = int(np.argmin(d))
            self.assertAlmostEqual(by_name[name]["clearance_mm"], round(float(d[idx]) - 5.0, 1), places=6)
            self.assertAlmostEqual(by_name[name]["depth_mm"], round(float(dep[idx]), 1), places=6)
            np.testing.assert_allclose(by_name[name]["point"], pts[idx], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
