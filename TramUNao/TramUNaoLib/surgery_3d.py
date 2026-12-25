"""Surgical 3D tools of the viewer panel: carving pen, layer-by-layer opening, operating position.

Uses only VTK, numpy and scipy, so it runs in PythonSlicer without the Slicer application
and is tested off screen (tests/test_surgery_3d.py).

Carving and opening work on plain surfaces (scalp, skull, cortex, white matter). Each
surface keeps one signed distance per point to the region removed so far (negative
inside); vtkClipPolyData then keeps the part where that distance is positive. A pen
click only updates the points near it (KD-tree ball query), so the cost of a click is
one clip of the surface, not one distance evaluation per sphere per point.

Operating position: the head is not moved in the scene (segments, fibres and plan lines
stay where they are); the camera is put where the surgeon's eye would be for that
position and head rotation, which shows the same picture.
"""

import math

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

CUT_ARRAY = "TramUNaoCut"
COLOR_ARRAY = "Colors"
# Points this far outside every removed region keep the "far" value. An edge that crosses
# a cut is much shorter than this, so both its ends always carry the true distance.
CUT_MARGIN_MM = 4.0
FAR_MM = 1.0e4

PEN_SIZES_MM = (3, 5, 8, 12)
DEFAULT_PEN_MM = 5

# Layers from outside in, with the colours used for the inside of a cut (back faces).
LAYER_ORDER = ("scalp", "skull", "cortex", "white")
LAYER_LABELS = {
    "scalp": "Da đầu",
    "skull": "Xương sọ",
    "cortex": "Vỏ não",
    "white": "Chất trắng",
}
LAYER_RGB = {
    "scalp": (0.86, 0.66, 0.56),
    "skull": (0.90, 0.86, 0.74),
    "cortex": (0.86, 0.64, 0.66),
    "white": (0.95, 0.93, 0.88),
}
LAYER_CUT_RGB = {
    "scalp": (0.55, 0.20, 0.18),
    "skull": (0.62, 0.52, 0.40),
    "cortex": (0.52, 0.34, 0.36),
    "white": (0.80, 0.78, 0.72),
}
# Each deeper layer is opened a little narrower than the one above it (a stepped window,
# as in an operative exposure), so every opened layer stays visible around the next.
WINDOW_STEP = 0.14


def _deep_copy(poly):
    out = vtk.vtkPolyData()
    out.DeepCopy(poly)
    return out


def _with_normals(poly):
    if poly.GetPointData().GetNormals() is not None:
        return _deep_copy(poly)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.ComputePointNormalsOn()
    normals.Update()
    return _deep_copy(normals.GetOutput())


def sphere_distance(points, center, radius):
    """Signed distance (mm) of each point to a ball: negative inside."""
    return np.linalg.norm(np.asarray(points, float) - np.asarray(center, float)[None, :], axis=1) - float(radius)


def window_distance(points, entry, target, radius):
    """Signed distance-like field of an opening window: negative inside.

    The window is a cylinder of `radius` around the line entry -> target, cut off at the
    plane through `target` (nothing beyond the target is opened) and open towards the
    entry side, so it goes through the head on the entry side only.
    """
    pts = np.asarray(points, float)
    entry = np.asarray(entry, float)
    target = np.asarray(target, float)
    axis = target - entry
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        raise ValueError("Điểm vào trùng điểm đích.")
    axis /= length
    rel = pts - target[None, :]
    along = rel @ axis  # > 0 beyond the target
    radial = np.linalg.norm(rel - along[:, None] * axis[None, :], axis=1)
    return np.maximum(radial - float(radius), along)


def _triangle_cells(tris):
    """vtkCellArray of (n, 3) point-index triangles."""
    from vtk.util.numpy_support import ID_TYPE_CODE, numpy_to_vtkIdTypeArray
    n = len(tris)
    offsets = np.arange(0, 3 * n + 1, 3, dtype=ID_TYPE_CODE)
    conn = np.ascontiguousarray(tris, dtype=ID_TYPE_CODE).ravel()
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(conn, deep=True))
    return cells


class CutLayer:
    """One surface that the pen and the layer opening cut into, drawn by two VTK actors.

    `actor` draws the triangles wholly outside the removed region: they share the
    surface's own points, only the triangle list is rebuilt (numpy, tens of ms on a
    700 000-point cortex). `edge_actor` draws the few triangles the cut runs through,
    clipped exactly on it, so the edge of a hole is round and not saw-toothed. On the
    real case (2026-12-24) clipping whole layers took 1.3 s per layer and a pen click
    4-8 s; a drag of 13 mouse moves took 102 s.
    """

    def __init__(self, key, poly, rgb=None, cut_rgb=None, opacity=1.0):
        from scipy.spatial import cKDTree

        if poly is None or poly.GetNumberOfPoints() == 0:
            raise ValueError(f"Lớp {key} rỗng.")
        self.key = key
        tri = vtk.vtkTriangleFilter()
        tri.SetInputData(_with_normals(poly))
        tri.PassVertsOff()
        tri.PassLinesOff()
        tri.Update()
        self.base = _deep_copy(tri.GetOutput())
        self.points = vtk_to_numpy(self.base.GetPoints().GetData()).astype(np.float64)
        self.tris = vtk_to_numpy(self.base.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
        self.tree = cKDTree(self.points)
        n = len(self.points)
        self.pen = np.full(n, FAR_MM)
        self.window = np.full(n, FAR_MM)
        self._dirty = False
        self._cut = numpy_to_vtk(np.full(n, FAR_MM), deep=True)
        self._cut.SetName(CUT_ARRAY)
        self.base.GetPointData().AddArray(self._cut)
        # vtkClipPolyData ignores SetInputArrayToProcess and clips on the active scalars
        # ("Cannot clip without clip function or input scalars", VTK 9.6). The colours stay
        # as a named array that the mapper selects.
        self.base.GetPointData().SetActiveScalars(CUT_ARRAY)

        # Whole triangles kept: the surface's points and point data, a new triangle list.
        self.kept = vtk.vtkPolyData()
        self.kept.SetPoints(self.base.GetPoints())
        self.kept.GetPointData().ShallowCopy(self.base.GetPointData())
        self.kept.SetPolys(self.base.GetPolys())
        # Triangles the cut runs through, clipped on the cut.
        self.band = vtk.vtkPolyData()
        self.band.SetPoints(self.base.GetPoints())
        self.band.GetPointData().ShallowCopy(self.base.GetPointData())
        self.band.SetPolys(vtk.vtkCellArray())
        self.clip = vtk.vtkClipPolyData()
        self.clip.SetInputData(self.band)
        self.clip.SetValue(0.0)
        self.clip.GenerateClipScalarsOff()
        self.edge = vtk.vtkPolyData()

        prop = vtk.vtkProperty()
        prop.SetColor(*(rgb or LAYER_RGB.get(key, (0.8, 0.8, 0.8))))
        prop.SetAmbient(0.15)
        prop.SetDiffuse(0.85)
        prop.SetSpecular(0.30)
        prop.SetSpecularPower(28)
        prop.SetOpacity(float(opacity))
        back = vtk.vtkProperty()
        back.SetColor(*(cut_rgb or LAYER_CUT_RGB.get(key, (0.4, 0.3, 0.3))))
        back.SetAmbient(0.25)
        back.SetDiffuse(0.65)
        has_colors = self.base.GetPointData().GetArray(COLOR_ARRAY) is not None
        self.actor = self._make_actor(self.kept, prop, back, has_colors)
        self.edge_actor = self._make_actor(self.edge, prop, back, has_colors)

    @staticmethod
    def _make_actor(poly, prop, back, has_colors):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        if has_colors:
            mapper.SetScalarModeToUsePointFieldData()
            mapper.SelectColorArray(COLOR_ARRAY)
            mapper.SetColorModeToDirectScalars()
            mapper.ScalarVisibilityOn()
        else:
            mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.SetProperty(prop)
        actor.SetBackfaceProperty(back)
        return actor

    @property
    def actors(self):
        return (self.actor, self.edge_actor)

    @property
    def is_cut(self):
        return bool((self.pen < CUT_MARGIN_MM).any() or (self.window < CUT_MARGIN_MM).any())

    def surface(self):
        """The visible surface as one polydata (kept + clipped edge, unused points dropped)."""
        append = vtk.vtkAppendPolyData()
        append.AddInputData(self.kept)
        append.AddInputData(self.edge)
        clean = vtk.vtkCleanPolyData()
        clean.SetInputConnection(append.GetOutputPort())
        clean.PointMergingOff()
        clean.Update()
        return _deep_copy(clean.GetOutput())

    def kept_points(self):
        return self.surface().GetNumberOfPoints()

    def reset_pen(self):
        if (self.pen < CUT_MARGIN_MM).any():
            self._dirty = True
        self.pen.fill(FAR_MM)

    def add_ball(self, center, radius):
        idx = self.tree.query_ball_point(np.asarray(center, float), float(radius) + CUT_MARGIN_MM)
        if not idx:
            return 0
        idx = np.asarray(idx, dtype=np.int64)
        d = sphere_distance(self.points[idx], center, radius)
        self.pen[idx] = np.minimum(self.pen[idx], d)
        self._dirty = True
        return int((d < 0).sum())

    def set_window(self, entry=None, target=None, radius=None):
        if entry is None or radius is None or radius <= 0:
            if (self.window < CUT_MARGIN_MM).any():
                self._dirty = True
            self.window.fill(FAR_MM)
        else:
            self.window = window_distance(self.points, entry, target, radius)
            self._dirty = True

    def update(self):
        """Rebuild what is drawn when the cut changed; returns True when anything is cut away."""
        field = np.minimum(self.pen, self.window)
        removed = field < 0
        if not self._dirty:
            return bool(removed.any())
        self._dirty = False
        inside = removed[self.tris].sum(axis=1)
        if not removed.any():
            self.kept.SetPolys(self.base.GetPolys())
            self.band.SetPolys(vtk.vtkCellArray())
            self.edge.Initialize()
        else:
            self.kept.SetPolys(_triangle_cells(self.tris[inside == 0]))
            crossing = self.tris[(inside > 0) & (inside < 3)]
            vtk_to_numpy(self._cut)[:] = field
            self._cut.Modified()
            self.band.SetPolys(_triangle_cells(crossing))
            self.band.Modified()
            self.clip.Update()
            self.edge.DeepCopy(self.clip.GetOutput())
        self.kept.Modified()
        self.edge.Modified()
        return bool(removed.any())


class SurgicalCut:
    """The layer stack of one case: pen strokes (with undo) and the stepped opening."""

    def __init__(self):
        self.layers = {}
        self.strokes = []  # list of strokes; a stroke is a list of (center, radius, layers cut)
        self.open_level = 0
        self.window_mm = 30.0
        self.entry = None
        self.target = None

    def add_layer(self, layer):
        self.layers[layer.key] = layer

    def ordered(self):
        return [self.layers[k] for k in LAYER_ORDER if k in self.layers]

    def actors(self):
        return [actor for layer in self.ordered() for actor in layer.actors]

    def begin_stroke(self):
        self.strokes.append([])

    def layer_of_actor(self, actor):
        for layer in self.ordered():
            if actor is layer.actor or actor is layer.edge_actor:
                return layer.key
        return None

    def stroke_count(self):
        return sum(1 for stroke in self.strokes if stroke)

    def carve(self, center, radius, hit_key=None):
        """Remove a ball from the layer `hit_key` and every layer outside it; returns points removed.

        Deeper layers are left alone, so clicking again at the same spot opens exactly one
        more layer (a 7 mm ball on the scalp would otherwise reach the skull 6 mm below).
        Without `hit_key` the ball cuts every layer.
        """
        keys = [layer.key for layer in self.ordered()]
        depth = keys.index(hit_key) + 1 if hit_key in keys else len(keys)
        if not self.strokes:
            self.strokes.append([])
        self.strokes[-1].append((tuple(float(c) for c in center), float(radius), depth))
        removed = 0
        for layer in self.ordered()[:depth]:
            removed += layer.add_ball(center, radius)
        return removed

    def undo(self):
        """Drop the last non-empty stroke and rebuild every pen field. False when nothing to undo."""
        while self.strokes and not self.strokes[-1]:
            self.strokes.pop()
        if not self.strokes:
            return False
        self.strokes.pop()
        for i, layer in enumerate(self.ordered()):
            layer.reset_pen()
            for stroke in self.strokes:
                for center, radius, depth in stroke:
                    if i < depth:
                        layer.add_ball(center, radius)
        return True

    def clear_pen(self):
        self.strokes = []
        for layer in self.ordered():
            layer.reset_pen()

    def window_radius(self, depth_index):
        return self.window_mm * max(0.2, 1.0 - WINDOW_STEP * depth_index)

    def set_opening(self, level, entry=None, target=None, window_mm=None):
        """Open the `level` outermost layers along entry -> target (0 closes them all)."""
        if entry is not None:
            self.entry = np.asarray(entry, float)
        if target is not None:
            self.target = np.asarray(target, float)
        if window_mm is not None:
            self.window_mm = float(window_mm)
        self.open_level = max(0, int(level))
        for i, layer in enumerate(self.ordered()):
            if i < self.open_level and self.entry is not None and self.target is not None:
                layer.set_window(self.entry, self.target, self.window_radius(i))
            else:
                layer.set_window(None)

    def update(self):
        return [layer.update() for layer in self.ordered()]

    def opened_label(self):
        layers = self.ordered()
        if self.open_level <= 0 or not layers:
            return "Nguyên vẹn"
        deepest = layers[min(self.open_level, len(layers)) - 1]
        return "Mở tới " + LAYER_LABELS.get(deepest.key, deepest.key).lower()


def make_picker(actors):
    """Picker for the pen, limited to the layer actors.

    vtkPropPicker finds the actor by hardware selection and the point from the depth
    buffer: 90 ms on four 640 000-point layers, where vtkCellPicker tested every
    triangle and took 1.8 s per mouse event (measured 2026-12-24, same picked point).
    """
    picker = vtk.vtkPropPicker()
    picker.PickFromListOn()
    for actor in actors:
        picker.AddPickList(actor)
    return picker


def pick(picker, renderer, x, y):
    """(RAS point, picked actor) under display pixel (x, y), or (None, None)."""
    if not picker.Pick(float(x), float(y), 0.0, renderer) or picker.GetActor() is None:
        return None, None
    return np.array(picker.GetPickPosition(), dtype=float), picker.GetActor()


def nearest_entry(surface_points, target):
    """Point of `surface_points` nearest to `target` (shortest way in from the surface)."""
    pts = np.asarray(surface_points, float)
    if len(pts) == 0:
        raise ValueError("Không có bề mặt để chọn điểm vào.")
    d = np.linalg.norm(pts - np.asarray(target, float)[None, :], axis=1)
    return pts[int(np.argmin(d))]


# Operating positions in the patient's own RAS axes (R = +x, A = +y, S = +z) with the head
# straight: which body direction points to the ceiling, and which one to the surgeon.
SURGICAL_POSITIONS = (
    ("supine", "Nằm ngửa", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ("prone", "Nằm sấp", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    # Lying on the left side: the right side faces the ceiling.
    ("lateral_left", "Nằm nghiêng trái", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("lateral_right", "Nằm nghiêng phải", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    # Sitting: the vertex faces the ceiling, the surgeon stands behind the head.
    ("sitting", "Ngồi", (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
)
POSITION_KEYS = tuple(p[0] for p in SURGICAL_POSITIONS)
SURGEON_ELEVATION_DEG = 50.0


def _rot_x(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _rot_y(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def head_rotation(turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0):
    """Head axes -> body axes.

    turn > 0 turns the face to the patient's left, flex > 0 brings the chin to the chest,
    tilt > 0 brings the left ear to the left shoulder.
    """
    return _rot_z(turn_deg) @ _rot_x(-flex_deg) @ _rot_y(-tilt_deg)


def surgical_camera(position, focal, distance, turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0,
                    elevation_deg=SURGEON_ELEVATION_DEG):
    """(camera position, view up, ceiling direction) in scene RAS for an operating position.

    The surgeon stands on the `toward-surgeon` side of the table and looks down at
    `elevation_deg` onto `focal`. The scene (the head) does not move: the room's
    directions are turned into head coordinates instead.
    """
    entry = {p[0]: p for p in SURGICAL_POSITIONS}.get(position)
    if entry is None:
        raise ValueError(f"Tư thế không rõ: {position}")
    ceiling_b = np.asarray(entry[2], float)
    surgeon_b = np.asarray(entry[3], float)
    e = math.radians(float(elevation_deg))
    view_b = surgeon_b * math.cos(e) + ceiling_b * math.sin(e)
    up_b = ceiling_b * math.cos(e) - surgeon_b * math.sin(e)
    to_head = head_rotation(turn_deg, flex_deg, tilt_deg).T
    view_h = to_head @ view_b
    up_h = to_head @ up_b
    ceiling_h = to_head @ ceiling_b
    pos = np.asarray(focal, float) + float(distance) * view_h / np.linalg.norm(view_h)
    return pos, up_h / np.linalg.norm(up_h), ceiling_h


def fit_distance(points, focal, view_angle_deg, margin=1.08):
    """Camera distance from `focal` at which every point fits in a view of `view_angle_deg`.

    The operating-position camera aims at the target, not at the head's centre; at a fixed
    280 mm the head ran off the picture when the tumour sat near the vertex (2026-12-24).
    """
    pts = np.asarray(points, float)
    if len(pts) == 0:
        raise ValueError("Không có điểm để canh khung.")
    reach = float(np.linalg.norm(pts - np.asarray(focal, float)[None, :], axis=1).max())
    half = math.radians(max(1.0, float(view_angle_deg)) / 2.0)
    return margin * reach / math.sin(half)


def pose_label(position, turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0):
    """'Nằm ngửa · xoay trái 30° · cúi 10°' (zero angles left out)."""
    name = {p[0]: p[1] for p in SURGICAL_POSITIONS}.get(position, position)
    parts = [name]
    if round(turn_deg):
        parts.append(f"xoay {'trái' if turn_deg > 0 else 'phải'} {abs(round(turn_deg))}°")
    if round(flex_deg):
        parts.append(f"{'cúi' if flex_deg > 0 else 'ngửa'} {abs(round(flex_deg))}°")
    if round(tilt_deg):
        parts.append(f"nghiêng {'trái' if tilt_deg > 0 else 'phải'} {abs(round(tilt_deg))}°")
    return " · ".join(parts)
