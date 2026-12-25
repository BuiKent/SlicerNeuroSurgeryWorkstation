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


# Canonical table rotation around body z-axis (mapping -y onto the dependent side).
_TABLE_Z_DEG = {
    "supine": 0.0,
    "prone": 180.0,
    "lateral_left": -90.0,
    "lateral_right": 90.0,
    "sitting": 0.0,
}

# Standard neurosurgical approach presets:
# (key, label_vi, position, turn_deg, flex_deg, tilt_deg, bed_deg)
APPROACH_PRESETS = (
    ("custom", "Tùy chỉnh", None, 0, 0, 0, 0),
    ("pterional_r", "Trán-thái dương (Pterional phải)", "supine", 30, -15, 5, 15),
    ("pterional_l", "Trán-thái dương (Pterional trái)", "supine", -30, -15, -5, 15),
    ("supraorbital", "Trên ổ mắt / Trán (Supraorbital)", "supine", 0, -15, 0, 15),
    ("parasagittal", "Liên bán cầu / Cạnh xoang", "supine", 0, 20, 0, 20),
    ("retrosigmoid_r", "Sau xoang sigma phải (Park-bench)", "lateral_left", 15, 20, 10, 15),
    ("retrosigmoid_l", "Sau xoang sigma trái (Park-bench)", "lateral_right", -15, 20, -10, 15),
    ("suboccipital_prone", "Hố sau đường giữa (Concorde sấp)", "prone", 0, 25, 0, 20),
    ("suboccipital_sitting", "Hố sau tư thế ngồi", "sitting", 0, 25, 0, 0),
)


def room_rotation_in_body(position, bed_deg=0.0):
    """3x3 rotation mapping room-level vectors (ceiling, floor) into tilted tabletop/body RAS.

    A positive `bed_deg` elevates the head end of a recumbent table (Reverse Trendelenburg).
    In tabletop coordinates the room ceiling tilts toward +z (head end) by `bed_deg`.
    """
    if position == "sitting" or abs(float(bed_deg)) < 1e-6:
        return np.eye(3, dtype=float)
    rt = _rot_z(_TABLE_Z_DEG[position])
    return rt @ _rot_x(float(bed_deg)) @ rt.T


def surgical_camera(position, focal, distance, turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0,
                    elevation_deg=SURGEON_ELEVATION_DEG, bed_deg=0.0):
    """(camera position, view up, ceiling direction) in scene RAS for an operating position.

    The surgeon stands on the `toward-surgeon` side of the table and looks down at
    `elevation_deg` onto `focal`. The scene (the head) does not move: the room's
    directions are turned into head coordinates instead.
    """
    entry = {p[0]: p for p in SURGICAL_POSITIONS}.get(position)
    if entry is None:
        raise ValueError(f"Tư thế không rõ: {position}")
    r_room = room_rotation_in_body(position, bed_deg)
    ceiling_b = r_room @ np.asarray(entry[2], float)
    surgeon_b = r_room @ np.asarray(entry[3], float)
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


def suggest_pose_for_target(entry, target, head_center=None, bed_deg=15.0):
    """A starting pose that turns the entry-to-target axis as close to vertical as it can.

    A geometric heuristic, not a positioning rule: it turns the axis `entry - target` (or
    `entry - head_center` when the two points coincide) towards the ceiling, inside these
    neck limits: |turn| <= 60, flex in [-25, 30], |tilt| <= 20 degrees. Supine wins near-ties,
    then lateral (only with the lesion side up), then prone. A vertical axis suits a
    convexity lesion. It does not suit approaches positioned by other landmarks, such as the
    pterional approach (malar eminence highest, Sylvian fissure vertical) or a gravity-assisted
    interhemispheric approach (the hemisphere hangs down). The surgeon adjusts from here.

    Returns dict: {position, turn_deg, flex_deg, tilt_deg, bed_deg, zenith_angle_deg}.
    """
    axis = np.asarray(entry, dtype=float) - np.asarray(target, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-3 and head_center is not None:
        axis = np.asarray(entry, dtype=float) - np.asarray(head_center, dtype=float)
        norm = float(np.linalg.norm(axis))
    if norm < 1e-3:
        raise ValueError("Không xác định được trục tiếp cận từ điểm vào tới đích.")
    u_h = axis / norm

    bed = float(np.clip(bed_deg, 0.0, 30.0))
    # Small clinical-ease preference: supine > lateral > prone when alignment is nearly tied.
    pos_bonus = {"supine": 0.015, "lateral_left": 0.004, "lateral_right": 0.004, "prone": 0.0}
    ceilings = {p[0]: room_rotation_in_body(p[0], bed) @ np.asarray(p[2], float) for p in SURGICAL_POSITIONS}

    best = None
    # Coarse search over safe physiological cervical range (5 deg step), then refine to 1 deg.
    turns_c = np.arange(-60, 61, 10, dtype=float)
    flexs_c = np.arange(-25, 31, 5, dtype=float)
    tilts_c = np.arange(-20, 21, 5, dtype=float)

    for pos_key in ("supine", "prone", "lateral_left", "lateral_right"):
        ceil_b = ceilings[pos_key]
        # Restrict lateral positions to putting the lesion side UP (never crushing the lesion side).
        if pos_key == "lateral_left" and u_h[0] < -0.15:
            continue
        if pos_key == "lateral_right" and u_h[0] > 0.15:
            continue

        local_best = None
        for flx in flexs_c:
            rx = _rot_x(-flx)
            for tlt in tilts_c:
                v_ft = rx @ (_rot_y(-tlt) @ u_h)
                for trn in turns_c:
                    v_b = _rot_z(trn) @ v_ft
                    dot = float(np.clip(v_b @ ceil_b, -1.0, 1.0))
                    strain = 0.008 * ((trn / 60.0) ** 2 + (flx / 30.0) ** 2 + (tlt / 20.0) ** 2)
                    score = dot - strain + pos_bonus[pos_key]
                    if local_best is None or score > local_best[0]:
                        local_best = (score, dot, trn, flx, tlt)

        # Fine 1-degree neighborhood refinement around the coarse winner.
        _, _, t0, f0, l0 = local_best
        for flx in range(max(-25, int(f0) - 5), min(30, int(f0) + 5) + 1, 1):
            rx = _rot_x(-flx)
            for tlt in range(max(-20, int(l0) - 5), min(20, int(l0) + 5) + 1, 1):
                v_ft = rx @ (_rot_y(-tlt) @ u_h)
                for trn in range(max(-60, int(t0) - 10), min(60, int(t0) + 10) + 1, 1):
                    v_b = _rot_z(trn) @ v_ft
                    dot = float(np.clip(v_b @ ceil_b, -1.0, 1.0))
                    strain = 0.008 * ((trn / 60.0) ** 2 + (flx / 30.0) ** 2 + (tlt / 20.0) ** 2)
                    score = dot - strain + pos_bonus[pos_key]
                    if best is None or score > best[0]:
                        best = (score, dot, pos_key, int(trn), int(flx), int(tlt))

    _score, dot, pos_key, turn_i, flex_i, tilt_i = best
    zenith_deg = round(math.degrees(math.acos(float(np.clip(dot, -1.0, 1.0)))), 1)
    return {
        "position": pos_key,
        "turn_deg": turn_i,
        "flex_deg": flex_i,
        "tilt_deg": tilt_i,
        "bed_deg": int(round(bed)),
        "zenith_angle_deg": zenith_deg,
    }


def pose_label(position, turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0, bed_deg=0.0):
    """'Nằm ngửa · nâng bàn 15° · xoay trái 30° · cúi 10°' (zero angles left out)."""
    name = {p[0]: p[1] for p in SURGICAL_POSITIONS}.get(position, position)
    parts = [name]
    if position != "sitting" and round(bed_deg) > 0:
        parts.append(f"nâng bàn {abs(round(bed_deg))}°")
    if round(turn_deg):
        parts.append(f"xoay {'trái' if turn_deg > 0 else 'phải'} {abs(round(turn_deg))}°")
    if round(flex_deg):
        parts.append(f"{'cúi' if flex_deg > 0 else 'ngửa'} {abs(round(flex_deg))}°")
    if round(tilt_deg):
        parts.append(f"nghiêng {'trái' if tilt_deg > 0 else 'phải'} {abs(round(tilt_deg))}°")
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# Operating table, draped body, flexible neck and Mayfield-style head clamp
# ---------------------------------------------------------------------------

STAGE_COLORS = {
    # Matched directly to LAYER_RGB["scalp"] so the flexible neck blends smoothly into the T1 head.
    "skin": LAYER_RGB["scalp"],
    "drape": (0.14, 0.37, 0.43),
    "pad": (0.17, 0.20, 0.24),
    "bolster": (0.24, 0.28, 0.33),
    "metal": (0.62, 0.67, 0.72),
    "base": (0.27, 0.31, 0.36),
    "floor": (0.09, 0.12, 0.16),
}

# Overview camera vectors in body RAS (R=+x, A=+y, S=+z): (view_dir, up_dir).
# Up always points to the room ceiling so the operating table sits horizontal on screen.
OVERVIEW_VIEWS = {
    "supine": ((0.76, 0.42, 0.34), (0.0, 1.0, 0.0)),
    "prone": ((0.76, -0.42, 0.34), (0.0, -1.0, 0.0)),
    "lateral_left": ((0.42, 0.78, 0.32), (1.0, 0.0, 0.0)),
    "lateral_right": ((-0.42, 0.78, 0.32), (-1.0, 0.0, 0.0)),
    "sitting": ((0.82, -0.34, 0.32), (0.0, 0.0, 1.0)),
}


def head_frame_from_points(surface_points):
    """Estimate head extents and lower-neck attachment directly from the scalp/head mesh."""
    pts = np.asarray(surface_points, dtype=float)
    if len(pts) == 0:
        raise ValueError("Không có điểm bề mặt đầu để dựng thân và bàn mổ.")
    p2 = np.percentile(pts, 2.0, axis=0)
    p98 = np.percentile(pts, 98.0, axis=0)
    z_min = float(np.percentile(pts[:, 2], 1.2))
    z_max = float(np.percentile(pts[:, 2], 99.0))
    width = max(80.0, float(p98[0] - p2[0]))
    depth = max(90.0, float(p98[1] - p2[1]))
    height = max(100.0, float(z_max - z_min))
    scale = float(np.clip(width / 155.0, 0.75, 1.25))

    # Fit the neck top directly to the bottom band of the real head mesh so there is no gap.
    band = pts[pts[:, 2] <= z_min + max(18.0, 0.14 * height)]
    if len(band) < 12:
        band = pts
    x_mid = float(np.median(pts[:, 0]))
    x_neck = float(np.median(band[:, 0]))
    y_neck = float(np.median(band[:, 1]))
    neck_rx = float(np.clip(0.5 * (np.percentile(band[:, 0], 95.0) - np.percentile(band[:, 0], 5.0)), 44.0 * scale, 70.0 * scale))
    neck_ry = float(np.clip(0.5 * (np.percentile(band[:, 1], 95.0) - np.percentile(band[:, 1], 5.0)), 48.0 * scale, 76.0 * scale))

    center = np.array([x_mid, float(np.median(pts[:, 1])), 0.5 * (z_min + z_max)], dtype=float)
    # Anatomically the cervical column sits posterior to the chin: shifting the top slightly
    # posterior avoids protruding under the jaw while keeping the scan bottom sealed at -40..+40 deg.
    y_cerv = y_neck - 0.05 * depth
    neck_top = np.array([x_neck, y_cerv, z_min + 26.0 * scale], dtype=float)
    neck_pivot = np.array([x_neck, y_cerv, z_min - 20.0 * scale], dtype=float)
    return {
        "center": center,
        "neck_top": neck_top,
        "neck_pivot": neck_pivot,
        "neck_rx": neck_rx,
        "neck_ry": neck_ry,
        "head_width": width,
        "head_depth": depth,
        "head_height": height,
        "z_min": z_min,
        "z_max": z_max,
        "scale": scale,
    }


def _apply_poly_transform(poly, matrix_4x4):
    mat = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            mat.SetElement(r, c, float(matrix_4x4[r, c]))
    tf = vtk.vtkTransform()
    tf.SetMatrix(mat)
    flt = vtk.vtkTransformPolyDataFilter()
    flt.SetTransform(tf)
    flt.SetInputData(poly)
    flt.Update()
    return _deep_copy(flt.GetOutput())


def _merge_polys(polys):
    append = vtk.vtkAppendPolyData()
    count = 0
    for p in polys:
        if p is not None and p.GetNumberOfPoints() > 0:
            append.AddInputData(p)
            count += 1
    if count == 0:
        return vtk.vtkPolyData()
    append.Update()
    return _with_normals(append.GetOutput())


def _ellipsoid_poly(center, radii, rot_3x3=None, res=24):
    src = vtk.vtkSphereSource()
    src.SetRadius(1.0)
    src.SetThetaResolution(res)
    src.SetPhiResolution(max(12, res // 2))
    src.Update()
    m = np.eye(4, dtype=float)
    s = np.diag([float(radii[0]), float(radii[1]), float(radii[2])])
    m[:3, :3] = (np.asarray(rot_3x3, float) @ s) if rot_3x3 is not None else s
    m[:3, 3] = np.asarray(center, float)
    return _apply_poly_transform(src.GetOutput(), m)


def _capsule_poly(p0, p1, r0, r1=None, rx_scale=1.0, ry_scale=1.0, n_rings=10, n_theta=22):
    """Smooth tapered capsule/limb segment from p0 to p1 with optional oval cross-section."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    r1 = float(r0 if r1 is None else r1)
    r0 = float(r0)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-4:
        return _ellipsoid_poly(p0, (r0 * rx_scale, r0 * ry_scale, r0), res=n_theta)
    w = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    # Build lofted rings with rounded hemispherical caps at both ends.
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    rings = []
    # Start cap
    for frac in (0.0, 0.35, 0.7):
        ang = frac * (math.pi / 2.0)
        rc = max(1e-3, r0 * math.sin(ang))
        center = p0 - w * (r0 * 0.55 * math.cos(ang))
        rings.append(center[None, :] + (rc * rx_scale * ct)[:, None] * u[None, :] + (rc * ry_scale * st)[:, None] * v[None, :])
    # Shaft
    for t in np.linspace(0.0, 1.0, max(2, n_rings)):
        rc = (1.0 - t) * r0 + t * r1
        center = (1.0 - t) * p0 + t * p1
        rings.append(center[None, :] + (rc * rx_scale * ct)[:, None] * u[None, :] + (rc * ry_scale * st)[:, None] * v[None, :])
    # End cap
    for frac in (0.7, 0.35, 0.0):
        ang = frac * (math.pi / 2.0)
        rc = max(1e-3, r1 * math.sin(ang))
        center = p1 + w * (r1 * 0.55 * math.cos(ang))
        rings.append(center[None, :] + (rc * rx_scale * ct)[:, None] * u[None, :] + (rc * ry_scale * st)[:, None] * v[None, :])
    return _loft_rings(rings)


def _loft_rings(rings):
    """Build a closed triangle mesh connecting a sequence of (M, 3) rings."""
    k = len(rings)
    m = len(rings[0])
    pts_arr = np.vstack(rings).astype(np.float32)
    tris = []
    for i in range(k - 1):
        b0 = i * m
        b1 = (i + 1) * m
        for j in range(m):
            jn = (j + 1) % m
            tris.append((b0 + j, b0 + jn, b1 + jn))
            tris.append((b0 + j, b1 + jn, b1 + j))
    poly = vtk.vtkPolyData()
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_to_vtk(pts_arr, deep=True))
    poly.SetPoints(vpts)
    poly.SetPolys(_triangle_cells(np.asarray(tris, dtype=np.int64)))
    return _with_normals(poly)


def _box_poly(center, size, rot_3x3=None):
    src = vtk.vtkCubeSource()
    src.SetXLength(float(size[0]))
    src.SetYLength(float(size[1]))
    src.SetZLength(float(size[2]))
    src.Update()
    m = np.eye(4, dtype=float)
    if rot_3x3 is not None:
        m[:3, :3] = np.asarray(rot_3x3, float)
    m[:3, 3] = np.asarray(center, float)
    return _apply_poly_transform(src.GetOutput(), m)


def _tube_poly(polyline_pts, radius, sides=16):
    pts = vtk.vtkPoints()
    line = vtk.vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(len(polyline_pts))
    for i, p in enumerate(polyline_pts):
        pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))
        line.GetPointIds().SetId(i, i)
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(line)
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(cells)
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(pd)
    tube.SetRadius(float(radius))
    tube.SetNumberOfSides(int(sides))
    tube.CappingOn()
    tube.Update()
    return _with_normals(tube.GetOutput())


def _rot_between(vec_from, vec_to):
    """3x3 rotation matrix taking unit vector `vec_from` onto `vec_to`."""
    a = np.asarray(vec_from, float)
    b = np.asarray(vec_to, float)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    c = float(np.clip(a @ b, -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=float)
    if c < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return -np.eye(3) + 2.0 * np.outer(axis, axis)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + (k @ k) * ((1.0 - c) / (s * s))


def _stage_actor(poly, rgb, specular=0.18, power=18.0, opacity=1.0):
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*rgb)
    prop.SetAmbient(0.22)
    prop.SetDiffuse(0.78)
    prop.SetSpecular(float(specular))
    prop.SetSpecularPower(float(power))
    prop.SetOpacity(float(opacity))
    actor.PickableOff()  # carving pen only hits the head layers
    return actor


def _set_actor_matrix(actor, rot_3x3, translation):
    mat = vtk.vtkMatrix4x4()
    for r in range(3):
        for c in range(3):
            mat.SetElement(r, c, float(rot_3x3[r, c]))
        mat.SetElement(r, 3, float(translation[r]))
    mat.SetElement(3, 3, 1.0)
    actor.SetUserMatrix(mat)


def _build_body_and_table_geometry(position, scale):
    """Build procedural body (skin collar + surgical drape) and operating table in body RAS.

    Origin (0, 0, 0) is the lower-neck pivot (`neck_pivot`):
      +x = patient Right, +y = Anterior (chest/face), +z = Superior (toward head).
    Returns dict of polydata plus `clamp_anchor_b` (where the Mayfield arm leaves the table)
    and `sample_points_b` (coarse points used to frame the overview camera).
    """
    s = float(scale)
    skin_parts = []
    drape_parts = []
    pad_parts = []
    bolster_parts = []
    metal_parts = []
    base_parts = []
    floor_parts = []

    # Exposed upper-neck base / trapezius collar (connects smoothly to the flexible neck tube).
    skin_parts.append(_ellipsoid_poly((0.0, -6.0 * s, -34.0 * s), (118.0 * s, 68.0 * s, 44.0 * s), res=24))

    if position == "sitting":
        # Semi-sitting neurosurgical position (~75 deg backrest, slightly raised thighs, knees flexed).
        drape_parts.append(_ellipsoid_poly((0.0, -8.0 * s, -150.0 * s), (206.0 * s, 108.0 * s, 124.0 * s), res=28))
        drape_parts.append(_capsule_poly((0.0, -8.0 * s, -130.0 * s), (0.0, -18.0 * s, -470.0 * s), 156.0 * s, 146.0 * s, rx_scale=1.18, ry_scale=0.66, n_rings=8))
        drape_parts.append(_ellipsoid_poly((0.0, 12.0 * s, -515.0 * s), (176.0 * s, 118.0 * s, 96.0 * s), res=24))
        # Arms resting forward on the lap / padded armrests
        for side in (-1.0, 1.0):
            sh = (side * 190.0 * s, -10.0 * s, -125.0 * s)
            el = (side * 204.0 * s, 32.0 * s, -360.0 * s)
            wr = (side * 135.0 * s, 215.0 * s, -425.0 * s)
            drape_parts.append(_capsule_poly(sh, el, 48.0 * s, 41.0 * s, n_rings=6))
            drape_parts.append(_capsule_poly(el, wr, 39.0 * s, 30.0 * s, n_rings=6))
        # Thighs angled gently upward (popliteal support) and calves angled down
        for side in (-1.0, 1.0):
            hip = (side * 96.0 * s, 25.0 * s, -518.0 * s)
            knee = (side * 100.0 * s, 415.0 * s, -445.0 * s)
            foot = (side * 96.0 * s, 645.0 * s, -730.0 * s)
            drape_parts.append(_capsule_poly(hip, knee, 74.0 * s, 58.0 * s, n_rings=7))
            drape_parts.append(_capsule_poly(knee, foot, 54.0 * s, 40.0 * s, n_rings=7))

        # Operating chair (backrest stops below shoulders/occiput so surgeon behind has clear view)
        back_rot = _rot_x(6.0)
        pad_parts.append(_box_poly((0.0, -154.0 * s, -355.0 * s), (490.0 * s, 56.0 * s, 420.0 * s), back_rot))
        seat_rot = _rot_x(-10.0)
        pad_parts.append(_box_poly((0.0, 170.0 * s, -585.0 * s), (500.0 * s, 500.0 * s, 56.0 * s), seat_rot))
        leg_rot = _rot_x(-52.0)
        pad_parts.append(_box_poly((0.0, 515.0 * s, -670.0 * s), (480.0 * s, 340.0 * s, 48.0 * s), leg_rot))
        # Popliteal pillow bolster under the knees
        bolster_parts.append(_capsule_poly((-180.0 * s, 410.0 * s, -520.0 * s), (180.0 * s, 410.0 * s, -520.0 * s), 34.0 * s, 34.0 * s, n_rings=5))
        # Metal side rails & compact pedestal column (keeps patient large and clear in overview)
        for side in (-1.0, 1.0):
            metal_parts.append(_tube_poly([
                (side * 265.0 * s, -154.0 * s, -175.0 * s),
                (side * 265.0 * s, -154.0 * s, -595.0 * s),
                (side * 265.0 * s, 400.0 * s, -540.0 * s),
            ], 12.0 * s))
        hinge_b = np.array([0.0, 130.0 * s, -620.0 * s], dtype=float)
        base_parts.append(_box_poly((0.0, 130.0 * s, -770.0 * s), (170.0 * s, 190.0 * s, 300.0 * s)))
        base_parts.append(_box_poly((0.0, 150.0 * s, -935.0 * s), (520.0 * s, 680.0 * s, 50.0 * s)))
        floor_parts.append(_box_poly((0.0, 150.0 * s, -968.0 * s), (760.0 * s, 940.0 * s, 12.0 * s)))
        # Sitting-position cross-bar Mayfield frame rising cleanly behind the upper backrest
        metal_parts.append(_tube_poly([
            (-265.0 * s, -154.0 * s, -220.0 * s),
            (-265.0 * s, -175.0 * s, -85.0 * s),
            (0.0, -185.0 * s, -85.0 * s),
            (265.0 * s, -175.0 * s, -85.0 * s),
            (265.0 * s, -154.0 * s, -220.0 * s),
        ], 11.0 * s))
        clamp_anchor_b = np.array([0.0, -185.0 * s, -85.0 * s], dtype=float)

    else:
        # Supine, prone, lateral_left, lateral_right: straight recumbent body on a flat OR table.
        drape_parts.append(_ellipsoid_poly((0.0, -4.0 * s, -150.0 * s), (206.0 * s, 108.0 * s, 125.0 * s), res=28))
        drape_parts.append(_capsule_poly((0.0, -4.0 * s, -125.0 * s), (0.0, -8.0 * s, -540.0 * s), 156.0 * s, 146.0 * s, rx_scale=1.18, ry_scale=0.66, n_rings=8))
        drape_parts.append(_ellipsoid_poly((0.0, -6.0 * s, -570.0 * s), (176.0 * s, 106.0 * s, 105.0 * s), res=24))
        is_lateral = position in ("lateral_left", "lateral_right")
        for side in (-1.0, 1.0):
            if is_lateral:
                top_arm = (position == "lateral_left" and side > 0) or (position == "lateral_right" and side < 0)
                if top_arm:
                    sh = (side * 182.0 * s, -4.0 * s, -128.0 * s)
                    el = (side * 180.0 * s, 42.0 * s, -365.0 * s)
                    wr = (side * 138.0 * s, 95.0 * s, -580.0 * s)
                else:
                    sh = (side * 182.0 * s, 8.0 * s, -128.0 * s)
                    el = (side * 195.0 * s, 125.0 * s, -320.0 * s)
                    wr = (side * 182.0 * s, 215.0 * s, -490.0 * s)
            else:
                sh = (side * 192.0 * s, -6.0 * s, -125.0 * s)
                el = (side * 204.0 * s, -4.0 * s, -385.0 * s)
                wr = (side * 188.0 * s, 8.0 * s, -630.0 * s)
            drape_parts.append(_capsule_poly(sh, el, 47.0 * s, 40.0 * s, n_rings=6))
            drape_parts.append(_capsule_poly(el, wr, 38.0 * s, 29.0 * s, n_rings=6))
        for side in (-1.0, 1.0):
            hip = (side * 94.0 * s, -6.0 * s, -585.0 * s)
            knee_y = (36.0 * s if side > 0 else 10.0 * s) if is_lateral else -4.0 * s
            knee = (side * 92.0 * s, knee_y, -980.0 * s)
            foot = (side * 90.0 * s, -12.0 * s, -1355.0 * s)
            drape_parts.append(_capsule_poly(hip, knee, 73.0 * s, 55.0 * s, n_rings=7))
            drape_parts.append(_capsule_poly(knee, foot, 53.0 * s, 37.0 * s, n_rings=7))

        if position == "supine":
            pad_surface_dist = 112.0 * s
        elif position == "prone":
            pad_surface_dist = 148.0 * s
            for side in (-1.0, 1.0):
                bolster_parts.append(_capsule_poly(
                    (side * 92.0 * s, 118.0 * s, -155.0 * s),
                    (side * 92.0 * s, 118.0 * s, -555.0 * s),
                    34.0 * s, 34.0 * s, n_rings=6,
                ))
        elif position == "lateral_left":
            pad_surface_dist = 226.0 * s
            bolster_parts.append(_capsule_poly((-188.0 * s, -85.0 * s, -235.0 * s), (-188.0 * s, 85.0 * s, -235.0 * s), 34.0 * s, 34.0 * s, n_rings=5))
            bolster_parts.append(_box_poly((-142.0 * s, -132.0 * s, -365.0 * s), (135.0 * s, 44.0 * s, 215.0 * s)))
        else:  # lateral_right
            pad_surface_dist = 226.0 * s
            bolster_parts.append(_capsule_poly((188.0 * s, -85.0 * s, -235.0 * s), (188.0 * s, 85.0 * s, -235.0 * s), 34.0 * s, 34.0 * s, n_rings=5))
            bolster_parts.append(_box_poly((142.0 * s, -132.0 * s, -365.0 * s), (135.0 * s, 44.0 * s, 215.0 * s)))

        rt = _rot_z(_TABLE_Z_DEG[position])
        pad_thick = 58.0 * s
        pad_y = -(pad_surface_dist + 0.5 * pad_thick)
        frame_y = pad_y - 0.5 * pad_thick - 20.0 * s

        sec_specs = [
            (-265.0 * s, 420.0 * s),
            (-675.0 * s, 370.0 * s),
            (-1165.0 * s, 570.0 * s),
        ]
        table_w = 540.0 * s
        for z_c, z_len in sec_specs:
            pad_parts.append(_box_poly(rt @ np.array([0.0, pad_y, z_c]), (table_w, pad_thick, z_len), rt))
        metal_parts.append(_box_poly(rt @ np.array([0.0, frame_y, -740.0 * s]), (490.0 * s, 34.0 * s, 1340.0 * s), rt))
        for side in (-1.0, 1.0):
            p_head = rt @ np.array([side * 288.0 * s, pad_y - 6.0 * s, -75.0 * s])
            p_foot = rt @ np.array([side * 288.0 * s, pad_y - 6.0 * s, -1420.0 * s])
            metal_parts.append(_tube_poly([p_head, p_foot], 11.0 * s))

        # Hydraulic pedestal + floor platform hinge at the center underneath the tabletop so the
        # tabletop tilts smoothly on bed elevation while the column and floor stay horizontal.
        hinge_local = np.array([0.0, frame_y - 12.0 * s, -690.0 * s], dtype=float)
        hinge_b = rt @ hinge_local
        col_h = 370.0 * s
        col_y = frame_y - 0.5 * col_h - 15.0 * s
        base_y = frame_y - col_h - 40.0 * s
        floor_y = base_y - 34.0 * s
        base_parts.append(_ellipsoid_poly(hinge_b, (42.0 * s, 42.0 * s, 42.0 * s), res=14))
        base_parts.append(_box_poly(rt @ np.array([0.0, col_y, -690.0 * s]), (185.0 * s, col_h, 230.0 * s), rt))
        base_parts.append(_box_poly(rt @ np.array([0.0, base_y, -710.0 * s]), (520.0 * s, 54.0 * s, 780.0 * s), rt))
        floor_parts.append(_box_poly(rt @ np.array([0.0, floor_y, -690.0 * s]), (780.0 * s, 12.0 * s, 1180.0 * s), rt))

        mount_z = -55.0 * s
        anchor_local = np.array([0.0, frame_y + 10.0 * s, 28.0 * s], dtype=float)
        for side in (-1.0, 1.0):
            metal_parts.append(_tube_poly([
                rt @ np.array([side * 120.0 * s, frame_y, mount_z - 60.0 * s]),
                rt @ np.array([side * 120.0 * s, frame_y, mount_z + 45.0 * s]),
                rt @ np.array([side * 45.0 * s, frame_y + 10.0 * s, 28.0 * s]),
                rt @ anchor_local,
            ], 10.0 * s))
        clamp_anchor_b = rt @ anchor_local

    skin_poly = _merge_polys(skin_parts)
    drape_poly = _merge_polys(drape_parts)
    pad_poly = _merge_polys(pad_parts)
    bolster_poly = _merge_polys(bolster_parts)
    metal_poly = _merge_polys(metal_parts)
    base_poly = _merge_polys(base_parts)
    floor_poly = _merge_polys(floor_parts)

    sample = []
    for p in (skin_poly, drape_poly, pad_poly, metal_poly):
        if p.GetNumberOfPoints() > 0:
            arr = vtk_to_numpy(p.GetPoints().GetData())
            step = max(1, len(arr) // 160)
            sample.append(arr[::step])
    sample_points_b = np.vstack(sample) if sample else np.zeros((1, 3), dtype=float)

    base_sample = []
    for p in (base_poly, floor_poly):
        if p.GetNumberOfPoints() > 0:
            arr = vtk_to_numpy(p.GetPoints().GetData())
            step = max(1, len(arr) // 120)
            base_sample.append(arr[::step])
    base_sample_b = np.vstack(base_sample) if base_sample else np.zeros((1, 3), dtype=float)

    return {
        "skin": skin_poly,
        "drape": drape_poly,
        "pad": pad_poly,
        "bolster": bolster_poly,
        "metal": metal_poly,
        "base": base_poly,
        "floor": floor_poly,
        "hinge_b": hinge_b,
        "clamp_anchor_b": clamp_anchor_b,
        "sample_points_b": sample_points_b,
        "base_sample_b": base_sample_b,
    }


def _build_head_clamp_c_arm(frame):
    """Authentic Mayfield 3-pin skull clamp in head RAS (1-pin torque side + 2-pin swivel rocker).

    The U-arch wraps behind the occiput/mastoid zone so it never crosses the face or vertex.
    """
    s = frame["scale"]
    cx, cy = float(frame["center"][0]), float(frame["center"][1])
    z_pin = float(frame["z_min"] + 0.44 * frame["head_height"])
    half_w = 0.51 * frame["head_width"] + 12.0 * s
    y_pin = cy - 0.14 * frame["head_depth"]  # posterior temporal/mastoid zone behind the ears
    y_back = cy - 0.56 * frame["head_depth"] - 24.0 * s
    z_joint = float(frame["z_min"] + 0.18 * frame["head_height"])

    u_pts = [
        (cx - half_w - 18.0 * s, y_pin, z_pin),
        (cx - half_w - 20.0 * s, y_back + 22.0 * s, z_joint + 18.0 * s),
        (cx - half_w * 0.58, y_back, z_joint),
        (cx, y_back - 8.0 * s, z_joint - 6.0 * s),
        (cx + half_w * 0.58, y_back, z_joint),
        (cx + half_w + 20.0 * s, y_back + 22.0 * s, z_joint + 18.0 * s),
        (cx + half_w + 18.0 * s, y_pin, z_pin),
    ]
    parts = [_tube_poly(u_pts, 8.0 * s)]

    # Right side (+x): single Mayfield torque-screw pin with knurled outer cylinder knob
    r_outer = (cx + half_w + 30.0 * s, y_pin, z_pin)
    r_arm = (cx + half_w + 18.0 * s, y_pin, z_pin)
    r_tip = (cx + 0.47 * frame["head_width"], y_pin, z_pin)
    parts.append(_tube_poly([r_outer, r_arm], 9.0 * s))
    parts.append(_tube_poly([r_arm, r_tip], 4.8 * s))

    # Left side (-x): swivel rocker arm holding 2 parallel skull pins (36 mm AP spacing)
    l_arm = (cx - half_w - 18.0 * s, y_pin, z_pin)
    l_rocker_x = cx - half_w - 6.0 * s
    pin_dy = 18.0 * s
    parts.append(_tube_poly([l_arm, (l_rocker_x, y_pin, z_pin)], 6.5 * s))
    parts.append(_tube_poly(
        [(l_rocker_x, y_pin - pin_dy, z_pin), (l_rocker_x, y_pin + pin_dy, z_pin)],
        6.0 * s,
    ))
    for dy in (-pin_dy, pin_dy):
        parts.append(_tube_poly(
            [(l_rocker_x, y_pin + dy, z_pin), (cx - 0.46 * frame["head_width"], y_pin + dy, z_pin)],
            4.2 * s,
        ))

    # Starburst ratchet joint at the base of the U-arch
    joint_h = np.array([cx, y_back - 8.0 * s, z_joint - 6.0 * s], dtype=float)
    parts.append(_ellipsoid_poly(joint_h, (16.0 * s, 16.0 * s, 16.0 * s), res=16))
    return _merge_polys(parts), joint_h


def _build_neck_bridge(frame, rot_to_head, n_rings=12, n_theta=28):
    """Flexible skin neck connecting the torso collar (body RAS) smoothly into the head base (head RAS)."""
    s = frame["scale"]
    pivot = frame["neck_pivot"]
    p_head = frame["neck_top"]
    # Lower end sits deeply inside the upper trapezius/shoulders in body RAS -> mapped into head RAS.
    p_body_h = pivot + rot_to_head @ np.array([0.0, -4.0 * s, -54.0 * s], dtype=float)

    u_head = np.array([1.0, 0.0, 0.0])
    v_head = np.array([0.0, 1.0, 0.0])
    u_body = rot_to_head @ np.array([1.0, 0.0, 0.0])
    v_body = rot_to_head @ np.array([0.0, 1.0, 0.0])

    # Slightly narrower anterior-posterior radius keeps the neck cleanly behind the chin on extension.
    rx_top, ry_top = frame["neck_rx"] * 0.96, frame["neck_ry"] * 0.88
    rx_bot, ry_bot = 68.0 * s, 64.0 * s

    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    rings = []
    for t in np.linspace(0.0, 1.0, n_rings):
        center = (1.0 - t) ** 2 * p_body_h + 2.0 * (1.0 - t) * t * pivot + (t ** 2) * p_head
        u = (1.0 - t) * u_body + t * u_head
        v = (1.0 - t) * v_body + t * v_head
        u_n = np.linalg.norm(u)
        v_n = np.linalg.norm(v)
        u = u / u_n if u_n > 1e-6 else u_head
        v = v / v_n if v_n > 1e-6 else v_head
        v = v - (v @ u) * u
        v_n = np.linalg.norm(v)
        v = v / v_n if v_n > 1e-6 else v_head
        rx = (1.0 - t) * rx_bot + t * rx_top
        ry = (1.0 - t) * ry_bot + t * ry_top
        rings.append(center[None, :] + (rx * ct)[:, None] * u[None, :] + (ry * st)[:, None] * v[None, :])
    return _loft_rings(rings)


class SurgicalStage:
    """Operating table, draped patient body, flexible neck and Mayfield 3-pin clamp for the 5 positions.

    The patient's head stays fixed in scene RAS; the body and tabletop carry the inverse head
    rotation around the lower-neck pivot, while the hydraulic pedestal and OR floor stay level
    with the true room horizon as `bed_deg` elevates the head of the table.
    """

    def __init__(self, head_points):
        self.frame = head_frame_from_points(head_points)
        self.head_sample = np.asarray(head_points, dtype=float)[::max(1, len(head_points) // 200)]
        self._geom_cache = {}
        self.position = "supine"
        self.turn_deg = 0.0
        self.flex_deg = 0.0
        self.tilt_deg = 0.0
        self.bed_deg = 0.0

        # Tabletop & body actors (transformed by rot_to_head at neck_pivot)
        # Match skin material lighting to CutLayer scalp for a seamless neck transition.
        self.skin_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["skin"], specular=0.30, power=28.0)
        self.skin_actor.GetProperty().SetAmbient(0.15)
        self.skin_actor.GetProperty().SetDiffuse(0.85)
        self.drape_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["drape"], specular=0.10, power=12.0)
        self.pad_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["pad"], specular=0.16, power=16.0)
        self.bolster_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["bolster"], specular=0.14, power=14.0)
        self.metal_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["metal"], specular=0.55, power=40.0)
        self._tabletop_actors = (
            self.skin_actor, self.drape_actor, self.pad_actor,
            self.bolster_actor, self.metal_actor,
        )

        # Room-level actors: hydraulic column/base + subtle OR floor stay flat when bed elevates.
        self.base_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["base"], specular=0.30, power=24.0)
        self.floor_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["floor"], specular=0.04, power=8.0)
        self._floor_actors = (self.base_actor, self.floor_actor)

        # Head-space actors: U-clamp stays on the skull; neck & articulated link bridge head <-> body.
        clamp_poly, self._clamp_joint_h = _build_head_clamp_c_arm(self.frame)
        self.clamp_actor = _stage_actor(clamp_poly, STAGE_COLORS["metal"], specular=0.55, power=40.0)
        self.neck_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["skin"], specular=0.30, power=28.0)
        self.neck_actor.GetProperty().SetAmbient(0.15)
        self.neck_actor.GetProperty().SetDiffuse(0.85)
        self.link_actor = _stage_actor(vtk.vtkPolyData(), STAGE_COLORS["metal"], specular=0.55, power=40.0)

        self._loaded_position = None
        self.set_pose("supine", 0.0, 0.0, 0.0, 0.0)

    def actors(self):
        return self._tabletop_actors + self._floor_actors + (self.neck_actor, self.clamp_actor, self.link_actor)

    def _geometry_for(self, position):
        if position not in self._geom_cache:
            self._geom_cache[position] = _build_body_and_table_geometry(position, self.frame["scale"])
        return self._geom_cache[position]

    def set_pose(self, position, turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0, bed_deg=0.0):
        """Update table/body configuration, bed elevation and head-to-body transform."""
        if position not in POSITION_KEYS:
            raise ValueError(f"Tư thế không rõ: {position}")
        self.position = position
        self.turn_deg = float(turn_deg)
        self.flex_deg = float(flex_deg)
        self.tilt_deg = float(tilt_deg)
        self.bed_deg = 0.0 if position == "sitting" else float(np.clip(bed_deg, 0.0, 30.0))

        geom = self._geometry_for(position)
        if self._loaded_position != position:
            self.skin_actor.GetMapper().SetInputData(geom["skin"])
            self.drape_actor.GetMapper().SetInputData(geom["drape"])
            self.pad_actor.GetMapper().SetInputData(geom["pad"])
            self.bolster_actor.GetMapper().SetInputData(geom["bolster"])
            self.metal_actor.GetMapper().SetInputData(geom["metal"])
            self.base_actor.GetMapper().SetInputData(geom["base"])
            self.floor_actor.GetMapper().SetInputData(geom["floor"])
            self._loaded_position = position

        rot_to_head = head_rotation(self.turn_deg, self.flex_deg, self.tilt_deg).T
        pivot = self.frame["neck_pivot"]
        for actor in self._tabletop_actors:
            _set_actor_matrix(actor, rot_to_head, pivot)

        # Keep the pedestal & floor flat on the true room horizon, hinged under the tabletop.
        r_room = room_rotation_in_body(position, self.bed_deg)
        hinge_b = geom["hinge_b"]
        rot_floor = rot_to_head @ r_room
        t_floor = pivot + rot_to_head @ (hinge_b - r_room @ hinge_b)
        for actor in self._floor_actors:
            _set_actor_matrix(actor, rot_floor, t_floor)

        neck_poly = _build_neck_bridge(self.frame, rot_to_head)
        self.neck_actor.GetMapper().SetInputData(neck_poly)

        # Articulated Mayfield link routing beneath the skull (towards the floor/-ceiling) so
        # it never crosses the face or upper temporal operative field in lateral positions.
        anchor_h = pivot + rot_to_head @ geom["clamp_anchor_b"]
        ceiling_b = np.asarray({p[0]: p[2] for p in SURGICAL_POSITIONS}[position], dtype=float)
        floor_h = -(rot_to_head @ ceiling_b)
        s = self.frame["scale"]
        elbow_h = 0.5 * (anchor_h + self._clamp_joint_h) + floor_h * (36.0 * s)
        link_poly = _merge_polys([
            _tube_poly([anchor_h, elbow_h, self._clamp_joint_h], 8.5 * s),
            _ellipsoid_poly(anchor_h, (14.0 * s, 14.0 * s, 14.0 * s), res=14),
            _ellipsoid_poly(elbow_h, (13.0 * s, 13.0 * s, 13.0 * s), res=14),
        ])
        self.link_actor.GetMapper().SetInputData(link_poly)

    def overview_points_head(self):
        """Coarse world points covering head + body + operating table + pedestal in current head RAS."""
        geom = self._geometry_for(self.position)
        rot_to_head = head_rotation(self.turn_deg, self.flex_deg, self.tilt_deg).T
        pivot = self.frame["neck_pivot"]
        body_h = (geom["sample_points_b"] @ rot_to_head.T) + pivot[None, :]
        r_room = room_rotation_in_body(self.position, self.bed_deg)
        hinge_b = geom["hinge_b"]
        rot_floor = rot_to_head @ r_room
        t_floor = pivot + rot_to_head @ (hinge_b - r_room @ hinge_b)
        base_h = (geom["base_sample_b"] @ rot_floor.T) + t_floor[None, :]
        return np.vstack([self.head_sample, body_h, base_h])


def overview_camera(position, points_head, view_angle_deg=30.0, aspect=1.55,
                    turn_deg=0.0, flex_deg=0.0, tilt_deg=0.0, margin=1.14, bed_deg=0.0):
    """3/4 room-level camera showing the full patient on the operating table with ceiling up.

    Returns (camera_position, focal_point, view_up) in head RAS.
    """
    if position not in OVERVIEW_VIEWS:
        raise ValueError(f"Tư thế không rõ: {position}")
    pts = np.asarray(points_head, dtype=float)
    if len(pts) == 0:
        raise ValueError("Không có điểm để canh khung toàn thân.")

    view_b, up_b = OVERVIEW_VIEWS[position]
    r_room = room_rotation_in_body(position, bed_deg)
    view_b = r_room @ np.asarray(view_b, float)
    view_b /= np.linalg.norm(view_b)
    up_b = r_room @ np.asarray(up_b, float)
    up_b = up_b - (up_b @ view_b) * view_b
    up_b /= np.linalg.norm(up_b)

    rot_to_head = head_rotation(turn_deg, flex_deg, tilt_deg).T
    view_h = rot_to_head @ view_b
    up_h = rot_to_head @ up_b
    right_h = np.cross(up_h, view_h)
    right_h /= np.linalg.norm(right_h)

    # Frame the bounding box projected onto the camera's right/up/depth axes.
    proj_r = pts @ right_h
    proj_u = pts @ up_h
    proj_d = pts @ view_h
    r_mid = 0.5 * (float(proj_r.min()) + float(proj_r.max()))
    u_mid = 0.5 * (float(proj_u.min()) + float(proj_u.max()))
    d_mid = 0.5 * (float(proj_d.min()) + float(proj_d.max()))
    focal = r_mid * right_h + u_mid * up_h + d_mid * view_h

    half_v = math.radians(max(5.0, float(view_angle_deg)) / 2.0)
    tan_v = math.tan(half_v)
    tan_h = tan_v * max(0.5, float(aspect))

    rel = pts - focal[None, :]
    req_v = (np.abs(rel @ up_h) / tan_v + (rel @ view_h)).max()
    req_h = (np.abs(rel @ right_h) / tan_h + (rel @ view_h)).max()
    dist = float(max(req_v, req_h, 400.0) * margin)
    pos = focal + dist * view_h
    return pos, focal, up_h


# ---------------------------------------------------------------------------- custom path
# A surgical path the surgeon draws: entry on the scalp, target in the lesion, and a
# straight working corridor of a chosen diameter between them. For each structure the panel
# reports its clearance: distance to the path axis minus the corridor radius. "Inside"
# (clearance <= 0) and "near" (within NEAR_MM) are geometric facts on the segmented surfaces
# and fibres, not a safety grading; NEAR_MM is a display band, shown in the panel text.

CORRIDOR_SIZES_MM = (5, 10, 15, 20)  # corridor diameters offered in the panel
DEFAULT_CORRIDOR_MM = 10
NEAR_MM = 3.0
PATH_RGB = {"inside": (0.93, 0.22, 0.20), "near": (0.98, 0.72, 0.18), "clear": (0.30, 0.82, 0.48)}


def segment_distance(points, entry, target):
    """Distance (mm) of each point to the segment entry-target, and its depth from the entry.

    Points beyond either end are measured to that end, so a vessel just under the target
    counts at the target's depth.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    e = np.asarray(entry, dtype=float)
    axis = np.asarray(target, dtype=float) - e
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        raise ValueError("Điểm vào trùng điểm đích.")
    unit = axis / length
    depth = np.clip((pts - e) @ unit, 0.0, length)
    closest = e[None, :] + depth[:, None] * unit[None, :]
    return np.linalg.norm(pts - closest, axis=1), depth


def _closest_to_segment(pts, entry, target):
    """Exact (min_dist_mm, depth_mm, closest_point) using a lossless AABB prefilter on large clouds."""
    e = np.asarray(entry, dtype=float)
    t = np.asarray(target, dtype=float)
    if float(np.linalg.norm(t - e)) < 1e-6:
        raise ValueError("Điểm vào trùng điểm đích.")
    cand = pts
    if len(pts) > 4096:
        stride = max(1, len(pts) // 1024)
        sample_d, _ = segment_distance(pts[::stride], e, t)
        pad = float(sample_d.min()) + 1e-9
        lo = np.minimum(e, t) - pad
        hi = np.maximum(e, t) + pad
        mask = (
            (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
            & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
            & (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
        )
        if np.any(mask):
            cand = pts[mask]
    dist, depth = segment_distance(cand, e, t)
    i = int(np.argmin(dist))
    return float(dist[i]), float(depth[i]), cand[i].copy()


def corridor_clearance(entry, target, diameter_mm, structures, near_mm=NEAR_MM):
    """Clearance of every structure from the corridor, closest first.

    structures: {name: Nx3 points (surface vertices or fibre points)}; empty ones are left out.
    Each row: name, clearance_mm (negative: reaches into the corridor), depth_mm (along the
    path from the entry, where it comes closest), status ("inside" / "near" / "clear"), point.
    """
    radius = float(diameter_mm) / 2.0
    rows = []
    for name, points in structures.items():
        if points is None:
            continue
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if not len(pts):
            continue
        min_dist, best_depth, best_pt = _closest_to_segment(pts, entry, target)
        clearance = min_dist - radius
        status = "inside" if clearance <= 0.0 else ("near" if clearance <= near_mm else "clear")
        rows.append({"name": name, "clearance_mm": round(clearance, 1), "depth_mm": round(best_depth, 1),
                     "status": status, "point": best_pt})
    rows.sort(key=lambda row: row["clearance_mm"])
    return rows


def path_status(rows):
    """The worst status of the rows ("clear" when there is nothing to report)."""
    for status in ("inside", "near"):
        if any(row["status"] == status for row in rows):
            return status
    return "clear"


def path_length_mm(entry, target):
    return float(np.linalg.norm(np.asarray(target, dtype=float) - np.asarray(entry, dtype=float)))


def corridor_polydata(entry, target, diameter_mm, sides=32):
    """A capped tube of the corridor's diameter from entry to target."""
    if path_length_mm(entry, target) < 1e-6:
        raise ValueError("Điểm vào trùng điểm đích.")
    line = vtk.vtkLineSource()
    line.SetPoint1(*[float(v) for v in entry])
    line.SetPoint2(*[float(v) for v in target])
    tube = vtk.vtkTubeFilter()
    tube.SetInputConnection(line.GetOutputPort())
    tube.SetRadius(float(diameter_mm) / 2.0)
    tube.SetNumberOfSides(int(sides))
    tube.CappingOn()
    tube.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tube.GetOutput())
    return out


def corridor_actor(entry, target, diameter_mm, status="clear", opacity=0.35):
    """The corridor drawn in the 3D view, coloured by path_status; not pickable (pen, markups)."""
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(corridor_polydata(entry, target, diameter_mm))
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*PATH_RGB.get(status, PATH_RGB["clear"]))
    prop.SetOpacity(float(opacity))
    prop.SetSpecular(0.2)
    actor.PickableOff()
    return actor


def path_view_camera(entry, target, back_mm=180.0):
    """Camera looking down the path from outside the entry: (position, focal point, view up)."""
    e = np.asarray(entry, dtype=float)
    t = np.asarray(target, dtype=float)
    out = e - t
    length = float(np.linalg.norm(out))
    if length < 1e-6:
        raise ValueError("Điểm vào trùng điểm đích.")
    out /= length
    up = np.array([0.0, 0.0, 1.0]) if abs(out[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    up = up - (up @ out) * out
    up /= np.linalg.norm(up)
    return e + out * float(back_mm), t, up
