"""3D picture and turntable-video export, and the glass (x-ray) surface look.

Uses only VTK, numpy and the standard library, so it runs in PythonSlicer without the
Slicer application and can be tested off screen (tests/test_scene_media.py).

Glass look: Slicer's own model/segment display has no rim (fresnel) shading, so a
transparent scalp is a uniform haze that hides what is inside. A fragment-shader
replacement makes a surface nearly clear where it faces the camera and bright where it
turns away, which draws the head and the gyri as glowing outlines around the coloured
structures inside (the look of the lecture videos the doctor showed, 2026-12-13).
"""

import datetime
import os
import shutil
import subprocess
import sys

import vtk
from vtk.util.numpy_support import vtk_to_numpy

# Rim exponent: higher = thinner outline. Base alpha: how much of the surface facing the
# camera still shows. Rim alpha: opacity reached at the silhouette.
GLASS_RIM_POWER = 2.4
GLASS_BASE_ALPHA = 0.03
GLASS_RIM_ALPHA = 0.85

VIDEO_FPS = 30
# libx264 quality (lower = better, 18 looks lossless on screen recordings).
VIDEO_CRF = 18


def glass_fragment_code(rgb, rim_power=GLASS_RIM_POWER, base_alpha=GLASS_BASE_ALPHA, rim_alpha=GLASS_RIM_ALPHA):
    """GLSL appended after VTK's lighting: colour and alpha from the view-angle rim term."""
    r, g, b = (min(1.0, max(0.0, float(c))) for c in rgb)
    return (
        "//VTK::Light::Impl\n"
        "  vec3 glassN = normalize(normalVCVSOutput);\n"
        "  vec3 glassE = normalize(-vertexVC.xyz);\n"
        f"  float glassRim = pow(1.0 - abs(dot(glassN, glassE)), {float(rim_power):.4f});\n"
        f"  fragOutput0 = vec4(vec3({r:.4f}, {g:.4f}, {b:.4f}) * (0.25 + 1.15 * glassRim),"
        f" clamp({float(base_alpha):.4f} + {float(rim_alpha):.4f} * glassRim, 0.0, 1.0));\n"
    )


def surface_with_normals(polydata):
    """Copy of a closed surface with point normals (the rim term needs them)."""
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(polydata)
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.ComputePointNormalsOn()
    normals.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out


def make_glass_actor(polydata, rgb, rim_power=GLASS_RIM_POWER, base_alpha=GLASS_BASE_ALPHA, rim_alpha=GLASS_RIM_ALPHA):
    """Translucent actor drawing `polydata` as glass. The input is copied (normals added)."""
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(surface_with_normals(polydata))
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*rgb)
    # Below 1 so VTK draws it in the translucent pass, after the opaque structures inside.
    prop.SetOpacity(0.99)
    prop.BackfaceCullingOff()
    actor.PickableOff()
    actor.GetShaderProperty().AddFragmentShaderReplacement(
        "//VTK::Light::Impl", True, glass_fragment_code(rgb, rim_power, base_alpha, rim_alpha), False)
    return actor


# Cortex look ("Não thật"): sulcus floor and gyral crown colours. Sulci are darkened by
# depth below a smooth hull of the brain, not by mesh curvature: per-vertex curvature on a
# contour mesh was too noisy (a sulcus floor measured +0.04/mm, a crown +0.18/mm, 2026-12-13).
SULCUS_RGB = (0.40, 0.20, 0.21)
CROWN_RGB = (0.93, 0.74, 0.74)
SULCAL_DEPTH_MM = 6.0
HULL_SIGMA_MM = 3.0
# Below one slice thickness the 1 mm slice steps show as ridges along the gyri (2026-12-13).
MIN_SLICE_SIGMA_MM = 1.1


def _matrix(ijk_to_ras):
    mat = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            mat.SetElement(r, c, float(ijk_to_ras[r][c]))
    return mat


def _spacing(ijk_to_ras):
    import numpy as np
    m = np.asarray(ijk_to_ras, dtype=float)
    return [float(np.linalg.norm(m[:3, c])) for c in range(3)]


def _image_from_kji(array_kji):
    """vtkImageData (unit spacing, index space) from a numpy (k, j, i) array."""
    import numpy as np
    from vtk.util.numpy_support import numpy_to_vtk
    arr = np.ascontiguousarray(array_kji, dtype=np.float32)
    img = vtk.vtkImageData()
    k, j, i = arr.shape
    img.SetDimensions(i, j, k)
    img.GetPointData().SetScalars(numpy_to_vtk(arr.ravel(), deep=True))
    return img


def field_surface(field_kji, ijk_to_ras, level, sigma_mm=0.6, smooth_iterations=12):
    """Iso-surface of a scalar field at `level`, in RAS, with point normals.

    The field is blurred with a Gaussian of `sigma_mm` in plane and at least
    MIN_SLICE_SIGMA_MM across slices (sigma is per axis, in mm), so the contour sits
    between voxels instead of on their faces. Returns None when nothing crosses `level`.
    """
    spacing = _spacing(ijk_to_ras)
    sig = [sigma_mm / spacing[0], sigma_mm / spacing[1], max(sigma_mm, MIN_SLICE_SIGMA_MM) / spacing[2]]
    if spacing[2] < 0.9 * MIN_SLICE_SIGMA_MM:
        sig[2] = sigma_mm / spacing[2]  # thin slices: no extra blur across them
    gauss = vtk.vtkImageGaussianSmooth()
    gauss.SetInputData(_image_from_kji(field_kji))
    gauss.SetStandardDeviations(*sig)
    gauss.SetRadiusFactors(3, 3, 3)
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputConnection(gauss.GetOutputPort())
    contour.SetValue(0, float(level))
    contour.ComputeNormalsOff()
    sinc = vtk.vtkWindowedSincPolyDataFilter()
    sinc.SetInputConnection(contour.GetOutputPort())
    sinc.SetNumberOfIterations(int(smooth_iterations))
    sinc.SetPassBand(0.1)
    sinc.NormalizeCoordinatesOn()
    transform = vtk.vtkTransform()
    transform.SetMatrix(_matrix(ijk_to_ras))
    to_ras = vtk.vtkTransformPolyDataFilter()
    to_ras.SetTransform(transform)
    to_ras.SetInputConnection(sinc.GetOutputPort())
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(to_ras.GetOutputPort())
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out if out.GetNumberOfPoints() else None


def mask_surface(mask_kji, ijk_to_ras, sigma_mm=0.6):
    """Smooth surface of a binary mask (boundary at 0.5 of the blurred mask)."""
    return field_surface(mask_kji, ijk_to_ras, 0.5, sigma_mm=sigma_mm)


def t1_pial_threshold(t1_kji, brain_kji):
    """T1 level between sulcal CSF and cortex inside the brain mask.

    Same robust rule as script 02's sulcal carving: median minus 1.85 robust SD of the
    brain voxels (CSF is the dark tail), never below 20 % of the median.
    """
    import numpy as np
    vals = np.asarray(t1_kji, dtype=float)[np.asarray(brain_kji, dtype=bool)]
    if vals.size == 0:
        raise ValueError("Mặt nạ não rỗng.")
    med = float(np.median(vals))
    sig = max(1e-6, 1.4826 * float(np.median(np.abs(vals - med))))
    return max(0.20 * med, med - 1.85 * sig)


def t1_pial_surface(t1_kji, brain_kji, ijk_to_ras, sigma_mm=0.5):
    """Cortex surface traced on the T1 image itself (grey matter / sulcal CSF boundary).

    A binary "carved" mask loses sulci narrower than its smoothing (the 1 mm case of
    2026-12-13 came out with holes and almost no sulci); contouring the T1 intensity
    keeps sub-voxel sulci. Outside the brain mask the field is 0, so the surface closes
    on the mask instead of following scalp or dura.
    """
    import numpy as np
    t1 = np.asarray(t1_kji, dtype=np.float32)
    brain = np.asarray(brain_kji, dtype=bool)
    level = t1_pial_threshold(t1, brain)
    field = np.where(brain, t1, 0.0).astype(np.float32)
    return field_surface(field, ijk_to_ras, level, sigma_mm=sigma_mm), level


def sulcal_depth(poly, hull_poly):
    """Per point of `poly`: distance (mm) to the nearest point of the smooth hull surface."""
    from scipy.spatial import cKDTree
    pts = vtk_to_numpy(poly.GetPoints().GetData())
    hull = vtk_to_numpy(hull_poly.GetPoints().GetData())
    return cKDTree(hull).query(pts, workers=-1)[0]


def depth_tint(poly, depth_mm, max_depth_mm=SULCAL_DEPTH_MM, sulcus_rgb=SULCUS_RGB, crown_rgb=CROWN_RGB):
    """Copy of `poly` with per-point RGB: crown (depth 0) pale, max_depth_mm and deeper dark."""
    import numpy as np
    from vtk.util.numpy_support import numpy_to_vtk
    t = np.clip(np.asarray(depth_mm, dtype=float) / float(max_depth_mm), 0.0, 1.0)[:, None]
    rgb = (np.asarray(crown_rgb)[None, :] * (1.0 - t) + np.asarray(sulcus_rgb)[None, :] * t) * 255.0
    out = vtk.vtkPolyData()
    out.DeepCopy(poly)
    colours = numpy_to_vtk(np.round(rgb).astype(np.uint8), deep=True)
    colours.SetName("Colors")
    out.GetPointData().SetScalars(colours)
    return out


def cortex_look(t1_kji, brain_kji, ijk_to_ras):
    """Cortex for "Não thật": traced on T1 inside the brain mask, sulci darkened by depth.

    Returns (polydata with RGB point colours, T1 level) or (None, level).
    """
    import numpy as np
    poly, level = t1_pial_surface(t1_kji, brain_kji, ijk_to_ras)
    if poly is None:
        return None, level
    hull = mask_surface(np.asarray(brain_kji, dtype=np.float32), ijk_to_ras, sigma_mm=HULL_SIGMA_MM)
    if hull is None:
        return poly, level
    depth = sulcal_depth(poly, hull)
    # The brain mask edge lies 1-2 mm outside the grey matter, so even gyral crowns sit a
    # little below the hull: measure depth from the shallowest points (the crowns).
    depth = np.maximum(depth - np.percentile(depth, 15), 0.0)
    return depth_tint(poly, depth), level


# Cortex built outwards from the white matter, the way FreeSurfer builds its pial surface
# (2026-12-24). On the 1 mm T1 BRAVO case the plain T1 iso-surface above merged the two
# banks of most sulci (partial volume); this one kept round gyri with narrow deep sulci.
# Offsets of 1.5, 2, 2.5, 3 and 3.5 mm were compared on that case: 3.5 mm looked most like
# a real brain, 1.5-2 mm gave thin worm-like gyri.
PIAL_OFFSET_MM = 3.5
# Within this distance of the white matter the T1 never trims the grey matter away.
PIAL_KEEP_MM = 1.0
# Assumed cortical thickness: turns T1 steps (CSF/GM to GM/WM) into millimetres.
CORTEX_THICKNESS_MM = 2.5
WHITE_RGB = (0.95, 0.93, 0.88)


def three_class_thresholds(values, bins=256):
    """Multi-Otsu with 3 classes (CSF, grey, white on T1): the two thresholds (low, high).

    Exhaustive search over a histogram, same criterion as skimage's threshold_multiotsu
    (maximum between-class variance), without needing scikit-image.
    """
    import numpy as np
    v = np.asarray(values, dtype=float).ravel()
    if v.size < 3:
        raise ValueError("Quá ít điểm ảnh để tìm ngưỡng.")
    lo, hi = np.percentile(v, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("Ảnh không có tương phản.")
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    p = hist / max(1, hist.sum())
    w = np.cumsum(p)
    mu = np.cumsum(p * centres)
    total = mu[-1]
    i = np.arange(bins - 1)[:, None]  # last bin of class 0
    j = np.arange(bins - 1)[None, :]  # last bin of class 1
    w0, m0 = w[i], mu[i]
    w1, m1 = w[j] - w[i], mu[j] - mu[i]
    w2, m2 = 1.0 - w[j], total - mu[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        score = m0 ** 2 / w0 + m1 ** 2 / w1 + m2 ** 2 / w2
    ok = (j > i) & (w0 > 0) & (w1 > 1e-12) & (w2 > 1e-12)
    score = np.where(ok, score, -np.inf)
    a, b = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(edges[a + 1]), float(edges[b + 1])


def bias_corrected(t1_kji, brain_kji, spacing_ijk, shrink=4):
    """T1 with the coil's slow brightness drift removed (N4 inside the brain mask).

    Fitted on a shrunk copy, applied at full resolution (about 2 s on a 1 mm head).
    Returns the input unchanged when SimpleITK is missing or N4 fails.
    """
    import numpy as np
    try:
        import SimpleITK as sitk
    except ImportError:
        return np.asarray(t1_kji, dtype=np.float32)
    t1 = sitk.GetImageFromArray(np.asarray(t1_kji, dtype=np.float32))
    t1.SetSpacing([float(s) for s in spacing_ijk])
    mask = sitk.GetImageFromArray(np.asarray(brain_kji, dtype=np.uint8))
    mask.CopyInformation(t1)
    factors = [max(1, int(shrink)) if s < 1.5 else 1 for s in spacing_ijk]
    try:
        n4 = sitk.N4BiasFieldCorrectionImageFilter()
        n4.SetMaximumNumberOfIterations([30, 20, 10])
        n4.Execute(sitk.Shrink(t1, factors), sitk.Shrink(mask, factors))
        log_bias = n4.GetLogBiasFieldAsImage(t1)
        return sitk.GetArrayFromImage(t1 / sitk.Exp(log_bias)).astype(np.float32)
    except Exception:
        return np.asarray(t1_kji, dtype=np.float32)


def white_matter_mask(smooth_t1, brain, threshold):
    """Largest connected white-matter body, small gaps closed, inner cavities filled."""
    import numpy as np
    from scipy import ndimage
    wm = (smooth_t1 > threshold) & brain
    lab, n = ndimage.label(wm)
    if n == 0:
        return wm
    sizes = ndimage.sum(np.ones(lab.shape, dtype=np.uint8), lab, index=np.arange(1, n + 1))
    wm = lab == (1 + int(np.argmax(sizes)))
    wm = ndimage.binary_closing(wm, structure=np.ones((3, 3, 3), dtype=bool), iterations=1)
    # Ventricles and deep grey nuclei enclosed by white matter are not cortex.
    return ndimage.binary_fill_holes(wm)


def _largest_piece(poly):
    keep = vtk.vtkPolyDataConnectivityFilter()
    keep.SetInputData(poly)
    keep.SetExtractionModeToLargestRegion()
    keep.Update()
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(keep.GetOutputPort())
    clean.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(clean.GetOutput())
    return out


def cortex_from_white(t1_kji, brain_kji, ijk_to_ras, offset_mm=PIAL_OFFSET_MM, correct_bias=True):
    """Cortex and white-matter surfaces of "Não thật", built from the white matter outwards.

    1. N4 bias correction inside the brain mask, then 3-class Otsu (CSF / grey / white).
    2. White matter: above the grey/white threshold, largest piece, holes filled.
    3. Pial surface: `offset_mm` outside the white matter, trimmed where the T1 is CSF
       (but never within PIAL_KEEP_MM of the white matter) and by the brain mask.
    Returns {"pial": depth-tinted polydata, "white": polydata, "thresholds": (csf/gm, gm/wm)}
    or None when the T1 has no usable grey/white contrast (the caller falls back to
    cortex_look).
    """
    import numpy as np
    from scipy import ndimage

    brain = np.asarray(brain_kji, dtype=bool)
    if not brain.any():
        raise ValueError("Mặt nạ não rỗng.")
    sx, sy, sz = _spacing(ijk_to_ras)
    sampling = (sz, sy, sx)  # k, j, i
    t1 = bias_corrected(t1_kji, brain, (sx, sy, sz)) if correct_bias else np.asarray(t1_kji, np.float32)
    vals = t1[brain]
    try:
        t_csf, t_wm = three_class_thresholds(vals[:: max(1, vals.size // 2_000_000)])
    except ValueError:
        return None
    if not t_wm > t_csf:
        return None
    smooth = ndimage.gaussian_filter(t1, sigma=[0.5 / s for s in sampling])
    wm = white_matter_mask(smooth, brain, t_wm)
    # A T1 without grey/white contrast gives a speck or the whole brain.
    if not 0.05 * brain.sum() < wm.sum() < 0.85 * brain.sum():
        return None
    sd_wm = ndimage.distance_transform_edt(~wm, sampling=sampling) - ndimage.distance_transform_edt(wm, sampling=sampling)
    sd_brain = ndimage.distance_transform_edt(brain, sampling=sampling) - ndimage.distance_transform_edt(~brain, sampling=sampling)
    mm_per_unit = CORTEX_THICKNESS_MM / max(1e-6, (t_wm - t_csf))
    t1_mm = (smooth - t_csf) * mm_per_unit
    field = np.minimum(np.minimum(float(offset_mm) - sd_wm, sd_brain), np.maximum(t1_mm, PIAL_KEEP_MM - sd_wm))
    pial = field_surface(field.astype(np.float32), ijk_to_ras, 0.0, sigma_mm=0.4)
    white = field_surface((-sd_wm).astype(np.float32), ijk_to_ras, 0.0, sigma_mm=0.4)
    if pial is None or white is None:
        return None
    pial = _largest_piece(pial)
    white = _largest_piece(white)
    hull = mask_surface(brain.astype(np.float32), ijk_to_ras, sigma_mm=HULL_SIGMA_MM)
    if hull is not None:
        depth = sulcal_depth(pial, hull)
        pial = depth_tint(pial, np.maximum(depth - np.percentile(depth, 15), 0.0))
    return {"pial": pial, "white": white, "thresholds": (t_csf, t_wm)}


HEAD_SIGMA_MM = 1.5
HEAD_GRID_MM = 1.0


def head_surface(image_kji, ijk_to_ras, sigma_mm=HEAD_SIGMA_MM):
    """Outer skin of the head from a T1 (or T1C), as one smooth surface, or None.

    Same threshold as script 03's scalp segment (10th percentile of the voxels above 4 %
    of the 98th percentile). Each axial slice of the head mask is filled, so only the
    outer skin is left (no inner skull or CSF surfaces), and the surface is contoured on
    a grid of about 1 mm with a 1.5 mm Gaussian. Script 03's scalp is built on a 2 mm
    grid and showed terraces like contour lines on the vertex (real case, 2026-12-24).
    The lowest 6 % of slices (neck, coil edge) are left out, as in script 03.
    """
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(image_kji, dtype=np.float32)
    spacing = _spacing(ijk_to_ras)  # i, j, k
    steps = [max(1, int(round(HEAD_GRID_MM / s))) for s in spacing]
    arr = arr[::steps[2], ::steps[1], ::steps[0]]
    m = np.asarray(ijk_to_ras, dtype=float).copy()
    for c in range(3):
        m[:3, c] *= steps[c]
    pos = arr[arr > 0]
    if pos.size == 0:
        return None
    floor = max(1e-6, 0.04 * float(np.percentile(pos, 98)))
    above = arr[arr > floor]
    if above.size == 0:
        return None
    head = arr > float(np.percentile(above, 10))
    head[: max(2, int(round(0.06 * head.shape[0])))] = False
    lab, n = ndimage.label(head)
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones(lab.shape, dtype=np.uint8), lab, index=np.arange(1, n + 1))
    head = lab == (1 + int(np.argmax(sizes)))
    head = ndimage.binary_closing(head, structure=np.ones((3, 3, 3), dtype=bool), iterations=2)
    for k in range(head.shape[0]):
        head[k] = ndimage.binary_fill_holes(head[k])
    poly = mask_surface(head.astype(np.float32), m, sigma_mm=sigma_mm)
    return _largest_piece(poly) if poly is not None else None


def make_cortex_actor(poly):
    """Opaque actor drawing a curvature-tinted cortex (direct RGB point colours)."""
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.SetScalarVisibility(True)
    mapper.SetColorModeToDirectScalars()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetAmbient(0.15)
    prop.SetDiffuse(0.85)
    prop.SetSpecular(0.35)
    prop.SetSpecularPower(30)
    # Inside of a cut (midline clipping) drawn dark, not lit like the outside.
    back = vtk.vtkProperty()
    back.SetColor(0.30, 0.16, 0.16)
    back.SetDiffuse(0.6)
    back.SetAmbient(0.2)
    actor.SetBackfaceProperty(back)
    actor.PickableOff()
    return actor


def _mm(value):
    """Report value as the doctor reads it: decimal comma, the report's own rounding."""
    return str(value).replace(".", ",")


def fibre_tumour_distances(points_by_bundle, tumour_points):
    """Per bundle: distance (mm) from its fibre points to the nearest tumour voxel.

    Same definition as script 01's report (min and 5th percentile, 0.1 mm), but measured
    on the scene that is on screen: the report on disk is accepted for any case whose
    bundle names match, so it can belong to another patient. `points_by_bundle` maps a
    bundle id to an (N, 3) RAS array; `tumour_points` is an (M, 3) RAS array of the
    tumour voxels (enhancing, non-enhancing, haemorrhage, necrosis; not oedema).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    tumour = np.asarray(tumour_points, dtype=np.float64).reshape(-1, 3)
    if len(tumour) == 0:
        return []
    tree = cKDTree(tumour)
    out = []
    for bid, pts in points_by_bundle.items():
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0:
            continue
        dist = tree.query(pts, workers=-1)[0]
        out.append({
            "id": bid,
            "min_dist_tumor_mm": round(float(dist.min()), 1),
            "p5_dist_tumor_mm": round(float(np.percentile(dist, 5)), 1),
        })
    return out


def bundle_distance_lines(bundles, present_ids=None, limit=6):
    """Caption lines: the bundles closest to the tumour.

    `bundles` are records shaped like script 01's report (see fibre_tumour_distances).
    Bundles without a measured distance are left out rather than shown as 0. Sorted by
    P5 (one stray fibre does not move it), then min.
    """
    rows = []
    for rec in bundles or ():
        bid = rec.get("id")
        if not bid or (present_ids is not None and bid not in present_ids):
            continue
        d_min = rec.get("min_dist_tumor_mm")
        d_p5 = rec.get("p5_dist_tumor_mm")
        if not isinstance(d_min, (int, float)):
            continue
        key = (d_p5 if isinstance(d_p5, (int, float)) else d_min, d_min, bid)
        text = f"{bid}   min {_mm(d_min)}"
        if isinstance(d_p5, (int, float)):
            text += f"   P5 {_mm(d_p5)}"
        rows.append((key, text + " mm"))
    rows.sort(key=lambda r: r[0])
    if not rows:
        return []
    return ["Bó sợi gần u nhất"] + [text for _key, text in rows[:limit]]


FONT_CANDIDATES = (
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "segoeui.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def find_font_file(candidates=FONT_CANDIDATES):
    """A TrueType font with Vietnamese glyphs; VTK's built-in Arial has none."""
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def make_caption_actor(lines, font_file=None, font_size=17, position=(0.015, 0.03)):
    """Text drawn inside the 3D view (so it is in pictures and videos).

    `position` is the anchor in normalized view coordinates: lower left by default; a
    y above 0.5 hangs the text down from that point instead.

    Without a font file the text is reduced to ASCII: VTK's own font would print
    Vietnamese letters as gaps ("U ngm thuc", 2026-12-05).
    """
    text = "\n".join(lines)
    actor = vtk.vtkTextActor()
    prop = actor.GetTextProperty()
    if font_file:
        prop.SetFontFamily(vtk.VTK_FONT_FILE)
        prop.SetFontFile(font_file)
    else:
        import unicodedata
        text = unicodedata.normalize("NFKD", text.replace("Đ", "D").replace("đ", "d"))
        text = text.encode("ascii", "ignore").decode("ascii")
    actor.SetInput(text)
    prop.SetFontSize(int(font_size))
    prop.SetColor(0.90, 0.94, 0.98)
    prop.SetBackgroundColor(0.03, 0.05, 0.08)
    prop.SetBackgroundOpacity(0.55)
    prop.SetLineSpacing(1.15)
    prop.SetJustificationToLeft()
    if float(position[1]) > 0.5:
        prop.SetVerticalJustificationToTop()
    else:
        prop.SetVerticalJustificationToBottom()
    actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    actor.GetPositionCoordinate().SetValue(float(position[0]), float(position[1]))
    actor.PickableOff()
    return actor


def find_ffmpeg(extra_candidates=()):
    """First ffmpeg executable found: explicit candidates, then $SLICER_FFMPEG, then PATH."""
    candidates = [c for c in extra_candidates if c]
    env = os.environ.get("SLICER_FFMPEG")
    if env:
        candidates.append(env)
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return shutil.which("ffmpeg")


def output_path(folder, stem, ext, now=None):
    """`<folder>/<stem> <yyyy-mm-dd HHMMSS>.<ext>`, never overwriting an existing file."""
    os.makedirs(folder, exist_ok=True)
    stamp = (now or datetime.datetime.now()).strftime("%Y-%m-%d %H%M%S")
    path = os.path.join(folder, f"{stem} {stamp}.{ext}")
    n = 2
    while os.path.exists(path):
        path = os.path.join(folder, f"{stem} {stamp} ({n}).{ext}")
        n += 1
    return path


def _grab(render_window, render):
    """RGB frame of the render window as (bytes, width, height); bottom row first (VTK order)."""
    render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(render_window)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.ShouldRerenderOff()
    w2i.Update()
    image = w2i.GetOutput()
    dims = image.GetDimensions()
    pixels = vtk_to_numpy(image.GetPointData().GetScalars())
    return pixels.tobytes(), int(dims[0]), int(dims[1])


def save_picture(render_window, path, render=None):
    """Write the current 3D view to a PNG file and return its path."""
    render = render or render_window.Render
    render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(render_window)
    w2i.SetInputBufferTypeToRGB()
    w2i.ReadFrontBufferOff()
    w2i.ShouldRerenderOff()
    w2i.Update()
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(path)
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.Write()
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f"Không ghi được ảnh: {path}")
    return path


def _camera_state(camera):
    return camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp()


def _restore_camera(camera, state):
    pos, focal, up = state
    camera.SetPosition(*pos)
    camera.SetFocalPoint(*focal)
    camera.SetViewUp(*up)


def record_turntable(render_window, renderer, path, ffmpeg, seconds=10.0, fps=VIDEO_FPS,
                     degrees=360.0, render=None, progress=None):
    """Spin the camera around its view-up axis and encode every frame to an H.264 MP4.

    Frames go straight to ffmpeg's stdin (no temporary image files). `progress(i, n)` is
    called after each frame; returning False stops the recording, and the partial file
    is deleted. The camera is put back where it was. Returns a dict with frames/size.
    """
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy ffmpeg để ghi video.")
    render = render or render_window.Render
    n_frames = max(2, int(round(float(seconds) * float(fps))))
    step = float(degrees) / n_frames
    camera = renderer.GetActiveCamera()
    state = _camera_state(camera)

    first, width, height = _grab(render_window, render)
    if width < 16 or height < 16:
        raise RuntimeError(f"Khung 3D quá nhỏ để ghi video ({width}×{height}).")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(int(fps)), "-i", "-",
        # VTK rows start at the bottom; H.264 with yuv420p needs even sizes.
        "-vf", "vflip,crop=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(VIDEO_CRF)),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, creationflags=flags)
    written = 0
    cancelled = False
    try:
        frame = first
        for i in range(n_frames):
            if i > 0:
                camera.Azimuth(step)
                camera.OrthogonalizeViewUp()
                renderer.ResetCameraClippingRange()
                frame, w_i, h_i = _grab(render_window, render)
                if (w_i, h_i) != (width, height):
                    raise RuntimeError("Cửa sổ 3D đổi kích thước trong lúc ghi video; hãy ghi lại.")
            proc.stdin.write(frame)
            written += 1
            if progress is not None and progress(i + 1, n_frames) is False:
                cancelled = True
                break
    except BaseException:
        proc.kill()
        proc.communicate()
        _remove_quietly(path)
        raise
    finally:
        _restore_camera(camera, state)
        renderer.ResetCameraClippingRange()
        render()
    # communicate() closes stdin (ffmpeg then finishes the file) and both pipes.
    _out, err_bytes = proc.communicate()
    err = (err_bytes or b"").decode("utf-8", "replace")
    code = proc.returncode
    if cancelled:
        _remove_quietly(path)
        return {"path": None, "frames": written, "cancelled": True, "width": width, "height": height}
    if code != 0 or not os.path.isfile(path) or os.path.getsize(path) == 0:
        _remove_quietly(path)
        raise RuntimeError(f"ffmpeg lỗi (mã {code}): {err.strip()[:400]}")
    return {"path": path, "frames": written, "cancelled": False,
            "width": width - width % 2, "height": height - height % 2}


def _remove_quietly(path):
    try:
        if path and os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


# --------------------------------------------------------------------------- open skull look
OPEN_SKULL_RGB = (0.86, 0.86, 0.88)
OPEN_SKULL_TUMOR_RGB = (0.58, 0.22, 0.90)


def default_skull_cut_z(bounds, tumor_z=None):
    """Default axial cut height (RAS Z, mm) opening the cranial vault above the skull base."""
    z0, z1 = float(bounds[4]), float(bounds[5])
    span = max(1.0, z1 - z0)
    z_cut = z0 + 0.56 * span
    if tumor_z is not None:
        z_cut = max(z_cut, float(tumor_z) + 6.0)
    return float(min(z1 - 0.16 * span, max(z0 + 0.35 * span, z_cut)))


def capped_skull_cut(polydata, z_mm, keep_below=True):
    """Clip a closed skull mesh at axial height z_mm with a solid flat bone rim and crisp cut edge."""
    import vtk
    plane = vtk.vtkPlane()
    plane.SetOrigin(0.0, 0.0, float(z_mm))
    plane.SetNormal(0.0, 0.0, -1.0 if keep_below else 1.0)
    planes = vtk.vtkPlaneCollection()
    planes.AddItem(plane)
    clip = vtk.vtkClipClosedSurface()
    clip.SetInputData(polydata)
    clip.SetClippingPlanes(planes)
    clip.GenerateFacesOn()
    clip.TriangulationErrorDisplayOff()
    clip.Update()
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(clip.GetOutput())
    normals.SetFeatureAngle(55.0)
    normals.SplittingOn()
    normals.ComputePointNormalsOn()
    normals.ConsistencyOn()
    normals.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(normals.GetOutput())
    return out


def make_open_skull_actor(polydata, z_mm, keep_below=True, rgb=OPEN_SKULL_RGB):
    """Opaque porcelain-grey skull actor cut at z_mm with a solid capped wall; not pickable."""
    import vtk
    cut = capped_skull_cut(polydata, z_mm, keep_below=keep_below)
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(cut)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*[float(c) for c in rgb])
    prop.SetAmbient(0.18)
    prop.SetDiffuse(0.82)
    prop.SetSpecular(0.26)
    prop.SetSpecularPower(26.0)
    prop.BackfaceCullingOff()
    actor.PickableOff()
    return actor


def open_skull_camera(bounds, side_sign=1.0):
    """(position, focal_point, view_up) looking ~46 deg down into the opened cranial base."""
    import numpy as np
    cx = 0.5 * (float(bounds[0]) + float(bounds[1]))
    cy = 0.5 * (float(bounds[2]) + float(bounds[3]))
    cz = 0.5 * (float(bounds[4]) + float(bounds[5]))
    rx = max(40.0, 0.5 * (float(bounds[1]) - float(bounds[0])))
    ry = max(40.0, 0.5 * (float(bounds[3]) - float(bounds[2])))
    rz = max(40.0, 0.5 * (float(bounds[5]) - float(bounds[4])))
    radius = float(max(rx, ry, rz))
    focal = np.array([cx, cy - 0.05 * ry, cz - 0.08 * rz], dtype=float)
    s = 1.0 if float(side_sign) >= 0 else -1.0
    direction = np.array([0.34 * s, 0.62, 0.71], dtype=float)
    direction /= np.linalg.norm(direction)
    pos = focal + direction * (radius * 3.35)
    up = np.array([-0.14 * s, -0.58, 0.80], dtype=float)
    up = up - (up @ direction) * direction
    up /= np.linalg.norm(up)
    return tuple(pos.tolist()), tuple(focal.tolist()), tuple(up.tolist())
