"""
Tumour measurements on a binary mask: volume, largest axial bidimensional
diameters (RANO style: longest diameter and the longest one perpendicular to it
on the same slice) and largest 3D diameter.

Inputs follow Slicer conventions:
  mask           numpy array indexed [k, j, i] (what slicer.util.arrayFrom... returns)
  ijk_to_ras     4x4 matrix (nested lists or numpy) mapping (i, j, k, 1) to RAS mm

Pure numpy, no Slicer import, so it is unit-tested outside Slicer.
"""

import numpy as np


def _matrix(ijk_to_ras):
    m = np.asarray(ijk_to_ras, dtype=float)
    if m.shape != (4, 4):
        raise ValueError("ijk_to_ras phải là ma trận 4x4")
    return m


def voxel_volume_mm3(ijk_to_ras):
    return abs(float(np.linalg.det(_matrix(ijk_to_ras)[:3, :3])))


def mask_points_ras(mask, ijk_to_ras):
    """RAS coordinates (N x 3, mm) of every voxel centre in the mask."""
    kji = np.argwhere(np.asarray(mask) > 0)
    if kji.size == 0:
        return np.zeros((0, 3))
    ijk = kji[:, ::-1].astype(float)
    m = _matrix(ijk_to_ras)
    return ijk @ m[:3, :3].T + m[:3, 3]


def volume_ml(mask, ijk_to_ras):
    return int(np.count_nonzero(np.asarray(mask) > 0)) * voxel_volume_mm3(ijk_to_ras) / 1000.0


def convex_hull_2d(points):
    """Andrew monotone chain. points: (N, 2). Returns hull vertices (M, 2)."""
    pts = np.unique(np.asarray(points, dtype=float), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _max_pair(points):
    """Largest pairwise distance and the unit direction between that pair."""
    if len(points) < 2:
        return 0.0, np.array([1.0, 0.0])
    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    a, b = np.unravel_index(np.argmax(dist), dist.shape)
    d = float(dist[a, b])
    direction = (points[b] - points[a]) / d if d > 0 else np.array([1.0, 0.0])
    return d, direction


def _axial_axis(ijk_to_ras):
    """Index (0=i, 1=j, 2=k) of the voxel axis that points most along S."""
    m = _matrix(ijk_to_ras)
    return int(np.argmax(np.abs(m[2, :3]) / np.linalg.norm(m[:3, :3], axis=0)))


def axial_bidimensional_mm(mask, ijk_to_ras):
    """(longest axial diameter, perpendicular diameter, slice index) in mm.

    Diameters are measured between voxel centres, then one voxel width is added
    so that a single-voxel lesion measures one voxel, not zero.
    """
    mask = np.asarray(mask) > 0
    if not mask.any():
        return 0.0, 0.0, None
    m = _matrix(ijk_to_ras)
    axis = _axial_axis(m)  # in ijk order
    kji_axis = 2 - axis
    spacing = np.linalg.norm(m[:3, :3], axis=0)
    in_plane = [spacing[a] for a in range(3) if a != axis]
    pad = float(np.mean(in_plane))
    best = (0.0, 0.0, None)
    for s in range(mask.shape[kji_axis]):
        sl = np.take(mask, s, axis=kji_axis)
        if not sl.any():
            continue
        sub = np.zeros_like(mask)
        index = [slice(None)] * 3
        index[kji_axis] = s
        sub[tuple(index)] = sl
        pts = mask_points_ras(sub, m)[:, :2]  # R, A
        hull = convex_hull_2d(pts)
        d_max, direction = _max_pair(hull)
        perp = np.array([-direction[1], direction[0]])
        proj = hull @ perp
        d_perp = float(proj.max() - proj.min()) if len(hull) else 0.0
        if d_max + pad > best[0]:
            best = (d_max + pad, d_perp + pad, s)
    return best


def axial_diameter_lines(mask, ijk_to_ras):
    """End points (RAS mm) of the D1 and D2 lines that axial_bidimensional_mm measures,
    as {"d1": (p, q), "d2": (p, q), "slice": index}, or None for an empty mask.

    Each line is lengthened by half a voxel at both ends, so its length on screen equals
    the value in the table (which adds one voxel width).
    """
    mask = np.asarray(mask) > 0
    d1, _d2, s = axial_bidimensional_mm(mask, ijk_to_ras)
    if s is None:
        return None
    m = _matrix(ijk_to_ras)
    kji_axis = 2 - _axial_axis(m)
    sub = np.zeros_like(mask)
    index = [slice(None)] * 3
    index[kji_axis] = s
    sub[tuple(index)] = np.take(mask, s, axis=kji_axis)
    pts3 = mask_points_ras(sub, m)
    superior = float(pts3[:, 2].mean())
    hull = convex_hull_2d(pts3[:, :2])
    spacing = np.linalg.norm(m[:3, :3], axis=0)
    pad = float(np.mean([spacing[a] for a in range(3) if a != _axial_axis(m)]))
    if len(hull) < 2:
        centre = hull[0] if len(hull) else pts3[0, :2]
        a, b = centre - [pad / 2, 0], centre + [pad / 2, 0]
        c, d = centre - [0, pad / 2], centre + [0, pad / 2]
    else:
        _length, direction = _max_pair(hull)
        diff = hull[:, None, :] - hull[None, :, :]
        i, j = np.unravel_index(np.argmax((diff ** 2).sum(-1)), diff.shape[:2])
        p, q = hull[i], hull[j]
        if np.dot(q - p, direction) < 0:
            p, q = q, p
        a, b = p - direction * pad / 2, q + direction * pad / 2
        perp = np.array([-direction[1], direction[0]])
        proj = hull @ perp
        centre = hull.mean(axis=0)
        base = centre - perp * float(centre @ perp)
        c = base + perp * (float(proj.min()) - pad / 2)
        d = base + perp * (float(proj.max()) + pad / 2)

    def lift(point):
        return (float(point[0]), float(point[1]), superior)
    return {"d1": (lift(a), lift(b)), "d2": (lift(c), lift(d)), "slice": s}


def surface_points(mask):
    """Boundary voxels (6-connectivity) of a [k, j, i] mask, as a boolean array."""
    mask = np.asarray(mask) > 0
    padded = np.pad(mask, 1)
    inner = padded[1:-1, 1:-1, 1:-1].copy()
    for axis in range(3):
        for shift in (1, -1):
            inner &= np.roll(padded, shift, axis=axis)[1:-1, 1:-1, 1:-1]
    return mask & ~inner


def max_diameter_3d_mm(mask, ijk_to_ras, max_points=3000, seed=0):
    """Largest distance between two boundary voxels, plus one voxel width (mm).

    Boundary points above max_points are subsampled, so the result can be
    slightly below the exact value on very large lesions.
    """
    surf = surface_points(mask)
    pts = mask_points_ras(surf, ijk_to_ras)
    if len(pts) == 0:
        return 0.0
    if len(pts) > max_points:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    d, _direction = _max_pair(pts)
    spacing = np.linalg.norm(_matrix(ijk_to_ras)[:3, :3], axis=0)
    return d + float(np.mean(spacing))


# Pieces smaller than this are left out of the diameters (not the volume). 0.1 ml is a
# sphere of about 6 mm, below RANO's 10 mm measurable size. The AI's "necrosis" came as
# hundreds of specks; 0.04 ml of them gave a 108.5 mm "3D diameter" (archive, 2026-12-03).
MIN_PIECE_ML = 0.1


def without_specks(mask, ijk_to_ras, min_ml=MIN_PIECE_ML):
    """The mask without its 26-connected pieces under `min_ml`; the largest piece is
    always kept, so a lesion made only of small pieces is still measured."""
    from scipy import ndimage

    mask = np.asarray(mask) > 0
    labels, count = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    if count <= 1:
        return mask
    sizes = np.asarray(ndimage.sum(mask, labels, range(1, count + 1))) * voxel_volume_mm3(ijk_to_ras) / 1000.0
    keep = [index + 1 for index, size in enumerate(sizes) if size >= min_ml]
    if not keep:
        keep = [int(np.argmax(sizes)) + 1]
    return np.isin(labels, keep)


def summarize(mask, ijk_to_ras):
    """All measurements for one segment as a dict (mm, ml).

    Volume counts every voxel; the diameters ignore specks (without_specks).
    """
    solid = without_specks(mask, ijk_to_ras)
    d1, d2, slice_index = axial_bidimensional_mm(solid, ijk_to_ras)
    return {
        "volume_ml": volume_ml(mask, ijk_to_ras),
        "axial_d1_mm": d1,
        "axial_d2_mm": d2,
        "axial_product_mm2": d1 * d2,
        "axial_slice": slice_index,
        "max_3d_mm": max_diameter_3d_mm(solid, ijk_to_ras),
    }
