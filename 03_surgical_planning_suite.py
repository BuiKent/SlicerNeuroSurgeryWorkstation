"""
Pure 3D Slicer Neurosurgical Planning Suite:
  1. Virtual Craniotomy & Bone Flap simulation ('Xương sọ' window cut + 'Nắp sọ mở (Craniotomy)')
  2. Automated Safe Trajectory Finder & Multi-Contact SEEG / Stereotactic Biopsy Probes
     - Maximizes clearance from TOF Arteries, T1+C/SWAN Veins & Sinuses, Ventricles, and HCP842 Tracts
     - Interactive vtkMRMLMarkupsLineNode trajectories + 3D multi-contact SEEG electrode geometry
     - 5 mm Safety Corridor cylinder ('Hành lang an toàn 5mm')
  3. Probe's Eye (perpendicular) & In-Plane (inline) Oblique Slice Reslicing along trajectory depth
  4. Epilepsy / Supramarginal Peritumoral Cortical Resection Shell ('Vùng cắt rộng quanh u (+8mm)')
  5. Surgeon's Eye Microscopic Camera & Operating Table Head Positions (Supine/Lateral/Prone)
  6. 1-Click STL 3D Print / Navigation mesh exporter ('surgical_stl/')

Zero PII; runs standalone or orchestrated by 02_slicer_pro_views_and_tract_dock.py.
"""

import json
import math
import os
import time

import numpy as np
from scipy.spatial import cKDTree
import SimpleITK as sitk
import sitkUtils
import slicer
import vtk
from vtk.util.numpy_support import vtk_to_numpy


OUT_DIR = os.environ.get("SLICER_OUTPUT_DIR") or os.path.join(
    os.path.expanduser("~"), "SlicerBrainTumor3D_out"
)
DEFAULT_CRANIOTOMY_RADIUS_MM = float(os.environ.get("SLICER_CRANIOTOMY_RADIUS_MM", "28.0"))


def _find_node_exact(name, class_name=None):
    nodes = (
        slicer.util.getNodesByClass(class_name)
        if class_name
        else [slicer.mrmlScene.GetNthNode(i) for i in range(slicer.mrmlScene.GetNumberOfNodes())]
    )
    for nd in nodes:
        if nd and nd.GetName() == name:
            return nd
    return None


def _find_reference_t1c():
    clean = [
        v for v in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        if not v.IsA("vtkMRMLDiffusionWeightedVolumeNode")
        and not v.IsA("vtkMRMLLabelMapVolumeNode")
        and v.GetImageData() is not None
        and not v.GetName().startswith(("_", "DTI_"))
        and not any(b in v.GetName().lower() for b in ("localizer", "processed", "col:", "pjn:"))
    ]
    for v in clean:
        # Attribute names are case-sensitive; TramUNao writes "TramUNao.Role".
        if (v.GetAttribute("TramUNao.Role") or "").strip().upper() == "T1C":
            return v
    for pref in ("9: 3D AX T1 BRAVO +C", "9: 3D AX T1 BRAVO+C", "patient_t1c"):
        nd = _find_node_exact(pref, "vtkMRMLScalarVolumeNode")
        if nd is not None and not nd.IsA("vtkMRMLDiffusionWeightedVolumeNode"):
            return nd
    for v in clean:
        nl = v.GetName().lower()
        if "orig" in nl:
            continue
        if ("t1" in nl or "bravo" in nl or "mprage" in nl) and any(k in nl for k in ("+c", "c+", "post", "gd", "gad")):
            return v
    try:
        red_comp = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceCompositeNodeRed")
        if red_comp and red_comp.GetBackgroundVolumeID():
            bg = slicer.mrmlScene.GetNodeByID(red_comp.GetBackgroundVolumeID())
            if bg in clean:
                return bg
    except Exception:
        pass
    if clean:
        clean.sort(key=lambda v: int(np.prod(v.GetImageData().GetDimensions())), reverse=True)
        return clean[0]
    return None


def _ijk_to_ras_matrix(vol_node):
    m4 = vtk.vtkMatrix4x4()
    vol_node.GetIJKToRASMatrix(m4)
    arr = np.array([[m4.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
    parent = vol_node.GetParentTransformNode()
    if parent is not None and parent.IsLinear():
        pm = vtk.vtkMatrix4x4()
        parent.GetMatrixTransformToParent(pm)
        parr = np.array([[pm.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=np.float64)
        arr = parr @ arr
    return arr


def _mask_to_ras_points(mask_kji, m4_ijk2ras, max_pts=25000):
    if mask_kji is None or not mask_kji.any():
        return np.zeros((0, 3), dtype=np.float32)
    ks, js, is_ = np.where(mask_kji)
    step = max(1, len(ks) // max_pts)
    ijk1 = np.column_stack([is_[::step], js[::step], ks[::step], np.ones(len(ks[::step]))])
    return (ijk1 @ m4_ijk2ras.T)[:, :3].astype(np.float32)


def _get_segment_mask(seg_node, seg_name, ref_vol):
    if seg_node is None or ref_vol is None:
        return None
    seg = seg_node.GetSegmentation()
    sid = seg.GetSegmentIdBySegmentName(seg_name)
    if not sid:
        return None
    arr = slicer.util.arrayFromSegmentBinaryLabelmap(seg_node, sid, ref_vol) > 0
    return arr if arr.any() else None


def _refine_closed_surfaces_high_detail(seg_node):
    """Subdivide and Windowed-Sinc smooth all Closed Surface segments and switch 2D slices to smooth Closed Surface contours."""
    if seg_node is None:
        return
    seg = seg_node.GetSegmentation()
    closed_rep = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
    seg.SetConversionParameter("Smoothing factor", "0.52")
    seg.SetConversionParameter("Decimation factor", "0.0")
    seg.SetConversionParameter("Compute surface normals", "1")
    seg_node.CreateClosedSurfaceRepresentation()

    disp = seg_node.GetDisplayNode()
    if disp:
        disp.SetPreferredDisplayRepresentationName2D(closed_rep)
        disp.SetPreferredDisplayRepresentationName3D(closed_rep)
        disp.SetSliceIntersectionThickness(1)

    for idx_s in range(seg.GetNumberOfSegments()):
        sid = seg.GetNthSegmentID(idx_s)
        seg_obj = seg.GetSegment(sid)
        pd = seg_obj.GetRepresentation(closed_rep)
        if pd is None or pd.GetNumberOfPoints() < 12 or pd.GetNumberOfCells() < 12:
            continue
        tag_val = vtk.mutable("")
        if seg_obj.GetTag("HighDetailRefined", tag_val) and str(tag_val) == str(pd.GetNumberOfPoints()):
            continue

        cln = vtk.vtkCleanPolyData()
        cln.SetInputData(pd)
        cln.ConvertPolysToLinesOff()
        cln.ConvertLinesToPointsOff()
        cln.ConvertStripsToPolysOn()
        cln.Update()
        tri = vtk.vtkTriangleFilter()
        tri.SetInputConnection(cln.GetOutputPort())
        tri.PassLinesOff()
        tri.PassVertsOff()
        tri.Update()
        cur_pd = tri.GetOutput()

        n_cells = cur_pd.GetNumberOfCells()
        if 12 <= n_cells <= 110000:
            max_edge_mm = 0.42 if n_cells <= 28000 else 0.58
            asub = vtk.vtkAdaptiveSubdivisionFilter()
            asub.SetInputData(cur_pd)
            asub.SetMaximumEdgeLength(max_edge_mm)
            asub.SetMaximumNumberOfPasses(2)
            asub.Update()
            sub_out = asub.GetOutput()
            if sub_out is not None and sub_out.GetNumberOfPoints() >= cur_pd.GetNumberOfPoints():
                cur_pd = sub_out

        sinc = vtk.vtkWindowedSincPolyDataFilter()
        sinc.SetInputData(cur_pd)
        sinc.SetNumberOfIterations(30 if n_cells <= 110000 else 24)
        sinc.SetPassBand(0.075 if n_cells <= 110000 else 0.088)
        sinc.BoundarySmoothingOff()
        sinc.FeatureEdgeSmoothingOff()
        sinc.NonManifoldSmoothingOn()
        sinc.NormalizeCoordinatesOn()
        sinc.Update()

        nrm = vtk.vtkPolyDataNormals()
        nrm.SetInputConnection(sinc.GetOutputPort())
        nrm.ComputePointNormalsOn()
        nrm.ComputeCellNormalsOn()
        nrm.SplittingOff()
        nrm.ConsistencyOn()
        nrm.AutoOrientNormalsOn()
        nrm.Update()

        if nrm.GetOutput() is not None and nrm.GetOutput().GetNumberOfPoints() > 0:
            pd.DeepCopy(nrm.GetOutput())
            pd.Modified()
            seg_obj.SetTag("HighDetailRefined", str(pd.GetNumberOfPoints()))
    seg_node.Modified()


def _import_or_replace_segment(seg_node, name, color_rgb, mask_arr, im_ref, op3d=0.65, op2d_fill=0.25, op2d_out=0.85, vis=True):
    seg = seg_node.GetSegmentation()
    # Remove any previous segment with this exact name or legacy '_tmp_sp_' prefix
    to_remove = []
    for idx_s in range(seg.GetNumberOfSegments()):
        sid_i = seg.GetNthSegmentID(idx_s)
        nm_i = seg.GetSegment(sid_i).GetName() or ""
        if nm_i == name or nm_i.startswith("_tmp_sp_"):
            to_remove.append(sid_i)
    for sid_r in to_remove:
        seg.RemoveSegment(sid_r)

    lbl = sitk.GetImageFromArray(mask_arr.astype(np.uint8))
    lbl.CopyInformation(im_ref)
    tmp_vol = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
    tmp_vol.SetName(name)
    sitkUtils.PushVolumeToSlicer(lbl, tmp_vol)
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(tmp_vol, seg_node)
    slicer.mrmlScene.RemoveNode(tmp_vol)
    sid = seg.GetSegmentIdBySegmentName(name)
    if not sid and seg.GetNumberOfSegments() > 0:
        sid = seg.GetNthSegmentID(seg.GetNumberOfSegments() - 1)
        seg.GetSegment(sid).SetName(name)
    if sid:
        seg.GetSegment(sid).SetName(name)
        seg.GetSegment(sid).SetColor(*color_rgb)
        dn = seg_node.GetDisplayNode()
        if dn:
            dn.SetSegmentVisibility(sid, bool(vis))
            dn.SetSegmentVisibility3D(sid, bool(vis))
            dn.SetSegmentVisibility2DFill(sid, bool(vis and op2d_fill > 0))
            dn.SetSegmentVisibility2DOutline(sid, bool(vis))
            dn.SetSegmentOpacity3D(sid, float(op3d))
            dn.SetSegmentOpacity2DFill(sid, float(op2d_fill))
            dn.SetSegmentOpacity2DOutline(sid, float(op2d_out))
    return sid


def _build_seeg_probe_polydata(entry_ras, target_ras, contact_pitch_mm=3.5, contact_len_mm=2.0, n_contacts=12):
    """Build combined 3D PolyData of Dixi D08 electrode shaft + platinum recording contacts + external guide bolt."""
    E = np.array(entry_ras, dtype=np.float64)
    T = np.array(target_ras, dtype=np.float64)
    vec = E - T
    L = float(np.linalg.norm(vec))
    if L < 1e-3:
        return vtk.vtkPolyData()
    u = vec / L  # unit vector from Deep Target (dTP) -> Superficial Entry (sTP)

    app = vtk.vtkAppendPolyData()

    # Main insulated shaft (Target dTP to 22mm outside skull entry so bolt protrudes through 3D scalp as in SEEG Final Check)
    E_top = E + u * 22.0
    line_src = vtk.vtkLineSource()
    line_src.SetPoint1(*T.tolist())
    line_src.SetPoint2(*E_top.tolist())
    line_src.Update()
    shaft_tube = vtk.vtkTubeFilter()
    shaft_tube.SetInputConnection(line_src.GetOutputPort())
    shaft_tube.SetRadius(0.45)
    shaft_tube.SetNumberOfSides(14)
    shaft_tube.CappingOn()
    shaft_tube.Update()
    app.AddInputData(shaft_tube.GetOutput())

    # Dixi D08 Recording contacts (2.0 mm length, 3.5 mm pitch) starting from deep tip (dTP) toward entry (sTP)
    max_contacts = min(n_contacts, max(2, int(math.floor((L - 3.0) / contact_pitch_mm))))
    for ci in range(max_contacts):
        p0 = T + u * (ci * contact_pitch_mm)
        p1 = p0 + u * contact_len_mm
        c_line = vtk.vtkLineSource()
        c_line.SetPoint1(*p0.tolist())
        c_line.SetPoint2(*p1.tolist())
        c_line.Update()
        c_tube = vtk.vtkTubeFilter()
        c_tube.SetInputConnection(c_line.GetOutputPort())
        c_tube.SetRadius(0.95)
        c_tube.SetNumberOfSides(16)
        c_tube.CappingOn()
        c_tube.Update()
        app.AddInputData(c_tube.GetOutput())

    # Stereotactic guide bolt collar protruding through skull & scalp at entry sTP
    b_line = vtk.vtkLineSource()
    b_line.SetPoint1(*(E - u * 2.5).tolist())
    b_line.SetPoint2(*(E + u * 16.0).tolist())
    b_line.Update()
    b_tube = vtk.vtkTubeFilter()
    b_tube.SetInputConnection(b_line.GetOutputPort())
    b_tube.SetRadius(1.75)
    b_tube.SetNumberOfSides(18)
    b_tube.CappingOn()
    b_tube.Update()
    app.AddInputData(b_tube.GetOutput())

    app.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(app.GetOutput())
    return out


def ensure_scalp_segment(segNode2, t1c, im_t1c=None):
    """Build translucent 3D head/scalp surface ('Da đầu 3D (Scalp)') for SEEG Final Check & external bolt inspection."""
    if segNode2 is None or t1c is None:
        return None
    seg2 = segNode2.GetSegmentation()
    existing_id = seg2.GetSegmentIdBySegmentName("Da đầu 3D (Scalp)")
    if existing_id:
        arr_ex = slicer.util.arrayFromSegmentBinaryLabelmap(segNode2, existing_id, t1c) > 0
        if arr_ex.any():
            return existing_id
    if im_t1c is None:
        im_t1c = sitk.Cast(sitkUtils.PullVolumeFromSlicer(t1c), sitk.sitkFloat32)
    a_t1c = sitk.GetArrayFromImage(im_t1c)
    nz_all = a_t1c[a_t1c > 0]
    p98 = float(np.percentile(nz_all, 98)) if nz_all.size else 100.0
    nz_floor = max(1.0, 0.04 * p98)
    pos_vals = a_t1c[a_t1c > nz_floor]
    thr = float(np.percentile(pos_vals, 10)) if pos_vals.size else nz_floor
    head_seed = a_t1c > thr
    cut_bottom = max(4, int(round(0.06 * a_t1c.shape[0])))
    head_seed[:cut_bottom, :, :] = False

    im_hd0 = sitk.GetImageFromArray(head_seed.astype(np.uint8))
    im_hd0.CopyInformation(im_t1c)
    new_size = [max(1, s // 2) for s in im_hd0.GetSize()]
    new_sp = [sp * 2.0 for sp in im_hd0.GetSpacing()]
    im_hd_ds = sitk.Resample(
        im_hd0, new_size, sitk.Transform(), sitk.sitkNearestNeighbor,
        im_hd0.GetOrigin(), new_sp, im_hd0.GetDirection(), 0, sitk.sitkUInt8
    )
    im_hd_ds = sitk.BinaryMorphologicalClosing(im_hd_ds, [4, 4, 2])
    im_hd_ds = sitk.BinaryFillhole(im_hd_ds)
    im_hd_ds = sitk.RelabelComponent(sitk.ConnectedComponent(im_hd_ds), sortByObjectSize=True) == 1
    # Round the solid head off before taking its shell: the threshold edge carried 2-4 mm lumps
    # that showed as a knobbly scalp in step 8 (2026-12-05). On a lumpy test sphere a 2-3 mm mask
    # Gaussian cut the surface error by a third to a half; mesh smoothing changed almost nothing.
    im_hd_ds = sitk.Cast(sitk.SmoothingRecursiveGaussian(sitk.Cast(im_hd_ds, sitk.sitkFloat32), 2.5) > 0.5, sitk.sitkUInt8)
    im_inner_ds = sitk.BinaryErode(im_hd_ds, [2, 2, 1])
    im_shell_ds = im_hd_ds & (~im_inner_ds)
    im_shell_prob = sitk.SmoothingRecursiveGaussian(sitk.Cast(im_shell_ds, sitk.sitkFloat32), 1.1)
    a_scalp = sitk.GetArrayFromImage(
        sitk.Resample(im_shell_prob, im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.28
    a_scalp[: max(4, int(round(0.07 * a_t1c.shape[0]))), :, :] = False
    if not a_scalp.any():
        return None
    return _import_or_replace_segment(
        segNode2,
        "Da đầu 3D (Scalp)",
        (0.93, 0.76, 0.64),
        a_scalp,
        im_t1c,
        op3d=0.38,
        op2d_fill=0.0,
        op2d_out=0.45,
        vis=False,
    )


def _build_safety_corridor_polydata(entry_ras, target_ras, radius_mm=5.0):
    line_src = vtk.vtkLineSource()
    line_src.SetPoint1(*target_ras)
    line_src.SetPoint2(*entry_ras)
    line_src.Update()
    tube = vtk.vtkTubeFilter()
    tube.SetInputConnection(line_src.GetOutputPort())
    tube.SetRadius(float(radius_mm))
    tube.SetNumberOfSides(24)
    tube.CappingOn()
    tube.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(tube.GetOutput())
    return out


def evaluate_trajectory_clearance(entry_ras, target_ras, trees_dict, skull_normal=None):
    """Evaluate exact mm clearance from trajectory segment E->T to vessels, ventricles, and tracts."""
    E = np.array(entry_ras, dtype=np.float64)
    T = np.array(target_ras, dtype=np.float64)
    vec = T - E
    length_mm = float(np.linalg.norm(vec))
    if length_mm < 1.0:
        return None
    u = vec / length_mm

    # Sample 60 points along the intracerebral shaft (from 3mm below entry to target)
    ts = np.linspace(0.06, 1.0, 60)
    sample_pts = E[None, :] + ts[:, None] * vec[None, :]

    def query_min(tree):
        if tree is None:
            return None
        d, _ = tree.query(sample_pts, workers=-1)
        return round(float(d.min()), 1)

    d_art = query_min(trees_dict.get("arteries"))
    d_vein = query_min(trees_dict.get("veins"))
    d_vent = query_min(trees_dict.get("ventricles"))

    # Nearest eloquent white-matter bundle along shaft (excluding terminal 4mm inside tumor core)
    shaft_pts = E[None, :] + np.linspace(0.06, 0.88, 45)[:, None] * vec[None, :]
    d_tract_min = None
    nearest_tract = None
    for bid, btree in trees_dict.get("tracts", {}).items():
        if btree is None or bid == "CC":
            continue
        d, _ = btree.query(shaft_pts, workers=-1)
        dm = float(d.min())
        if d_tract_min is None or dm < d_tract_min:
            d_tract_min = round(dm, 1)
            nearest_tract = bid

    if skull_normal is not None and np.linalg.norm(skull_normal) > 1e-3:
        sn = skull_normal / np.linalg.norm(skull_normal)
        cos_a = min(1.0, max(0.0, float(abs(np.dot(-u, sn)))))
        angle_deg = round(90.0 - math.degrees(math.acos(cos_a)), 1)
    else:
        outward = E / max(1.0, float(np.linalg.norm(E)))
        cos_a = min(1.0, max(0.0, float(abs(np.dot(-u, outward)))))
        angle_deg = round(90.0 - math.degrees(math.acos(cos_a)), 1)

    min_vess = min([x for x in (d_art, d_vein) if x is not None], default=99.0)
    status = "AN TOÀN (>=3.0mm)" if min_vess >= 3.0 else ("LƯU Ý MẠCH (<3.0mm)" if min_vess >= 1.5 else "NGUY HIỂM MẠCH (<1.5mm)")

    return {
        "entry_ras": [round(float(x), 2) for x in E],
        "target_ras": [round(float(x), 2) for x in T],
        "length_mm": round(length_mm, 1),
        "skull_angle_deg": angle_deg,
        "min_dist_artery_mm": d_art,
        "min_dist_vein_mm": d_vein,
        "min_dist_ventricle_mm": d_vent,
        "min_dist_tract_mm": d_tract_min,
        "nearest_tract": nearest_tract,
        "safety_status": status,
    }


def _find_optimal_entry_for_target(target_ras, skull_pts, trees_dict, hemi_sign, prefer_vec=None):
    """Search candidate cranial surface points to maximize vascular + ventricle + tract clearance."""
    T = np.array(target_ras, dtype=np.float64)
    if len(skull_pts) == 0:
        # Fallback geometric entry on ipsilateral superior-lateral convexity
        E_fb = T + np.array([hemi_sign * 32.0, 12.0, 38.0])
        return E_fb, evaluate_trajectory_clearance(E_fb, T, trees_dict)

    # Filter skull candidates: same hemisphere, >= 14mm from midline SSS, above skull base (Z >= T_z - 10mm)
    cands = skull_pts[
        (skull_pts[:, 0] * hemi_sign >= 14.0)
        & (skull_pts[:, 2] >= T[2] - 5.0)
    ]
    if len(cands) < 25:
        cands = skull_pts[skull_pts[:, 0] * hemi_sign >= 8.0]
    if len(cands) > 350:
        cands = cands[:: max(1, len(cands) // 350)]

    vecs = cands - T[None, :]
    dists = np.linalg.norm(vecs, axis=1)
    valid_len = (dists >= 22.0) & (dists <= 95.0)
    if valid_len.any():
        cands = cands[valid_len]
        vecs = vecs[valid_len]
        dists = dists[valid_len]

    best_score = -1e9
    best_E = cands[0]
    best_metrics = None

    for idx in range(len(cands)):
        E = cands[idx]
        L = float(dists[idx])
        u = vecs[idx] / max(1e-3, L)  # Target -> Entry direction
        # Prefer superior/lateral approach (avoid steep inferior skull-base approach)
        if u[2] < 0.15:
            continue
        ts = np.linspace(0.10, 0.92, 25)
        pts = E[None, :] + ts[:, None] * (T - E)[None, :]

        d_vess = 25.0
        for vk in ("arteries", "veins"):
            tr = trees_dict.get(vk)
            if tr is not None:
                dv = float(tr.query(pts, workers=-1)[0].min())
                d_vess = min(d_vess, dv)
        d_vent = 20.0
        if trees_dict.get("ventricles") is not None:
            d_vent = float(trees_dict["ventricles"].query(pts, workers=-1)[0].min())

        d_cst = 25.0
        for tk, tr in trees_dict.get("tracts", {}).items():
            if tr is not None and (tk.startswith("CST") or tk.startswith("SLF") or tk.startswith("C_")):
                dt = float(tr.query(pts[:-4], workers=-1)[0].min())
                d_cst = min(d_cst, dt)

        align_bonus = 0.0
        if prefer_vec is not None:
            pv = np.array(prefer_vec, dtype=np.float64)
            pv = pv / max(1e-3, np.linalg.norm(pv))
            align_bonus = 6.0 * float(np.dot(u, pv))

        # Score rewards vascular clearance (capped at 12mm), ventricle avoidance, tract clearance, and short path
        score = (
            min(d_vess, 12.0) * 4.5
            + min(d_vent, 10.0) * 2.2
            + min(d_cst, 12.0) * 2.0
            - 0.28 * L
            + 4.0 * u[2]
            + align_bonus
        )
        if score > best_score:
            best_score = score
            best_E = E

    best_metrics = evaluate_trajectory_clearance(best_E, T, trees_dict)
    return best_E, best_metrics


def apply_slice_oblique_along_trajectory(entry_ras, target_ras, depth_fraction=0.5, enable=True):
    """Orient Red (Probe's Eye), Yellow (In-Plane 1), and Green (In-Plane 2) slices along trajectory."""
    sn_red = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNodeRed")
    sn_yel = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNodeYellow")
    sn_grn = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNodeGreen")
    if not enable:
        if sn_red:
            sn_red.SetOrientationToAxial()
        if sn_yel:
            sn_yel.SetOrientationToSagittal()
        if sn_grn:
            sn_grn.SetOrientationToCoronal()
        return

    E = np.array(entry_ras, dtype=np.float64)
    T = np.array(target_ras, dtype=np.float64)
    vec = T - E
    L = float(np.linalg.norm(vec))
    if L < 1e-3:
        return
    u = vec / L  # Needle forward direction (Entry -> Target)
    P = E + float(np.clip(depth_fraction, 0.0, 1.0)) * vec

    # Construct stable orthonormal basis (t1, t2, u)
    ref_up = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.88 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(ref_up, u)
    t1 = t1 / max(1e-6, float(np.linalg.norm(t1)))
    t2 = np.cross(u, t1)
    t2 = t2 / max(1e-6, float(np.linalg.norm(t2)))

    # Red = Probe's Eye (perpendicular to trajectory at depth P)
    if sn_red:
        sn_red.SetSliceToRASByNTP(
            float(u[0]), float(u[1]), float(u[2]),
            float(t1[0]), float(t1[1]), float(t1[2]),
            float(P[0]), float(P[1]), float(P[2]),
            0,
        )
    # Yellow = In-Plane 1 (contains trajectory vector u)
    if sn_yel:
        sn_yel.SetSliceToRASByNTP(
            float(t1[0]), float(t1[1]), float(t1[2]),
            float(u[0]), float(u[1]), float(u[2]),
            float(P[0]), float(P[1]), float(P[2]),
            0,
        )
    # Green = In-Plane 2 (orthogonal plane containing trajectory vector u)
    if sn_grn:
        sn_grn.SetSliceToRASByNTP(
            float(t2[0]), float(t2[1]), float(t2[2]),
            float(u[0]), float(u[1]), float(u[2]),
            float(P[0]), float(P[1]), float(P[2]),
            0,
        )


def apply_virtual_craniotomy(segNode2, t1c, entry_ras, target_ras, radius_mm=28.0, show_flap=True, open_scalp=True):
    """Cut synchronized virtual craniotomy window in both Skull (radius_mm) and Scalp (radius_mm + 6mm skin retraction)."""
    if segNode2 is None or t1c is None:
        return None
    seg2 = segNode2.GetSegmentation()
    skull_name = "Xương sọ (CT)" if seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") else "Xương sọ (MRI)"
    skull_id = seg2.GetSegmentIdBySegmentName(skull_name)
    if not skull_id:
        return None

    im_t1c = sitk.Cast(sitkUtils.PullVolumeFromSlicer(t1c), sitk.sitkFloat32)
    m4 = _ijk_to_ras_matrix(t1c)

    # Cache pristine full skull array so radius slider can resize cleanly
    full_skull_cache = os.path.join(OUT_DIR, "_cache_full_skull.npy")
    cur_skull = slicer.util.arrayFromSegmentBinaryLabelmap(segNode2, skull_id, t1c) > 0
    flap_id_existing = seg2.GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)")
    if flap_id_existing:
        cur_flap = slicer.util.arrayFromSegmentBinaryLabelmap(segNode2, flap_id_existing, t1c) > 0
        full_skull = cur_skull | cur_flap
    elif os.path.exists(full_skull_cache):
        try:
            loaded = np.load(full_skull_cache)
            full_skull = loaded if loaded.shape == cur_skull.shape else cur_skull
        except Exception:
            full_skull = cur_skull
    else:
        full_skull = cur_skull
    np.save(full_skull_cache, full_skull)

    # Cache pristine full scalp array so skin flap incision retracts cleanly around bone rim
    scalp_name = "Da đầu 3D (Scalp)"
    scalp_id = seg2.GetSegmentIdBySegmentName(scalp_name)
    full_scalp = None
    full_scalp_cache = os.path.join(OUT_DIR, "_cache_full_scalp.npy")
    if scalp_id:
        cur_scalp = slicer.util.arrayFromSegmentBinaryLabelmap(segNode2, scalp_id, t1c) > 0
        if os.path.exists(full_scalp_cache):
            try:
                loaded_sc = np.load(full_scalp_cache)
                full_scalp = loaded_sc if loaded_sc.shape == cur_scalp.shape else cur_scalp
            except Exception:
                full_scalp = cur_scalp
        else:
            full_scalp = cur_scalp
        # Preserve larger union in case full scalp was previously uncut
        if cur_scalp.sum() > full_scalp.sum():
            full_scalp = cur_scalp
        np.save(full_scalp_cache, full_scalp)

    if radius_mm <= 1.0:
        _import_or_replace_segment(segNode2, skull_name, (0.94, 0.90, 0.80), full_skull, im_t1c, op3d=0.65, op2d_fill=0.0, op2d_out=0.80, vis=True)
        if flap_id_existing:
            seg2.RemoveSegment(flap_id_existing)
        if full_scalp is not None:
            _import_or_replace_segment(segNode2, scalp_name, (0.76, 0.56, 0.78), full_scalp, im_t1c, op3d=0.58, op2d_fill=0.0, op2d_out=0.45, vis=False)
        _refine_closed_surfaces_high_detail(segNode2)
        return {"craniotomy_radius_mm": 0.0, "bone_flap_cm3": 0.0}

    E = np.array(entry_ras, dtype=np.float64)
    T = np.array(target_ras, dtype=np.float64)
    axis = E - T
    axis_len = float(np.linalg.norm(axis))
    u = axis / max(1e-3, axis_len)

    def _cylinder_cut_mask(mask_bool, rad_mm, axial_lo=-28.0, axial_hi=36.0):
        ks_, js_, is__ = np.where(mask_bool)
        if len(ks_) == 0:
            return mask_bool.copy(), np.zeros_like(mask_bool, dtype=bool)
        ijk1_ = np.column_stack([is__, js_, ks_, np.ones(len(ks_))])
        pts_ = (ijk1_ @ m4.T)[:, :3]
        rel_ = pts_ - E[None, :]
        ap_ = rel_ @ u
        rv_ = rel_ - ap_[:, None] * u[None, :]
        rd_ = np.linalg.norm(rv_, axis=1)
        in_w = (rd_ <= float(rad_mm)) & (ap_ >= axial_lo) & (ap_ <= axial_hi)
        opened = mask_bool.copy()
        opened[ks_[in_w], js_[in_w], is__[in_w]] = False
        cut_part = np.zeros_like(mask_bool, dtype=bool)
        cut_part[ks_[in_w], js_[in_w], is__[in_w]] = True
        return opened, cut_part

    opened_skull, flap_mask = _cylinder_cut_mask(full_skull, radius_mm, axial_lo=-28.0, axial_hi=30.0)

    sp = im_t1c.GetSpacing()
    vox_ml = (sp[0] * sp[1] * sp[2]) / 1000.0
    flap_cm3 = round(float(flap_mask.sum()) * vox_ml, 2)

    _import_or_replace_segment(segNode2, skull_name, (0.94, 0.90, 0.80), opened_skull, im_t1c, op3d=0.88, op2d_fill=0.0, op2d_out=0.80, vis=True)
    if flap_mask.any():
        _import_or_replace_segment(
            segNode2,
            "Nắp sọ mở (Craniotomy)",
            (0.98, 0.76, 0.28),
            flap_mask,
            im_t1c,
            op3d=0.50,
            op2d_fill=0.15,
            op2d_out=0.90,
            vis=bool(show_flap),
        )
    if full_scalp is not None and open_scalp:
        # Retract scalp 6.5 mm wider than bone flap so cranial bone rim is clearly visible like 3-YMF craniotomy view
        opened_scalp, _ = _cylinder_cut_mask(full_scalp, float(radius_mm) + 6.5, axial_lo=-26.0, axial_hi=42.0)
        _import_or_replace_segment(
            segNode2,
            scalp_name,
            (0.76, 0.56, 0.78),
            opened_scalp,
            im_t1c,
            op3d=0.62,
            op2d_fill=0.0,
            op2d_out=0.40,
            vis=True,
        )
    _refine_closed_surfaces_high_detail(segNode2)
    slicer.util.saveNode(segNode2, os.path.join(OUT_DIR, "seg_gyri_skull.seg.nrrd"))
    return {"craniotomy_radius_mm": round(float(radius_mm), 1), "bone_flap_cm3": flap_cm3}


def export_surgical_stl_package(segNode1, segNode2, out_stl_dir=None):
    """Export all 3D closed surface segments & SEEG/Biopsy probe models as STL files for 3D printing / Navigation."""
    if out_stl_dir is None:
        out_stl_dir = os.path.join(OUT_DIR, "surgical_stl")
    os.makedirs(out_stl_dir, exist_ok=True)
    exported = []

    for seg_node, prefix in [(segNode1, "Node1"), (segNode2, "Node2")]:
        if seg_node is None:
            continue
        seg_node.CreateClosedSurfaceRepresentation()
        slicer.modules.segmentations.logic().ExportSegmentsClosedSurfaceRepresentationToFiles(
            out_stl_dir, seg_node, None, "STL", True, 1.0, False
        )
    for fn in sorted(os.listdir(out_stl_dir)):
        if fn.lower().endswith(".stl"):
            exported.append(os.path.join(out_stl_dir, fn))

    for mn in slicer.util.getNodesByClass("vtkMRMLModelNode"):
        if mn.GetName().startswith(("Kim & Điện cực", "Hành lang an toàn")):
            safe_nm = "SEEG_Biopsy_Probes.stl" if mn.GetName().startswith("Kim") else "Safety_Corridor_5mm.stl"
            out_p = os.path.join(out_stl_dir, safe_nm)
            slicer.util.saveNode(mn, out_p)
            exported.append(out_p)
    return exported


def build_surgical_plan(craniotomy_radius_mm=None):
    """Build full neurosurgical plan: Epilepsy resection margin, 3 SEEG/Biopsy trajectories, 3D probes, and craniotomy."""
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    if craniotomy_radius_mm is None:
        craniotomy_radius_mm = DEFAULT_CRANIOTOMY_RADIUS_MM

    t1c = _find_reference_t1c()
    segNode1 = _find_node_exact("U não 3D", "vtkMRMLSegmentationNode")
    segNode2 = _find_node_exact("Vỏ não & Xương sọ 3D", "vtkMRMLSegmentationNode")
    if t1c is None or segNode1 is None or segNode2 is None:
        raise RuntimeError("Scene must contain T1+C, 'U não 3D', and 'Vỏ não & Xương sọ 3D' before running 03_surgical_planning_suite.")

    im_t1c = sitk.Cast(sitkUtils.PullVolumeFromSlicer(t1c), sitk.sitkFloat32)
    sp = im_t1c.GetSpacing()
    vox_ml = (sp[0] * sp[1] * sp[2]) / 1000.0
    m4 = _ijk_to_ras_matrix(t1c)

    # 1. Gather anatomical masks & build spatial KD-trees in RAS
    a_enh = _get_segment_mask(segNode1, "U ngấm thuốc (T1+C)", t1c)
    a_non = _get_segment_mask(segNode1, "U không ngấm thuốc (T1-/FLAIR+)", t1c)
    a_hem = _get_segment_mask(segNode1, "Xuất huyết trong u", t1c)
    a_nec = _get_segment_mask(segNode1, "Lõi hoại tử", t1c)
    a_ed = _get_segment_mask(segNode1, "Phù não quanh u (FLAIR)", t1c)
    a_vent = _get_segment_mask(segNode1, "Hệ thống não thất", t1c)
    a_art = _get_segment_mask(segNode1, "Động mạch (TOF-MRA)", t1c)
    a_vein = _get_segment_mask(segNode1, "Tĩnh mạch / Mạch ngấm (T1+C)", t1c)
    if a_vein is None:
        a_vein = _get_segment_mask(segNode1, "Mạch máu nội sọ", t1c)
    a_gyri = _get_segment_mask(segNode2, "Cuộn vỏ não (Gyri/Sulci)", t1c)
    a_skull = _get_segment_mask(segNode2, "Xương sọ (CT)", t1c)
    if a_skull is None:
        a_skull = _get_segment_mask(segNode2, "Xương sọ (MRI)", t1c)

    a_core = np.zeros_like(slicer.util.arrayFromVolume(t1c) > 0, dtype=bool)
    for m in (a_enh, a_non, a_hem, a_nec):
        if m is not None:
            a_core |= m
    if not a_core.any() and a_ed is not None:
        a_core = a_ed.copy()

    pts_core = _mask_to_ras_points(a_core, m4, max_pts=20000)
    centroid_ras = pts_core.mean(axis=0) if len(pts_core) else np.array([10.0, -25.0, 30.0])
    hemi_sign = 1.0 if centroid_ras[0] >= 0 else -1.0

    # 2. Epilepsy / Supramarginal Peritumoral Resection Shell (+8 mm Euclidean geodesic cortical shell around tumor core)
    resection_cm3 = 0.0
    resection_tract_hits = {}
    if a_core.any():
        # Crop SignedMaurerDistanceMap to +/-16mm tumor bbox for 100x faster exact Euclidean distance
        kz, ky, kx = np.where(a_core)
        pz = max(4, int(math.ceil(16.0 / sp[2])))
        py = max(4, int(math.ceil(16.0 / sp[1])))
        px = max(4, int(math.ceil(16.0 / sp[0])))
        z0, z1 = max(0, int(kz.min()) - pz), min(a_core.shape[0], int(kz.max()) + pz + 1)
        y0, y1 = max(0, int(ky.min()) - py), min(a_core.shape[1], int(ky.max()) + py + 1)
        x0, x1 = max(0, int(kx.min()) - px), min(a_core.shape[2], int(kx.max()) + px + 1)
        im_sub = sitk.GetImageFromArray(a_core[z0:z1, y0:y1, x0:x1].astype(np.uint8))
        im_sub.SetSpacing(sp)
        im_dist_sub = sitk.SignedMaurerDistanceMap(im_sub, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
        a_dist_sub = sitk.GetArrayFromImage(im_dist_sub)
        a_shell8 = np.zeros_like(a_core, dtype=bool)
        a_shell8[z0:z1, y0:y1, x0:x1] = (a_dist_sub > 0.0) & (a_dist_sub <= 8.0)
        a_shell8 &= ~a_core
        if a_gyri is not None:
            a_shell8 &= a_gyri
        if a_vent is not None:
            a_shell8 &= ~a_vent
        if a_art is not None:
            a_shell8 &= ~a_art
        if a_vein is not None:
            a_shell8 &= ~a_vein
        im_sh_sm = sitk.DiscreteGaussian(sitk.GetImageFromArray(a_shell8[z0:z1, y0:y1, x0:x1].astype(np.float32)), [0.32, 0.32, 0.42])
        a_shell8[z0:z1, y0:y1, x0:x1] = sitk.GetArrayFromImage(im_sh_sm) > 0.44
        a_shell8 &= ~a_core
        if a_vent is not None:
            a_shell8 &= ~a_vent
        resection_cm3 = round(float(a_shell8.sum()) * vox_ml, 2)
        if resection_cm3 >= 0.2:
            _import_or_replace_segment(
                segNode1,
                "Vùng cắt rộng quanh u (+8mm)",
                (0.18, 0.92, 0.52),
                a_shell8,
                im_t1c,
                op3d=0.32,
                op2d_fill=0.22,
                op2d_out=0.90,
                vis=False,
            )
            _refine_closed_surfaces_high_detail(segNode1)
            slicer.util.saveNode(segNode1, os.path.join(OUT_DIR, "seg_tumor_vessels.seg.nrrd"))

    # Build KD-trees for vessels, ventricles, and tracts
    pts_art = _mask_to_ras_points(a_art, m4, max_pts=25000)
    pts_vein = _mask_to_ras_points(a_vein, m4, max_pts=30000)
    pts_vent = _mask_to_ras_points(a_vent, m4, max_pts=20000)
    pts_skull = _mask_to_ras_points(a_skull, m4, max_pts=30000)
    pts_resect = _mask_to_ras_points(a_shell8 if a_core.any() else None, m4, max_pts=15000)
    tree_resect = cKDTree(pts_resect) if len(pts_resect) else None

    tract_trees = {}
    for fb in slicer.util.getNodesByClass("vtkMRMLFiberBundleNode"):
        nm = fb.GetName()
        if nm.startswith(("Toàn não", "_tmp")) or fb.GetPolyData() is None:
            continue
        pd = fb.GetPolyData()
        if pd.GetNumberOfPoints() == 0:
            continue
        pts_fb = vtk_to_numpy(pd.GetPoints().GetData())
        step = max(1, len(pts_fb) // 20000)
        tract_trees[nm] = cKDTree(pts_fb[::step])
        if tree_resect is not None and nm != "CC":
            d_r, _ = tree_resect.query(pts_fb[:: max(1, len(pts_fb) // 8000)], workers=-1)
            if float(d_r.min()) <= 2.0:
                resection_tract_hits[nm] = round(float(d_r.min()), 1)

    trees_dict = {
        "arteries": cKDTree(pts_art) if len(pts_art) else None,
        "veins": cKDTree(pts_vein) if len(pts_vein) else None,
        "ventricles": cKDTree(pts_vent) if len(pts_vent) else None,
        "tracts": tract_trees,
    }

    # 3. Compute 3 Distinct Stereotactic Biopsy / SEEG Electrode Trajectories
    # Target 1: Tumor core center
    # Target 2: Anterior-lateral epileptogenic/peritumoral border
    # Target 3: Posterior-medial / deep paracentral border
    if len(pts_core) >= 20:
        q_ant = np.percentile(pts_core[:, 1], 82)
        pts_ant = pts_core[pts_core[:, 1] >= q_ant]
        t_ant = pts_ant.mean(axis=0) if len(pts_ant) else (centroid_ras + np.array([hemi_sign * 4.0, 8.0, -2.0]))

        q_post = np.percentile(pts_core[:, 1], 18)
        pts_post = pts_core[pts_core[:, 1] <= q_post]
        t_post = pts_post.mean(axis=0) if len(pts_post) else (centroid_ras + np.array([hemi_sign * 2.0, -8.0, -3.0]))
    else:
        t_ant = centroid_ras + np.array([hemi_sign * 5.0, 8.0, 0.0])
        t_post = centroid_ras + np.array([hemi_sign * 3.0, -8.0, -2.0])

    traj_defs = [
        ("Điện cực A' (SMA / Tâm u)", "A'", centroid_ras, [hemi_sign * 0.45, 0.25, 0.85], (0.15, 0.96, 1.00)),
        ("Điện cực B' (Pre-SMA / Bờ trước)", "B'", t_ant, [hemi_sign * 0.55, 0.55, 0.62], (1.00, 0.78, 0.15)),
        ("Điện cực C' (Hồi đai / Bờ sau-đáy)", "C'", t_post, [hemi_sign * 0.50, -0.35, 0.78], (0.95, 0.38, 0.92)),
    ]

    # Clean previous trajectory & contact nodes
    for old_ln in list(slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode")):
        if old_ln.GetName().startswith(("Đường kim", "Điện cực")):
            slicer.mrmlScene.RemoveNode(old_ln)
    for old_fn in list(slicer.util.getNodesByClass("vtkMRMLMarkupsFiducialNode")):
        if old_fn.GetName().startswith(("Electrode", "Tiếp điểm SEEG")):
            slicer.mrmlScene.RemoveNode(old_fn)
    for old_mn in list(slicer.util.getNodesByClass("vtkMRMLModelNode")):
        if old_mn.GetName().startswith(("Kim & Điện cực", "Hành lang an toàn")):
            slicer.mrmlScene.RemoveNode(old_mn)

    shNode = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    plan_folder = shNode.GetItemByName("Kế hoạch Phẫu thuật & SEEG")
    if not plan_folder:
        plan_folder = shNode.CreateFolderItem(shNode.GetSceneItemID(), "Kế hoạch Phẫu thuật & SEEG")

    # Create MarkupsFiducial list 'Electrode (Tiếp điểm SEEG)' matching conference Photos 18 & 19
    contacts_fid = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Electrode (Tiếp điểm SEEG)")
    contacts_fid.CreateDefaultDisplayNodes()
    cf_dn = contacts_fid.GetDisplayNode()
    if cf_dn:
        cf_dn.SetGlyphTypeFromString("Sphere3D")
        cf_dn.SetUseGlyphScale(True)
        cf_dn.SetGlyphScale(1.6)
        cf_dn.SetTextScale(2.2)
        cf_dn.SetColor(0.96, 0.98, 1.0)
        cf_dn.SetSelectedColor(0.25, 0.96, 1.0)
        cf_dn.SetSliceProjection(True)
        cf_dn.SetSliceProjectionUseFiducialColor(True)
        cf_dn.SetSliceProjectionOpacity(0.85)
        cf_dn.SetVisibility(True)
        cf_dn.SetVisibility2D(True)
        cf_dn.SetVisibility3D(True)
    shNode.SetItemParent(shNode.GetItemByDataNode(contacts_fid), plan_folder)

    m4_ras2ijk = np.linalg.inv(m4)
    shape_kji = a_core.shape

    def _classify_contact_zone(pt_ras, ci_idx, max_c):
        ijk = m4_ras2ijk @ np.array([pt_ras[0], pt_ras[1], pt_ras[2], 1.0])
        ii, jj, kk = int(round(ijk[0])), int(round(ijk[1])), int(round(ijk[2]))
        if 0 <= kk < shape_kji[0] and 0 <= jj < shape_kji[1] and 0 <= ii < shape_kji[2]:
            if a_core[kk, jj, ii]:
                return "dTP: Lõi tổn thương (Lesional)"
            if a_core.any() and a_shell8[kk, jj, ii]:
                return "iTP: Vùng EZ cắt rộng (+8mm)"
            if a_ed is not None and a_ed[kk, jj, ii]:
                return "iTP: Vùng phù / kích thích quanh u"
            if a_gyri is not None and a_gyri[kk, jj, ii]:
                return "sTP: Vỏ não bề mặt" if ci_idx >= max_c - 2 else "iTP: Vỏ não trung gian"
        return "sTP: Điểm vào vỏ-sọ" if ci_idx >= max_c - 2 else "Chất trắng dưới vỏ"

    traj_reports = []
    seeg_contacts_report = []
    probes_append = vtk.vtkAppendPolyData()
    primary_E, primary_T = None, None
    contact_pitch_mm = 3.5

    for idx, (t_name, short_code, target_pt, pref_v, rgb) in enumerate(traj_defs):
        entry_pt, metrics = _find_optimal_entry_for_target(target_pt, pts_skull, trees_dict, hemi_sign, prefer_vec=pref_v)
        if idx == 0:
            primary_E, primary_T = entry_pt, target_pt

        ln = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", t_name)
        ln.CreateDefaultDisplayNodes()
        ln.AddControlPoint(vtk.vtkVector3d(float(entry_pt[0]), float(entry_pt[1]), float(entry_pt[2])), f"{short_code}_sTP")
        ln.AddControlPoint(vtk.vtkVector3d(float(target_pt[0]), float(target_pt[1]), float(target_pt[2])), f"{short_code}_dTP")
        dn = ln.GetDisplayNode()
        if dn:
            dn.SetColor(*rgb)
            dn.SetSelectedColor(*rgb)
            dn.SetLineThickness(0.35)
            dn.SetGlyphScale(2.1)
            dn.SetTextScale(2.5)
            dn.SetVisibility(True)
            dn.SetVisibility2D(True)
            dn.SetVisibility3D(True)
        shNode.SetItemParent(shNode.GetItemByDataNode(ln), plan_folder)
        slicer.util.saveNode(ln, os.path.join(OUT_DIR, f"traj_{idx+1}.mrk.json"))

        # Populate Dixi D08 individual contacts (A'_1 .. A'_N from deep dTP to superficial sTP)
        vec_te = np.array(entry_pt, dtype=np.float64) - np.array(target_pt, dtype=np.float64)
        L_te = float(np.linalg.norm(vec_te))
        u_te = vec_te / max(1e-3, L_te)
        n_c = min(10, max(4, int(math.floor((L_te - 3.0) / contact_pitch_mm))))
        for ci in range(n_c):
            c_pos = np.array(target_pt, dtype=np.float64) + u_te * (ci * contact_pitch_mm + 1.0)
            c_lbl = f"{short_code}_{ci+1}"
            c_zone = _classify_contact_zone(c_pos, ci, n_c)
            cp_idx = contacts_fid.AddControlPoint(
                vtk.vtkVector3d(float(c_pos[0]), float(c_pos[1]), float(c_pos[2])),
                c_lbl,
            )
            contacts_fid.SetNthControlPointDescription(cp_idx, f"{t_name} | {c_zone}")
            seeg_contacts_report.append({
                "contact": c_lbl,
                "electrode": short_code,
                "zone": c_zone,
                "ras": [round(float(c_pos[0]), 2), round(float(c_pos[1]), 2), round(float(c_pos[2]), 2)],
            })

        probe_pd = _build_seeg_probe_polydata(entry_pt, target_pt, contact_pitch_mm=contact_pitch_mm, n_contacts=n_c)
        probes_append.AddInputData(probe_pd)

        metrics["id"] = short_code
        metrics["name"] = t_name
        metrics["n_contacts_dixi_35mm"] = n_c
        metrics["color_rgb"] = list(rgb)
        traj_reports.append(metrics)

    slicer.util.saveNode(contacts_fid, os.path.join(OUT_DIR, "seeg_contacts.mrk.json"))

    probes_append.Update()
    probe_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Kim & Điện cực SEEG 3D")
    probe_model.SetAndObservePolyData(probes_append.GetOutput())
    probe_model.CreateDefaultDisplayNodes()
    pdn = probe_model.GetDisplayNode()
    if pdn:
        pdn.SetColor(0.20, 0.92, 0.98)
        pdn.SetAmbient(0.25)
        pdn.SetDiffuse(0.75)
        pdn.SetSpecular(0.45)
        pdn.SetVisibility(True)
        pdn.SetVisibility2D(True)
        pdn.SetSliceIntersectionThickness(2)
        pdn.SetOpacity(0.96)
    shNode.SetItemParent(shNode.GetItemByDataNode(probe_model), plan_folder)
    slicer.util.saveNode(probe_model, os.path.join(OUT_DIR, "seeg_biopsy_probes.vtk"))

    # 5mm Safety Corridor around primary trajectory
    corridor_pd = _build_safety_corridor_polydata(primary_E, primary_T, radius_mm=5.0)
    corridor_model = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Hành lang an toàn 5mm")
    corridor_model.SetAndObservePolyData(corridor_pd)
    corridor_model.CreateDefaultDisplayNodes()
    cdn = corridor_model.GetDisplayNode()
    if cdn:
        cdn.SetColor(0.20, 0.95, 0.45)
        cdn.SetOpacity(0.24)
        cdn.SetVisibility(True)
        cdn.SetVisibility2D(True)
        cdn.SetSliceIntersectionThickness(1)
        cdn.SetSliceIntersectionOpacity(0.55)
    shNode.SetItemParent(shNode.GetItemByDataNode(corridor_model), plan_folder)
    slicer.util.saveNode(corridor_model, os.path.join(OUT_DIR, "safety_corridor_5mm.vtk"))

    # 4. Translucent 3D Scalp Envelope ('Da đầu 3D (Scalp)') + Virtual Craniotomy Window & Bone Flap
    ensure_scalp_segment(segNode2, t1c, im_t1c=im_t1c)
    cran_info = apply_virtual_craniotomy(
        segNode2, t1c, primary_E, primary_T, radius_mm=craniotomy_radius_mm, show_flap=True
    )

    report = {
        "engine": "3D Slicer Neurosurgical Workstation (Craniotomy + Dixi D08 SEEG Contacts + Probe's Eye + Epilepsy Resection)",
        "elapsed_s": round(time.time() - t0, 2),
        "tumor_centroid_ras": [round(float(x), 2) for x in centroid_ras],
        "craniotomy": cran_info,
        "epilepsy_resection_shell_8mm_cm3": resection_cm3,
        "epilepsy_resection_eloquent_tracts_within_2mm": resection_tract_hits,
        "trajectories": traj_reports,
        "seeg_contacts_count": len(seeg_contacts_report),
        "seeg_contacts": seeg_contacts_report,
    }
    rep_path = os.path.join(OUT_DIR, "surgical_plan_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(
        f"SURGICAL_PLAN_DONE in {report['elapsed_s']}s | craniotomy_r={craniotomy_radius_mm}mm "
        f"| trajectories={len(traj_reports)} -> {rep_path}",
        flush=True,
    )
    return report


if __name__ == "__main__" or os.environ.get("SLICER_RUN_MAIN", "1") == "1":
    build_surgical_plan()
