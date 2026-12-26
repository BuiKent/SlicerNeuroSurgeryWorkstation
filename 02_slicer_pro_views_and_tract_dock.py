"""
Unified 3D Slicer Surgical Scene & Tractography Control Panel.

Combines multi-sequence 3D tumor/gyri/skull visualization (2-node ClipModels
architecture + 6 Native SceneViews) with full interactive Tractography controls:
  - Per-bundle toggles (HCP842 white-matter tracts + whole-brain UKF toggle)
  - 2D slice intersections (SetVisibility2D on Axial/Coronal/Sagittal views)
  - Color mode switching: Solid bundle / DEC orientation / FA1 / FreeWater
  - Live interactive 3D ROI filtering (vtkMRMLMarkupsROINode SetSelectWithMarkups)
  - Interactive tube radius slider & quantitative distance/FA metrics table

Rule #5 UI compliant: concise text-only controls, zero icon+label redundancy,
zero patient-identifying strings.
"""

import importlib.util
import json
import os
import sys
import time
import traceback

import numpy as np
import qt
import SimpleITK as sitk
import sitkUtils
import slicer
import vtk
from vtk.util.numpy_support import vtk_to_numpy


OUT_DIR = os.environ.get("SLICER_OUTPUT_DIR") or os.path.join(
    os.path.expanduser("~"), "SlicerBrainTumor3D_out"
)
SCRIPT_DIR = (
    os.environ.get("SLICER_TRACTO_DIR")
    or (os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else None)
    or OUT_DIR
)
REBUILD_SEG1 = os.environ.get("SLICER_REBUILD_SEG1", "0") == "1"
REBUILD_SEG2 = os.environ.get("SLICER_REBUILD_SEG2", "0") == "1"
REBUILD_SURGICAL_PLAN = os.environ.get("SLICER_REBUILD_PLAN", "0") == "1"
# Opening the viewer shows what the case already has and builds nothing (doctor, 2026-12-13:
# building tumour, vessels, tracts and plan in one go took too long). Each part has its own
# button in "Dựng từng phần". SLICER_VIEWER_AUTOBUILD=1 restores the old build-everything start.
AUTOBUILD = os.environ.get("SLICER_VIEWER_AUTOBUILD", "0") == "1"
VIEWER_SCRIPT = "02_slicer_pro_views_and_tract_dock.py"
# TramUNao step 3 (AI) segment name -> the name this viewer and script 00 use.
AI_TO_VIEWER_SEGMENTS = (
    ("U ngấm thuốc", "U ngấm thuốc (T1+C)"),
    ("Hoại tử", "Lõi hoại tử"),
    ("Xuất huyết", "Xuất huyết trong u"),
    ("Phù quanh u", "Phù não quanh u (FLAIR)"),
)
FROM_AI_ATTRIBUTE = "TramUNao.ViewerFromAI"

# The 3D panel and TramUNao's 9-step menu (TramUNaoFloatingWizard.WIDTH) share one width,
# so switching between them keeps the overlay the same size; both widen for large fonts.
PANEL_WIDTH = 340
PANEL_MAX_WIDTH = 520
# Pictures and turntable videos of the 3D view ("Ảnh & Video 3D").
MEDIA_DIR = os.environ.get("SLICER_MEDIA_DIR") or os.path.join(OUT_DIR, "3D_media")
VIDEO_SECONDS = (6, 10, 15, 20)
LOCAL_FFMPEG = os.path.join(SCRIPT_DIR, "bin", "ffmpeg.exe" if os.name == "nt" else "ffmpeg")


def _load_scene_media():
    """TramUNaoLib.scene_media (glass look, picture, video); None if the module folder is missing."""
    candidates = (
        os.path.join(SCRIPT_DIR, "TramUNao"),
        os.path.dirname(SCRIPT_DIR),
        SCRIPT_DIR,
    )
    for lib_parent in candidates:
        if os.path.isdir(os.path.join(lib_parent, "TramUNaoLib")):
            if lib_parent not in sys.path:
                sys.path.insert(0, lib_parent)
            break
    try:
        from TramUNaoLib import scene_media
        return scene_media
    except ImportError:
        return None


def _load_surgery_3d():
    """TramUNaoLib.surgery_3d (carving pen, layer opening, operating position); None if missing."""
    if _load_scene_media() is None:
        return None
    from TramUNaoLib import surgery_3d
    return surgery_3d


_UI_TEXT = []


def _load_ui_text():
    """TramUNaoLib.ui_text (Vietnamese / English panel text); None if the module folder is missing."""
    if not _UI_TEXT:
        lib = None
        if _load_scene_media() is not None:
            from TramUNaoLib import ui_text as lib
        _UI_TEXT.append(lib)
    return _UI_TEXT[0]


def _t(text, context=None):
    """The text in the panel language (Vietnamese as written when TramUNaoLib is missing)."""
    lib = _load_ui_text()
    return lib.tr(text, context=context) if lib is not None else text


def _t_fmt(template, *args, context=None, **kwargs):
    """Translate template first, then format with dynamic values."""
    lib = _load_ui_text()
    if lib is not None:
        return lib.tr_fmt(template, *args, context=context, **kwargs)
    return template.format(*args, **kwargs)


def _t_val(value):
    """Mark a dynamic argument as translatable for _set_text / _t_fmt."""
    lib = _load_ui_text()
    return lib.T(value) if lib is not None else value


def _set_text(widget, text, *args, context=None, **kwargs):
    """setText in the panel language, remembering the Vietnamese for a later switch."""
    lib = _load_ui_text()
    if lib is None:
        shown = text.format(*args, **kwargs) if (args or kwargs) else text
        widget.setText(shown)
        return shown
    return lib.set_text(widget, text, *args, context=context, **kwargs)


def _ffmpeg_path(scene_media):
    """Slicer's Screen Capture setting, then SLICER_FFMPEG/FFMPEG_PATH, local bin/, then PATH."""
    candidates = []
    try:
        settings = slicer.app.settings()
        if settings.contains("General/ffmpegPath"):
            candidates.append(slicer.app.toSlicerHomeAbsolutePath(settings.value("General/ffmpegPath")))
    except Exception:
        pass
    for env_key in ("SLICER_FFMPEG", "FFMPEG_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(val)
    candidates.append(LOCAL_FFMPEG)
    return scene_media.find_ffmpeg(candidates)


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


def _find_volume_by_keywords(include_kw, exclude_kw=()):
    vols = list(slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"))
    dwi_hijacked = [v for v in slicer.util.getNodesByClass("vtkMRMLVolumeNode") if "- as dwi volume" in (v.GetName() or "").lower()]
    clean_t1 = [
        v for v in vols
        if not v.IsA("vtkMRMLDiffusionWeightedVolumeNode")
        and not v.IsA("vtkMRMLLabelMapVolumeNode")
        and any(k in (v.GetName() or "").lower() for k in ("t1", "bravo", "flair"))
    ]
    if not clean_t1 and dwi_hijacked:
        mod00 = _run_module_entry("00_segment_tumor_vessels_skull.py", "slicer_seg_autofix", "_auto_fix_dwi_hijacked_scene")
        vols = list(slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"))
    cands = []
    bad_global = ("localizer", "processed", "col:", "pjn:", "orig", "key image", "screen save")
    for v in vols:
        if v.IsA("vtkMRMLDiffusionWeightedVolumeNode") or v.IsA("vtkMRMLLabelMapVolumeNode"):
            continue
        if v.GetName().startswith(("_", "DTI_", "patient_")) or v.GetImageData() is None:
            continue
        nl = v.GetName().lower()
        if any(b in nl for b in bad_global):
            continue
        if all(k in nl for k in include_kw) and not any(k in nl for k in exclude_kw):
            cands.append(v)
    if cands:
        cands.sort(
            key=lambda v: int(np.prod(v.GetImageData().GetDimensions())) if v.GetImageData() else 0,
            reverse=True,
        )
        return cands[0]
    return None


def _pull_hardened_sitk(vol_node):
    parent = vol_node.GetParentTransformNode()
    if parent is None:
        return sitk.Cast(sitkUtils.PullVolumeFromSlicer(vol_node), sitk.sitkFloat32)
    tmp = slicer.modules.volumes.logic().CloneVolume(
        slicer.mrmlScene, vol_node, vol_node.GetName() + "__view_tmp"
    )
    try:
        if tmp.GetParentTransformNode() is None:
            tmp.SetAndObserveTransformNodeID(parent.GetID())
        tmp.HardenTransform()
        return sitk.Cast(sitkUtils.PullVolumeFromSlicer(tmp), sitk.sitkFloat32)
    finally:
        slicer.mrmlScene.RemoveNode(tmp)


def _import_segment_mask(seg_node, name, color_rgb, mask_arr, im_ref):
    lbl = sitk.GetImageFromArray(mask_arr.astype(np.uint8))
    lbl.CopyInformation(im_ref)
    tmp_vol = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
    sitkUtils.PushVolumeToSlicer(lbl, tmp_vol)
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(tmp_vol, seg_node)
    slicer.mrmlScene.RemoveNode(tmp_vol)
    s_obj = seg_node.GetSegmentation()
    sid = s_obj.GetSegmentIdBySegmentName(name)
    if sid:
        s_obj.GetSegment(sid).SetColor(*color_rgb)
    return sid


def _run_module_entry(script_name, module_name, entry_fn):
    script_path = os.path.join(SCRIPT_DIR, script_name)
    if not os.path.exists(script_path):
        return None
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    mod = importlib.util.module_from_spec(spec)
    old_flag = os.environ.get("SLICER_RUN_MAIN")
    os.environ["SLICER_RUN_MAIN"] = "0"
    try:
        spec.loader.exec_module(mod)
        return getattr(mod, entry_fn)()
    finally:
        if old_flag is None:
            os.environ.pop("SLICER_RUN_MAIN", None)
        else:
            os.environ["SLICER_RUN_MAIN"] = old_flag


def _refine_closed_surfaces_high_detail(seg_node, force_rebuild=False):
    """Ensure 2D slices and 3D views use Loop-subdivided, Windowed-Sinc smoothed Closed Surface meshes."""
    if seg_node is None:
        return
    seg = seg_node.GetSegmentation()
    closed_rep = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
    seg.SetConversionParameter("Smoothing factor", "0.52")
    seg.SetConversionParameter("Decimation factor", "0.0")
    seg.SetConversionParameter("Compute surface normals", "1")

    needs_any = force_rebuild or not seg.ContainsRepresentation(closed_rep)
    if not needs_any:
        for idx_s in range(seg.GetNumberOfSegments()):
            seg_obj = seg.GetSegment(seg.GetNthSegmentID(idx_s))
            pd_c = seg_obj.GetRepresentation(closed_rep)
            tag_v = vtk.mutable("")
            if pd_c is None or not (seg_obj.GetTag("HighDetailRefined", tag_v) and str(tag_v) == str(pd_c.GetNumberOfPoints())):
                needs_any = True
                break
    if needs_any:
        if seg.ContainsRepresentation(closed_rep):
            seg.RemoveRepresentation(closed_rep)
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
        if not force_rebuild and seg_obj.GetTag("HighDetailRefined", tag_val) and str(tag_val) == str(pd.GetNumberOfPoints()):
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


def ensure_segmentation_ready(report_path):
    """Ensure 'U não 3D' and 'Vỏ não & Xương sọ 3D' exist with v2 high-detail boundaries; run 00_ pipeline if absent or v1."""
    seg1_n = _find_node_exact("U não 3D", "vtkMRMLSegmentationNode")
    seg2_n = _find_node_exact("Vỏ não & Xương sọ 3D", "vtkMRMLSegmentationNode")
    has_seg1 = seg1_n is not None and seg1_n.GetSegmentation().GetNumberOfSegments() > 0
    if has_seg1 and seg2_n is not None and not REBUILD_SEG1:
        s1_obj = seg1_n.GetSegmentation()
        scene_names = {s1_obj.GetNthSegment(i).GetName() for i in range(s1_obj.GetNumberOfSegments())}
        for cand in (report_path, os.path.join(SCRIPT_DIR, "segmentation_report.json")):
            if os.path.exists(cand):
                with open(cand, "r", encoding="utf-8") as f:
                    data = json.load(f)
                rep_vols = data.get("volumes_cm3", {})
                if (
                    data.get("surface_detail_version") == "v3_solid_adaptive_surfaces"
                    and scene_names
                    and scene_names.issubset(set(rep_vols.keys()) | {"Vùng cắt rộng quanh u (+8mm)"})
                ):
                    return data
    if AUTOBUILD:
        return _run_module_entry("00_segment_tumor_vessels_skull.py", "slicer_seg_pipeline", "run_segmentation")
    tumour_node_without_script00()
    return None


def tumour_node_without_script00():
    """'U não 3D' when script 00 has not built it: the AI tumour of TramUNao step 3, else empty.

    A node this function made from the AI result is rebuilt on every viewer start, so a
    rerun of the AI shows up; one script 00 built is left alone.
    """
    node = _find_node_exact("U não 3D", "vtkMRMLSegmentationNode")
    if node is not None and node.GetAttribute(FROM_AI_ATTRIBUTE) != "1":
        return node
    if node is not None:
        slicer.mrmlScene.RemoveNode(node)
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "U não 3D")
    node.CreateDefaultDisplayNodes()
    ai_node = _find_node_exact("U não", "vtkMRMLSegmentationNode")
    if ai_node is None:
        return node
    source = ai_node.GetSegmentation()
    target = node.GetSegmentation()
    copied = 0
    for ai_name, viewer_name in AI_TO_VIEWER_SEGMENTS:
        sid = source.GetSegmentIdBySegmentName(ai_name)
        if not sid or not target.CopySegmentFromSegmentation(source, sid):
            continue
        target.GetSegment(sid).SetName(viewer_name)
        copied += 1
    if copied:
        node.SetAttribute(FROM_AI_ATTRIBUTE, "1")
        if ai_node.GetParentTransformNode() is not None:
            node.SetAndObserveTransformNodeID(ai_node.GetParentTransformNode().GetID())
        ai_display = ai_node.GetDisplayNode()
        if ai_display is not None:
            ai_display.SetVisibility3D(False)  # the viewer draws the copy
    return node


def rebuild_viewer():
    """Run this script again (fresh from disk) so the panel picks up newly built parts."""
    path = os.path.join(SCRIPT_DIR, VIEWER_SCRIPT)
    with open(path, encoding="utf-8") as fh:
        code = compile(fh.read(), path, "exec")
    exec(code, {"__name__": "__main__", "__file__": path})


def ensure_tractography_ready(report_path):
    """Ensure HCP842 FiberBundle nodes exist in scene; run pipeline if absent."""
    existing_fb = list(slicer.util.getNodesByClass("vtkMRMLFiberBundleNode"))
    bundle_nodes = [
        n for n in existing_fb
        if n.GetName() not in ("Toàn não (UKF 2-Tensor + FreeWater)", "Toàn não (DTI RK4 Baseline)")
    ]
    scene_bids = {n.GetName() for n in bundle_nodes}
    for cand in (report_path, os.path.join(SCRIPT_DIR, "tractography_report.json")):
        if bundle_nodes and os.path.exists(cand):
            with open(cand, "r", encoding="utf-8") as f:
                data = json.load(f)
            rep_bids = {r.get("id") for r in data.get("bundles", [])}
            if rep_bids & scene_bids:
                return data
    if len(bundle_nodes) >= 5:
        fallback = []
        for fb in bundle_nodes:
            dn = fb.GetTubeDisplayNode() or fb.GetLineDisplayNode()
            col = list(dn.GetColor()) if dn else [0.8, 0.8, 0.8]
            n_cells = int(fb.GetPolyData().GetNumberOfCells()) if fb.GetPolyData() else 0
            fallback.append({
                "id": fb.GetName(),
                "label_vi": fb.GetName(),
                "fibers": n_cells,
                "fa1_mean": None,
                "freewater_mean": None,
                "min_dist_tumor_mm": None,
                "min_dist_enh_mm": None,
                "fibers_within_5mm_tumor": 0,
                "fibers_within_5mm_enh": 0,
                "color_rgb": [round(float(c), 3) for c in col],
            })
        return {"bundles": fallback}

    if not AUTOBUILD:
        return None  # built on demand: "Bó sợi DTI" in "Dựng từng phần"
    try:
        return _run_module_entry("01_tractography_pipeline.py", "slicer_tractography_pipeline", "run_pipeline")
    except RuntimeError as exc:
        if "No vtkMRMLDiffusionWeightedVolumeNode" in str(exc) or "DTI" in str(exc):
            print("TRACT_SKIPPED_NO_DTI:", exc, flush=True)
            return None
        raise


def _load_surgical_suite_module():
    script_path = os.path.join(SCRIPT_DIR, "03_surgical_planning_suite.py")
    if not os.path.exists(script_path):
        return None
    spec = importlib.util.spec_from_file_location("slicer_surgical_planning_suite", script_path)
    mod = importlib.util.module_from_spec(spec)
    old_flag = os.environ.get("SLICER_RUN_MAIN")
    os.environ["SLICER_RUN_MAIN"] = "0"
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        if old_flag is None:
            os.environ.pop("SLICER_RUN_MAIN", None)
        else:
            os.environ["SLICER_RUN_MAIN"] = old_flag


def ensure_surgical_plan_ready(report_path, suite_mod=None):
    """Ensure craniotomy, SEEG/biopsy trajectories, Dixi contacts, scalp 3D, and epilepsy resection shell exist."""
    probe_node = _find_node_exact("Kim & Điện cực SEEG 3D", "vtkMRMLModelNode")
    contacts_node = _find_node_exact("Electrode (Tiếp điểm SEEG)", "vtkMRMLMarkupsFiducialNode")
    seg1_n = _find_node_exact("U não 3D", "vtkMRMLSegmentationNode")
    seg2_n = _find_node_exact("Vỏ não & Xương sọ 3D", "vtkMRMLSegmentationNode")
    has_scalp = bool(seg2_n and seg2_n.GetSegmentation().GetSegmentIdBySegmentName("Da đầu 3D (Scalp)"))
    has_flap = bool(seg2_n and seg2_n.GetSegmentation().GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)"))
    has_resect = bool(seg1_n and seg1_n.GetSegmentation().GetSegmentIdBySegmentName("Vùng cắt rộng quanh u (+8mm)"))
    has_tmp_sp = False
    for sn in (seg1_n, seg2_n):
        if sn:
            so = sn.GetSegmentation()
            for idx_s in range(so.GetNumberOfSegments()):
                if (so.GetNthSegment(idx_s).GetName() or "").startswith("_tmp_sp_"):
                    has_tmp_sp = True
    line_nodes = [
        n for n in slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode")
        if n.GetName().startswith(("Đường kim", "Điện cực"))
    ]
    if (
        probe_node is not None
        and contacts_node is not None
        and has_scalp
        and has_flap
        and has_resect
        and not has_tmp_sp
        and len(line_nodes) >= 1
        and not REBUILD_SURGICAL_PLAN
    ):
        for cand in (report_path, os.path.join(SCRIPT_DIR, "surgical_plan_report.json")):
            if os.path.exists(cand):
                with open(cand, "r", encoding="utf-8") as f:
                    return json.load(f)
    if not AUTOBUILD:
        return None  # built on demand: "Kế hoạch mổ, SEEG" in "Dựng từng phần"
    if suite_mod is None:
        suite_mod = _load_surgical_suite_module()
    if suite_mod is None:
        return None
    return suite_mod.build_surgical_plan()


def ensure_cortex_skull_seg2(t1c, t1, flair, swan, seg_node1):
    """Build or verify Node 2 ('Vỏ não & Xương sọ 3D') with Gyri/Sulci & MRI/CT Skull."""
    SEG2_NAME = "Vỏ não & Xương sọ 3D"
    existing = _find_node_exact(SEG2_NAME, "vtkMRMLSegmentationNode")
    if not AUTOBUILD and not REBUILD_SEG2:
        # Cortex and skull come from script 00 ("Mạch máu, vỏ não, sọ" in "Dựng từng phần");
        # until then the viewer works with an empty node.
        if existing is None:
            existing = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", SEG2_NAME)
        existing.CreateDefaultDisplayNodes()
        seg2 = existing.GetSegmentation()
        g_id = seg2.GetSegmentIdBySegmentName("Cuộn vỏ não (Gyri/Sulci)")
        s_id = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)")
        if seg2.GetNumberOfSegments():
            _refine_closed_surfaces_high_detail(existing)
        return existing, g_id, s_id
    if existing is not None and not REBUILD_SEG2:
        seg2 = existing.GetSegmentation()
        g_id = seg2.GetSegmentIdBySegmentName("Cuộn vỏ não (Gyri/Sulci)")
        s_id = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)")
        if g_id and s_id:
            if (slicer.util.arrayFromSegmentBinaryLabelmap(existing, s_id, t1c) > 0).any():
                existing.CreateDefaultDisplayNodes()
                _refine_closed_surfaces_high_detail(existing)
                return existing, g_id, s_id

    if existing is not None:
        slicer.mrmlScene.RemoveNode(existing)

    # Pull raw T1C grid so shapes match arrayFromSegmentBinaryLabelmap(..., t1c); apply parent transform onto segNode2
    im_t1c = sitk.Cast(sitkUtils.PullVolumeFromSlicer(t1c), sitk.sitkFloat32)
    if t1 is not None and t1 != t1c:
        im_t1 = sitk.Resample(_pull_hardened_sitk(t1), im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    else:
        im_t1 = im_t1c

    a_t1c = sitk.GetArrayFromImage(im_t1c)
    a_t1 = sitk.GetArrayFromImage(im_t1)

    if flair is not None:
        im_fl = sitk.Resample(_pull_hardened_sitk(flair), im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        a_fl = sitk.GetArrayFromImage(im_fl)
    else:
        a_fl = np.zeros_like(a_t1c)

    if swan is not None:
        im_sw = sitk.Resample(_pull_hardened_sitk(swan), im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        a_sw = sitk.GetArrayFromImage(im_sw)
    else:
        a_sw = np.zeros_like(a_t1c)

    # Intracranial brain envelope (scanner-adaptive percentiles -> 2x morphological smooth -> 1x linear threshold)
    nz_t1c = a_t1c[a_t1c > 0]
    p98_t1c = float(np.percentile(nz_t1c, 98)) if nz_t1c.size else 100.0
    nz_t1 = a_t1[a_t1 > 0]
    p98_t1 = float(np.percentile(nz_t1, 98)) if nz_t1.size else p98_t1c
    nz_fl = a_fl[a_fl > 0]
    p98_fl = float(np.percentile(nz_fl, 98)) if nz_fl.size else 100.0
    nz_sw = a_sw[a_sw > 0]
    p98_sw = float(np.percentile(nz_sw, 98)) if nz_sw.size else 100.0

    n_sl = a_t1c.shape[0]
    cut_bot = max(4, int(round(0.08 * n_sl)))
    ic_seed = ((a_fl > 0.25 * p98_fl) if flair is not None else (a_t1 > 0.22 * p98_t1)) & (a_t1c > 0.08 * p98_t1c)
    ic_seed[:cut_bot, :, :] = False
    im_ic0 = sitk.GetImageFromArray(ic_seed.astype(np.uint8))
    im_ic0.CopyInformation(im_t1c)
    new_size = [max(1, s // 2) for s in im_ic0.GetSize()]
    new_sp = [sp * 2.0 for sp in im_ic0.GetSpacing()]

    im_t1c_ds = sitk.Resample(im_t1c, new_size, sitk.Transform(), sitk.sitkLinear, im_t1c.GetOrigin(), new_sp, im_t1c.GetDirection(), 0.0, sitk.sitkFloat32)
    im_ic_ds = sitk.Resample(im_ic0, new_size, sitk.Transform(), sitk.sitkNearestNeighbor, im_ic0.GetOrigin(), new_sp, im_ic0.GetDirection(), 0, sitk.sitkUInt8)
    im_ic_ds = sitk.BinaryFillhole(im_ic_ds)
    im_ic_ds = sitk.BinaryErode(im_ic_ds, [2, 2, 1])
    im_ic_ds = sitk.RelabelComponent(sitk.ConnectedComponent(im_ic_ds), sortByObjectSize=True) == 1
    im_ic_ds = sitk.BinaryDilate(im_ic_ds, [2, 2, 1])
    im_ic_ds = sitk.BinaryFillhole(im_ic_ds)
    im_ic_ds = im_ic_ds | (sitk.BinaryDilate(im_ic_ds, [1, 1, 1]) & (im_t1c_ds > 0.16 * p98_t1c))
    im_ic_ds = sitk.BinaryFillhole(sitk.BinaryMedian(im_ic_ds, [1, 1, 1]))

    im_ic_prob = sitk.SmoothingRecursiveGaussian(sitk.Cast(im_ic_ds, sitk.sitkFloat32), 1.6)
    im_brain_prob = sitk.Resample(im_ic_prob, im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    a_brain_env = sitk.GetArrayFromImage(im_brain_prob) > 0.50
    a_brain_env[:cut_bot, :, :] = False

    # Tumor union from seg_node1 so gyri preserves tumor boundary
    a_tum_union = np.zeros_like(a_brain_env, dtype=bool)
    if seg_node1 is not None:
        s1 = seg_node1.GetSegmentation()
        for nm in ("U ngấm thuốc (T1+C)", "Xuất huyết trong u", "Lõi hoại tử", "Phù não quanh u (FLAIR)"):
            sid = s1.GetSegmentIdBySegmentName(nm)
            if sid:
                a_tum_union |= slicer.util.arrayFromSegmentBinaryLabelmap(seg_node1, sid, t1c) > 0

    im_core_ds = sitk.BinaryFillhole(sitk.BinaryErode(im_ic_ds, [5, 5, 3]))
    im_core_up = sitk.Resample(sitk.Cast(im_core_ds, sitk.sitkFloat32), im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    a_white_core = sitk.GetArrayFromImage(im_core_up) > 0.5

    brain_vals = a_t1[a_brain_env]
    med_b = float(np.median(brain_vals)) if brain_vals.size else 0.5 * p98_t1
    sig_b = max(1.0, float(1.4826 * np.median(np.abs(brain_vals - med_b)))) if brain_vals.size else 0.1 * p98_t1
    t1_thr = max(0.20 * med_b, med_b - 1.85 * sig_b)
    sulcal_csf = (a_t1 < t1_thr) & (~a_white_core) & (~a_tum_union)
    a_paren_raw = a_brain_env & (~sulcal_csf) & ((a_t1 >= t1_thr) | a_white_core | a_tum_union)
    im_gy0 = sitk.GetImageFromArray(a_paren_raw.astype(np.uint8))
    im_gy0.CopyInformation(im_t1c)
    im_gy_cc = sitk.RelabelComponent(sitk.ConnectedComponent(im_gy0), sortByObjectSize=True) == 1
    im_gy_cc = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(im_gy_cc, [1, 1, 1]))
    # Same smoothing as script 00 (sigma about 1.1 mm); 0.35-0.45 left 2-4 mm lumps (2026-12-05).
    im_gy_sm = sitk.DiscreteGaussian(sitk.Cast(im_gy_cc, sitk.sitkFloat32), [1.2, 1.2, 1.2])
    a_gyri = sitk.GetArrayFromImage(im_gy_sm) > 0.44
    a_gyri[:cut_bot, :, :] = False

    # MRI Skull Band (scanner-adaptive + closed continuous vault)
    head_seed = (a_t1 > 0.12 * p98_t1) | (a_t1c > 0.12 * p98_t1c) | a_brain_env
    im_hd0 = sitk.GetImageFromArray(head_seed.astype(np.uint8))
    im_hd0.CopyInformation(im_t1c)
    im_hd_ds = sitk.Resample(im_hd0, new_size, sitk.Transform(), sitk.sitkNearestNeighbor, im_hd0.GetOrigin(), new_sp, im_hd0.GetDirection(), 0, sitk.sitkUInt8)
    im_hd_ds = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(im_hd_ds, [3, 3, 2]))
    im_hd_ds = sitk.RelabelComponent(sitk.ConnectedComponent(im_hd_ds), sortByObjectSize=True) == 1
    im_hd_prob = sitk.SmoothingRecursiveGaussian(sitk.Cast(im_hd_ds, sitk.sitkFloat32), 1.0)
    a_hd_in = sitk.GetArrayFromImage(sitk.Resample(im_hd_prob, im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)) > 0.55

    im_band_ds = sitk.BinaryDilate(im_ic_ds, [8, 8, 4])
    im_band_prob = sitk.SmoothingRecursiveGaussian(sitk.Cast(im_band_ds, sitk.sitkFloat32), 1.4)
    a_skull_band = (sitk.GetArrayFromImage(sitk.Resample(im_band_prob, im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)) > 0.45) & a_hd_in & (~a_brain_env)

    sw_slice_max = np.array([a_sw[k].max() for k in range(a_sw.shape[0])]) if swan is not None else np.zeros(a_t1.shape[0])
    in_sw = np.broadcast_to((sw_slice_max > 0.15 * p98_sw)[:, None, None], a_t1.shape)
    k_idx = np.arange(a_t1.shape[0])[:, None, None]
    upper_cut = int(round(0.32 * n_sl))
    base_cut = int(round(0.18 * n_sl))
    upper_vault = k_idx >= upper_cut
    base_zone = (k_idx >= base_cut) & (k_idx < upper_cut)

    im_base_band_ds = sitk.BinaryDilate(im_ic_ds, [5, 5, 3])
    im_base_prob = sitk.SmoothingRecursiveGaussian(sitk.Cast(im_base_band_ds, sitk.sitkFloat32), 1.2)
    a_base_band = sitk.GetArrayFromImage(sitk.Resample(im_base_prob, im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)) > 0.45
    not_empty_air = (a_t1 > 0.04 * med_b) | (a_t1c > 0.04 * p98_t1c) | (a_sw > 0.05 * p98_sw)
    fl_dark_fb = (a_fl < 0.45 * p98_fl) if flair is not None else True

    skull_raw = (
        upper_vault
        & a_skull_band
        & ((in_sw & (a_sw < 0.25 * p98_sw) & (a_t1c < 0.95 * p98_t1c)) | ((~in_sw) & (a_t1 < 0.60 * med_b) & fl_dark_fb))
    ) | (base_zone & a_skull_band & a_base_band & not_empty_air & ((~in_sw) | (a_sw < 0.22 * p98_sw)) & (a_t1c < 0.90 * p98_t1c))

    im_sk0 = sitk.GetImageFromArray(skull_raw.astype(np.uint8))
    im_sk0.CopyInformation(im_t1c)
    im_sk_ds = sitk.Resample(im_sk0, new_size, sitk.Transform(), sitk.sitkNearestNeighbor, im_sk0.GetOrigin(), new_sp, im_sk0.GetDirection(), 0, sitk.sitkUInt8)
    im_sk_ds = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(im_sk_ds, [3, 3, 2]))
    im_sk_cc = sitk.RelabelComponent(sitk.ConnectedComponent(im_sk_ds), minimumObjectSize=300)
    im_sk_solid = sitk.BinaryMorphologicalClosing(sitk.Cast(im_sk_cc > 0, sitk.sitkUInt8), [2, 2, 1])
    a_sk_up = sitk.GetArrayFromImage(
        # 2.0 mm with a 0.43 cut (edge about where 0.9 mm / 0.35 put it), as in script 00:
        # 0.9 mm on the 2x-downsampled grid kept the steps of the wavy skull rim (2026-12-05).
        sitk.Resample(sitk.SmoothingRecursiveGaussian(sitk.Cast(im_sk_solid, sitk.sitkFloat32), 2.0), im_t1c, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.43
    a_skull = a_sk_up & a_skull_band & (~a_brain_env)
    a_skull[:base_cut, :, :] = False

    segNode2 = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", SEG2_NAME)
    segNode2.CreateDefaultDisplayNodes()
    segNode2.SetReferenceImageGeometryParameterFromVolumeNode(t1c)
    seg2 = segNode2.GetSegmentation()
    seg2.SetConversionParameter("Smoothing factor", "0.16")

    gyri_id = _import_segment_mask(segNode2, "Cuộn vỏ não (Gyri/Sulci)", (0.83, 0.68, 0.59), a_gyri, im_t1c)
    skull_id = _import_segment_mask(segNode2, "Xương sọ (MRI)", (0.95, 0.91, 0.78), a_skull, im_t1c)
    if seg_node1 is not None and seg_node1.GetParentTransformNode() is not None:
        segNode2.SetAndObserveTransformNodeID(seg_node1.GetParentTransformNode().GetID())
    _refine_closed_surfaces_high_detail(segNode2, force_rebuild=True)
    return segNode2, gyri_id, skull_id


def _find_volume_by_role_attr(role_code):
    for v in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"):
        if v.IsA("vtkMRMLDiffusionWeightedVolumeNode") or v.IsA("vtkMRMLLabelMapVolumeNode"):
            continue
        if v.GetImageData() is None:
            continue
        # Attribute names are case-sensitive; TramUNao writes "TramUNao.Role".
        if (v.GetAttribute("TramUNao.Role") or "").strip().upper() == role_code:
            return v
    return None


def _fallback_primary_volume():
    clean = [
        v for v in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        if not v.IsA("vtkMRMLDiffusionWeightedVolumeNode")
        and not v.IsA("vtkMRMLLabelMapVolumeNode")
        and v.GetImageData() is not None
        and not v.GetName().startswith(("_", "DTI_"))
    ]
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


def build_views_and_dock():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    report_path = os.path.join(OUT_DIR, "tractography_report.json")
    seg_report_path = os.path.join(OUT_DIR, "segmentation_report.json")

    t1c = (
        _find_volume_by_role_attr("T1C")
        or _find_node_exact("9: 3D AX T1 BRAVO +C", "vtkMRMLScalarVolumeNode")
        or _find_node_exact("9: 3D AX T1 BRAVO+C", "vtkMRMLScalarVolumeNode")
        or _find_volume_by_keywords(("t1", "+c"))
        or _fallback_primary_volume()
    )
    t1 = (
        _find_volume_by_role_attr("T1")
        or _find_volume_by_keywords(("t1",), ("+c", "fs"))
        or _find_volume_by_keywords(("t1",), ("+c",))
        or _find_node_exact("4: 3D AX T1 BRAVO", "vtkMRMLScalarVolumeNode")
    )
    flair = _find_volume_by_role_attr("FLAIR") or _find_volume_by_keywords(("flair",))
    swan = _find_volume_by_role_attr("SWI") or _find_volume_by_keywords(("swan",), ("pha",))

    # 1. Generalized Multi-Sequence Segmentation (Node 1 + Node 2)
    seg_report = ensure_segmentation_ready(seg_report_path)
    segNode1 = _find_node_exact("U não 3D", "vtkMRMLSegmentationNode")
    if segNode1 is None:
        raise RuntimeError("Missing 'U não 3D' segmentation node in Slicer scene.")
    seg1 = segNode1.GetSegmentation()
    segNode1.CreateDefaultDisplayNodes()
    _refine_closed_surfaces_high_detail(segNode1)
    disp1 = segNode1.GetDisplayNode()
    sids_tumor = [
        s for s in (
            seg1.GetSegmentIdBySegmentName("U ngấm thuốc (T1+C)"),
            seg1.GetSegmentIdBySegmentName("U không ngấm thuốc (T1-/FLAIR+)"),
        )
        if s
    ]
    sid_edema = seg1.GetSegmentIdBySegmentName("Phù não quanh u (FLAIR)")
    sids_hem_nec = [
        s for s in (
            seg1.GetSegmentIdBySegmentName("Xuất huyết trong u"),
            seg1.GetSegmentIdBySegmentName("Lõi hoại tử"),
        )
        if s
    ]
    sid_vent = seg1.GetSegmentIdBySegmentName("Hệ thống não thất")
    sid_art = seg1.GetSegmentIdBySegmentName("Động mạch (TOF-MRA)")
    sid_vein = (
        seg1.GetSegmentIdBySegmentName("Tĩnh mạch / Mạch ngấm (T1+C)")
        or seg1.GetSegmentIdBySegmentName("Mạch máu nội sọ")
    )

    # 2. Tractography & HCP842 bundles
    tract_report = ensure_tractography_ready(report_path)
    bundle_nodes = {}
    bundle_colors = {}
    all_ukf_node = _find_node_exact("Toàn não (UKF 2-Tensor + FreeWater)", "vtkMRMLFiberBundleNode")
    roi_node = _find_node_exact("ROI lọc bó sợi quanh u", "vtkMRMLMarkupsROINode")

    for fb in slicer.util.getNodesByClass("vtkMRMLFiberBundleNode"):
        nm = fb.GetName()
        if nm == "Toàn não (UKF 2-Tensor + FreeWater)":
            continue
        bundle_nodes[nm] = fb
        td = fb.GetTubeDisplayNode()
        bundle_colors[nm] = tuple(td.GetColor()) if td else (0.2, 0.8, 1.0)

    # Order bundles nicely from report if available
    ordered_bids = []
    if tract_report and tract_report.get("bundles"):
        for rec in tract_report["bundles"]:
            if rec["id"] in bundle_nodes:
                ordered_bids.append(rec["id"])
                bundle_colors[rec["id"]] = tuple(rec["color_rgb"])
    for nm in sorted(bundle_nodes):
        if nm not in ordered_bids:
            ordered_bids.append(nm)

    # 2. Node 2 ('Vỏ não & Xương sọ 3D') & Clipping
    segNode2, gyri_id, skull_id = ensure_cortex_skull_seg2(t1c, t1, flair, swan, segNode1)
    seg2 = segNode2.GetSegmentation()
    disp2 = segNode2.GetDisplayNode()
    disp2.SetAmbient(0.14)
    disp2.SetDiffuse(0.84)
    disp2.SetSpecular(0.24)
    disp2.SetOpacity2DFill(0.10)
    disp2.SetOpacity2DOutline(0.85)
    disp2.Visibility2DOn()
    disp2.Visibility3DOn()

    # 3. Neurosurgical Planning Suite (Virtual Craniotomy, SEEG/Biopsy Trajectories, Dixi Contacts, Scalp 3D, Probe's Eye)
    plan_report_path = os.path.join(OUT_DIR, "surgical_plan_report.json")
    suite_mod = _load_surgical_suite_module()
    plan_report = ensure_surgical_plan_ready(plan_report_path, suite_mod=suite_mod)
    skull_id = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)") or skull_id
    flap_id = seg2.GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)")
    scalp_id = seg2.GetSegmentIdBySegmentName("Da đầu 3D (Scalp)")
    sid_resect = seg1.GetSegmentIdBySegmentName("Vùng cắt rộng quanh u (+8mm)")
    probe_model = _find_node_exact("Kim & Điện cực SEEG 3D", "vtkMRMLModelNode")
    corridor_model = _find_node_exact("Hành lang an toàn 5mm", "vtkMRMLModelNode")
    contacts_fid = _find_node_exact("Electrode (Tiếp điểm SEEG)", "vtkMRMLMarkupsFiducialNode")
    traj_line_nodes = [
        n for n in slicer.util.getNodesByClass("vtkMRMLMarkupsLineNode")
        if n.GetName().startswith(("Đường kim", "Điện cực"))
    ]
    traj_line_nodes.sort(key=lambda n: n.GetName())

    clipNode = (
        slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLClipModelsNode")
        or slicer.mrmlScene.AddNewNodeByClass("vtkMRMLClipModelsNode")
    )
    disp1.ClippingOff()
    disp2.SetAndObserveClipNodeID(clipNode.GetID())
    disp2.ClippingCapSurfaceOn()
    disp2.ClippingOutlineOn()
    disp2.ClippingOff()

    # Dynamic tumor centroid for camera framing & axial offset
    cx, cy, cz = (-38.0, -40.0, 23.0)
    centroid_src = (
        (tract_report or {}).get("tumor_centroid_ras")
        or (seg_report or {}).get("tumor_centroid_ras")
    )
    if centroid_src:
        cx, cy, cz = centroid_src
    else:
        enh_sid = (
            seg1.GetSegmentIdBySegmentName("U ngấm thuốc (T1+C)")
            or seg1.GetSegmentIdBySegmentName("U không ngấm thuốc (T1-/FLAIR+)")
        )
        if enh_sid and t1c is not None:
            arr_e = slicer.util.arrayFromSegmentBinaryLabelmap(segNode1, enh_sid, t1c) > 0
            if arr_e.any():
                ks, js, is_ = np.where(arr_e)
                m4 = vtk.vtkMatrix4x4()
                t1c.GetIJKToRASMatrix(m4)
                p = [0.0, 0.0, 0.0, 1.0]
                m4.MultiplyPoint([float(is_.mean()), float(js.mean()), float(ks.mean()), 1.0], p)
                cx, cy, cz = p[0], p[1], p[2]

    # Before _get_traj_endpoints' first call: without a surgical plan (no trajectory lines,
    # the usual case now that the viewer builds nothing) its default needs it. It used to be
    # set after that call, which raised "cannot access free variable 'side_sign'" (2026-12-13).
    side_sign = -1.0 if cx <= 0 else 1.0

    def _get_traj_endpoints(ln_node=None):
        if ln_node is None and traj_line_nodes:
            ln_node = traj_line_nodes[0]
        if ln_node is not None and ln_node.GetNumberOfControlPoints() >= 2:
            p0, p1 = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            ln_node.GetNthControlPointPositionWorld(0, p0)
            ln_node.GetNthControlPointPositionWorld(1, p1)
            return np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)
        e_def = np.array([cx + side_sign * 30.0, cy + 12.0, cz + 42.0], dtype=np.float64)
        t_def = np.array([cx, cy, cz], dtype=np.float64)
        return e_def, t_def

    e0, t0_pt = _get_traj_endpoints()
    u_surg = e0 - t0_pt
    u_surg = u_surg / max(1e-3, float(np.linalg.norm(u_surg)))
    surg_pos = tuple((t0_pt + u_surg * 255.0).tolist())
    CAMERA_VIEWS = {
        "ant_sup": {
            "focal": (cx * 0.25, cy * 0.55, cz),
            "pos": (side_sign * 310.0, 145.0, 165.0),
            "viewup": (-side_sign * 0.18, -0.05, 0.98),
        },
        "lat_sup": {
            "focal": (cx * 0.45, cy * 0.70, cz),
            "pos": (side_sign * 340.0, 45.0, 145.0),
            "viewup": (-side_sign * 0.20, -0.02, 0.98),
        },
        "sup_steep": {
            "focal": (cx * 0.35, cy * 0.65, cz - 5.0),
            "pos": (side_sign * 260.0, 145.0, 265.0),
            "viewup": (-side_sign * 0.35, -0.15, 0.92),
        },
        "surgeon_eye": {
            "focal": (float(t0_pt[0]), float(t0_pt[1]), float(t0_pt[2])),
            "pos": surg_pos,
            "viewup": (0.0, 1.0, 0.15),
        },
        "supine": {
            "focal": (cx * 0.3, cy * 0.4, cz),
            "pos": (cx * 0.3, 285.0, cz + 145.0),
            "viewup": (0.0, -0.45, 0.89),
        },
        "lateral": {
            "focal": (cx * 0.4, cy * 0.5, cz),
            "pos": (side_sign * 345.0, cy * 0.5, cz + 25.0),
            "viewup": (0.0, 0.0, 1.0),
        },
        "prone": {
            "focal": (cx * 0.3, cy * 0.4, cz),
            "pos": (cx * 0.3, -295.0, cz + 135.0),
            "viewup": (0.0, 0.42, 0.91),
        },
    }

    PRESET_ORDER = [
        ("CuaSoMo", "Cửa sổ mổ", "1. Cửa sổ mở da & sọ (3D Phẫu thuật)"),
        ("UBoSoi", "U + Bó sợi", "2. U não + Bó sợi HCP842 (UKF 2-Tensor)"),
        ("CuonNaoU", "Cuộn não", "3. Cuộn nhu mô não & Mạch máu"),
        ("LoiBenhLy", "Lõi bệnh lý", "4. Lõi U, Não thất & Mạch máu"),
        ("CatLat3D", "Cắt lát 3D", "5. Cắt lát xuyên vỏ & xương sọ 3D"),
        ("KiemTraSEEG", "Kiểm tra SEEG", "6. Kiểm tra SEEG (Vỏ + Mạch + Da đầu 3D)"),
    ]

    PRESET_CFG = {
        "CuaSoMo": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 0.96),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.88),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (False, 0.85),
                "Động mạch (TOF-MRA)": (True, 0.98), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.96), "Mạch máu nội sọ": (True, 0.96),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (True, 0.92), "skull": (True, 0.92), "flap": (False, 0.45), "scalp": (True, 0.64),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "red_offset": cz, "tracts": True, "camera": "surgeon_eye",
        },
        "UBoSoi": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 0.92),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.88),
                "Phù não quanh u (FLAIR)": (True, 0.14), "Hệ thống não thất": (True, 0.82),
                "Động mạch (TOF-MRA)": (True, 0.95), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.90), "Mạch máu nội sọ": (True, 0.92),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (True, 0.16), "skull": (False, 0.40), "flap": (False, 0.45), "scalp": (False, 0.35),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "red_offset": cz, "tracts": True, "camera": "lat_sup",
        },
        "CuonNaoU": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 0.96),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.90),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (False, 0.90),
                "Động mạch (TOF-MRA)": (True, 0.98), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.94), "Mạch máu nội sọ": (True, 0.96),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (True, 0.88), "skull": (False, 0.40), "flap": (False, 0.45), "scalp": (False, 0.35),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": False, "camera": "lat_sup",
        },
        "LoiBenhLy": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 0.96),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.88),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (True, 0.95),
                "Động mạch (TOF-MRA)": (True, 0.98), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.95), "Mạch máu nội sọ": (True, 1.0),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (False, 0.20), "skull": (False, 0.40), "flap": (False, 0.45), "scalp": (False, 0.35),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": False, "camera": "lat_sup",
        },
        "CatLat3D": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 0.94),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.85),
                "Phù não quanh u (FLAIR)": (True, 0.14), "Hệ thống não thất": (True, 0.92),
                "Động mạch (TOF-MRA)": (True, 0.96), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.92), "Mạch máu nội sọ": (True, 0.95),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (True, 0.94), "skull": (True, 0.94), "flap": (False, 0.45), "scalp": (False, 0.35),
            "probes": True, "contacts": True, "corridor": False,
            "clip": True, "slice3d": (True, False, False), "red_offset": cz, "tracts": True, "camera": "sup_steep",
        },
        "KiemTraSEEG": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 0.95),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.88),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (False, 0.82),
                "Động mạch (TOF-MRA)": (True, 0.98), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.96), "Mạch máu nội sọ": (True, 0.96),
                "Vùng cắt rộng quanh u (+8mm)": (True, 0.36),
            },
            "gyri": (True, 0.94), "skull": (False, 0.40), "flap": (False, 0.45), "scalp": (True, 0.38),
            "probes": True, "contacts": True, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "red_offset": cz, "tracts": False, "camera": "lat_sup",
        },
        # Picture looks ("Ảnh & Video 3D"), modelled on the lecture videos the doctor showed
        # (2026-12-13). Not in PRESET_ORDER: a scene view cannot hold the glass actors.
        "DauKinh": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 1.0),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 1.0),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (True, 1.0),
                "Động mạch (TOF-MRA)": (True, 1.0), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.95), "Mạch máu nội sọ": (True, 1.0),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (False, 0.0), "skull": (False, 0.0), "flap": (False, 0.0), "scalp": (False, 0.0),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": False, "camera": "lateral",
        },
        "NaoThat": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 1.0),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 1.0),
            },
            "gyri": (True, 1.0), "skull": (False, 0.0), "flap": (False, 0.0), "scalp": (False, 0.0),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": False, "camera": "lateral",
        },
        # Every bundle (CC too) with the tumour, nothing else and no slice planes (doctor, 2026-12-13).
        "BoSoiU": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 1.0),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 1.0),
                "Phù não quanh u (FLAIR)": (True, 0.22),
            },
            "gyri": (False, 0.0), "skull": (False, 0.0), "flap": (False, 0.0), "scalp": (False, 0.0),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": True, "tracts_all": True, "camera": "lateral",
        },
        # Sinovation-style cranial vault cut: solid capped bone rim opening the skull base,
        # intact uncut DTI fiber bundles rising out of the vault, arteries in red, tumor in violet.
        "MoVomSo": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 1.0),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 0.95),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (False, 0.85),
                "Động mạch (TOF-MRA)": (True, 1.0), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.95), "Mạch máu nội sọ": (True, 1.0),
                "Vùng cắt rộng quanh u (+8mm)": (False, 0.30),
            },
            "gyri": (False, 0.0), "skull": (False, 0.0), "flap": (False, 0.0), "scalp": (False, 0.0),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": True, "tracts_focus": True, "camera": "sup_steep",
        },
        # "Mổ 3D": scalp, skull, cortex and white matter are the cut layers of surgery_3d, so
        # node 2's own copies stay hidden; what the opening reaches is drawn underneath.
        "MoLop": {
            "seg1": {
                "U ngấm thuốc (T1+C)": (True, 1.0), "U không ngấm thuốc (T1-/FLAIR+)": (True, 1.0),
                "Xuất huyết trong u": (True, 1.0), "Lõi hoại tử": (True, 1.0),
                "Phù não quanh u (FLAIR)": (False, 0.0), "Hệ thống não thất": (True, 1.0),
                "Động mạch (TOF-MRA)": (True, 1.0), "Tĩnh mạch / Mạch ngấm (T1+C)": (True, 0.95), "Mạch máu nội sọ": (True, 1.0),
            },
            "gyri": (False, 0.0), "skull": (False, 0.0), "flap": (False, 0.0), "scalp": (False, 0.0),
            "probes": False, "contacts": False, "corridor": False,
            "clip": False, "slice3d": (False, False, False), "tracts": True, "camera": "surgeon_eye",
        },
    }

    scene_media = _load_scene_media()
    surgery = _load_surgery_3d()
    ui_text = _load_ui_text()

    LOOK_ORDER = [
        ("DauKinh", "Đầu kính"),
        ("NaoThat", "Não thật"),
        ("BoSoiU", "Bó sợi + u"),
        ("MoVomSo", "Mở vòm sọ"),
    ]
    DEFAULT_BG = ((0.047, 0.075, 0.094), (0.070, 0.106, 0.130))
    # (ambient, diffuse, specular, specular power) of a segmentation display node.
    DEFAULT_MATERIAL = (0.16, 0.84, 0.30, 24.0)
    TUMOUR_RED = (0.95, 0.12, 0.12)
    TUMOUR_VIOLET = scene_media.OPEN_SKULL_TUMOR_RGB if scene_media is not None else (0.58, 0.22, 0.90)
    LOOK_CFG = {
        "DauKinh": {
            "bg": ((0.0, 0.02, 0.07), (0.02, 0.09, 0.24)), "ssao": False, "glass": True,
            "colors1": {
                "U ngấm thuốc (T1+C)": TUMOUR_RED, "U không ngấm thuốc (T1-/FLAIR+)": TUMOUR_RED,
                "Hệ thống não thất": (0.10, 0.30, 1.0), "Động mạch (TOF-MRA)": (0.92, 0.10, 0.12),
                "Tĩnh mạch / Mạch ngấm (T1+C)": (0.80, 0.12, 0.30), "Mạch máu nội sọ": (0.92, 0.10, 0.12),
            },
        },
        "NaoThat": {
            "bg": ((0.09, 0.10, 0.10), (0.17, 0.18, 0.18)), "ssao": True, "glass": False,
            "gyri_rgb": (0.86, 0.64, 0.66), "material2": (0.24, 0.76, 0.34, 30.0),
            # Cortex traced on T1 with darkened sulci; the carved mask above is the fallback.
            "real_cortex": True,
        },
        "BoSoiU": {
            "bg": DEFAULT_BG, "ssao": True, "glass": False, "caption": "bundles",
            "colors1": {"U ngấm thuốc (T1+C)": TUMOUR_RED, "U không ngấm thuốc (T1-/FLAIR+)": TUMOUR_RED},
            # The corpus callosum is thick enough to hide every other bundle behind it.
            "bundle_opacity": {"CC": 0.30},
        },
        "MoVomSo": {
            "bg": ((0.02, 0.03, 0.04), (0.04, 0.06, 0.08)), "ssao": True, "glass": False,
            "open_skull": True, "fiber_color": "dec",
            "colors1": {
                "U ngấm thuốc (T1+C)": TUMOUR_VIOLET, "U không ngấm thuốc (T1-/FLAIR+)": TUMOUR_VIOLET,
                "Xuất huyết trong u": (0.72, 0.20, 0.78), "Lõi hoại tử": (0.50, 0.18, 0.80),
                "Động mạch (TOF-MRA)": (0.94, 0.12, 0.12), "Mạch máu nội sọ": (0.94, 0.12, 0.12),
                "Tĩnh mạch / Mạch ngấm (T1+C)": (0.88, 0.16, 0.28),
            },
        },
        "MoLop": {
            "bg": DEFAULT_BG, "ssao": True, "glass": False, "surgery": True, "caption": "surgery",
            "colors1": {"U ngấm thuốc (T1+C)": TUMOUR_RED, "U không ngấm thuốc (T1-/FLAIR+)": TUMOUR_RED},
        },
    }
    # Glass layers drawn over the opaque structures: (which surface, colour, rim power, base alpha, rim alpha).
    GLASS_LAYERS = (
        ("scalp", (0.55, 0.75, 1.0), 2.0, 0.02, 0.80),
        ("gyri", (0.35, 0.55, 1.0), 2.6, 0.012, 0.55),
    )
    look_state = {
        "key": None, "bg": DEFAULT_BG, "material2": DEFAULT_MATERIAL,
        "overrides": [], "glass": [], "caption": None, "bundle_opacity": {},
    }

    # "Dựng từng phần": (key, label, button text, already in the scene).
    BUILD_PARTS = [
        # Any tumour counts as present (AI of step 3, or script 00's own); the button opens the AI.
        ("U", "U não", "Tách u (AI)", bool(sids_tumor)),
        ("ANAT", "Mạch máu, vỏ não, sọ", "Dựng", bool(sid_art or sid_vein or gyri_id or skull_id)),
        ("DTI", "Bó sợi DTI", "Dựng", bool(bundle_nodes)),
        ("PLAN", "Kế hoạch mổ, SEEG", "Dựng", bool(probe_model is not None or traj_line_nodes)),
    ]
    PART_SCRIPTS = {
        "ANAT": ("00_segment_tumor_vessels_skull.py", "slicer_seg_pipeline", "run_segmentation"),
        "DTI": ("01_tractography_pipeline.py", "slicer_tractography_pipeline", "run_pipeline"),
    }

    has_ui = slicer.app.layoutManager() is not None and slicer.util.mainWindow() is not None

    def _get_3d_view_and_renderer():
        if not has_ui:
            return None, None
        lm = slicer.app.layoutManager()
        if lm.threeDViewCount == 0:
            return None, None
        w = lm.threeDWidget(0)
        if not w:
            return None, None
        v = w.threeDView()
        rw = v.renderWindow()
        ren = rw.GetRenderers().GetFirstRenderer() if rw else None
        return v, ren

    def configure_surgical_3d_viewport(ssao_on=True, perspective_on=True, light_azim=25.0, light_elev=35.0):
        v, ren = _get_3d_view_and_renderer()
        if v is None or ren is None:
            return
        vn = v.mrmlViewNode()
        if vn:
            bg1, bg2 = look_state["bg"]
            vn.SetBackgroundColor(*bg1)
            vn.SetBackgroundColor2(*bg2)
            vn.SetBoxVisible(False)
            vn.SetAxisLabelsVisible(False)
            try:
                vn.SetOrientationMarkerType(vn.OrientationMarkerTypeNone)
            except Exception:
                pass
        for dn_s, material in ((disp1, DEFAULT_MATERIAL), (disp2, look_state["material2"])):
            if dn_s:
                dn_s.SetAmbient(material[0])
                dn_s.SetDiffuse(material[1])
                dn_s.SetSpecular(material[2])
                if hasattr(dn_s, "SetPower"):
                    dn_s.SetPower(material[3])
        try:
            if hasattr(ren, "SetUseSSAO"):
                ren.SetUseSSAO(bool(ssao_on))
                if ssao_on:
                    ren.SetSSAORadius(14.0)
                    ren.SetSSAOBias(0.12)
                    ren.SetSSAOKernelSize(64)
                    ren.SetSSAOBlur(True)
        except Exception:
            pass
        cam = ren.GetActiveCamera()
        if cam:
            cam.SetParallelProjection(not bool(perspective_on))
        lights = ren.GetLights()
        if lights and lights.GetNumberOfItems() > 0:
            lgt = lights.GetItemAsObject(0)
            if lgt:
                lgt.SetLightTypeToCameraLight()
                lgt.SetDirectionAngle(float(light_elev), float(light_azim))
                lgt.SetIntensity(1.08)
        ren.ResetCameraClippingRange()
        v.forceRender()

    def set_camera_preset(cam_key):
        v, ren = _get_3d_view_and_renderer()
        if v is None or ren is None:
            return
        cfg = CAMERA_VIEWS.get(cam_key, CAMERA_VIEWS["lat_sup"])
        cam = ren.GetActiveCamera()
        cam.SetFocalPoint(*cfg["focal"])
        cam.SetPosition(*cfg["pos"])
        cam.SetViewUp(*cfg["viewup"])
        ren.ResetCameraClippingRange()
        v.forceRender()

    def set_slice_3d_visibility(red_vis, green_vis, yellow_vis):
        for name, vis in [("Red", red_vis), ("Green", green_vis), ("Yellow", yellow_vis)]:
            sn = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNode" + name)
            if sn:
                sn.SetSliceVisible(bool(vis))

    def apply_clip_states(red_on=False, green_on=False, yellow_on=False, clip_sign=None):
        if clip_sign is None:
            clip_sign = clipNode.ClipNegativeSpace
        any_on = bool(red_on or green_on or yellow_on)
        clipNode.SetClipType(clipNode.ClipIntersection)
        clipNode.SetRedSliceClipState(clip_sign if red_on else clipNode.ClipOff)
        clipNode.SetGreenSliceClipState(clip_sign if green_on else clipNode.ClipOff)
        clipNode.SetYellowSliceClipState(clip_sign if yellow_on else clipNode.ClipOff)
        disp2.SetClipping(any_on)

    def set_bundle_visibility(fb, on, slice_2d_on=True):
        td = fb.GetTubeDisplayNode()
        ld = fb.GetLineDisplayNode()
        if td:
            td.SetVisibility(bool(on))
            td.SetVisibility2D(False)
        if ld:
            ld.SetVisibility(bool(on))
            ld.SetVisibility2D(bool(on and slice_2d_on))

    def _focused_bundle_ids():
        """Bilateral motor CST plus the 2 non-CC bundles nearest the tumor for an uncluttered skull-base view."""
        non_cc = [b for b in ordered_bids if b != "CC"]
        if len(non_cc) <= 4:
            return set(non_cc)
        chosen = [b for b in ("CST_L", "CST_R") if b in bundle_nodes]
        ranked = []
        for rec in ((tract_report or {}).get("bundles") or []):
            bid = rec.get("id")
            if bid and bid != "CC" and bid in bundle_nodes:
                d = rec.get("min_dist_tumor_mm", rec.get("min_dist_enh_mm", 999.0))
                ranked.append((float(999.0 if d is None else d), bid))
        ranked.sort(key=lambda item: item[0])
        for _d, bid in ranked:
            if bid not in chosen:
                chosen.append(bid)
            if len(chosen) >= 4:
                break
        for bid in non_cc:
            if len(chosen) >= 4:
                break
            if bid not in chosen:
                chosen.append(bid)
        return set(chosen)

    def apply_tracts_visibility(tracts_on, slice_2d_on=True, include_cc=False, focus_only=False):
        keep = _focused_bundle_ids() if (tracts_on and focus_only) else None
        for bid, fb in bundle_nodes.items():
            if keep is not None:
                vis_this = bid in keep
            else:
                vis_this = bool(tracts_on) and (include_cc or bid != "CC")
            set_bundle_visibility(fb, vis_this, slice_2d_on=slice_2d_on)

    def apply_color_mode(mode_key):
        for bid, fb in bundle_nodes.items():
            rgb = bundle_colors.get(bid, (0.2, 0.8, 1.0))
            for dn in (fb.GetTubeDisplayNode(), fb.GetLineDisplayNode()):
                if not dn:
                    continue
                if mode_key == "solid":
                    dn.SetScalarVisibility(False)
                    dn.SetColor(*rgb)
                    dn.SetColorModeToSolid()
                elif mode_key == "dec":
                    dn.SetScalarVisibility(False)
                    dn.SetColorModeToPointFiberOrientation()
                elif mode_key in ("fa1", "fw"):
                    arr_nm = "FA1" if mode_key == "fa1" else "FreeWater"
                    lut_id = (
                        "vtkMRMLColorTableNodeFileColdToHotRainbow.txt"
                        if mode_key == "fa1"
                        else "vtkMRMLColorTableNodeFilePlasma.txt"
                    )
                    if slicer.mrmlScene.GetNodeByID(lut_id) is None:
                        lut_id = "vtkMRMLColorTableNodeRainbow"
                    dn.SetActiveScalarName(arr_nm)
                    dn.SetAndObserveColorNodeID(lut_id)
                    if hasattr(dn, "SetAutoScalarRange"):
                        dn.SetAutoScalarRange(False)
                    elif hasattr(dn, "SetScalarRangeFlag"):
                        dn.SetScalarRangeFlag(dn.UseManualScalarRange)
                    dn.SetScalarRange(0.15, 0.75) if mode_key == "fa1" else dn.SetScalarRange(0.0, 0.65)
                    dn.SetScalarVisibility(True)
                    dn.SetColorModeToScalarData()

    def apply_preset(key):
        cfg = PRESET_CFG[key]
        for idx_s in range(seg1.GetNumberOfSegments()):
            sid_all = seg1.GetNthSegmentID(idx_s)
            disp1.SetSegmentVisibility3D(sid_all, False)
            disp1.SetSegmentVisibility(sid_all, False)
        for seg_name, (vis, op) in cfg["seg1"].items():
            sid = seg1.GetSegmentIdBySegmentName(seg_name)
            if sid:
                disp1.SetSegmentVisibility3D(sid, bool(vis))
                disp1.SetSegmentVisibility(sid, bool(vis))
                disp1.SetSegmentOpacity3D(sid, float(op))
        for idx_s in range(seg2.GetNumberOfSegments()):
            sid_all = seg2.GetNthSegmentID(idx_s)
            disp2.SetSegmentVisibility3D(sid_all, False)
            disp2.SetSegmentVisibility(sid_all, False)
        cur_skull_id = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)") or skull_id
        cur_flap_id = seg2.GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)")
        cur_scalp_id = seg2.GetSegmentIdBySegmentName("Da đầu 3D (Scalp)")
        for sid, (vis, op) in [
            (gyri_id, cfg["gyri"]),
            (cur_skull_id, cfg["skull"]),
            (cur_flap_id, cfg.get("flap", (False, 0.45))),
            (cur_scalp_id, cfg.get("scalp", (False, 0.35))),
        ]:
            if sid:
                disp2.SetSegmentVisibility3D(sid, bool(vis))
                disp2.SetSegmentVisibility(sid, bool(vis))
                disp2.SetSegmentOpacity3D(sid, float(op))
        probes_vis = bool(cfg.get("probes", False))
        if probe_model and probe_model.GetDisplayNode():
            probe_model.GetDisplayNode().SetVisibility(probes_vis)
            probe_model.GetDisplayNode().SetVisibility2D(probes_vis)
        for ln_t in traj_line_nodes:
            if ln_t.GetDisplayNode():
                ln_t.GetDisplayNode().SetVisibility(probes_vis)
        contacts_vis = bool(cfg.get("contacts", probes_vis))
        if contacts_fid and contacts_fid.GetDisplayNode():
            contacts_fid.GetDisplayNode().SetVisibility(contacts_vis)
            contacts_fid.GetDisplayNode().SetVisibility2D(contacts_vis)
            contacts_fid.GetDisplayNode().SetVisibility3D(contacts_vis)
        corr_vis = bool(cfg.get("corridor", False))
        if corridor_model and corridor_model.GetDisplayNode():
            corridor_model.GetDisplayNode().SetVisibility(corr_vis)
            corridor_model.GetDisplayNode().SetVisibility2D(corr_vis)
        if "red_offset" in cfg:
            sn_r = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNodeRed")
            if sn_r:
                sn_r.SetSliceOffset(float(cfg["red_offset"]))
        set_slice_3d_visibility(*cfg["slice3d"])
        apply_clip_states(red_on=bool(cfg["clip"]), green_on=False, yellow_on=False)
        apply_tracts_visibility(
            cfg["tracts"],
            slice_2d_on=True,
            include_cc=bool(cfg.get("tracts_all")),
            focus_only=bool(cfg.get("tracts_focus")),
        )
        set_camera_preset(cfg["camera"])

    def _segment_world_polydata(seg_node, sid):
        """Closed surface of one segment in world (RAS) coordinates, or None."""
        if not sid:
            return None
        seg_node.CreateClosedSurfaceRepresentation()
        poly = vtk.vtkPolyData()
        if not seg_node.GetClosedSurfaceRepresentation(sid, poly) or poly.GetNumberOfPoints() == 0:
            return None
        tnode = seg_node.GetParentTransformNode()
        if tnode is not None:
            to_world = vtk.vtkGeneralTransform()
            tnode.GetTransformToWorld(to_world)
            tf = vtk.vtkTransformPolyDataFilter()
            tf.SetTransform(to_world)
            tf.SetInputData(poly)
            tf.Update()
            poly = tf.GetOutput()
        return poly

    def _glass_segment_ids():
        scalp = seg2.GetSegmentIdBySegmentName("Da đầu 3D (Scalp)")
        if not scalp and suite_mod is not None:
            scalp = suite_mod.ensure_scalp_segment(segNode2, t1c)
            _refine_closed_surfaces_high_detail(segNode2)
        if not scalp:
            # No scalp mask (no T1C): the skull still outlines the head.
            scalp = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)")
        return {"scalp": scalp, "gyri": gyri_id}

    def set_glass_head(on):
        """Draw scalp and cortex as glass (rim-lit outlines) over the opaque structures.

        Plain VTK actors on the 3D renderer, not MRML nodes: they are not saved in the
        scene and must be removed again (teardown, other presets). Returns the layer count.
        """
        v, ren = _get_3d_view_and_renderer()
        for actor in look_state["glass"]:
            if ren is not None:
                ren.RemoveActor(actor)
        look_state["glass"] = []
        if on and ren is not None and scene_media is not None:
            ids = _glass_segment_ids()
            for key, rgb, rim_power, base_alpha, rim_alpha in GLASS_LAYERS:
                poly = _segment_world_polydata(segNode2, ids.get(key))
                if poly is None:
                    continue
                actor = scene_media.make_glass_actor(poly, rgb, rim_power, base_alpha, rim_alpha)
                ren.AddActor(actor)
                look_state["glass"].append(actor)
            vn = v.mrmlViewNode()
            if vn is not None and hasattr(vn, "SetUseDepthPeeling"):
                vn.SetUseDepthPeeling(True)
        if v is not None:
            v.forceRender()
        return len(look_state["glass"])

    def _set_segment_overrides(pairs):
        """Display-only colours (the segment's own colour is untouched); previous ones are unset."""
        for dn, sid in look_state["overrides"]:
            dn.UnsetSegmentOverrideColor(sid)
        look_state["overrides"] = []
        for dn, sid, rgb in pairs:
            if dn is not None and sid:
                dn.SetSegmentOverrideColor(sid, *rgb)
                look_state["overrides"].append((dn, sid))

    def _bundle_display_nodes(bid):
        fb = bundle_nodes.get(bid)
        if fb is None:
            return []
        # Tubes and lines are both drawn in 3D (set_bundle_visibility).
        return [dn for dn in (fb.GetTubeDisplayNode(), fb.GetLineDisplayNode()) if dn]

    def _set_bundle_opacity(opacity_by_id):
        for bid, old in look_state["bundle_opacity"].items():
            for dn, value in zip(_bundle_display_nodes(bid), old):
                dn.SetOpacity(value)
        look_state["bundle_opacity"] = {}
        for bid, opacity in opacity_by_id.items():
            nodes = _bundle_display_nodes(bid)
            if nodes:
                look_state["bundle_opacity"][bid] = [dn.GetOpacity() for dn in nodes]
                for dn in nodes:
                    dn.SetOpacity(float(opacity))

    def _tumour_ras_points():
        """RAS centres of every tumour voxel (script 01's 'whole tumour': no oedema).

        Not subsampled: a sparser tumour would make the caption's min distance too large
        without saying so. A 100 ml tumour on a 0.49 mm grid is about 850 000 points.
        """
        if t1c is None:
            return np.zeros((0, 3))
        mask = None
        for name in ("U ngấm thuốc (T1+C)", "U không ngấm thuốc (T1-/FLAIR+)", "Xuất huyết trong u", "Lõi hoại tử"):
            sid = seg1.GetSegmentIdBySegmentName(name)
            if not sid:
                continue
            arr = slicer.util.arrayFromSegmentBinaryLabelmap(segNode1, sid, t1c) > 0
            mask = arr if mask is None else (mask | arr)
        if mask is None or not mask.any():
            return np.zeros((0, 3))
        ks, js, is_ = np.nonzero(mask)
        m4 = vtk.vtkMatrix4x4()
        t1c.GetIJKToRASMatrix(m4)
        mat = np.array([[m4.GetElement(r, c) for c in range(4)] for r in range(4)])
        ijk1 = np.column_stack([is_, js, ks, np.ones(len(ks))])
        return (ijk1 @ mat.T)[:, :3]

    def _fiber_world_polydata(fb):
        """Fiber bundle polydata in world (RAS) coordinates, applying any parent transform."""
        poly = fb.GetPolyData() if fb is not None else None
        if poly is None or poly.GetNumberOfPoints() == 0:
            return None
        tnode = fb.GetParentTransformNode()
        if tnode is not None:
            to_world = vtk.vtkGeneralTransform()
            tnode.GetTransformToWorld(to_world)
            tf = vtk.vtkTransformPolyDataFilter()
            tf.SetTransform(to_world)
            tf.SetInputData(poly)
            tf.Update()
            poly = tf.GetOutput()
        return poly

    def bundle_caption_lines():
        """Bundles nearest the tumour, measured now on the scene shown (never the report on disk)."""
        if scene_media is None or not bundle_nodes:
            return []
        tumour = _tumour_ras_points()
        if len(tumour) == 0:
            return []
        points = {}
        for bid, fb in bundle_nodes.items():
            poly = _fiber_world_polydata(fb)
            if poly is None:
                continue
            points[bid] = vtk_to_numpy(poly.GetPoints().GetData())
        return scene_media.bundle_distance_lines(scene_media.fibre_tumour_distances(points, tumour))

    def set_caption(lines):
        v, ren = _get_3d_view_and_renderer()
        if look_state["caption"] is not None and ren is not None:
            ren.RemoveViewProp(look_state["caption"])
        look_state["caption"] = None
        look_state["caption_lines"] = list(lines or [])  # Vietnamese, redrawn on a language switch
        if lines and ren is not None and scene_media is not None:
            # Upper left: the key hint badge covers the lower left on screen, the panel the right.
            look_state["caption"] = scene_media.make_caption_actor(
                [_t(line) for line in lines], scene_media.find_font_file(), position=(0.015, 0.97))
            ren.AddViewProp(look_state["caption"])
        if v is not None:
            v.forceRender()

    def _full_skull_world_polydata():
        """Intact world-RAS skull mesh (re-joining any virtual craniotomy bone flap) for Open Skull."""
        if look_state.get("full_skull_poly") is not None:
            return look_state["full_skull_poly"]
        sk_id = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)") or skull_id
        sk_poly = _segment_world_polydata(segNode2, sk_id)
        if sk_poly is None:
            return None
        fl_id = seg2.GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)")
        fl_poly = _segment_world_polydata(segNode2, fl_id) if fl_id else None
        if fl_poly is not None and fl_poly.GetNumberOfPoints() > 0:
            app = vtk.vtkAppendPolyData()
            app.AddInputData(sk_poly)
            app.AddInputData(fl_poly)
            app.Update()
            clean = vtk.vtkCleanPolyData()
            clean.SetInputData(app.GetOutput())
            clean.Update()
            merged = vtk.vtkPolyData()
            merged.DeepCopy(clean.GetOutput())
            sk_poly = merged
        look_state["full_skull_poly"] = sk_poly
        return sk_poly

    def update_open_skull_cut(z_mm, keep_below=True):
        """Re-cut the solid capped skull actor when the Z slider or Flip changes."""
        actor = look_state.get("open_skull_actor")
        poly = look_state.get("full_skull_poly")
        if actor is None or poly is None or scene_media is None:
            return False
        cut = scene_media.capped_skull_cut(poly, float(z_mm), keep_below=bool(keep_below))
        actor.GetMapper().SetInputData(cut)
        look_state["open_skull_z"] = float(z_mm)
        look_state["open_skull_below"] = bool(keep_below)
        v, _ren = _get_3d_view_and_renderer()
        if v is not None:
            v.forceRender()
        return True

    def set_open_skull(on):
        """Show (building once) or hide the solid-rimmed axial skull-base bowl."""
        v, ren = _get_3d_view_and_renderer()
        if not on or ren is None or scene_media is None:
            old = look_state.get("open_skull_actor")
            if old is not None and ren is not None:
                ren.RemoveActor(old)
            look_state["open_skull_actor"] = None
            if v is not None:
                v.forceRender()
            return False, ""
        poly = _full_skull_world_polydata()
        if poly is None:
            return False, 'Chưa có xương sọ 3D: dựng "Mạch máu, vỏ não, sọ" trước.'
        bounds = poly.GetBounds()
        z_cut = look_state.get("open_skull_z")
        if z_cut is None:
            z_cut = scene_media.default_skull_cut_z(bounds, tumor_z=cz)
        keep_below = bool(look_state.get("open_skull_below", True))
        old = look_state.get("open_skull_actor")
        if old is not None:
            ren.RemoveActor(old)
        actor = scene_media.make_open_skull_actor(poly, z_cut, keep_below=keep_below)
        ren.AddActor(actor)
        look_state["open_skull_actor"] = actor
        look_state["open_skull_z"] = float(z_cut)
        look_state["open_skull_below"] = keep_below
        pos, focal, up = scene_media.open_skull_camera(bounds, side_sign=side_sign)
        cam = ren.GetActiveCamera()
        cam.SetFocalPoint(*focal)
        cam.SetPosition(*pos)
        cam.SetViewUp(*up)
        ren.ResetCameraClippingRange()
        v.forceRender()
        return True, f"{z_cut:+.1f}"

    def apply_look(key):
        """Background, materials, colours, glass and caption of a picture look; None resets them."""
        cfg = LOOK_CFG.get(key) or {}
        look_state["key"] = key if key in LOOK_CFG else None
        look_state["bg"] = cfg.get("bg", DEFAULT_BG)
        look_state["material2"] = cfg.get("material2", DEFAULT_MATERIAL)
        pairs = [(disp1, seg1.GetSegmentIdBySegmentName(name), rgb) for name, rgb in cfg.get("colors1", {}).items()]
        if "gyri_rgb" in cfg:
            pairs.append((disp2, gyri_id, cfg["gyri_rgb"]))
        _set_segment_overrides(pairs)
        _set_bundle_opacity(cfg.get("bundle_opacity", {}))
        set_glass_head(bool(cfg.get("glass")))
        set_caption(bundle_caption_lines() if cfg.get("caption") == "bundles" else [])
        set_cortex_cut(False, None)
        shown, message = set_real_cortex(bool(cfg.get("real_cortex")))
        if shown and gyri_id:
            # The T1-traced cortex replaces the carved-mask one.
            disp2.SetSegmentVisibility3D(gyri_id, False)
        if shown:
            # The camera presets aim at the tumour; a tumour near the vertex left the brain
            # in the lower corner of the picture (real case, 2026-12-24). Frame the brain.
            _v, ren = _get_3d_view_and_renderer()
            if ren is not None:
                ren.ResetCamera(look_state["cortex_actor"].GetBounds())
                ren.GetActiveCamera().Dolly(1.7)  # ResetCamera leaves a wide margin
                ren.ResetCameraClippingRange()
        look_state["cortex_shown"] = shown
        look_state["cortex_message"] = message
        open_shown, open_z = set_open_skull(bool(cfg.get("open_skull")))
        look_state["open_skull_shown"] = open_shown
        look_state["open_skull_message"] = open_z
        # "Mổ 3D" layers; the panel writes its caption (operating position, layers opened).
        surg_shown, surg_message = set_surgery_layers(bool(cfg.get("surgery")))
        look_state["surgery_shown"] = surg_shown
        look_state["surgery_message"] = surg_message
        return cfg

    def midline_sagittal_offset():
        """R coordinate of the head's midline (centre of the real cortex, else of node 2)."""
        actor = look_state.get("cortex_actor")
        if actor is not None:
            b = actor.GetMapper().GetInput().GetBounds()
            if b[1] > b[0]:
                return 0.5 * (b[0] + b[1])
        bounds = [0.0] * 6
        segNode2.GetRASBounds(bounds)
        if bounds[1] > bounds[0]:
            return 0.5 * (bounds[0] + bounds[1])
        return 0.0

    def _sitk_ijk_to_ras(image):
        d = np.array(image.GetDirection(), dtype=float).reshape(3, 3)
        m = np.eye(4)
        m[:3, :3] = d @ np.diag(image.GetSpacing())
        m[:3, 3] = image.GetOrigin()
        return np.diag([-1.0, -1.0, 1.0, 1.0]) @ m  # ITK is LPS

    def _brain_mask_node():
        if t1c is None:
            return None
        for node in slicer.util.getNodesByClass("vtkMRMLLabelMapVolumeNode"):
            if node.GetAttribute("TramUNao.BrainMaskFor") == t1c.GetID():
                return node
        return None

    def real_cortex_surface():
        """(pial polydata, source) of the cortex traced on T1 for "Não thật", or (None, reason).

        Inside the HD-BET brain mask of TramUNao (cached per T1C) when there is one,
        otherwise inside script 00's cortex dilated by 2 mm. The non-contrast T1 is
        preferred: on T1C enhancing dura and vessels make false lumps on the surface.
        Built outwards from the white matter (scene_media.cortex_from_white); the white
        surface is kept in look_state["white_poly"] for the midline cut and "Mổ 3D".
        The plain T1 iso-surface is the fallback when the T1 has no grey/white contrast.
        Cached: built once per viewer.
        """
        if look_state.get("pial_poly") is not None:
            return look_state["pial_poly"], look_state.get("cortex_source", "")
        if scene_media is None:
            return None, "Thiếu TramUNaoLib."
        t1_src = t1 or t1c
        if t1_src is None:
            return None, "Ca chưa có ảnh T1."
        im_t1 = sitk.Cast(_pull_hardened_sitk(t1_src), sitk.sitkFloat32)
        mask_node = _brain_mask_node()
        if mask_node is not None:
            im_mask = sitk.Resample(_pull_hardened_sitk(mask_node), im_t1, sitk.Transform(),
                                    sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
            source = "T1 trong mặt nạ não HD-BET"
        elif gyri_id:
            gyri = slicer.util.arrayFromSegmentBinaryLabelmap(segNode2, gyri_id, t1_src) > 0
            im_g = sitk.GetImageFromArray(gyri.astype(np.uint8))
            im_g.CopyInformation(im_t1)
            radius = [max(1, int(round(2.0 / s))) for s in im_t1.GetSpacing()]
            im_mask = sitk.BinaryDilate(im_g, radius)
            source = "T1 quanh vỏ não của script 00"
        else:
            return None, "Chưa có mặt nạ não: chạy AI tách u (tự tách sọ) hoặc dựng \"Mạch máu, vỏ não, sọ\"."
        brain = sitk.GetArrayFromImage(im_mask) > 0
        if not brain.any():
            return None, "Mặt nạ não rỗng."
        t1_arr = sitk.GetArrayFromImage(im_t1)
        ks, js, is_ = np.nonzero(brain)
        pad = 4
        lo = [max(int(a.min()) - pad, 0) for a in (ks, js, is_)]
        hi = [int(a.max()) + pad + 1 for a in (ks, js, is_)]
        crop = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        shift = np.eye(4)
        shift[:3, 3] = [lo[2], lo[1], lo[0]]  # i, j, k of the crop's first voxel
        ijk_to_ras = _sitk_ijk_to_ras(im_t1) @ shift
        layers = scene_media.cortex_from_white(t1_arr[crop], brain[crop], ijk_to_ras)
        if layers is not None:
            poly = layers["pial"]
            look_state["white_poly"] = layers["white"]
            source += ", dựng từ chất trắng"
        else:
            poly, _level = scene_media.cortex_look(t1_arr[crop], brain[crop], ijk_to_ras)
            look_state["white_poly"] = None
        if poly is None:
            return None, "Không dựng được bề mặt vỏ não từ T1."
        look_state["pial_poly"] = poly
        look_state["cortex_source"] = source
        return poly, source

    def _white_matter_actor(poly):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*scene_media.WHITE_RGB)
        prop.SetAmbient(0.18)
        prop.SetDiffuse(0.80)
        prop.SetSpecular(0.20)
        actor.PickableOff()
        return actor

    def _cortex_actors():
        return [a for a in (look_state.get("cortex_actor"), look_state.get("white_actor")) if a is not None]

    def set_real_cortex(on):
        """Show (building once) or hide the T1-traced cortex and the white matter under it.

        The white matter is hidden by the cortex until the midline cut opens it: the cut
        then shows the grey ribbon around white matter instead of a hollow shell.
        Returns (shown, message).
        """
        v, ren = _get_3d_view_and_renderer()
        if not on or ren is None:
            if ren is not None:
                for actor in _cortex_actors():
                    ren.RemoveActor(actor)
            if v is not None:
                v.forceRender()
            return False, ""
        message = look_state.get("cortex_source", "")
        if look_state.get("cortex_actor") is None:
            poly, message = real_cortex_surface()
            if poly is None:
                return False, message
            look_state["cortex_actor"] = scene_media.make_cortex_actor(poly)
            white = look_state.get("white_poly")
            look_state["white_actor"] = _white_matter_actor(white) if white is not None else None
        for actor in _cortex_actors():
            if not ren.HasViewProp(actor):
                ren.AddActor(actor)
        v.forceRender()
        return True, message

    def set_cortex_cut(on, clip_sign):
        """Midline cut of the T1-traced cortex (the MRML clip node only cuts node 2)."""
        if not _cortex_actors():
            return
        for actor in _cortex_actors():
            mapper = actor.GetMapper()
            mapper.RemoveAllClippingPlanes()
            if on:
                plane = vtk.vtkPlane()
                plane.SetOrigin(midline_sagittal_offset(), 0.0, 0.0)
                plane.SetNormal(1.0 if clip_sign == clipNode.ClipNegativeSpace else -1.0, 0.0, 0.0)
                mapper.AddClippingPlane(plane)
        v, _ren = _get_3d_view_and_renderer()
        if v is not None:
            v.forceRender()

    # --- "Mổ 3D": opening layer by layer, carving pen, operating position (TramUNaoLib.surgery_3d).
    # The layers are plain VTK actors on the 3D renderer, like the glass and the real cortex.
    surg_state = {
        "cut": None, "shown": False, "picker": None, "tags": {}, "interactor": None,
        "stroke_key": None, "last_ball": None, "update_pending": False,
        "pen_mm": float(surgery.DEFAULT_PEN_MM) if surgery is not None else 5.0,
        "stage": None, "stage_on": True, "full_body": False,
    }

    def _surgery_layer_polys():
        """{layer key: world polydata} for the layers this case has (scalp, skull, cortex, white)."""
        polys = {}
        # The skin traced on the T1 at 1 mm; script 03's 2 mm scalp segment showed terraces.
        head_src = t1 or t1c
        if head_src is not None:
            im_head = _pull_hardened_sitk(head_src)
            polys["scalp"] = scene_media.head_surface(sitk.GetArrayFromImage(im_head), _sitk_ijk_to_ras(im_head))
        if polys.get("scalp") is None:
            scalp = seg2.GetSegmentIdBySegmentName("Da đầu 3D (Scalp)")
            if not scalp and suite_mod is not None and t1c is not None:
                scalp = suite_mod.ensure_scalp_segment(segNode2, t1c)
                _refine_closed_surfaces_high_detail(segNode2)
            polys["scalp"] = _segment_world_polydata(segNode2, scalp)
        skull = seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)")
        polys["skull"] = _segment_world_polydata(segNode2, skull or skull_id)
        pial, _message = real_cortex_surface()
        polys["cortex"] = pial if pial is not None else _segment_world_polydata(segNode2, gyri_id)
        polys["white"] = look_state.get("white_poly")
        return {k: p for k, p in polys.items() if p is not None and p.GetNumberOfPoints() > 0}

    def _default_surgical_axis(cut):
        """Fallback (entry, target) when no custom path is drawn."""
        if traj_line_nodes:
            return np.asarray(e0, dtype=float), np.asarray(t0_pt, dtype=float)
        target = np.array([cx, cy, cz], dtype=float)
        entry = surgery.nearest_entry(cut.ordered()[0].points, target)
        return entry, target

    def ensure_surgical_cut():
        """The layer stack of this case, built on first use. Returns (cut or None, message)."""
        if surg_state["cut"] is not None:
            return surg_state["cut"], ""
        if surgery is None:
            return None, "Thiếu TramUNaoLib."
        polys = _surgery_layer_polys()
        if not polys:
            return None, "Ca chưa có da đầu, xương sọ hay vỏ não 3D: dựng \"Mạch máu, vỏ não, sọ\" trước."
        cut = surgery.SurgicalCut()
        for key in surgery.LAYER_ORDER:
            if key in polys:
                cut.add_layer(surgery.CutLayer(key, polys[key]))
        drawn = custom_path_points()
        entry, target = drawn if drawn is not None else _default_surgical_axis(cut)
        cut.set_opening(0, entry, target)
        surg_state["cut"] = cut
        surg_state["picker"] = surgery.make_picker(cut.actors())
        return cut, ""

    def ensure_surgical_stage():
        """Operating table, draped torso, neck and head clamp sized to this patient's head."""
        if surg_state["stage"] is not None:
            return surg_state["stage"]
        if surgery is None or surg_state["cut"] is None:
            return None
        layers = surg_state["cut"].ordered()
        if not layers:
            return None
        surg_state["stage"] = surgery.SurgicalStage(layers[0].points)
        return surg_state["stage"]

    def set_surgery_stage(on):
        """Show or hide the operating table, body and Mayfield clamp on the 3D renderer."""
        v, ren = _get_3d_view_and_renderer()
        if not on or not surg_state["shown"]:
            stage = surg_state["stage"]
            if stage is not None and ren is not None:
                for actor in stage.actors():
                    ren.RemoveActor(actor)
            if v is not None:
                v.forceRender()
            return False
        if ren is None:
            return False
        stage = ensure_surgical_stage()
        if stage is None:
            return False
        for actor in stage.actors():
            if not ren.HasViewProp(actor):
                ren.AddActor(actor)
        v.forceRender()
        return True

    def set_surgery_layers(on):
        """Show the cut layers (in place of node 2's scalp, skull and cortex) or take them away.

        The cuts are kept when the layers are hidden and come back with them.
        Returns (shown, message).
        """
        v, ren = _get_3d_view_and_renderer()
        if not on:
            set_pen(False)
            set_surgery_stage(False)
            cut = surg_state["cut"]
            if cut is not None and ren is not None:
                for actor in cut.actors():
                    ren.RemoveActor(actor)
            surg_state["shown"] = False
            if v is not None:
                v.forceRender()
            return False, ""
        if ren is None:
            return False, ""
        cut, message = ensure_surgical_cut()
        if cut is None:
            return False, message
        for actor in cut.actors():
            if not ren.HasViewProp(actor):
                ren.AddActor(actor)
        surg_state["shown"] = True
        if surg_state["stage_on"]:
            set_surgery_stage(True)
        v.forceRender()
        return True, ", ".join(surgery.LAYER_LABELS[layer.key] for layer in cut.ordered())

    def refresh_cut_later():
        """Re-clip the layers once the current mouse events are handled (moves are coalesced)."""
        if surg_state["update_pending"]:
            return
        surg_state["update_pending"] = True

        def run():
            surg_state["update_pending"] = False
            cut = surg_state["cut"]
            if cut is None:
                return
            cut.update()
            if surg_state.get("on_change") is not None:
                surg_state["on_change"]()  # the panel's caption (pen strokes, layers opened)
            v, _ren = _get_3d_view_and_renderer()
            if v is not None:
                v.forceRender()

        qt.QTimer.singleShot(0, run)

    # --- custom surgical path: a markups line the surgeon places and drags (entry, target)
    CUSTOM_PATH_NAME = "Đường mổ tùy chỉnh"
    PATH_EVENTS = ("PointAddedEvent", "PointModifiedEvent", "PointPositionDefinedEvent",
                   "PointRemovedEvent", "PointEndInteractionEvent")
    path_state = {
        "node": None, "tags": [], "actor": None, "rows": [], "length": 0.0, "structures": None,
        "pending": False, "diameter": float(surgery.DEFAULT_CORRIDOR_MM) if surgery is not None else 10.0,
        "view": False, "hidden_for_look": False, "on_change": None,
    }
    tract_labels = {rec["id"]: rec.get("label_vi") or rec["id"]
                    for rec in ((tract_report or {}).get("bundles") or []) if rec.get("id")}

    def _observe_path_node(node):
        old = path_state["node"]
        if old is not None:
            for tag in path_state["tags"]:
                old.RemoveObserver(tag)
        path_state["tags"] = []
        path_state["node"] = node
        if node is not None:
            for event in PATH_EVENTS:
                path_state["tags"].append(
                    node.AddObserver(getattr(slicer.vtkMRMLMarkupsNode, event),
                                     lambda *_a: refresh_custom_path_later()))

    def custom_path_node(create=False):
        """The scene's custom path line (made on request), observed while this panel lives."""
        node = path_state["node"]
        if node is not None and slicer.mrmlScene.IsNodePresent(node):
            return node
        node = _find_node_exact(CUSTOM_PATH_NAME, "vtkMRMLMarkupsLineNode")
        if node is None and create:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", CUSTOM_PATH_NAME)
            node.CreateDefaultDisplayNodes()
            disp = node.GetDisplayNode()
            if disp is not None:
                disp.SetSelectedColor(0.98, 0.72, 0.18)
                disp.SetColor(0.98, 0.72, 0.18)
                # The markups label font has no Vietnamese letters ("Đng m tùy chnh"); the
                # panel shows the length instead.
                disp.SetPropertiesLabelVisibility(False)
        _observe_path_node(node)
        return node

    def custom_path_points():
        """(entry, target) of the custom path, or None until both points are placed.

        The point farther from the tumour centre is the entry, whichever was clicked first.
        """
        node = custom_path_node()
        if node is None or node.GetNumberOfDefinedControlPoints() < 2:
            return None
        p0, p1 = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        node.GetNthControlPointPositionWorld(0, p0)
        node.GetNthControlPointPositionWorld(1, p1)
        p0, p1 = np.array(p0, dtype=float), np.array(p1, dtype=float)
        if float(np.linalg.norm(p1 - p0)) < 1.0:
            return None
        centre = np.array([cx, cy, cz], dtype=float)
        if np.linalg.norm(p1 - centre) > np.linalg.norm(p0 - centre):
            p0, p1 = p1, p0
        return p0, p1

    def _path_structures():
        """Points of the structures the corridor is measured against, read once per panel."""
        if path_state["structures"] is not None:
            return path_state["structures"]
        from vtk.util.numpy_support import vtk_to_numpy
        found = {}
        for sid in (sid_art, sid_vein, sid_vent):
            poly = _segment_world_polydata(segNode1, sid)
            if poly is not None:
                found[seg1.GetSegment(sid).GetName()] = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
        for bid, fb in bundle_nodes.items():
            poly = _fiber_world_polydata(fb)
            if poly is not None:
                found[tract_labels.get(bid, bid)] = vtk_to_numpy(poly.GetPoints().GetData()).astype(float)
        path_state["structures"] = found
        return found

    def refresh_custom_path():
        """Corridor, clearances and the opening window after the path changed."""
        path_state["pending"] = False
        v, ren = _get_3d_view_and_renderer()
        if path_state["actor"] is not None and ren is not None:
            ren.RemoveActor(path_state["actor"])
        path_state["actor"] = None
        points = custom_path_points() if surgery is not None else None
        if points is None:
            path_state["rows"], path_state["length"] = [], 0.0
            cut = surg_state["cut"]
            if cut is not None and cut.ordered():
                cut.set_opening(cut.open_level, *_default_surgical_axis(cut))
                refresh_cut_later()
        else:
            entry, target = points
            rows = surgery.corridor_clearance(entry, target, path_state["diameter"], _path_structures())
            path_state["rows"] = rows
            path_state["length"] = surgery.path_length_mm(entry, target)
            if ren is not None and not path_state["hidden_for_look"]:
                path_state["actor"] = surgery.corridor_actor(
                    entry, target, path_state["diameter"], surgery.path_status(rows))
                ren.AddActor(path_state["actor"])
            cut = surg_state["cut"]
            if cut is not None:
                # The stepped opening follows the drawn path from now on.
                cut.set_opening(cut.open_level, entry, target)
                refresh_cut_later()
            if path_state["view"] and ren is not None:
                pos, focal, up = surgery.path_view_camera(entry, target)
                cam = ren.GetActiveCamera()
                cam.SetPosition(*pos)
                cam.SetFocalPoint(*focal)
                cam.SetViewUp(*up)
                ren.ResetCameraClippingRange()
        if path_state["on_change"] is not None:
            path_state["on_change"]()
        if v is not None:
            v.forceRender()

    def refresh_custom_path_later():
        """Coalesce the many events of one drag into one update."""
        if path_state["pending"]:
            return
        path_state["pending"] = True
        qt.QTimer.singleShot(60, refresh_custom_path)

    def remove_custom_path_actor():
        v, ren = _get_3d_view_and_renderer()
        if path_state["actor"] is not None and ren is not None:
            ren.RemoveActor(path_state["actor"])
        path_state["actor"] = None
        _observe_path_node(None)
        if v is not None:
            v.forceRender()

    def _pen_pick(interactor):
        """(RAS point, layer key) of the visible layer under the mouse, or (None, None)."""
        _v, ren = _get_3d_view_and_renderer()
        picker = surg_state["picker"]
        if ren is None or picker is None:
            return None, None
        x, y = interactor.GetEventPosition()
        point, actor = surgery.pick(picker, ren, x, y)
        if point is None:
            return None, None
        return point, surg_state["cut"].layer_of_actor(actor)

    def _on_pen_event(interactor, event):
        cut = surg_state["cut"]
        if cut is None:
            return
        radius = surg_state["pen_mm"]
        consumed = False
        if event == "LeftButtonPressEvent":
            point, key = _pen_pick(interactor)
            if point is not None:  # outside the head the left button still turns the view
                cut.begin_stroke()
                cut.carve(point, radius, key)
                surg_state["stroke_key"] = key
                surg_state["last_ball"] = point
                consumed = True
        elif event == "MouseMoveEvent" and surg_state["stroke_key"] is not None:
            point, _key = _pen_pick(interactor)
            if point is not None and np.linalg.norm(point - surg_state["last_ball"]) >= 0.4 * radius:
                # A drag never goes deeper than the layer the stroke started on.
                cut.carve(point, radius, surg_state["stroke_key"])
                surg_state["last_ball"] = point
            consumed = True
        elif event == "LeftButtonReleaseEvent" and surg_state["stroke_key"] is not None:
            surg_state["stroke_key"] = None
            consumed = True
        if consumed:
            refresh_cut_later()
            # Stop Slicer's own handling (rotating the view) of this mouse event.
            interactor.GetCommand(surg_state["tags"][event]).SetAbortFlag(1)

    def set_pen(on):
        """Carving pen on the 3D view: the left button cuts instead of turning the view."""
        interactor = surg_state["interactor"]
        for tag in surg_state["tags"].values():
            if interactor is not None:
                interactor.RemoveObserver(tag)
        surg_state["tags"] = {}
        surg_state["interactor"] = None
        surg_state["stroke_key"] = None
        if not on or surg_state["cut"] is None:
            return False
        v, _ren = _get_3d_view_and_renderer()
        if v is None:
            return False
        interactor = v.interactor()
        for event in ("LeftButtonPressEvent", "MouseMoveEvent", "LeftButtonReleaseEvent"):
            # Priority above Slicer's interactor style, so the pen sees the event first.
            surg_state["tags"][event] = interactor.AddObserver(event, _on_pen_event, 10.0)
        surg_state["interactor"] = interactor
        return True

    def apply_surgical_pose(position, turn_deg, flex_deg, tilt_deg, bed_deg=0.0):
        """Update table/body pose, bed elevation and set camera (close-up or full-body overview)."""
        v, ren = _get_3d_view_and_renderer()
        if v is None or ren is None or surgery is None:
            return ""
        stage = surg_state["stage"]
        if stage is not None:
            stage.set_pose(position, turn_deg, flex_deg, tilt_deg, bed_deg)
        cam = ren.GetActiveCamera()
        cut = surg_state["cut"]
        if surg_state["full_body"] and stage is not None and surg_state["stage_on"]:
            rw = v.renderWindow()
            w, h = rw.GetSize() if rw is not None else (1280, 720)
            aspect = float(w) / float(max(1, h))
            pos, focal, up = surgery.overview_camera(
                position,
                stage.overview_points_head(),
                view_angle_deg=cam.GetViewAngle(),
                aspect=aspect,
                turn_deg=turn_deg,
                flex_deg=flex_deg,
                tilt_deg=tilt_deg,
                bed_deg=bed_deg,
            )
        else:
            focal = cut.target if cut is not None and cut.target is not None else np.array([cx, cy, cz], dtype=float)
            if cut is not None:
                # Whole head in the picture, aimed at the target (outermost layer's points).
                distance = surgery.fit_distance(cut.ordered()[0].points[::50], focal, cam.GetViewAngle())
            else:
                distance = min(700.0, max(280.0, cam.GetDistance()))
            pos, up, _ceiling = surgery.surgical_camera(
                position, focal, distance, turn_deg, flex_deg, tilt_deg, bed_deg=bed_deg
            )
        cam.SetFocalPoint(*[float(c) for c in focal])
        cam.SetPosition(*[float(c) for c in pos])
        cam.SetViewUp(*[float(c) for c in up])
        ren.ResetCameraClippingRange()
        v.forceRender()
        return surgery.pose_label(position, turn_deg, flex_deg, tilt_deg, bed_deg)

    # Compute SegmentStatistics cleanly across BOTH nodes (temporarily ensure visibility for stats)
    import SegmentStatistics
    for idx_s in range(seg1.GetNumberOfSegments()):
        sid = seg1.GetNthSegmentID(idx_s)
        disp1.SetSegmentVisibility3D(sid, True)
        disp1.SetSegmentVisibility(sid, True)
    for sid in [gyri_id, skull_id, flap_id, scalp_id]:
        if sid:
            disp2.SetSegmentVisibility3D(sid, True)
            disp2.SetSegmentVisibility(sid, True)
    stats_out = {"node1_segments": [], "node2_segments": [], "scene_views_count": 0}
    for node_label, node in [("node1_segments", segNode1), ("node2_segments", segNode2)]:
        ssLogic = SegmentStatistics.SegmentStatisticsLogic()
        ssLogic.getParameterNode().SetParameter("Segmentation", node.GetID())
        ssLogic.computeStatistics()
        st = ssLogic.getStatistics()
        for sid in st["SegmentIDs"]:
            nm = node.GetSegmentation().GetSegment(sid).GetName()
            stats_out[node_label].append(
                {
                    "name": nm,
                    "volume_labelmap_cm3": round(float(st.get((sid, "LabelmapSegmentStatisticsPlugin.volume_cm3"), 0.0)), 2),
                    "volume_surface_cm3": round(float(st.get((sid, "ClosedSurfaceSegmentStatisticsPlugin.volume_cm3"), 0.0)), 2),
                }
            )

    if has_ui:
        lm = slicer.app.layoutManager()
        ln = lm.layoutLogic().GetLayoutNode()
        ln.SetViewArrangement(ln.SlicerLayoutConventionalWidescreenView)
        if t1c is not None:
            try:
                slicer.util.setSliceViewerLayers(background=t1c, fit=True)
            except Exception:
                for sname in ("Red", "Green", "Yellow"):
                    sw = lm.sliceWidget(sname)
                    if sw:
                        sw.sliceLogic().GetSliceCompositeNode().SetBackgroundVolumeID(t1c.GetID())
                        sw.sliceLogic().FitSliceToAll()

        configure_surgical_3d_viewport(ssao_on=True, perspective_on=True, light_azim=25.0, light_elev=35.0)

        svLogic = slicer.modules.sceneviews.logic()
        existing_names = [svLogic.GetNthSceneViewName(i) for i in range(svLogic.GetNumberOfSceneViews())]
        for idx in reversed(range(len(existing_names))):
            if existing_names[idx].startswith(("1. ", "2. ", "3. ", "4. ", "5. ", "6. ", "7. ", "8. ")):
                svLogic.RemoveSceneView(idx)

        for key, _btn_lbl, sv_name in PRESET_ORDER:
            apply_preset(key)
            slicer.app.processEvents()
            svLogic.CreateSceneView(sv_name, "", svLogic.ScreenShotType3D)
        stats_out["scene_views_count"] = svLogic.GetNumberOfSceneViews()

        default_preset = "CuaSoMo"
        apply_preset(default_preset)
        ln.SetViewArrangement(ln.SlicerLayoutOneUp3DView)
        configure_surgical_3d_viewport(ssao_on=True, perspective_on=True, light_azim=25.0, light_elev=35.0)

        def get_axial_bounds():
            sw_r = lm.sliceWidget("Red")
            b = [0.0] * 6
            step = 1.0
            if sw_r:
                sl = sw_r.sliceLogic()
                sl.GetLowestVolumeSliceBounds(b)
                sp = sl.GetLowestVolumeSliceSpacing()
                if sp and sp[2] > 0:
                    step = float(sp[2])
            if b[5] <= b[4]:
                segNode2.GetRASBounds(b)
            if b[5] <= b[4]:
                return -80.0, 80.0, step
            return float(b[4]), float(b[5]), step

        class Neuro3DFloatingPanel:
            """Dedicated distraction-free 3D Neurosurgical Viewer (3-YMF style) with compact collapsible floating right panel."""

            def __init__(self):
                self.mw = slicer.util.mainWindow()
                self.timer = qt.QTimer()
                self.timer.setInterval(120)
                self.timer.timeout.connect(self._on_tick)
                self.pos_timer = qt.QTimer()
                self.pos_timer.setInterval(250)
                self.pos_timer.timeout.connect(self._reposition_overlays)
                self.step_dir = 1
                self._syncing = False
                self._last_geometry = None
                self._recording = False
                self._cancel_recording = False
                self.rot_timer = qt.QTimer()
                self.rot_timer.setInterval(33)
                self.rot_timer.timeout.connect(self._on_rotate_tick)
                self.clip_sign = clipNode.ClipNegativeSpace
                self.color_mode = "solid"
                self._stats_dialog = None
                self.dedicated_mode = True
                self.panel_collapsed = False
                self.current_layout_key = "3D"
                self._saved_visible_toolbars = None

                # Main floating panel overlaid on top-right of 3D viewport
                self.panel = qt.QFrame(self.mw)
                self.panel.setObjectName("Neuro3DFloatingPanel")
                self.panel.setFixedWidth(PANEL_WIDTH)
                self.panel.setStyleSheet(
                    "QFrame#Neuro3DFloatingPanel { background-color: rgba(18, 24, 31, 236); border: 1px solid #303d4d; border-radius: 9px; }"
                    "QWidget { color: #e6edf3; font-family: 'Segoe UI', sans-serif; font-size: 13px; }"
                    "QLabel { color: #c9d4e0; font-size: 12.5px; font-weight: 600; background: transparent; }"
                    "QLabel#PanelTitle { color: #ffffff; font-size: 14px; font-weight: 700; }"
                    "QLabel#MediaStatus { color: #9fb3c8; font-size: 12px; font-weight: 500; }"
                    "QPushButton { background-color: #25303d; color: #dce6f0; border: 1px solid #39485a; border-radius: 5px; padding: 4px 7px; font-size: 12.5px; font-weight: 600; min-height: 24px; }"
                    "QPushButton:hover { background-color: #2f3e4f; border-color: #587290; }"
                    "QPushButton:checked { background-color: #1f6feb; color: #ffffff; border: 1px solid #6cb6ff; }"
                    "QPushButton:disabled { background-color: #1b222b; color: #6e7c8c; border-color: #26303c; }"
                    "QPushButton#SectionHeader { background-color: #18202a; color: #8b9bb0; border: 1px solid #283544; border-left: 3px solid #39485a; text-align: left; padding: 5px 8px; font-size: 13px; font-weight: 700; }"
                    "QPushButton#SectionHeader:checked { background-color: #1d2836; color: #b6dcff; border: 1px solid #2e4259; border-left: 3px solid #58a6ff; }"
                    "QPushButton#SectionHeader:hover { background-color: #222e3b; }"
                    "QComboBox { background-color: #222c38; color: #e6edf3; border: 1px solid #39485a; border-radius: 4px; padding: 3px 6px; min-height: 24px; }"
                    "QComboBox QAbstractItemView { background-color: #1b242e; color: #e6edf3; selection-background-color: #1f6feb; }"
                    "QSlider::groove:horizontal { height: 4px; background: #303c4a; border-radius: 2px; }"
                    "QSlider::handle:horizontal { background: #58a6ff; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }"
                    "QScrollArea { background: transparent; border: none; }"
                    "QScrollBar:vertical { width: 6px; background: transparent; }"
                    "QScrollBar::handle:vertical { background: #3b4b5e; border-radius: 3px; }"
                )

                outer = qt.QVBoxLayout(self.panel)
                outer.setContentsMargins(8, 8, 8, 8)
                outer.setSpacing(6)

                # Header Bar: Title + Layout / Slicer / Hide switches
                hdr = qt.QHBoxLayout()
                hdr.setSpacing(4)
                lbl_title = qt.QLabel("Trạm 3D")
                lbl_title.setObjectName("PanelTitle")
                hdr.addWidget(lbl_title)
                hdr.addStretch(1)

                self.btn_mode_3d = qt.QPushButton("3D")
                self.btn_mode_3d.setCheckable(True)
                self.btn_mode_3d.clicked.connect(lambda *_a: self.set_viewer_layout("3D"))
                hdr.addWidget(self.btn_mode_3d)

                self.btn_mode_3d2d = qt.QPushButton("3D+2D")
                self.btn_mode_3d2d.setCheckable(True)
                self.btn_mode_3d2d.clicked.connect(lambda *_a: self.set_viewer_layout("3D+2D"))
                hdr.addWidget(self.btn_mode_3d2d)

                self.btn_slicer_chrome = qt.QPushButton("Slicer")
                self.btn_slicer_chrome.setCheckable(True)
                self.btn_slicer_chrome.toggled.connect(self._on_slicer_chrome_toggled)
                hdr.addWidget(self.btn_slicer_chrome)

                if ui_text is not None:
                    hdr.addWidget(ui_text.language_button())

                self.btn_hide_panel = qt.QPushButton("Ẩn")
                self.btn_hide_panel.clicked.connect(lambda *_a: self.set_panel_collapsed(True))
                hdr.addWidget(self.btn_hide_panel)
                outer.addLayout(hdr)

                # Scrollable Body
                self._scroll = scroll = qt.QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
                self._body_w = qt.QWidget()
                self._body_w.setStyleSheet("background: transparent;")
                vbox = qt.QVBoxLayout(self._body_w)
                vbox.setContentsMargins(0, 0, 2, 0)
                vbox.setSpacing(6)

                # --- Section 0: Dựng từng phần (each part on its own; opening the viewer builds nothing) ---
                parts_have = {key: has for key, _label, _button, has in BUILD_PARTS}
                sec0_body = self._add_collapsible_section(vbox, "Dựng từng phần", expanded=not all(parts_have.values()))
                g_parts = qt.QGridLayout(sec0_body)
                g_parts.setContentsMargins(2, 2, 2, 2)
                g_parts.setHorizontalSpacing(6)
                g_parts.setVerticalSpacing(4)
                g_parts.setColumnStretch(0, 1)
                self.part_btns = {}
                for row_p, (key, label, button_text, has) in enumerate(BUILD_PARTS):
                    g_parts.addWidget(qt.QLabel(label), row_p, 0)
                    state = qt.QLabel("Đã có" if has else "Chưa có")
                    state.setStyleSheet("QLabel { color: %s; font-weight: 600; }" % ("#7ee2a8" if has else "#f2b36b"))
                    g_parts.addWidget(state, row_p, 1)
                    btn = qt.QPushButton(("Làm lại" if has else button_text))
                    btn.clicked.connect(lambda *_a, k=key: self._on_build_part(k))
                    g_parts.addWidget(btn, row_p, 2)
                    self.part_btns[key] = btn
                self.btn_refresh_viewer = qt.QPushButton("Cập nhật 3D")
                self.btn_refresh_viewer.clicked.connect(lambda *_a: self._rebuild_later())
                g_parts.addWidget(self.btn_refresh_viewer, len(BUILD_PARTS), 0, 1, 3)
                self.lbl_parts = qt.QLabel("")
                self.lbl_parts.setObjectName("MediaStatus")
                self.lbl_parts.setWordWrap(True)
                self.lbl_parts.setVisible(False)
                g_parts.addWidget(self.lbl_parts, len(BUILD_PARTS) + 1, 0, 1, 3)

                # --- Section 1: Chế độ xem nhanh (2x3 grid) ---
                sec1_body = self._add_collapsible_section(vbox, "Chế độ xem nhanh", expanded=True)
                g_pres = qt.QGridLayout(sec1_body)
                g_pres.setContentsMargins(2, 2, 2, 2)
                g_pres.setSpacing(4)
                self.preset_btns = {}
                for idx_p, (key, label, _sv) in enumerate(PRESET_ORDER):
                    btn = qt.QPushButton(label)
                    btn.setCheckable(True)
                    btn.clicked.connect(lambda *_a, k=key: self.select_preset(k))
                    g_pres.addWidget(btn, idx_p // 2, idx_p % 2)
                    self.preset_btns[key] = btn

                # --- Section 1b: Ảnh & Video 3D (glass head / real cortex / fibres + tumour, picture, turntable video) ---
                sec_media = self._add_collapsible_section(vbox, "Ảnh && Video 3D", expanded=True)
                l_media = qt.QVBoxLayout(sec_media)
                l_media.setContentsMargins(2, 2, 2, 2)
                l_media.setSpacing(4)
                g_look = qt.QGridLayout()
                g_look.setSpacing(4)
                for idx_l, (key, label) in enumerate(LOOK_ORDER):
                    btn = qt.QPushButton(label)
                    btn.setCheckable(True)
                    btn.clicked.connect(lambda *_a, k=key: self.select_preset(k))
                    g_look.addWidget(btn, idx_l // 2, idx_l % 2)
                    self.preset_btns[key] = btn
                l_media.addLayout(g_look)

                r_look2 = qt.QHBoxLayout()
                r_look2.setSpacing(4)
                self.btn_glass = qt.QPushButton("Kính")
                self.btn_glass.setCheckable(True)
                self.btn_glass.setEnabled(scene_media is not None)
                self.btn_glass.toggled.connect(self._on_glass_toggled)
                r_look2.addWidget(self.btn_glass)
                self.btn_midcut = qt.QPushButton("Cắt dọc")
                self.btn_midcut.setCheckable(True)
                self.btn_midcut.toggled.connect(self._on_midcut_toggled)
                r_look2.addWidget(self.btn_midcut)
                self.btn_midcut_flip = qt.QPushButton("Đảo")
                self.btn_midcut_flip.clicked.connect(self._flip_clip)
                r_look2.addWidget(self.btn_midcut_flip)
                self.btn_rotate = qt.QPushButton("Xoay")
                self.btn_rotate.setCheckable(True)
                self.btn_rotate.toggled.connect(self._on_rotate_toggled)
                r_look2.addWidget(self.btn_rotate)
                l_media.addLayout(r_look2)

                r_out = qt.QHBoxLayout()
                r_out.setSpacing(4)
                self.btn_picture = qt.QPushButton("Ảnh")
                self.btn_picture.setEnabled(scene_media is not None)
                self.btn_picture.clicked.connect(self._on_save_picture)
                r_out.addWidget(self.btn_picture)
                self.btn_video = qt.QPushButton("Video")
                self.btn_video.setEnabled(scene_media is not None)
                self.btn_video.clicked.connect(self._on_video_clicked)
                r_out.addWidget(self.btn_video)
                self.cmb_video_secs = qt.QComboBox()
                for secs in VIDEO_SECONDS:
                    self.cmb_video_secs.addItem(f"{secs} giây")
                self.cmb_video_secs.setCurrentIndex(VIDEO_SECONDS.index(10))
                r_out.addWidget(self.cmb_video_secs)
                self.btn_media_dir = qt.QPushButton("Thư mục")
                self.btn_media_dir.clicked.connect(self._on_open_media_dir)
                r_out.addWidget(self.btn_media_dir)
                l_media.addLayout(r_out)

                self.lbl_media = qt.QLabel("")
                self.lbl_media.setObjectName("MediaStatus")
                self.lbl_media.setWordWrap(True)
                self.lbl_media.setVisible(False)
                l_media.addWidget(self.lbl_media)

                # --- Section 1c: Mổ 3D (open layer by layer, carving pen, operating position) ---
                sec_surg = self._add_collapsible_section(vbox, "Mổ 3D", expanded=True)
                l_surg = qt.QVBoxLayout(sec_surg)
                l_surg.setContentsMargins(2, 2, 2, 2)
                l_surg.setSpacing(4)
                surg_ok = surgery is not None

                r_s1 = qt.QHBoxLayout()
                r_s1.setSpacing(4)
                btn_scene = qt.QPushButton("Cảnh mổ")
                btn_scene.setCheckable(True)
                btn_scene.setEnabled(surg_ok)
                btn_scene.clicked.connect(lambda *_a: self.select_preset("MoLop"))
                r_s1.addWidget(btn_scene)
                self.preset_btns["MoLop"] = btn_scene
                self.btn_pen = qt.QPushButton("Bút gọt")
                self.btn_pen.setCheckable(True)
                self.btn_pen.setEnabled(surg_ok)
                self.btn_pen.toggled.connect(self._on_pen_toggled)
                r_s1.addWidget(self.btn_pen)
                self.cmb_pen = qt.QComboBox()
                pen_sizes = surgery.PEN_SIZES_MM if surg_ok else (5,)
                for mm in pen_sizes:
                    self.cmb_pen.addItem(f"{mm} mm")
                if surg_ok:
                    self.cmb_pen.setCurrentIndex(pen_sizes.index(surgery.DEFAULT_PEN_MM))
                self.cmb_pen.currentIndexChanged.connect(self._on_pen_size)
                r_s1.addWidget(self.cmb_pen)
                l_surg.addLayout(r_s1)

                r_s2 = qt.QHBoxLayout()
                r_s2.setSpacing(4)
                self.btn_undo_cut = qt.QPushButton("Hoàn tác")
                self.btn_undo_cut.setEnabled(surg_ok)
                self.btn_undo_cut.clicked.connect(self._on_undo_cut)
                r_s2.addWidget(self.btn_undo_cut)
                self.btn_clear_cut = qt.QPushButton("Xoá gọt")
                self.btn_clear_cut.setEnabled(surg_ok)
                self.btn_clear_cut.clicked.connect(self._on_clear_cut)
                r_s2.addWidget(self.btn_clear_cut)
                l_surg.addLayout(r_s2)

                def _slider_row(label, lo, hi, value, slot, value_width=82):
                    row = qt.QHBoxLayout()
                    row.setSpacing(4)
                    name = qt.QLabel(label)
                    name.setFixedWidth(74)
                    row.addWidget(name)
                    slider = qt.QSlider(qt.Qt.Horizontal)
                    slider.setRange(lo, hi)
                    slider.setValue(value)
                    slider.setEnabled(surg_ok)
                    slider.valueChanged.connect(slot)
                    row.addWidget(slider)
                    shown = qt.QLabel("")
                    shown.setFixedWidth(value_width)
                    row.addWidget(shown)
                    l_surg.addLayout(row)
                    return slider, shown

                n_layers = len(surgery.LAYER_ORDER) if surg_ok else 0
                self.sl_open, self.lbl_open = _slider_row("Mở lớp:", 0, n_layers, 0, self._on_open_level, 110)
                self.lbl_open.setText("Nguyên vẹn")
                self.sl_window, self.lbl_window = _slider_row("Cửa sổ:", 15, 60, 30, self._on_window_changed)
                self.lbl_window.setText("30 mm")

                r_stage = qt.QHBoxLayout()
                r_stage.setSpacing(4)
                self.btn_table = qt.QPushButton("Bàn mổ")
                self.btn_table.setCheckable(True)
                self.btn_table.setChecked(True)
                self.btn_table.setEnabled(surg_ok)
                self.btn_table.toggled.connect(self._on_table_toggled)
                r_stage.addWidget(self.btn_table)
                self.btn_full_body = qt.QPushButton("Toàn thân")
                self.btn_full_body.setCheckable(True)
                self.btn_full_body.setChecked(False)
                self.btn_full_body.setEnabled(surg_ok)
                self.btn_full_body.toggled.connect(self._on_full_body_toggled)
                r_stage.addWidget(self.btn_full_body)
                self.btn_auto_pose = qt.QPushButton("Gợi ý tư thế")
                self.btn_auto_pose.setEnabled(surg_ok)
                self.btn_auto_pose.clicked.connect(self._on_auto_pose_clicked)
                r_stage.addWidget(self.btn_auto_pose)
                l_surg.addLayout(r_stage)

                r_app = qt.QHBoxLayout()
                r_app.setSpacing(4)
                lbl_app = qt.QLabel("Đường mổ:")
                lbl_app.setFixedWidth(74)
                r_app.addWidget(lbl_app)
                self.cmb_approach = qt.QComboBox()
                for _akey, albl, *_rest in (surgery.APPROACH_PRESETS if surg_ok else ()):
                    self.cmb_approach.addItem(albl)
                self.cmb_approach.setEnabled(surg_ok)
                self.cmb_approach.currentIndexChanged.connect(self._on_approach_selected)
                r_app.addWidget(self.cmb_approach, 1)
                l_surg.addLayout(r_app)

                r_pos = qt.QHBoxLayout()
                r_pos.setSpacing(4)
                lbl_pos = qt.QLabel("Tư thế:")
                lbl_pos.setFixedWidth(74)
                r_pos.addWidget(lbl_pos)
                self.cmb_position = qt.QComboBox()
                for _key, pos_label, _ceiling, _surgeon in (surgery.SURGICAL_POSITIONS if surg_ok else ()):
                    self.cmb_position.addItem(pos_label)
                self.cmb_position.setEnabled(surg_ok)
                self.cmb_position.currentIndexChanged.connect(self._on_pose_changed)
                r_pos.addWidget(self.cmb_position, 1)
                l_surg.addLayout(r_pos)
                self.sl_turn, self.lbl_turn = _slider_row("Xoay đầu:", -90, 90, 0, self._on_pose_changed)
                self.sl_flex, self.lbl_flex = _slider_row("Cúi/ngửa:", -40, 40, 0, self._on_pose_changed)
                self.sl_tilt, self.lbl_tilt = _slider_row("Nghiêng:", -40, 40, 0, self._on_pose_changed)
                self.sl_bed, self.lbl_bed = _slider_row("Nâng bàn:", 0, 30, 0, self._on_pose_changed)
                self._pose_labels()

                # Custom path: entry and target placed with Slicer's markups, corridor clearances.
                r_path = qt.QHBoxLayout()
                r_path.setSpacing(4)
                lbl_path_t = qt.QLabel("Hành lang:")
                lbl_path_t.setFixedWidth(74)
                r_path.addWidget(lbl_path_t)
                self.btn_path_draw = qt.QPushButton("Vẽ")
                self.btn_path_draw.setEnabled(surg_ok)
                self.btn_path_draw.clicked.connect(self._on_path_draw)
                r_path.addWidget(self.btn_path_draw)
                self.cmb_corridor = qt.QComboBox()
                corridor_sizes = surgery.CORRIDOR_SIZES_MM if surg_ok else (10,)
                for mm in corridor_sizes:
                    self.cmb_corridor.addItem(f"Ø {mm} mm")
                if surg_ok:
                    self.cmb_corridor.setCurrentIndex(corridor_sizes.index(surgery.DEFAULT_CORRIDOR_MM))
                self.cmb_corridor.currentIndexChanged.connect(self._on_corridor_size)
                r_path.addWidget(self.cmb_corridor)
                self.btn_path_view = qt.QPushButton("Nhìn dọc")
                self.btn_path_view.setCheckable(True)
                self.btn_path_view.setEnabled(surg_ok)
                self.btn_path_view.toggled.connect(self._on_path_view_toggled)
                r_path.addWidget(self.btn_path_view)
                self.btn_path_clear = qt.QPushButton("Xoá")
                self.btn_path_clear.setEnabled(surg_ok)
                self.btn_path_clear.clicked.connect(self._on_path_clear)
                r_path.addWidget(self.btn_path_clear)
                l_surg.addLayout(r_path)
                self.lbl_path = qt.QLabel("")
                self.lbl_path.setObjectName("MediaStatus")
                self.lbl_path.setWordWrap(True)
                self.lbl_path.setVisible(False)
                if ui_text is not None:
                    # Composed from rows on every change and on a language switch (_render_path).
                    self.lbl_path.setProperty(ui_text.SKIP_PROPERTY, True)
                l_surg.addWidget(self.lbl_path)
                path_state["on_change"] = self._render_path
                if surg_ok and custom_path_node() is not None:
                    refresh_custom_path_later()  # a path saved with the scene shows again

                self.lbl_surg = qt.QLabel("")
                self.lbl_surg.setObjectName("MediaStatus")
                self.lbl_surg.setWordWrap(True)
                self.lbl_surg.setVisible(False)
                l_surg.addWidget(self.lbl_surg)
                surg_state["on_change"] = self._surgery_caption

                # --- Section 2: Lớp giải phẫu 3D (Tumor, Edema, Blood, Ventricles, Vessels, Cortex, Skull, Scalp, Craniotomy) ---
                sec2_body = self._add_collapsible_section(vbox, "Lớp giải phẫu 3D", expanded=True)
                l2 = qt.QVBoxLayout(sec2_body)
                l2.setContentsMargins(2, 2, 2, 2)
                l2.setSpacing(4)

                g_anat = qt.QGridLayout()
                g_anat.setSpacing(4)
                self.btn_tumor = qt.QPushButton("Khối u")
                self.btn_tumor.setCheckable(True)
                self.btn_tumor.setEnabled(len(sids_tumor) > 0)
                self.btn_tumor.toggled.connect(lambda chk: self._toggle_seg1_list(sids_tumor, chk))
                g_anat.addWidget(self.btn_tumor, 0, 0)

                self.btn_edema = qt.QPushButton("Phù não")
                self.btn_edema.setCheckable(True)
                self.btn_edema.setEnabled(sid_edema is not None)
                self.btn_edema.toggled.connect(lambda chk: self._toggle_seg1(sid_edema, chk))
                g_anat.addWidget(self.btn_edema, 0, 1)

                hem_lbl = "Máu/Hoại tử" if len(sids_hem_nec) > 0 else "Máu/Hoại tử (0)"
                self.btn_hem_nec = qt.QPushButton(hem_lbl)
                self.btn_hem_nec.setCheckable(True)
                self.btn_hem_nec.toggled.connect(self._on_hem_nec_toggled)
                g_anat.addWidget(self.btn_hem_nec, 1, 0)

                self.btn_vent = qt.QPushButton("Não thất")
                self.btn_vent.setCheckable(True)
                self.btn_vent.setEnabled(sid_vent is not None)
                self.btn_vent.toggled.connect(lambda chk: self._toggle_seg1(sid_vent, chk))
                g_anat.addWidget(self.btn_vent, 1, 1)

                self.btn_art = qt.QPushButton("Động mạch")
                self.btn_art.setCheckable(True)
                self.btn_art.setEnabled(sid_art is not None)
                self.btn_art.toggled.connect(lambda chk: self._toggle_seg1(sid_art, chk))
                g_anat.addWidget(self.btn_art, 2, 0)

                self.btn_vein = qt.QPushButton("Tĩnh mạch")
                self.btn_vein.setCheckable(True)
                self.btn_vein.setEnabled(sid_vein is not None)
                self.btn_vein.toggled.connect(lambda chk: self._toggle_seg1(sid_vein, chk))
                g_anat.addWidget(self.btn_vein, 2, 1)
                l2.addLayout(g_anat)

                # Inline toggle + opacity slider rows for Cortex, Skull, Scalp
                self.btn_gyri, self.op_gyri, self.lbl_op_gyri = self._add_layer_opacity_row(
                    l2, "Vỏ não", gyri_id is not None,
                    lambda chk: self._toggle_seg2(gyri_id, chk, self.op_gyri, 88),
                    lambda v: self._set_seg2_opacity(gyri_id, v),
                )
                self.btn_skull, self.op_skull, self.lbl_op_skull = self._add_layer_opacity_row(
                    l2, "Xương sọ", skull_id is not None,
                    lambda chk: self._toggle_seg2(self._cur_skull_id(), chk, self.op_skull, 90),
                    lambda v: self._set_seg2_opacity(self._cur_skull_id(), v),
                )
                self.btn_scalp, self.op_scalp, self.lbl_op_scalp = self._add_layer_opacity_row(
                    l2, "Da đầu", True,
                    self._on_scalp_toggled,
                    lambda v: self._set_seg2_opacity(self._cur_scalp_id(), v),
                )

                # Craniotomy (Synchronized Scalp + Skull Window) row right in Layers
                rcran = qt.QHBoxLayout()
                rcran.setSpacing(4)
                self.btn_flap = qt.QPushButton("Nắp sọ")
                self.btn_flap.setCheckable(True)
                self.btn_flap.setFixedWidth(78)
                self.btn_flap.toggled.connect(self._on_flap_toggled)
                rcran.addWidget(self.btn_flap)

                self.sl_cran = qt.QSlider(qt.Qt.Horizontal)
                self.sl_cran.setRange(0, 50)
                init_cran_r = int(round((plan_report or {}).get("craniotomy", {}).get("craniotomy_radius_mm", 28.0)))
                self.sl_cran.setValue(init_cran_r)
                self.sl_cran.sliderReleased.connect(self._on_craniotomy_resized)
                self.sl_cran.valueChanged.connect(lambda v: _set_text(self.lbl_cran, "Mở {mm}mm", mm=v))
                rcran.addWidget(self.sl_cran)
                self.lbl_cran = qt.QLabel()
                _set_text(self.lbl_cran, "Mở {mm}mm", mm=init_cran_r)
                self.lbl_cran.setFixedWidth(64)
                rcran.addWidget(self.lbl_cran)
                l2.addLayout(rcran)

                # --- Section 3: Bó sợi chất trắng DTI (Collapsible) ---
                sec3_body = self._add_collapsible_section(vbox, f"Bó sợi DTI ({len(ordered_bids)} bó)", expanded=False)
                l3 = qt.QVBoxLayout(sec3_body)
                l3.setContentsMargins(2, 2, 2, 2)
                l3.setSpacing(4)

                r_dti1 = qt.QHBoxLayout()
                r_dti1.setSpacing(3)
                self.btn_tracts_2d = qt.QPushButton("Lát 2D")
                self.btn_tracts_2d.setCheckable(True)
                self.btn_tracts_2d.setChecked(True)
                self.btn_tracts_2d.toggled.connect(self._on_2d_tracts_toggled)
                r_dti1.addWidget(self.btn_tracts_2d)

                self.btn_roi = qt.QPushButton("ROI u")
                self.btn_roi.setCheckable(True)
                self.btn_roi.setEnabled(roi_node is not None)
                self.btn_roi.toggled.connect(self._on_roi_toggled)
                r_dti1.addWidget(self.btn_roi)

                self.btn_whole_ukf = qt.QPushButton("Toàn não")
                self.btn_whole_ukf.setCheckable(True)
                self.btn_whole_ukf.setEnabled(all_ukf_node is not None)
                self.btn_whole_ukf.toggled.connect(self._on_whole_ukf_toggled)
                r_dti1.addWidget(self.btn_whole_ukf)
                l3.addLayout(r_dti1)

                r_dti2 = qt.QHBoxLayout()
                r_dti2.setSpacing(3)
                self.color_btns = {}
                for cm_key, cm_lbl in [("solid", "Bó"), ("dec", "DEC"), ("fa1", "FA1"), ("fw", "FW")]:
                    b = qt.QPushButton(cm_lbl)
                    b.setCheckable(True)
                    b.clicked.connect(lambda *_a, ck=cm_key: self.select_color_mode(ck))
                    r_dti2.addWidget(b)
                    self.color_btns[cm_key] = b
                l3.addLayout(r_dti2)

                r_rad = qt.QHBoxLayout()
                r_rad.setSpacing(4)
                r_rad.addWidget(qt.QLabel("Cỡ sợi:"))
                self.sl_radius = qt.QSlider(qt.Qt.Horizontal)
                # Tenths of a mm. 0.4 mm tubes looked twice as thick as the Dcom viewer's
                # streamlines (doctor, 2026-12-05); script 01 now builds them at 0.2 mm.
                self.sl_radius.setRange(1, 12)
                self.sl_radius.setValue(2)
                self.sl_radius.valueChanged.connect(self._on_radius_changed)
                r_rad.addWidget(self.sl_radius)
                l3.addLayout(r_rad)

                g_bnd = qt.QGridLayout()
                g_bnd.setSpacing(3)
                self.bundle_btns = {}
                for idx_b, bid in enumerate(ordered_bids):
                    b = qt.QPushButton(bid)
                    b.setCheckable(True)
                    b.toggled.connect(lambda chk, bn=bid: self._toggle_bundle(bn, chk))
                    g_bnd.addWidget(b, idx_b // 4, idx_b % 4)
                    self.bundle_btns[bid] = b
                l3.addLayout(g_bnd)

                r_ball = qt.QHBoxLayout()
                r_ball.setSpacing(4)
                b_on = qt.QPushButton("Hiện hết bó")
                b_on.clicked.connect(lambda *_a: self._set_all_bundles(True))
                r_ball.addWidget(b_on)
                b_off = qt.QPushButton("Ẩn hết bó")
                b_off.clicked.connect(lambda *_a: self._set_all_bundles(False))
                r_ball.addWidget(b_off)
                l3.addLayout(r_ball)

                # --- Section 4: Phẫu thuật & Điện cực SEEG (Collapsible) ---
                sec4_body = self._add_collapsible_section(vbox, "Phẫu thuật && Điện cực SEEG", expanded=False)
                l4 = qt.QVBoxLayout(sec4_body)
                l4.setContentsMargins(2, 2, 2, 2)
                l4.setSpacing(4)

                r_s1 = qt.QHBoxLayout()
                r_s1.setSpacing(3)
                self.btn_resect = qt.QPushButton("Vỏ EZ +8mm")
                self.btn_resect.setCheckable(True)
                self.btn_resect.setEnabled(sid_resect is not None)
                self.btn_resect.toggled.connect(lambda chk: self._toggle_seg1(sid_resect, chk))
                r_s1.addWidget(self.btn_resect)

                self.btn_probes = qt.QPushButton("Điện cực")
                self.btn_probes.setCheckable(True)
                self.btn_probes.setEnabled(probe_model is not None)
                self.btn_probes.toggled.connect(self._on_probes_toggled)
                r_s1.addWidget(self.btn_probes)

                self.btn_corridor = qt.QPushButton("Ống 5mm")
                self.btn_corridor.setCheckable(True)
                self.btn_corridor.setEnabled(corridor_model is not None)
                self.btn_corridor.toggled.connect(self._on_corridor_toggled)
                r_s1.addWidget(self.btn_corridor)
                l4.addLayout(r_s1)

                self.cmb_traj = qt.QComboBox()
                for ln_t in traj_line_nodes:
                    self.cmb_traj.addItem(ln_t.GetName())
                self.cmb_traj.currentIndexChanged.connect(self._on_traj_selected)
                l4.addWidget(self.cmb_traj)

                self.cmb_contact = qt.QComboBox()
                self._populate_contacts_combo()
                self.cmb_contact.currentIndexChanged.connect(self._on_contact_jump_selected)
                l4.addWidget(self.cmb_contact)

                r_s2 = qt.QHBoxLayout()
                r_s2.setSpacing(3)
                self.btn_probe_eye = qt.QPushButton("Lát theo kim")
                self.btn_probe_eye.setCheckable(True)
                self.btn_probe_eye.toggled.connect(self._on_probe_eye_toggled)
                r_s2.addWidget(self.btn_probe_eye)

                self.btn_place_traj = qt.QPushButton("Đặt điểm")
                self.btn_place_traj.setEnabled(len(traj_line_nodes) > 0)
                self.btn_place_traj.clicked.connect(self._on_place_traj_clicked)
                r_s2.addWidget(self.btn_place_traj)

                self.btn_markups_seeg = qt.QPushButton("Markups")
                self.btn_markups_seeg.clicked.connect(self._on_open_markups_seeg)
                r_s2.addWidget(self.btn_markups_seeg)
                l4.addLayout(r_s2)

                r_dep = qt.QHBoxLayout()
                r_dep.setSpacing(4)
                r_dep.addWidget(qt.QLabel("Sâu kim:"))
                self.sl_depth = qt.QSlider(qt.Qt.Horizontal)
                self.sl_depth.setRange(0, 100)
                self.sl_depth.setValue(100)
                self.sl_depth.valueChanged.connect(self._on_depth_changed)
                r_dep.addWidget(self.sl_depth)
                self.lbl_depth = qt.QLabel("100%")
                self.lbl_depth.setFixedWidth(36)
                r_dep.addWidget(self.lbl_depth)
                l4.addLayout(r_dep)

                # --- Section 5: Ánh sáng, Tư thế & Cắt lát 3D (3-YMF Enhanced Visualisation) ---
                sec5_body = self._add_collapsible_section(vbox, "Ánh sáng && Góc nhìn", expanded=False)
                l5 = qt.QVBoxLayout(sec5_body)
                l5.setContentsMargins(2, 2, 2, 2)
                l5.setSpacing(4)

                r_vis = qt.QHBoxLayout()
                r_vis.setSpacing(4)
                self.btn_ssao = qt.QPushButton("Nổi khối SSAO")
                self.btn_ssao.setCheckable(True)
                self.btn_ssao.setChecked(True)
                self.btn_ssao.toggled.connect(self._on_lighting_changed)
                r_vis.addWidget(self.btn_ssao)

                self.btn_persp = qt.QPushButton("Phối cảnh")
                self.btn_persp.setCheckable(True)
                self.btn_persp.setChecked(True)
                self.btn_persp.toggled.connect(self._on_lighting_changed)
                r_vis.addWidget(self.btn_persp)
                l5.addLayout(r_vis)

                r_la = qt.QHBoxLayout()
                r_la.setSpacing(4)
                r_la.addWidget(qt.QLabel("Xoay sáng:"))
                self.sl_light_azim = qt.QSlider(qt.Qt.Horizontal)
                self.sl_light_azim.setRange(-180, 180)
                self.sl_light_azim.setValue(25)
                self.sl_light_azim.valueChanged.connect(self._on_lighting_changed)
                r_la.addWidget(self.sl_light_azim)
                self.lbl_azim = qt.QLabel("25°")
                self.lbl_azim.setFixedWidth(34)
                r_la.addWidget(self.lbl_azim)
                l5.addLayout(r_la)

                r_le = qt.QHBoxLayout()
                r_le.setSpacing(4)
                r_le.addWidget(qt.QLabel("Cao độ:"))
                self.sl_light_elev = qt.QSlider(qt.Qt.Horizontal)
                self.sl_light_elev.setRange(-45, 85)
                self.sl_light_elev.setValue(35)
                self.sl_light_elev.valueChanged.connect(self._on_lighting_changed)
                r_le.addWidget(self.sl_light_elev)
                self.lbl_elev = qt.QLabel("35°")
                self.lbl_elev.setFixedWidth(34)
                r_le.addWidget(self.lbl_elev)
                l5.addLayout(r_le)

                r_cam = qt.QHBoxLayout()
                r_cam.setSpacing(3)
                for cam_lbl, cam_k in [("Góc mổ", "surgeon_eye"), ("Ngửa", "supine"), ("Nghiêng", "lateral"), ("Sấp", "prone")]:
                    bc = qt.QPushButton(cam_lbl)
                    bc.clicked.connect(lambda *_a, ck=cam_k: set_camera_preset(ck))
                    r_cam.addWidget(bc)
                l5.addLayout(r_cam)

                r_clip = qt.QHBoxLayout()
                r_clip.setSpacing(3)
                r_clip.addWidget(qt.QLabel("Cắt:"))
                self.clip_btns = {}
                for sname, blbl in [("Red", "Đỏ"), ("Green", "Xanh"), ("Yellow", "Vàng")]:
                    b = qt.QPushButton(blbl)
                    b.setCheckable(True)
                    b.toggled.connect(lambda *_a: self._sync_clip_from_btns())
                    r_clip.addWidget(b)
                    self.clip_btns[sname] = b
                self.btn_flip = qt.QPushButton("Đảo")
                self.btn_flip.clicked.connect(self._flip_clip)
                r_clip.addWidget(self.btn_flip)
                l5.addLayout(r_clip)

                r_s3d = qt.QHBoxLayout()
                r_s3d.setSpacing(3)
                r_s3d.addWidget(qt.QLabel("Lát 3D:"))
                self.s3d_btns = {}
                for sname, blbl in [("Red", "Đỏ"), ("Green", "Xanh"), ("Yellow", "Vàng")]:
                    b = qt.QPushButton(blbl)
                    b.setCheckable(True)
                    b.toggled.connect(lambda chk, sn=sname: self._toggle_slice_3d(sn, chk))
                    r_s3d.addWidget(b)
                    self.s3d_btns[sname] = b
                l5.addLayout(r_s3d)

                r_ax = qt.QHBoxLayout()
                r_ax.setSpacing(3)
                self.z_min, self.z_max, self.z_step = get_axial_bounds()
                self.ax_slider = qt.QSlider(qt.Qt.Horizontal)
                self.ax_slider.setRange(int(round(self.z_min * 10)), int(round(self.z_max * 10)))
                self.ax_slider.valueChanged.connect(self._on_slider_changed)
                r_ax.addWidget(self.ax_slider)
                self.lbl_z = qt.QLabel(f"{cz:+.1f}")
                self.lbl_z.setFixedWidth(42)
                r_ax.addWidget(self.lbl_z)
                self.btn_play = qt.QPushButton("Chạy")
                if ui_text is not None:
                    ui_text.set_context(self.btn_play, "play")
                self.btn_play.setCheckable(True)
                self.btn_play.toggled.connect(self._on_play_toggled)
                r_ax.addWidget(self.btn_play)
                l5.addLayout(r_ax)

                vbox.addStretch(1)
                scroll.setWidget(self._body_w)
                outer.addWidget(scroll, 1)

                # Bottom Action Bar
                ftr = qt.QHBoxLayout()
                ftr.setSpacing(4)
                self.btn_stats = qt.QPushButton("Số liệu")
                self.btn_stats.setEnabled(tract_report is not None or seg_report is not None)
                self.btn_stats.clicked.connect(self._show_stats_dialog)
                ftr.addWidget(self.btn_stats)

                self.btn_export_stl = qt.QPushButton("STL")
                self.btn_export_stl.clicked.connect(self._on_export_stl)
                ftr.addWidget(self.btn_export_stl)

                self.btn_tram_dock = qt.QPushButton("9 bước")
                self.btn_tram_dock.clicked.connect(self._on_open_tram_u_nao)
                ftr.addWidget(self.btn_tram_dock)

                self.btn_new_case = qt.QPushButton("DICOM")
                self.btn_new_case.clicked.connect(self._on_open_new_case)
                ftr.addWidget(self.btn_new_case)
                outer.addLayout(ftr)

                # Collapsed floating pill (top-right when panel is hidden)
                self.pill_btn = qt.QPushButton("Trạm 3D (N)", self.mw)
                self.pill_btn.setObjectName("Neuro3DCollapsePill")
                self.pill_btn.setStyleSheet(
                    "QPushButton { background-color: rgba(24, 34, 46, 235); color: #ffffff; border: 1px solid #4a7ec7; border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 700; }"
                    "QPushButton:hover { background-color: #1f6feb; }"
                )
                self.pill_btn.clicked.connect(lambda *_a: self.set_panel_collapsed(False))
                self.pill_btn.hide()

                # Subtle bottom-left navigation hint (3-YMF style, transparent to mouse)
                self.hint_lbl = qt.QLabel(
                    "Chuột trái: Xoay 3D   |   Chuột giữa: Kéo   |   Cuộn: Phóng to   |   Phím N: Ẩn / Hiện bảng",
                    self.mw,
                )
                self.hint_lbl.setObjectName("Neuro3DHintBadge")
                self.hint_lbl.setAttribute(qt.Qt.WA_TransparentForMouseEvents, True)
                self.hint_lbl.setStyleSheet(
                    "QLabel { background-color: rgba(12, 19, 24, 175); color: #9aa7b5; border-radius: 4px; padding: 3px 8px; font-size: 11px; font-weight: 500; }"
                )
                self.hint_lbl.adjustSize()

                # Hotkey N to toggle panel visibility
                self.shortcut_n = qt.QShortcut(qt.QKeySequence("N"), self.mw)
                self.shortcut_n.activated.connect(lambda: self.set_panel_collapsed(not self.panel_collapsed))

                if ui_text is not None:
                    for root in (self.panel, self.pill_btn, self.hint_lbl):
                        ui_text.register_root(root)
                    ui_text.on_language_changed(self._on_language_changed)

                self.sn_red = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNodeRed")
                self.obs_tag = self.sn_red.AddObserver(vtk.vtkCommand.ModifiedEvent, self._sync_from_mrml) if self.sn_red else None
                self.current_preset = default_preset
                self.select_color_mode("solid")
                self._apply_dedicated_chrome(True)
                self.set_viewer_layout("3D")
                self.sync_ui_state(default_preset)
                self.panel.show()
                self.panel.raise_()
                self.hint_lbl.show()
                self.hint_lbl.raise_()
                self._reposition_overlays(force=True)
                # Measured again once Qt has polished the style sheet (see _reposition_overlays).
                qt.QTimer.singleShot(0, lambda: self._reposition_overlays(force=True))
                self.pos_timer.start()
                if not getattr(slicer, "_neuro3dQuitHookInstalled", False):
                    slicer.app.aboutToQuit.connect(self._restore_chrome_before_quit)
                    slicer._neuro3dQuitHookInstalled = True

            def _on_language_changed(self):
                """The 3D caption is drawn by VTK, not a widget: draw it again in the new language."""
                if getattr(self, "_torn_down", False):
                    return
                self._render_path()
                set_caption(look_state.get("caption_lines") or [])
                self._reposition_overlays(force=True)

            def _restore_chrome_before_quit(self):
                """Restore standard Slicer toolbars & 4-up layout before Qt persists windowState on exit."""
                try:
                    cur_panel = getattr(slicer, "_tumor3dPanel", None)
                    if cur_panel is not None and getattr(cur_panel, "dedicated_mode", False):
                        cur_panel._apply_dedicated_chrome(False)
                    lm = slicer.app.layoutManager()
                    if lm is not None and lm.layout == slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView:
                        lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
                except Exception:
                    pass

            def _add_collapsible_section(self, parent_layout, title, expanded=True):
                hdr_btn = qt.QPushButton(title)
                hdr_btn.setObjectName("SectionHeader")
                hdr_btn.setCheckable(True)
                hdr_btn.setChecked(bool(expanded))
                body = qt.QWidget()
                body.setVisible(bool(expanded))

                def _on_sec_toggle(chk, b=body):
                    b.setVisible(bool(chk))
                    qt.QTimer.singleShot(0, lambda: self._reposition_overlays(force=True))

                hdr_btn.toggled.connect(_on_sec_toggle)
                parent_layout.addWidget(hdr_btn)
                parent_layout.addWidget(body)
                return body

            def _add_layer_opacity_row(self, parent_layout, label, enabled, on_toggle, on_slide):
                row = qt.QHBoxLayout()
                row.setSpacing(4)
                btn = qt.QPushButton(label)
                btn.setCheckable(True)
                btn.setEnabled(bool(enabled))
                btn.setFixedWidth(78)
                btn.toggled.connect(on_toggle)
                row.addWidget(btn)
                sl = qt.QSlider(qt.Qt.Horizontal)
                sl.setRange(0, 100)
                sl.setEnabled(bool(enabled))
                sl.valueChanged.connect(on_slide)
                row.addWidget(sl)
                lbl = qt.QLabel("0%")
                lbl.setFixedWidth(34)
                row.addWidget(lbl)
                parent_layout.addLayout(row)
                return btn, sl, lbl

            def _cur_skull_id(self):
                return seg2.GetSegmentIdBySegmentName("Xương sọ (CT)") or seg2.GetSegmentIdBySegmentName("Xương sọ (MRI)") or skull_id

            def _cur_scalp_id(self):
                return seg2.GetSegmentIdBySegmentName("Da đầu 3D (Scalp)")

            def _cur_cam(self):
                return PRESET_CFG.get(self.current_preset, {}).get("camera", "surgeon_eye")

            def _panel_size(self, max_h):
                """(width, height) the panel needs now, measured from its current content.

                Measured on every tick: the first measure runs before Qt has applied the
                style sheet, so it came out short and the panel stayed shrunk (content
                scrolling inside) until a section was opened or the panel hidden and shown
                again, which looked like the panel jumping size (doctor, 2026-12-13).
                """
                chrome_w = self.panel.width - self._scroll.viewport().width
                if not 0 < chrome_w < PANEL_WIDTH // 2:
                    chrome_w = 30  # not laid out yet
                needed_w = max(
                    int(self.panel.minimumSizeHint.width()),
                    int(self._body_w.minimumSizeHint.width()) + chrome_w + 2,
                )
                width = max(PANEL_WIDTH, min(PANEL_MAX_WIDTH, needed_w))
                chrome_h = self.panel.height - self._scroll.viewport().height
                if not 40 < chrome_h < 260:
                    chrome_h = 100
                desired_h = int(self._body_w.sizeHint.height()) + chrome_h + 4
                return width, max(260, min(max_h, desired_h))

            def _reposition_overlays(self, force=False):
                if not self.mw:
                    return
                mw_w = self.mw.width
                mw_h = self.mw.height
                top_y = 14 if self.dedicated_mode else 72
                bot_m = 16 if self.dedicated_mode else 34
                right_m = 14
                max_h = max(320, mw_h - top_y - bot_m)
                try:
                    width, panel_h = self._panel_size(max_h)
                except Exception:
                    width, panel_h = self.panel.width, max_h
                # When 3D+2D widescreen is active, place floating panel on left edge of 3D view so right 2D MRI slices remain unobstructed
                if self.current_layout_key == "3D+2D":
                    px = 14 if self.dedicated_mode else 360
                else:
                    px = max(14, mw_w - width - right_m)
                geometry = (px, top_y, width, panel_h, mw_w, mw_h, self.panel_collapsed)
                if not force and geometry == self._last_geometry:
                    return
                self._last_geometry = geometry
                if width != self.panel.width:
                    self.panel.setFixedWidth(width)
                self.panel.setGeometry(px, top_y, width, panel_h)
                self.pill_btn.adjustSize()
                self.pill_btn.move(max(14, mw_w - self.pill_btn.width - right_m), top_y)
                self.hint_lbl.adjustSize()
                self.hint_lbl.move(14, max(40, mw_h - self.hint_lbl.height - (12 if self.dedicated_mode else 30)))
                if not self.panel_collapsed:
                    self.panel.raise_()
                else:
                    self.pill_btn.raise_()
                self.hint_lbl.raise_()

            def set_panel_collapsed(self, collapsed):
                self.panel_collapsed = bool(collapsed)
                self.panel.setVisible(not self.panel_collapsed)
                self.pill_btn.setVisible(self.panel_collapsed)
                self._reposition_overlays(force=True)

            def _apply_dedicated_chrome(self, dedicated):
                self.dedicated_mode = bool(dedicated)
                if self._saved_visible_toolbars is None:
                    self._saved_visible_toolbars = {
                        tb.objectName for tb in self.mw.findChildren("QToolBar") if tb.visible and tb.objectName
                    }
                    self._saved_visible_toolbars.add("NeuroQuickLaunchToolBar")
                try:
                    slicer.util.setDataProbeVisible(not dedicated)
                except Exception:
                    pass
                try:
                    slicer.util.setPythonConsoleVisible(False)
                except Exception:
                    pass
                try:
                    if self.mw.menuBar():
                        self.mw.menuBar().setVisible(not dedicated)
                    if self.mw.statusBar():
                        self.mw.statusBar().setVisible(not dedicated)
                except Exception:
                    pass
                for tb in self.mw.findChildren("QToolBar"):
                    if dedicated:
                        tb.setVisible(False)
                    else:
                        tb.setVisible((tb.objectName in self._saved_visible_toolbars) or (not self._saved_visible_toolbars))
                for d in self.mw.findChildren("QDockWidget"):
                    onm = d.objectName or ""
                    if onm in ("PanelDockWidget", "PythonConsoleDockWidget", "DICOMBrowserDockWidget", "ErrorLogDockWidget"):
                        d.setVisible((not dedicated) if onm == "PanelDockWidget" else False)
                self.btn_slicer_chrome.blockSignals(True)
                self.btn_slicer_chrome.setChecked(not dedicated)
                self.btn_slicer_chrome.blockSignals(False)
                self._reposition_overlays(force=True)

            def _on_slicer_chrome_toggled(self, show_slicer):
                self._apply_dedicated_chrome(not bool(show_slicer))

            def _on_open_new_case(self):
                self._apply_dedicated_chrome(False)
                slicer.util.selectModule("DICOM")

            def _on_open_tram_u_nao(self):
                self._apply_dedicated_chrome(False)
                self.set_viewer_layout("3D+2D")
                if slicer.app.moduleManager().module("TramUNao") is None:
                    for mod_file in (
                        os.path.join(SCRIPT_DIR, "TramUNao", "TramUNao.py"),
                        os.path.join(os.path.dirname(SCRIPT_DIR), "TramUNao.py"),
                    ):
                        if os.path.isfile(mod_file):
                            fm = slicer.app.moduleManager().factoryManager()
                            fm.registerModule(qt.QFileInfo(mod_file))
                            fm.loadModules(["TramUNao"])
                            break
                if slicer.app.moduleManager().module("TramUNao") is not None:
                    slicer.util.selectModule("TramUNao")
                    try:
                        widget = slicer.util.getModuleWidget("TramUNao")
                        if widget is not None and widget.floating_preference():
                            widget.open_floating()
                        else:
                            for d in self.mw.findChildren("QDockWidget"):
                                if d.objectName == "PanelDockWidget":
                                    d.setVisible(True)
                    except Exception:
                        for d in self.mw.findChildren("QDockWidget"):
                            if d.objectName == "PanelDockWidget":
                                d.setVisible(True)

            def set_viewer_layout(self, mode_key):
                self.current_layout_key = mode_key
                if mode_key == "3D":
                    ln.SetViewArrangement(ln.SlicerLayoutOneUp3DView)
                else:
                    ln.SetViewArrangement(ln.SlicerLayoutConventionalWidescreenView)
                self.btn_mode_3d.blockSignals(True)
                self.btn_mode_3d.setChecked(mode_key == "3D")
                self.btn_mode_3d.blockSignals(False)
                self.btn_mode_3d2d.blockSignals(True)
                self.btn_mode_3d2d.setChecked(mode_key == "3D+2D")
                self.btn_mode_3d2d.blockSignals(False)
                self._on_lighting_changed()
                self._reposition_overlays(force=True)

            def _on_lighting_changed(self, *_args):
                az = float(self.sl_light_azim.value)
                el = float(self.sl_light_elev.value)
                self.lbl_azim.setText(f"{int(round(az))}°")
                self.lbl_elev.setText(f"{int(round(el))}°")
                configure_surgical_3d_viewport(
                    ssao_on=self.btn_ssao.isChecked(),
                    perspective_on=self.btn_persp.isChecked(),
                    light_azim=az,
                    light_elev=el,
                )

            def select_preset(self, key):
                if self._recording:
                    return
                self.timer.stop()
                self.btn_play.setChecked(False)
                self.current_preset = key
                slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
                try:
                    apply_preset(key)
                    apply_clip_states(
                        red_on=bool(PRESET_CFG[key]["clip"]),
                        green_on=False,
                        yellow_on=False,
                        clip_sign=self.clip_sign,
                    )
                    look = apply_look(key)
                finally:
                    slicer.app.restoreOverrideCursor()
                self.btn_ssao.blockSignals(True)
                self.btn_ssao.setChecked(bool(look.get("ssao", True)))
                self.btn_ssao.blockSignals(False)
                if key in LOOK_CFG and self.current_layout_key != "3D":
                    self.set_viewer_layout("3D")  # also refreshes lighting and background
                else:
                    self._on_lighting_changed()
                if look.get("open_skull") and look_state.get("open_skull_shown") and self.sn_red:
                    self._syncing = True
                    self.sn_red.SetSliceOffset(float(look_state.get("open_skull_z", cz)))
                    self._syncing = False
                self.sync_ui_state(key)
                if look.get("real_cortex"):
                    if look_state.get("cortex_shown"):
                        self._media_status("Vỏ não dựng từ {source}.", source=_t_val(look_state["cortex_message"]))
                    else:
                        self._media_status("Vỏ não từ mặt nạ cũ. {note}", note=_t_val(look_state.get("cortex_message", "")))
                elif look.get("open_skull"):
                    if look_state.get("open_skull_shown"):
                        z_val = float(look_state.get("open_skull_z", cz))
                        if look.get("fiber_color") and bundle_nodes:
                            self.select_color_mode(look["fiber_color"])
                        self._media_status(
                            "Mở vòm sọ tại Z = {z} mm (kéo thanh Z ở Ánh sáng & Góc nhìn để nâng/hạ).",
                            z=f"{z_val:+.1f}",
                        )
                    else:
                        self._media_status(
                            look_state.get("open_skull_message") or 'Chưa có xương sọ 3D: dựng "Mạch máu, vỏ não, sọ" trước.',
                            error=True,
                        )
                else:
                    self._media_status("")  # look notes belong only to Não thật / Mở vòm sọ
                path_state["hidden_for_look"] = key in ("DauKinh", "NaoThat", "BoSoiU", "MoVomSo")
                if look.get("surgery"):
                    if look_state.get("surgery_shown"):
                        self._sync_open_slider()
                        self._surg_status("Các lớp: {layers}.", layers=_t_val(look_state["surgery_message"]))
                        self._on_pose_changed()  # camera of the chosen operating position
                        if custom_path_points() is not None:
                            refresh_custom_path()
                        qt.QTimer.singleShot(40, lambda: self._scroll.ensureWidgetVisible(
                            self.lbl_surg if self.lbl_surg.isVisible() else self.sl_bed, 0, 12
                        ))
                    else:
                        self._surg_status(look_state.get("surgery_message") or "Không dựng được các lớp.", error=True)
                else:
                    self.btn_pen.blockSignals(True)
                    self.btn_pen.setChecked(False)  # the pen went with the layers
                    self.btn_pen.blockSignals(False)
                    self._exit_path_view(restore_stage=False)
                    if path_state["hidden_for_look"]:
                        if path_state["actor"] is not None:
                            v_p, ren_p = _get_3d_view_and_renderer()
                            if ren_p is not None:
                                ren_p.RemoveActor(path_state["actor"])
                            path_state["actor"] = None
                            if v_p is not None:
                                v_p.forceRender()
                    elif custom_path_points() is not None and path_state["actor"] is None:
                        refresh_custom_path()
                    self._surg_status("")

            def select_color_mode(self, mode_key):
                self.color_mode = mode_key
                apply_color_mode(mode_key)
                for k, b in self.color_btns.items():
                    b.blockSignals(True)
                    b.setChecked(k == mode_key)
                    b.blockSignals(False)

            def sync_ui_state(self, active_key):
                for k, b in self.preset_btns.items():
                    b.blockSignals(True)
                    b.setChecked(k == active_key)
                    b.blockSignals(False)
                for sname, b in self.s3d_btns.items():
                    sn = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNode" + sname)
                    b.blockSignals(True)
                    b.setChecked(bool(sn and sn.GetSliceVisible()))
                    b.blockSignals(False)
                cstates = {
                    "Red": clipNode.GetRedSliceClipState() != clipNode.ClipOff,
                    "Green": clipNode.GetGreenSliceClipState() != clipNode.ClipOff,
                    "Yellow": clipNode.GetYellowSliceClipState() != clipNode.ClipOff,
                }
                clip_active = bool(disp2.GetClipping())
                for sname, b in self.clip_btns.items():
                    b.blockSignals(True)
                    b.setChecked(clip_active and cstates[sname])
                    b.blockSignals(False)
                for b, on in (
                    (self.btn_midcut, clip_active and cstates["Yellow"]),
                    (self.btn_glass, bool(look_state["glass"])),
                ):
                    b.blockSignals(True)
                    b.setChecked(bool(on))
                    b.blockSignals(False)

                cur_sk = self._cur_skull_id()
                cur_sc = self._cur_scalp_id()
                for btn, slider, lbl, sid in [
                    (self.btn_gyri, self.op_gyri, self.lbl_op_gyri, gyri_id),
                    (self.btn_skull, self.op_skull, self.lbl_op_skull, cur_sk),
                    (self.btn_scalp, self.op_scalp, self.lbl_op_scalp, cur_sc),
                ]:
                    vis = bool(sid and disp2.GetSegmentVisibility3D(sid) and disp2.GetSegmentVisibility(sid))
                    pct = int(round(disp2.GetSegmentOpacity3D(sid) * 100)) if vis else 0
                    btn.blockSignals(True)
                    btn.setChecked(vis)
                    btn.blockSignals(False)
                    slider.blockSignals(True)
                    slider.setValue(pct)
                    slider.blockSignals(False)
                    lbl.setText(f"{pct}%")

                for bid, b in self.bundle_btns.items():
                    fb = bundle_nodes.get(bid)
                    td = fb.GetTubeDisplayNode() if fb else None
                    ld = fb.GetLineDisplayNode() if fb else None
                    b.blockSignals(True)
                    b.setChecked(bool((td and td.GetVisibility()) or (ld and ld.GetVisibility())))
                    b.blockSignals(False)

                tum_vis = any(disp1.GetSegmentVisibility3D(s) and disp1.GetSegmentVisibility(s) for s in sids_tumor)
                self.btn_tumor.blockSignals(True)
                self.btn_tumor.setChecked(tum_vis)
                self.btn_tumor.blockSignals(False)

                hem_vis = any(disp1.GetSegmentVisibility3D(s) and disp1.GetSegmentVisibility(s) for s in sids_hem_nec)
                self.btn_hem_nec.blockSignals(True)
                self.btn_hem_nec.setChecked(hem_vis)
                self.btn_hem_nec.blockSignals(False)

                for btn, sid in [
                    (self.btn_edema, sid_edema),
                    (self.btn_vent, sid_vent),
                    (self.btn_art, sid_art),
                    (self.btn_vein, sid_vein),
                    (self.btn_resect, sid_resect),
                ]:
                    vis = bool(sid and disp1.GetSegmentVisibility3D(sid) and disp1.GetSegmentVisibility(sid))
                    btn.blockSignals(True)
                    btn.setChecked(vis)
                    btn.blockSignals(False)

                cur_flap = seg2.GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)")
                flap_vis = bool(cur_flap and disp2.GetSegmentVisibility3D(cur_flap) and disp2.GetSegmentVisibility(cur_flap))
                self.btn_flap.blockSignals(True)
                self.btn_flap.setChecked(flap_vis)
                self.btn_flap.blockSignals(False)

                p_vis = bool(probe_model and probe_model.GetDisplayNode() and probe_model.GetDisplayNode().GetVisibility())
                self.btn_probes.blockSignals(True)
                self.btn_probes.setChecked(p_vis)
                self.btn_probes.blockSignals(False)
                c_vis = bool(corridor_model and corridor_model.GetDisplayNode() and corridor_model.GetDisplayNode().GetVisibility())
                self.btn_corridor.blockSignals(True)
                self.btn_corridor.setChecked(c_vis)
                self.btn_corridor.blockSignals(False)
                self._sync_from_mrml(None, None)

            def _on_flap_toggled(self, chk):
                cur_flap = seg2.GetSegmentIdBySegmentName("Nắp sọ mở (Craniotomy)")
                if cur_flap:
                    disp2.SetSegmentVisibility3D(cur_flap, bool(chk))
                    disp2.SetSegmentVisibility(cur_flap, bool(chk))

            def _on_scalp_toggled(self, chk):
                cur_scalp = self._cur_scalp_id()
                if not cur_scalp and suite_mod is not None:
                    cur_scalp = suite_mod.ensure_scalp_segment(segNode2, t1c)
                    _refine_closed_surfaces_high_detail(segNode2)
                if cur_scalp:
                    self._toggle_seg2(cur_scalp, chk, self.op_scalp, 62)

            def _on_hem_nec_toggled(self, chk):
                if len(sids_hem_nec) == 0:
                    if chk:
                        self.btn_hem_nec.blockSignals(True)
                        self.btn_hem_nec.setChecked(False)
                        self.btn_hem_nec.blockSignals(False)
                        qt.QMessageBox.information(
                            self.mw,
                            _t("Không có xuất huyết / hoại tử trong u"),
                            _t(
                                "Ca chụp hiện tại là u thần kinh đệm không ngấm thuốc,\n"
                                "thể tích Xuất huyết trong u = 0,00 cm³ và Lõi hoại tử = 0,00 cm³ trên SWAN & T1+C."
                            ),
                        )
                    return
                self._toggle_seg1_list(sids_hem_nec, chk)

            def _on_craniotomy_resized(self):
                if suite_mod is None:
                    return
                rad_mm = float(self.sl_cran.value)
                e_pt, t_pt = _get_traj_endpoints(self._active_traj_node())
                suite_mod.apply_virtual_craniotomy(
                    segNode2,
                    t1c,
                    e_pt,
                    t_pt,
                    radius_mm=rad_mm,
                    show_flap=self.btn_flap.isChecked(),
                    open_scalp=True,
                )
                self.sync_ui_state(self.current_preset)

            def _on_probes_toggled(self, chk):
                if probe_model and probe_model.GetDisplayNode():
                    probe_model.GetDisplayNode().SetVisibility(bool(chk))
                    probe_model.GetDisplayNode().SetVisibility2D(bool(chk))
                for ln_t in traj_line_nodes:
                    if ln_t.GetDisplayNode():
                        ln_t.GetDisplayNode().SetVisibility(bool(chk))
                if contacts_fid and contacts_fid.GetDisplayNode():
                    contacts_fid.GetDisplayNode().SetVisibility(bool(chk))
                    contacts_fid.GetDisplayNode().SetVisibility2D(bool(chk))
                    contacts_fid.GetDisplayNode().SetVisibility3D(bool(chk))

            def _on_corridor_toggled(self, chk):
                if corridor_model and corridor_model.GetDisplayNode():
                    corridor_model.GetDisplayNode().SetVisibility(bool(chk))
                    corridor_model.GetDisplayNode().SetVisibility2D(bool(chk))

            def _populate_contacts_combo(self):
                self.cmb_contact.blockSignals(True)
                self.cmb_contact.clear()
                if contacts_fid is not None:
                    n_cp = contacts_fid.GetNumberOfControlPoints()
                    for ci in range(n_cp):
                        lbl = contacts_fid.GetNthControlPointLabel(ci)
                        desc = contacts_fid.GetNthControlPointDescription(ci) or ""
                        zone_short = desc.split("|")[-1].strip() if "|" in desc else desc
                        self.cmb_contact.addItem(f"{lbl} — {zone_short}" if zone_short else lbl)
                self.cmb_contact.blockSignals(False)

            def _on_contact_jump_selected(self, idx):
                if contacts_fid is None or idx < 0 or idx >= contacts_fid.GetNumberOfControlPoints():
                    return
                if self.current_layout_key == "3D":
                    self.set_viewer_layout("3D+2D")
                pos = [0.0, 0.0, 0.0]
                contacts_fid.GetNthControlPointPositionWorld(idx, pos)
                slicer.vtkMRMLSliceNode.JumpAllSlices(
                    slicer.mrmlScene,
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    slicer.vtkMRMLSliceNode.CenteredJumpSlice,
                )

            def _on_open_markups_seeg(self):
                self._apply_dedicated_chrome(False)
                self.set_viewer_layout("3D+2D")
                slicer.util.selectModule("Markups")
                if contacts_fid is not None:
                    try:
                        mw_mod = slicer.modules.markups.widgetRepresentation()
                        if mw_mod:
                            for cb in mw_mod.findChildren("qMRMLNodeComboBox"):
                                if cb.setCurrentNode(contacts_fid):
                                    break
                    except Exception:
                        pass

            def _active_traj_node(self):
                idx = self.cmb_traj.currentIndex
                if 0 <= idx < len(traj_line_nodes):
                    return traj_line_nodes[idx]
                return traj_line_nodes[0] if traj_line_nodes else None

            def _on_traj_selected(self, _idx):
                ln_t = self._active_traj_node()
                if ln_t is None:
                    return
                e_pt, t_pt = _get_traj_endpoints(ln_t)
                if corridor_model and suite_mod is not None:
                    corridor_model.SetAndObservePolyData(suite_mod._build_safety_corridor_polydata(e_pt, t_pt, 5.0))
                u_v = e_pt - t_pt
                u_v = u_v / max(1e-3, float(np.linalg.norm(u_v)))
                CAMERA_VIEWS["surgeon_eye"]["focal"] = (float(t_pt[0]), float(t_pt[1]), float(t_pt[2]))
                CAMERA_VIEWS["surgeon_eye"]["pos"] = tuple((t_pt + u_v * 255.0).tolist())
                if self.btn_probe_eye.isChecked() and suite_mod is not None:
                    suite_mod.apply_slice_oblique_along_trajectory(
                        e_pt, t_pt, depth_fraction=self.sl_depth.value / 100.0, enable=True
                    )

            def _on_place_traj_clicked(self):
                ln_t = self._active_traj_node()
                if ln_t is None:
                    return
                ln_t.RemoveAllControlPoints()
                sel_node = slicer.app.applicationLogic().GetSelectionNode()
                sel_node.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsLineNode")
                sel_node.SetActivePlaceNodeID(ln_t.GetID())
                inode = slicer.app.applicationLogic().GetInteractionNode()
                inode.SetPlaceModePersistence(0)
                inode.SetCurrentInteractionMode(inode.Place)

            def _on_probe_eye_toggled(self, chk):
                if suite_mod is None:
                    return
                if chk and self.current_layout_key == "3D":
                    self.set_viewer_layout("3D+2D")
                e_pt, t_pt = _get_traj_endpoints(self._active_traj_node())
                suite_mod.apply_slice_oblique_along_trajectory(
                    e_pt, t_pt, depth_fraction=self.sl_depth.value / 100.0, enable=bool(chk)
                )

            def _on_depth_changed(self, val):
                self.lbl_depth.setText(f"{val}%")
                if self.btn_probe_eye.isChecked() and suite_mod is not None:
                    e_pt, t_pt = _get_traj_endpoints(self._active_traj_node())
                    suite_mod.apply_slice_oblique_along_trajectory(
                        e_pt, t_pt, depth_fraction=float(val) / 100.0, enable=True
                    )

            def _on_export_stl(self):
                if suite_mod is None:
                    return
                files = suite_mod.export_surgical_stl_package(segNode1, segNode2)
                qt.QMessageBox.information(
                    self.mw,
                    _t("Xuất STL hoàn tất"),
                    _t_fmt(
                        "Đã xuất {count} tệp 3D STL vào:\n{folder}",
                        count=len(files),
                        folder=os.path.join(OUT_DIR, "surgical_stl"),
                    ),
                )

            def _toggle_seg1(self, sid, chk):
                if sid:
                    disp1.SetSegmentVisibility3D(sid, bool(chk))
                    disp1.SetSegmentVisibility(sid, bool(chk))

            def _toggle_seg1_list(self, sids, chk):
                for sid in sids:
                    if sid:
                        disp1.SetSegmentVisibility3D(sid, bool(chk))
                        disp1.SetSegmentVisibility(sid, bool(chk))

            def _toggle_seg2(self, sid, chk, slider=None, default_pct=60):
                if not sid:
                    return
                disp2.SetSegmentVisibility3D(sid, bool(chk))
                disp2.SetSegmentVisibility(sid, bool(chk))
                if chk and disp2.GetSegmentOpacity3D(sid) < 0.05:
                    disp2.SetSegmentOpacity3D(sid, default_pct / 100.0)
                if slider is not None:
                    pct = int(round(disp2.GetSegmentOpacity3D(sid) * 100)) if chk else 0
                    slider.blockSignals(True)
                    slider.setValue(pct)
                    slider.blockSignals(False)
                    if slider == self.op_gyri:
                        self.lbl_op_gyri.setText(f"{pct}%")
                    elif slider == self.op_skull:
                        self.lbl_op_skull.setText(f"{pct}%")
                    elif slider == self.op_scalp:
                        self.lbl_op_scalp.setText(f"{pct}%")

            def _set_seg2_opacity(self, sid, pct):
                if not sid:
                    return
                vis = pct > 0
                disp2.SetSegmentVisibility3D(sid, vis)
                disp2.SetSegmentVisibility(sid, vis)
                if vis:
                    disp2.SetSegmentOpacity3D(sid, pct / 100.0)
                cur_sk = self._cur_skull_id()
                cur_sc = self._cur_scalp_id()
                if sid == gyri_id:
                    self.btn_gyri.blockSignals(True)
                    self.btn_gyri.setChecked(vis)
                    self.btn_gyri.blockSignals(False)
                    self.lbl_op_gyri.setText(f"{pct}%")
                elif sid == cur_sk:
                    self.btn_skull.blockSignals(True)
                    self.btn_skull.setChecked(vis)
                    self.btn_skull.blockSignals(False)
                    self.lbl_op_skull.setText(f"{pct}%")
                elif sid == cur_sc:
                    self.btn_scalp.blockSignals(True)
                    self.btn_scalp.setChecked(vis)
                    self.btn_scalp.blockSignals(False)
                    self.lbl_op_scalp.setText(f"{pct}%")

            def _toggle_bundle(self, bid, chk):
                fb = bundle_nodes.get(bid)
                if fb:
                    set_bundle_visibility(fb, chk, slice_2d_on=self.btn_tracts_2d.isChecked())

            def _set_all_bundles(self, on):
                for bid, fb in bundle_nodes.items():
                    set_bundle_visibility(fb, on, slice_2d_on=self.btn_tracts_2d.isChecked())
                    b = self.bundle_btns.get(bid)
                    if b:
                        b.blockSignals(True)
                        b.setChecked(bool(on))
                        b.blockSignals(False)

            def _on_2d_tracts_toggled(self, on):
                for bid, fb in bundle_nodes.items():
                    td = fb.GetTubeDisplayNode()
                    ld = fb.GetLineDisplayNode()
                    if ld:
                        ld.SetVisibility2D(bool(on and td and td.GetVisibility()))

            def _on_roi_toggled(self, on):
                if roi_node is None:
                    return
                dn = roi_node.GetDisplayNode()
                if dn:
                    dn.SetVisibility(bool(on))
                for fb in bundle_nodes.values():
                    fb.SetSelectWithMarkups(bool(on))
                if all_ukf_node is not None and self.btn_whole_ukf.isChecked():
                    all_ukf_node.SetSelectWithMarkups(bool(on))

            def _on_whole_ukf_toggled(self, on):
                if all_ukf_node is None:
                    return
                set_bundle_visibility(all_ukf_node, on, slice_2d_on=self.btn_tracts_2d.isChecked())
                all_ukf_node.SetSelectWithMarkups(bool(on and self.btn_roi.isChecked()))

            def _on_radius_changed(self, val):
                rad = float(val) / 10.0
                for fb in bundle_nodes.values():
                    td = fb.GetTubeDisplayNode()
                    if td:
                        td.SetTubeRadius(rad)

            def _show_stats_dialog(self):
                if tract_report is None and seg_report is None and plan_report is None:
                    return
                if self._stats_dialog is None:
                    dlg = qt.QDialog(self.mw)
                    dlg.setWindowTitle("Bảng số liệu Phẫu thuật: U, Phù, Mạch máu, Mở sọ, Tiếp điểm SEEG & Bó sợi HCP842")
                    dlg.resize(1040, 680)
                    lay = qt.QVBoxLayout(dlg)
                    tr = tract_report or {}
                    sr = seg_report or {}
                    pr = plan_report or {}
                    asym = tr.get("cst_fa_asymmetry_pct")
                    b0r = tr.get("b0_to_t1c_rigid", {})
                    d_art = sr.get("min_dist_tumor_artery_mm", "—")
                    d_vein = sr.get("min_dist_tumor_vein_mm", "—")
                    cran = pr.get("craniotomy", {})
                    resect_v = pr.get("epilepsy_resection_shell_8mm_cm3", "—")
                    vols_d = sr.get("volumes_cm3", {})
                    info_lbl = qt.QLabel(
                        f"U không ngấm: {vols_d.get('U không ngấm thuốc (T1-/FLAIR+)', 0.0)} cm³ | "
                        f"Phù quanh u: {vols_d.get('Phù não quanh u (FLAIR)', 0.0)} cm³ | "
                        f"U ngấm thuốc: {vols_d.get('U ngấm thuốc (T1+C)', 0.0)} cm³ | "
                        f"Xuất huyết/Hoại tử: {vols_d.get('Xuất huyết trong u', 0.0)} / {vols_d.get('Lõi hoại tử', 0.0)} cm³ | "
                        f"Vỏ cắt EZ +8mm: {resect_v} cm³\n"
                        f"Tổng sợi UKF: {tr.get('ukf_total_fibers', 0)} | "
                        f"b0->T1+C: dịch {b0r.get('translation_ras_mm')} mm, xoay {b0r.get('total_rot_deg')}° | "
                        f"Bất đối xứng FA1 CST: {asym}% | "
                        f"U->Động mạch: {d_art} mm | U->Tĩnh mạch: {d_vein} mm | "
                        f"Mở sọ R={cran.get('craniotomy_radius_mm', '—')}mm (Nắp sọ {cran.get('bone_flap_cm3', '—')} cm³)"
                    )
                    lay.addWidget(info_lbl)

                    if pr.get("trajectories"):
                        lay.addWidget(qt.QLabel("1. Đường sinh thiết & Điện cực sâu SEEG Dixi D08 (pitch 3.5 mm, khoảng cách an toàn sTP -> iTP -> dTP):"))
                        tbl_t = qt.QTableWidget()
                        t_cols = ["Mã", "Hướng kim / Điện cực", "Số cực", "Dài (mm)", "Góc sọ (°)", "Cách ĐM (mm)", "Cách TM (mm)", "Cách Não thất (mm)", "Cách Bó sợi (mm)", "Bó gần nhất", "Đánh giá"]
                        tbl_t.setColumnCount(len(t_cols))
                        tbl_t.setHorizontalHeaderLabels(t_cols)
                        t_rows = pr.get("trajectories", [])
                        tbl_t.setRowCount(len(t_rows))
                        for ri, r_t in enumerate(t_rows):
                            t_vals = [
                                r_t.get("id", ""),
                                r_t.get("name", ""),
                                r_t.get("n_contacts_dixi_35mm", "—"),
                                r_t.get("length_mm", "—"),
                                r_t.get("skull_angle_deg", "—"),
                                r_t.get("min_dist_artery_mm", "—"),
                                r_t.get("min_dist_vein_mm", "—"),
                                r_t.get("min_dist_ventricle_mm", "—"),
                                r_t.get("min_dist_tract_mm", "—"),
                                r_t.get("nearest_tract", "—"),
                                r_t.get("safety_status", ""),
                            ]
                            for ci, v in enumerate(t_vals):
                                tbl_t.setItem(ri, ci, qt.QTableWidgetItem(str("—" if v is None else v)))
                        tbl_t.resizeColumnsToContents()
                        tbl_t.setMaximumHeight(135)
                        lay.addWidget(tbl_t)

                    if pr.get("seeg_contacts"):
                        lay.addWidget(qt.QLabel("2. Danh sách tiếp điểm SEEG (A'_1..N, B'_1..N, C'_1..N — phân vùng 7 Zones: dTP Lõi u / iTP EZ +8mm / sTP Vỏ não):"))
                        tbl_c = qt.QTableWidget()
                        c_cols = ["Tiếp điểm", "Điện cực", "Phân vùng giải phẫu / 7 Zones (dTP -> iTP -> sTP)", "Tọa độ R (mm)", "Tọa độ A (mm)", "Tọa độ S (mm)"]
                        tbl_c.setColumnCount(len(c_cols))
                        tbl_c.setHorizontalHeaderLabels(c_cols)
                        c_rows = pr.get("seeg_contacts", [])
                        tbl_c.setRowCount(len(c_rows))
                        for ri, rc in enumerate(c_rows):
                            ras_c = rc.get("ras", [0, 0, 0])
                            c_vals = [rc.get("contact", ""), rc.get("electrode", ""), rc.get("zone", ""), ras_c[0], ras_c[1], ras_c[2]]
                            for ci, v in enumerate(c_vals):
                                tbl_c.setItem(ri, ci, qt.QTableWidgetItem(str(v)))
                        tbl_c.resizeColumnsToContents()
                        tbl_c.setMaximumHeight(165)
                        lay.addWidget(tbl_c)

                    lay.addWidget(qt.QLabel("3. Thông số 12 bó sợi chất trắng HCP842 (UKF 2-Tensor + FreeWater):"))
                    tbl = qt.QTableWidget()
                    cols = ["Bó sợi", "Tên giải phẫu", "Số sợi", "Dài TB (mm)", "FA1", "FA2", "FreeWater", "Min U (mm)", "P5 U (mm)", "Min Phù (mm)", "Trong vỏ 5mm"]
                    tbl.setColumnCount(len(cols))
                    tbl.setHorizontalHeaderLabels(cols)
                    rows = tr.get("bundles", [])
                    tbl.setRowCount(len(rows))
                    for ri, rec in enumerate(rows):
                        vals = [
                            rec.get("id", ""),
                            rec.get("label_vi", ""),
                            rec.get("fibers", 0),
                            rec.get("mean_len_mm", ""),
                            rec.get("fa1_mean", "—"),
                            rec.get("fa2_mean", "—"),
                            rec.get("freewater_mean", "—"),
                            rec.get("min_dist_tumor_mm", rec.get("min_dist_enh_mm", "—")),
                            rec.get("p5_dist_tumor_mm", rec.get("p5_dist_enh_mm", "—")),
                            rec.get("min_dist_edema_mm", "—"),
                            rec.get("fibers_within_5mm_tumor", rec.get("fibers_within_5mm_enh", 0)),
                        ]
                        for ci, v in enumerate(vals):
                            tbl.setItem(ri, ci, qt.QTableWidgetItem(str("—" if v is None else v)))
                    tbl.resizeColumnsToContents()
                    lay.addWidget(tbl)
                    if ui_text is not None:
                        ui_text.register_root(dlg)
                        tbl.resizeColumnsToContents()
                    self._stats_dialog = dlg
                self._stats_dialog.show()
                self._stats_dialog.raise_()

            def _sync_from_mrml(self, _caller, _ev):
                if self._syncing or not self.sn_red:
                    return
                self._syncing = True
                off = float(self.sn_red.GetSliceOffset())
                self.ax_slider.blockSignals(True)
                self.ax_slider.setValue(int(round(off * 10)))
                self.ax_slider.blockSignals(False)
                self.lbl_z.setText(f"{off:+.1f}")
                self._syncing = False
                if self.current_preset == "MoVomSo" and look_state.get("open_skull_shown"):
                    prev_z = look_state.get("open_skull_z")
                    if prev_z is None or abs(off - float(prev_z)) > 1e-3:
                        update_open_skull_cut(off, keep_below=look_state.get("open_skull_below", True))
                    self._media_status(
                        "Mở vòm sọ tại Z = {z} mm (kéo thanh Z ở Ánh sáng & Góc nhìn để nâng/hạ).",
                        z=f"{off:+.1f}",
                    )

            def _on_slider_changed(self, val):
                if self._syncing or not self.sn_red:
                    return
                self.sn_red.SetSliceOffset(val / 10.0)

            def _on_play_toggled(self, on):
                _set_text(self.btn_play, "Dừng" if on else "Chạy", context="play")
                if on:
                    if not any(b.isChecked() for b in self.s3d_btns.values()):
                        self.s3d_btns["Red"].setChecked(True)
                    self.timer.start()
                else:
                    self.timer.stop()

            def _on_tick(self):
                cur = float(self.sn_red.GetSliceOffset())
                nxt = cur + self.step_dir * self.z_step * 2.0
                if nxt >= self.z_max:
                    nxt = self.z_max
                    self.step_dir = -1
                elif nxt <= self.z_min:
                    nxt = self.z_min
                    self.step_dir = 1
                self.sn_red.SetSliceOffset(nxt)

            def _toggle_slice_3d(self, sname, chk):
                sn = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNode" + sname)
                if sn:
                    sn.SetSliceVisible(bool(chk))

            def _sync_clip_from_btns(self):
                apply_clip_states(
                    red_on=self.clip_btns["Red"].isChecked(),
                    green_on=self.clip_btns["Green"].isChecked(),
                    yellow_on=self.clip_btns["Yellow"].isChecked(),
                    clip_sign=self.clip_sign,
                )
                self.btn_midcut.blockSignals(True)
                self.btn_midcut.setChecked(self.clip_btns["Yellow"].isChecked())
                self.btn_midcut.blockSignals(False)
                set_cortex_cut(self.clip_btns["Yellow"].isChecked(), self.clip_sign)

            # --- Ảnh & Video 3D
            def _media_status(self, text, *args, error=False, **kwargs):
                _set_text(self.lbl_media, text, *args, **kwargs)
                self.lbl_media.setStyleSheet("QLabel { color: #ff8a80; }" if error else "")
                self.lbl_media.setVisible(bool(text))
                qt.QTimer.singleShot(0, lambda: self._reposition_overlays(force=True))

            def _on_glass_toggled(self, on):
                slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
                try:
                    layers = set_glass_head(bool(on))
                finally:
                    slicer.app.restoreOverrideCursor()
                if on and layers == 0:
                    self.btn_glass.blockSignals(True)
                    self.btn_glass.setChecked(False)
                    self.btn_glass.blockSignals(False)
                    self._media_status("Chưa có da đầu, xương sọ hay vỏ não 3D để vẽ kính.", error=True)

            def _on_midcut_toggled(self, on):
                if on:
                    sn_y = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceNodeYellow")
                    if sn_y:
                        sn_y.SetSliceOffset(midline_sagittal_offset())
                for sname, b in self.clip_btns.items():
                    b.blockSignals(True)
                    b.setChecked(bool(on) and sname == "Yellow")
                    b.blockSignals(False)
                self._sync_clip_from_btns()

            def _on_rotate_toggled(self, on):
                if on:
                    self.rot_timer.start()
                else:
                    self.rot_timer.stop()

            def _on_rotate_tick(self):
                v, ren = _get_3d_view_and_renderer()
                if v is None or ren is None:
                    return
                cam = ren.GetActiveCamera()
                cam.Azimuth(1.0)
                cam.OrthogonalizeViewUp()
                ren.ResetCameraClippingRange()
                v.forceRender()

            def _on_save_picture(self):
                v, _ren = _get_3d_view_and_renderer()
                if v is None or scene_media is None:
                    return
                try:
                    path = scene_media.output_path(MEDIA_DIR, "3D_view", "png")
                    scene_media.save_picture(v.renderWindow(), path, render=v.forceRender)
                except Exception as exc:
                    self._media_status("Không lưu được ảnh: {err}", err=exc, error=True)
                    return
                self._media_status("Đã lưu ảnh: {name}", name=os.path.basename(path))

            def _on_video_clicked(self):
                if self._recording:
                    self._cancel_recording = True
                    return
                v, ren = _get_3d_view_and_renderer()
                if v is None or ren is None or scene_media is None:
                    return
                ffmpeg = _ffmpeg_path(scene_media)
                if not ffmpeg:
                    self._media_status(
                        "Không tìm thấy ffmpeg. Đặt đường dẫn ffmpeg trong mô-đun Screen Capture của Slicer.", error=True)
                    return
                seconds = VIDEO_SECONDS[max(0, self.cmb_video_secs.currentIndex)]
                path = scene_media.output_path(MEDIA_DIR, "3D_turntable", "mp4")
                was_rotating = self.btn_rotate.isChecked()
                self.btn_rotate.setChecked(False)
                self._recording = True
                self._cancel_recording = False
                _set_text(self.btn_video, "Dừng")
                locked = (self.btn_picture, self.cmb_video_secs, self.btn_rotate)
                for w in locked:
                    w.setEnabled(False)

                def progress(i, n):
                    if i == 1 or i % 5 == 0 or i == n:
                        self._media_status("Đang ghi video: khung {i}/{n}", i=i, n=n)
                        slicer.app.processEvents()
                    return not self._cancel_recording

                try:
                    info = scene_media.record_turntable(
                        v.renderWindow(), ren, path, ffmpeg, seconds=seconds, render=v.forceRender, progress=progress)
                except Exception as exc:
                    self._media_status("Không ghi được video: {err}", err=exc, error=True)
                else:
                    if info["cancelled"]:
                        self._media_status("Đã dừng ghi video, không lưu tệp.")
                    else:
                        self._media_status("Đã lưu video {secs} giây: {name}", secs=seconds, name=os.path.basename(path))
                finally:
                    self._recording = False
                    _set_text(self.btn_video, "Video")
                    for w in locked:
                        w.setEnabled(True)
                    if was_rotating:
                        self.btn_rotate.setChecked(True)

            def _on_open_media_dir(self):
                os.makedirs(MEDIA_DIR, exist_ok=True)
                qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(MEDIA_DIR))

            # --- Mổ 3D
            def _surg_status(self, text, *args, error=False, **kwargs):
                _set_text(self.lbl_surg, text, *args, **kwargs)
                self.lbl_surg.setStyleSheet("QLabel { color: #ff8a80; }" if error else "")
                self.lbl_surg.setVisible(bool(text))

                def _after():
                    self._reposition_overlays(force=True)
                    if self.lbl_surg.isVisible():
                        self._scroll.ensureWidgetVisible(self.lbl_surg, 0, 12)

                qt.QTimer.singleShot(0, _after)

            # -- custom path
            def _exit_path_view(self, restore_stage=True):
                was_view = bool(path_state["view"] or self.btn_path_view.isChecked())
                path_state["view"] = False
                if self.btn_path_view.isChecked():
                    self.btn_path_view.blockSignals(True)
                    self.btn_path_view.setChecked(False)
                    self.btn_path_view.blockSignals(False)
                if was_view and restore_stage and surg_state["shown"]:
                    set_surgery_stage(self.btn_table.isChecked())
                return was_view

            def _on_path_draw(self):
                """Two clicks with Slicer's markups: entry on the scalp, target in the tumour."""
                if surgery is None:
                    return
                self.btn_pen.setChecked(False)  # the pen would swallow the clicks
                node = custom_path_node(create=True)
                node.RemoveAllControlPoints()
                sel = slicer.app.applicationLogic().GetSelectionNode()
                sel.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsLineNode")
                sel.SetActivePlaceNodeID(node.GetID())
                inode = slicer.app.applicationLogic().GetInteractionNode()
                inode.SetPlaceModePersistence(0)
                inode.SetCurrentInteractionMode(inode.Place)
                self._path_draw_hint = True
                self._surg_status("Bấm điểm vào trên da đầu rồi điểm đích trong u, trên khung 3D hoặc lát cắt. "
                                  "Kéo hai điểm để sửa đường.")

            def _on_corridor_size(self, idx):
                if surgery is None:
                    return
                sizes = surgery.CORRIDOR_SIZES_MM
                path_state["diameter"] = float(sizes[max(0, min(len(sizes) - 1, int(idx)))])
                refresh_custom_path()

            def _on_path_view_toggled(self, on):
                if on:
                    if custom_path_points() is None:
                        path_state["view"] = False
                        self.btn_path_view.blockSignals(True)
                        self.btn_path_view.setChecked(False)
                        self.btn_path_view.blockSignals(False)
                        self._surg_status("Chưa có đường mổ: bấm Vẽ trước.", error=True)
                        return
                    path_state["view"] = True
                    # The head clamp stood between the camera and a lateral entry.
                    set_surgery_stage(False)
                    refresh_custom_path()
                else:
                    path_state["view"] = False
                    set_surgery_stage(self.btn_table.isChecked())
                    if surg_state["shown"]:
                        self._on_pose_changed()  # back to the operating-position camera

            def _on_path_clear(self):
                inode = slicer.app.applicationLogic().GetInteractionNode()
                if inode is not None and inode.GetCurrentInteractionMode() == inode.Place:
                    inode.SetCurrentInteractionMode(inode.ViewTransform)
                if getattr(self, "_path_draw_hint", False):
                    self._path_draw_hint = False
                    self._surg_status("")
                was_view = self._exit_path_view(restore_stage=True)
                node = custom_path_node()
                if node is not None:
                    node.RemoveAllControlPoints()
                refresh_custom_path()
                if was_view and surg_state["shown"]:
                    self._on_pose_changed()

            def _render_path(self):
                """The clearance lines under the path row (rebuilt on a language switch too)."""
                if getattr(self, "_torn_down", False):
                    return
                length = path_state["length"]
                if not length:
                    self.lbl_path.setText("")
                    self.lbl_path.setVisible(False)
                    return
                if getattr(self, "_path_draw_hint", False):
                    self._path_draw_hint = False
                    self._surg_status("")
                rows = path_state["rows"]
                lines = [_t_fmt("Đường mổ {length} mm, ống Ø {diameter} mm.",
                                length=f"{length:.0f}", diameter=f"{path_state['diameter']:.0f}")]
                for row in rows[:4]:
                    name, gap, depth = _t_val(row["name"]), f"{row['clearance_mm']:.1f}", f"{row['depth_mm']:.0f}"
                    if row["status"] == "inside":
                        lines.append(_t_fmt("{name}: chạm ống, sâu {depth} mm", name=name, depth=depth))
                    elif row["status"] == "near":
                        lines.append(_t_fmt("{name}: cách ống {gap} mm, sâu {depth} mm", name=name, gap=gap, depth=depth))
                    else:
                        lines.append(_t_fmt("{name}: cách ống {gap} mm", name=name, gap=gap))
                if not rows:
                    lines.append(_t("Chưa có mạch máu, não thất hay bó sợi để đo."))
                else:
                    near = f"{surgery.NEAR_MM:.0f}" if surgery is not None else "3"
                    lines.append(_t_fmt("Đỏ: chạm ống. Vàng: cách ống ≤ {near} mm.", near=near))
                status = surgery.path_status(rows) if surgery is not None else "clear"
                colour = {"inside": "#ff8a80", "near": "#f2c26b", "clear": "#7ee2a8"}[status]
                self.lbl_path.setStyleSheet("QLabel { color: %s; }" % colour)
                self.lbl_path.setText("\n".join(lines))
                self.lbl_path.setVisible(True)

                def _after():
                    self._reposition_overlays(force=True)
                    target_lbl = self.lbl_surg if self.lbl_surg.isVisible() else self.lbl_path
                    if target_lbl.isVisible():
                        self._scroll.ensureWidgetVisible(target_lbl, 0, 12)

                qt.QTimer.singleShot(0, _after)

            def _enter_surgery(self):
                """Switch to "Cảnh mổ" (building the layers the first time). True when they are shown."""
                if self.current_preset != "MoLop" or not surg_state["shown"]:
                    self.select_preset("MoLop")
                return bool(surg_state["shown"])

            def _sync_open_slider(self):
                cut = surg_state["cut"]
                if cut is None:
                    return
                self.sl_open.blockSignals(True)
                self.sl_open.setRange(0, len(cut.ordered()))
                self.sl_open.setValue(cut.open_level)
                self.sl_open.blockSignals(False)
                _set_text(self.lbl_open, cut.opened_label())

            def _pose_args(self):
                keys = surgery.POSITION_KEYS if surgery is not None else ("supine",)
                position = keys[max(0, min(len(keys) - 1, self.cmb_position.currentIndex))]
                bed = 0.0 if position == "sitting" else float(self.sl_bed.value)
                return position, float(self.sl_turn.value), float(self.sl_flex.value), float(self.sl_tilt.value), bed

            def _pose_labels(self):
                turn, flex, tilt, bed = self.sl_turn.value, self.sl_flex.value, self.sl_tilt.value, self.sl_bed.value
                keys = surgery.POSITION_KEYS if surgery is not None else ("supine",)
                position = keys[max(0, min(len(keys) - 1, self.cmb_position.currentIndex))]
                is_sitting = position == "sitting"
                self.sl_bed.setEnabled(surgery is not None and not is_sitting)
                _set_text(self.lbl_turn, "Thẳng" if turn == 0 else f"{'Trái' if turn > 0 else 'Phải'} {abs(turn)}°")
                _set_text(self.lbl_flex, "Thẳng" if flex == 0 else f"{'Cúi' if flex > 0 else 'Ngửa'} {abs(flex)}°")
                _set_text(self.lbl_tilt, "Thẳng" if tilt == 0 else f"{'Trái' if tilt > 0 else 'Phải'} {abs(tilt)}°")
                _set_text(self.lbl_bed, "Phẳng" if (bed == 0 or is_sitting) else f"+{bed}°")

            def _set_pose_controls(self, position, turn_deg, flex_deg, tilt_deg, bed_deg):
                if surgery is None or position not in surgery.POSITION_KEYS:
                    return
                for w in (self.cmb_position, self.sl_turn, self.sl_flex, self.sl_tilt, self.sl_bed):
                    w.blockSignals(True)
                self.cmb_position.setCurrentIndex(surgery.POSITION_KEYS.index(position))
                self.sl_turn.setValue(int(round(turn_deg)))
                self.sl_flex.setValue(int(round(flex_deg)))
                self.sl_tilt.setValue(int(round(tilt_deg)))
                self.sl_bed.setValue(0 if position == "sitting" else int(round(bed_deg)))
                for w in (self.cmb_position, self.sl_turn, self.sl_flex, self.sl_tilt, self.sl_bed):
                    w.blockSignals(False)
                self._pose_labels()

            def _surgery_caption(self):
                if self.current_preset != "MoLop" or surgery is None:
                    return
                lines = [surgery.pose_label(*self._pose_args())]
                cut = surg_state["cut"]
                if cut is not None:
                    lines.append(cut.opened_label())
                    if cut.stroke_count():
                        lines.append(f"Bút gọt: {cut.stroke_count()} nhát")
                set_caption(lines)

            def _on_pose_changed(self, *_args):
                self._pose_labels()
                if self._recording or surgery is None:
                    return
                self._exit_path_view(restore_stage=True)
                if not getattr(self, "_applying_approach", False) and self.cmb_approach.currentIndex != 0:
                    self.cmb_approach.blockSignals(True)
                    self.cmb_approach.setCurrentIndex(0)
                    self.cmb_approach.blockSignals(False)
                apply_surgical_pose(*self._pose_args())
                self._surgery_caption()

            def _on_approach_selected(self, idx):
                if self._recording or surgery is None or idx <= 0 or idx >= len(surgery.APPROACH_PRESETS):
                    return
                _key, _lbl, pos_key, turn_d, flex_d, tilt_d, bed_d = surgery.APPROACH_PRESETS[idx]
                if not self._enter_surgery():
                    return
                self._applying_approach = True
                try:
                    self._exit_path_view(restore_stage=True)
                    self._set_pose_controls(pos_key, turn_d, flex_d, tilt_d, bed_d)
                    apply_surgical_pose(*self._pose_args())
                    self._surgery_caption()
                finally:
                    self._applying_approach = False

            def _on_auto_pose_clicked(self):
                if self._recording or surgery is None:
                    return
                if not self._enter_surgery():
                    return
                cut = surg_state["cut"]
                stage = surg_state["stage"]
                if cut is None or cut.entry is None or cut.target is None:
                    self._surg_status("Chưa có vị trí u để căn tư thế.", error=True)
                    return
                bed = max(15, int(self.sl_bed.value))
                head_c = stage.frame["center"] if stage is not None else None
                rec = surgery.suggest_pose_for_target(cut.entry, cut.target, head_center=head_c, bed_deg=bed)
                self.cmb_approach.blockSignals(True)
                self.cmb_approach.setCurrentIndex(0)
                self.cmb_approach.blockSignals(False)
                self._exit_path_view(restore_stage=True)
                self._set_pose_controls(
                    rec["position"], rec["turn_deg"], rec["flex_deg"], rec["tilt_deg"], rec["bed_deg"]
                )
                apply_surgical_pose(*self._pose_args())
                self._surgery_caption()
                self._surg_status(
                    "Gợi ý tư thế: đường từ u ra da lệch trục đứng {deg}°. Hợp với u vòm sọ; đường mổ khác chỉnh tay.",
                    deg=f"{rec['zenith_angle_deg']:.1f}")

            def _on_table_toggled(self, on):
                if self._recording or surgery is None:
                    return
                surg_state["stage_on"] = bool(on)
                if on:
                    if not self._enter_surgery():
                        self.btn_table.blockSignals(True)
                        self.btn_table.setChecked(False)
                        self.btn_table.blockSignals(False)
                        surg_state["stage_on"] = False
                        return
                    self._exit_path_view(restore_stage=False)
                    set_surgery_stage(True)
                    apply_surgical_pose(*self._pose_args())
                else:
                    if self.btn_full_body.isChecked():
                        self.btn_full_body.blockSignals(True)
                        self.btn_full_body.setChecked(False)
                        self.btn_full_body.blockSignals(False)
                        surg_state["full_body"] = False
                    set_surgery_stage(False)
                    if surg_state["shown"]:
                        apply_surgical_pose(*self._pose_args())

            def _on_full_body_toggled(self, on):
                if self._recording or surgery is None:
                    return
                if on:
                    if not self._enter_surgery():
                        self.btn_full_body.blockSignals(True)
                        self.btn_full_body.setChecked(False)
                        self.btn_full_body.blockSignals(False)
                        return
                    if not surg_state["stage_on"]:
                        surg_state["stage_on"] = True
                        self.btn_table.blockSignals(True)
                        self.btn_table.setChecked(True)
                        self.btn_table.blockSignals(False)
                        set_surgery_stage(True)
                    self._exit_path_view(restore_stage=True)
                surg_state["full_body"] = bool(on)
                apply_surgical_pose(*self._pose_args())

            def _on_open_level(self, level):
                if self._recording:
                    return
                if not self._enter_surgery():
                    self.sl_open.blockSignals(True)
                    self.sl_open.setValue(0)
                    self.sl_open.blockSignals(False)
                    return
                cut = surg_state["cut"]
                cut.set_opening(int(level), window_mm=float(self.sl_window.value))
                refresh_cut_later()
                _set_text(self.lbl_open, cut.opened_label())
                self._surgery_caption()

            def _on_window_changed(self, mm):
                self.lbl_window.setText(f"{mm} mm")
                cut = surg_state["cut"]
                if cut is not None and surg_state["shown"] and cut.open_level > 0:
                    cut.set_opening(cut.open_level, window_mm=float(mm))
                    refresh_cut_later()

            def _on_pen_toggled(self, on):
                if on and not self._enter_surgery():
                    self.btn_pen.blockSignals(True)
                    self.btn_pen.setChecked(False)
                    self.btn_pen.blockSignals(False)
                    return
                active = set_pen(bool(on))
                if active:
                    self._surg_status("Bút gọt: bấm hoặc kéo chuột trái trên đầu để gọt từng lớp. Tắt bút để xoay.")
                elif on:
                    self._surg_status("Không bật được bút gọt.", error=True)
                else:
                    self._surg_status("")

            def _on_pen_size(self, idx):
                if surgery is not None:
                    surg_state["pen_mm"] = float(surgery.PEN_SIZES_MM[max(0, idx)])

            def _on_undo_cut(self):
                cut = surg_state["cut"]
                if cut is None or not cut.undo():
                    self._surg_status("Không còn nhát gọt nào để hoàn tác.")
                    return
                refresh_cut_later()

            def _on_clear_cut(self):
                cut = surg_state["cut"]
                if cut is None:
                    return
                cut.clear_pen()
                refresh_cut_later()

            # --- Dựng từng phần
            def _parts_status(self, text, *args, error=False, **kwargs):
                _set_text(self.lbl_parts, text, *args, **kwargs)
                self.lbl_parts.setStyleSheet("QLabel { color: #ff8a80; }" if error else "")
                self.lbl_parts.setVisible(bool(text))
                qt.QTimer.singleShot(0, lambda: self._reposition_overlays(force=True))

            def _rebuild_later(self):
                # After this slot returns: the rebuild tears this panel down.
                qt.QTimer.singleShot(0, rebuild_viewer)

            def _on_build_part(self, key):
                if self._recording:
                    return
                if key == "U":
                    # The AI tumour lives in TramUNao step 3; "Cập nhật 3D" brings it in here.
                    self._on_open_tram_u_nao()
                    try:
                        widget = slicer.util.getModuleWidget("TramUNao")
                        if widget is not None and widget.floating_active():
                            widget.wizard.go_to(2)
                    except Exception:
                        pass
                    return
                label = next(lbl for k, lbl, _b, _h in BUILD_PARTS if k == key)
                self._parts_status("Đang dựng: {part} (có thể mất vài phút)...", part=_t_val(label))
                slicer.app.processEvents()
                slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
                try:
                    if key == "PLAN":
                        if suite_mod is None:
                            raise RuntimeError(_t("Không thấy 03_surgical_planning_suite.py"))
                        suite_mod.build_surgical_plan()
                    else:
                        script, module_name, entry = PART_SCRIPTS[key]
                        if not os.path.isfile(os.path.join(SCRIPT_DIR, script)):
                            raise RuntimeError(_t_fmt("Không thấy {name}", name=script))
                        _run_module_entry(script, module_name, entry)
                except Exception as exc:
                    traceback.print_exc()
                    self._parts_status("Không dựng được {part}: {err}", part=_t_val(label), err=exc, error=True)
                    return
                finally:
                    slicer.app.restoreOverrideCursor()
                self._parts_status("Đã dựng xong: {part}. Đang cập nhật cảnh 3D...", part=_t_val(label))
                self._rebuild_later()

            def _flip_clip(self):
                if self.current_preset == "MoVomSo" and look_state.get("open_skull_shown"):
                    keep_below = not bool(look_state.get("open_skull_below", True))
                    z_cur = float(self.sn_red.GetSliceOffset()) if self.sn_red else float(look_state.get("open_skull_z", cz))
                    update_open_skull_cut(z_cur, keep_below=keep_below)
                    return
                self.clip_sign = (
                    clipNode.ClipPositiveSpace
                    if self.clip_sign == clipNode.ClipNegativeSpace
                    else clipNode.ClipNegativeSpace
                )
                if not any(b.isChecked() for b in self.clip_btns.values()):
                    self.clip_btns["Red"].setChecked(True)
                else:
                    self._sync_clip_from_btns()

            def teardown(self):
                self._torn_down = True  # a language switch must not draw on the next panel's view
                self.timer.stop()
                self.pos_timer.stop()
                self.rot_timer.stop()
                try:
                    # Glass and caption are plain VTK actors on the shared renderer: remove them.
                    set_glass_head(False)
                    set_real_cortex(False)
                    set_open_skull(False)
                    surg_state["on_change"] = None  # this panel's widgets are about to go
                    path_state["on_change"] = None
                    remove_custom_path_actor()  # the line node itself stays in the scene
                    set_surgery_layers(False)  # also takes the pen's mouse observers off
                    set_caption([])
                    _set_segment_overrides([])
                    _set_bundle_opacity({})
                except Exception:
                    pass
                if self._stats_dialog is not None:
                    self._stats_dialog.close()
                if self.sn_red and self.obs_tag is not None:
                    self.sn_red.RemoveObserver(self.obs_tag)
                for w_del in (self.panel, self.pill_btn, self.hint_lbl, self.shortcut_n):
                    try:
                        w_del.deleteLater()
                    except Exception:
                        pass

        for old_attr in ("_tumor3dPanel", "_brainTumor3DPanel"):
            old_p = getattr(slicer, old_attr, None)
            if old_p is not None:
                try:
                    old_p.teardown()
                except Exception:
                    pass
        mw_clean = slicer.util.mainWindow()
        for d in mw_clean.findChildren("QDockWidget"):
            if d.objectName == "Tumor3DControlDock":
                mw_clean.removeDockWidget(d)
                d.deleteLater()
        for child in mw_clean.findChildren("QWidget"):
            if child.objectName in ("Neuro3DFloatingPanel", "Neuro3DCollapsePill", "Neuro3DHintBadge"):
                child.hide()
                child.deleteLater()

        slicer._tumor3dPanel = Neuro3DFloatingPanel()
    else:
        apply_preset("CuaSoMo")

    stats_out["elapsed_s"] = round(time.time() - t0, 2)
    # Bind ASCII storage paths on Vietnamese-named nodes so File->Save (.mrb/.mrml) never emits unescaped '&' or signed-%ff
    for nd, ascii_fn in [
        (segNode1, "seg_tumor_vessels.seg.nrrd"),
        (segNode2, "seg_gyri_skull.seg.nrrd"),
        (roi_node, "roi_peritumoral.mrk.json"),
        (contacts_fid, "seeg_contacts.mrk.json"),
    ]:
        if nd is None:
            continue
        st = nd.GetStorageNode()
        cur_fn = (st.GetFileName() or "") if st is not None else ""
        if (st is None) or (not cur_fn) or ("&" in cur_fn) or (not cur_fn.isascii()):
            slicer.util.saveNode(nd, os.path.join(OUT_DIR, ascii_fn))
    mrb_bundle = os.environ.get("SLICER_MRB_PATH") or os.path.join(OUT_DIR, "BrainTumor_3D_Scene.mrb")
    if os.environ.get("SLICER_SAVE_MRB", "0") == "1" and contacts_fid is not None:
        try:
            slicer.util.saveScene(mrb_bundle)
        except Exception:
            pass
    with open(os.path.join(OUT_DIR, "slicer_pro_views_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2, ensure_ascii=False)
    print("PRO_VIEWS_TRACTO_DONE", stats_out["elapsed_s"], "bundles=", len(bundle_nodes), flush=True)
    return stats_out


if __name__ == "__main__" or os.environ.get("SLICER_RUN_MAIN", "1") == "1":
    build_views_and_dock()
