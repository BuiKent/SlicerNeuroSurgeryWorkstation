"""
Generalized Multi-Sequence Brain Tumor, Vessels, Ventricles, Gyri & Skull Segmentation.

Pure 3D Slicer 5.12.4 implementation (no hardcoded IJK boxes, slice indices,
or scanner-specific intensity thresholds):
  - Role-based multi-sequence discovery (T1+C, T1, FLAIR, T2, TOF-MRA, SWAN, Phase, CT)
  - Fast 2mm-proxy BRAINSFit rigid registration -> T1+C + full-res transform application
  - Fast N4 bias-field correction (fitted at 2mm, applied via exp(logBiasField) at 1x)
  - MNI ICBM 2009a Affine + BSpline registration (shared cache with tractography)
    providing anatomy-grounded intracranial envelope, skull-base Z cut, and midline
  - Dual-phenotype tumor segmentation:
      * Enhancing / Hemorrhagic / Necrotic core (high-grade phenotype)
      * Non-enhancing FLAIR-hyperintense / T1-hypointense core (low-grade / diffuse)
      * Optional MarkupsFiducial tumor seed guidance ('TumorSeed' / 'F' / 'CC')
  - Two-layer intracranial vascular segmentation:
      * Intracranial Arteries from TOF-MRA (multi-scale Frangi Objectness + TOF Z-score)
      * Cortical Veins & Dural Sinuses from T1+C - T1 Frangi Objectness + SWAN deep veins
  - Cortical Gyri/Sulci & MRI/CT Skull stored in separated 2-node MRML architecture:
      * Node 1: 'U não 3D'
      * Node 2: 'Vỏ não & Xương sọ 3D' (ClipModels target)

Zero PII; runs in Slicer Python Console or headless via `--python-script`.
"""

import hashlib
import json
import math
import os
import time
import urllib.request

import numpy as np
from scipy.spatial import cKDTree
import SimpleITK as sitk
import sitkUtils
import slicer
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy


# ---------------------------------------------------------------------------
# Portable Configuration (env-overridable, zero PII)
# ---------------------------------------------------------------------------
OUT_DIR = os.environ.get("SLICER_OUTPUT_DIR") or os.path.join(
    os.path.expanduser("~"), "SlicerBrainTumor3D_out"
)
CACHE_DIR = os.environ.get("SLICER_TRACT_CACHE") or os.path.join(OUT_DIR, "tracto_cache")
MNI_DIR = os.environ.get("SLICER_MNI_DIR") or os.path.join(OUT_DIR, "mni_icbm2009a")
FORCE_RECOMPUTE = os.environ.get("SLICER_FORCE_RECOMPUTE", "0") == "1"

MNI_URLS = {
    "MNI152NLin2009aAsym_1mm_T1w.nii.gz": (
        "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009aAsym/"
        "tpl-MNI152NLin2009aAsym_res-1_T1w.nii.gz"
    ),
    "MNI152NLin2009aAsym_1mm_brainmask.nii.gz": (
        "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009aAsym/"
        "tpl-MNI152NLin2009aAsym_res-1_desc-brain_mask.nii.gz"
    ),
}


# ---------------------------------------------------------------------------
# Helpers: Node Discovery, DICOM Study Key, Resampling, Rigid Reg, N4
# ---------------------------------------------------------------------------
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


def _auto_fix_dwi_hijacked_scene():
    """If Slicer's DICOMDiffusionVolumePlugin hijacked structural MR series ('- as DWI Volume'), reload them as ScalarVolumes."""
    all_vols = list(slicer.util.getNodesByClass("vtkMRMLVolumeNode"))
    dwi_hijacked = [v for v in all_vols if "- as dwi volume" in (v.GetName() or "").lower()]
    clean_scalars = [
        v for v in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        if not v.IsA("vtkMRMLDiffusionWeightedVolumeNode")
        and not v.IsA("vtkMRMLLabelMapVolumeNode")
        and v.GetImageData() is not None
        and any(k in (v.GetName() or "").lower() for k in ("t1", "bravo", "mprage", "flair"))
    ]
    if clean_scalars or not dwi_hijacked:
        return
    db = slicer.dicomDatabase
    if not db or not db.isOpen:
        return
    study_uid = os.environ.get("SLICER_STUDY_UID", "").strip() or None
    if not study_uid:
        for v in dwi_hijacked:
            inst = (v.GetAttribute("DICOM.instanceUIDs") or "").strip().split()
            if inst:
                fp = db.fileForInstance(inst[0])
                if fp:
                    su = db.seriesForFile(fp)
                    if su:
                        study_uid = db.studyForSeries(su) or None
                        if study_uid:
                            break
    if not study_uid:
        return
    from DICOMLib import DICOMUtils
    for v in dwi_hijacked:
        slicer.mrmlScene.RemoveNode(v)
    bad_desc = ("localizer", "processed", "col:", "pjn:", "orig:", "adc", "eadc", "trace", "fa:", "b1000", "dwi", "dti")
    for suid in db.seriesForStudy(study_uid):
        desc = (db.descriptionForSeries(suid) or "").lower()
        if any(b in desc for b in bad_desc):
            continue
        files = db.filesForSeries(suid)
        if 15 <= len(files) <= 400:
            DICOMUtils.loadSeriesByUID([suid], enabledPluginClassNames=["DICOMScalarVolumePlugin"])


def find_volume_by_role(role):
    """Find best matching ScalarVolume by anatomical imaging role."""
    _auto_fix_dwi_hijacked_scene()
    vols = list(slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"))
    if not vols:
        return None
    # Reject DiffusionWeighted / LabelMap / Processed RGB / MIP / temporary nodes
    clean_vols = []
    for v in vols:
        if v.IsA("vtkMRMLDiffusionWeightedVolumeNode") or v.IsA("vtkMRMLLabelMapVolumeNode"):
            continue
        if v.GetName().startswith(("_", "DTI_", "patient_")):
            continue
        nl = v.GetName().lower()
        if any(bad in nl for bad in ("localizer", "processed", "col:", "pjn:", "key image", "screen save")):
            continue
        if v.GetImageData() is None:
            continue
        clean_vols.append(v)

    def pick_best(cands):
        if not cands:
            return None
        cands.sort(
            key=lambda v: (
                0 if "orig" in v.GetName().lower() else 1,
                int(np.prod(v.GetImageData().GetDimensions())),
            ),
            reverse=True,
        )
        return cands[0]

    # Priority 1: Honor the explicit role the clinician assigned in Step 1. MRML attribute
    # names are case-sensitive: TramUNao writes "TramUNao.Role" (capital R).
    role_attr_map = {
        "t1c": "T1C",
        "t1": "T1",
        "flair": "FLAIR",
        "t2": "T2",
        "tof": "TOF",
        "swan": "SWI",
        "ct": "CT",
    }
    wanted_attr = role_attr_map.get(role)
    if wanted_attr:
        tagged = [v for v in clean_vols if (v.GetAttribute("TramUNao.Role") or "").strip().upper() == wanted_attr]
        if tagged:
            return pick_best(tagged)

    if role == "t1c":
        found = pick_best([
            v for v in clean_vols
            if ("t1" in v.GetName().lower() or "bravo" in v.GetName().lower() or "mprage" in v.GetName().lower())
            and any(k in v.GetName().lower() for k in ("+c", "c+", "post", "gd", "gad", "contrast", " ce"))
            and "fs" not in v.GetName().lower()
        ]) or pick_best([
            v for v in clean_vols
            if ("t1" in v.GetName().lower()) and any(k in v.GetName().lower() for k in ("+c", "c+", "post", "gd", "gad"))
        ])
        if found is not None:
            return found
        # Fallback for generic / de-identified volumes (e.g. SampleData MRBrainTumor1): active Red background or largest scalar volume
        try:
            red_comp = slicer.mrmlScene.GetNodeByID("vtkMRMLSliceCompositeNodeRed")
            if red_comp and red_comp.GetBackgroundVolumeID():
                bg = slicer.mrmlScene.GetNodeByID(red_comp.GetBackgroundVolumeID())
                if bg in clean_vols:
                    return bg
        except Exception:
            pass
        return pick_best(clean_vols)
    if role == "t1":
        return pick_best([
            v for v in clean_vols
            if ("t1" in v.GetName().lower() or "bravo" in v.GetName().lower() or "mprage" in v.GetName().lower())
            and not any(k in v.GetName().lower() for k in ("+c", "c+", "post", "gd", "gad", "fs", "sub", "se "))
        ]) or pick_best([
            v for v in clean_vols
            if ("t1" in v.GetName().lower()) and not any(k in v.GetName().lower() for k in ("+c", "c+", "post", "sub"))
        ])
    if role == "flair":
        return pick_best([v for v in clean_vols if "flair" in v.GetName().lower() or "dark-fluid" in v.GetName().lower()])
    if role == "tof":
        return pick_best([v for v in clean_vols if "tof" in v.GetName().lower() or "mra" in v.GetName().lower()])
    if role == "swan_pha":
        return pick_best([
            v for v in clean_vols
            if ("pha" in v.GetName().lower() or "filt_pha" in v.GetName().lower())
            and ("swan" in v.GetName().lower() or "swi" in v.GetName().lower())
        ])
    if role == "swan":
        return pick_best([
            v for v in clean_vols
            if ("swan" in v.GetName().lower() or "swi" in v.GetName().lower())
            and ("pha" not in v.GetName().lower())
        ])
    if role == "t2":
        return pick_best([
            v for v in clean_vols
            if ("t2" in v.GetName().lower())
            and not any(k in v.GetName().lower() for k in ("flair", "swan", "swi", "dark-fluid"))
        ])
    if role == "ct":
        return pick_best([
            v for v in clean_vols
            if ("ct " in v.GetName().lower() or v.GetName().lower().startswith("ct"))
            and "mr" not in v.GetName().lower()
        ])
    return None


def get_study_cache_dir(t1c_node):
    """Return isolated PII-free per-study cache directory under CACHE_DIR."""
    if os.environ.get("SLICER_FLAT_CACHE", "0") == "1":
        os.makedirs(CACHE_DIR, exist_ok=True)
        return CACHE_DIR, None

    study_uid = os.environ.get("SLICER_STUDY_UID", "").strip() or None
    if study_uid is None and t1c_node is not None:
        inst_attr = t1c_node.GetAttribute("DICOM.instanceUIDs") or ""
        first_uid = inst_attr.strip().split()[0] if inst_attr.strip() else ""
        db = slicer.dicomDatabase
        if first_uid and db and db.isOpen:
            try:
                fpath = db.fileForInstance(first_uid)
                if fpath:
                    ser_uid = db.seriesForFile(fpath)
                    if ser_uid:
                        study_uid = db.studyForSeries(ser_uid) or None
            except Exception:
                study_uid = None

    if study_uid:
        sig = hashlib.sha1(study_uid.encode("utf-8")).hexdigest()[:10]
    else:
        existing_rep = os.path.join(OUT_DIR, "segmentation_report.json")
        cached_tag = None
        if os.path.exists(existing_rep):
            try:
                with open(existing_rep, "r", encoding="utf-8") as f:
                    cached_tag = json.load(f).get("study_cache_tag")
            except Exception:
                cached_tag = None
        if cached_tag and os.path.isdir(os.path.join(CACHE_DIR, cached_tag)):
            cdir = os.path.join(CACHE_DIR, cached_tag)
            os.makedirs(cdir, exist_ok=True)
            return cdir, None
        if t1c_node is not None and t1c_node.GetImageData() is not None:
            key = f"{t1c_node.GetImageData().GetDimensions()}|{t1c_node.GetSpacing()}|{t1c_node.GetOrigin()}"
            sig = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
        else:
            sig = "default"
    cdir = os.path.join(CACHE_DIR, f"study_{sig}")
    os.makedirs(cdir, exist_ok=True)
    return cdir, study_uid


def pull_hardened_sitk(vol_node):
    p = vol_node.GetParentTransformNode()
    if p is None:
        return sitk.Cast(sitkUtils.PullVolumeFromSlicer(vol_node), sitk.sitkFloat32)
    tmp = slicer.modules.volumes.logic().CloneVolume(
        slicer.mrmlScene, vol_node, "__seg_hard_tmp"
    )
    try:
        tmp.HardenTransform()
        return sitk.Cast(sitkUtils.PullVolumeFromSlicer(tmp), sitk.sitkFloat32)
    finally:
        slicer.mrmlScene.RemoveNode(tmp)


def resample_iso(im, spacing=2.0):
    sz = [max(1, int(round(s * sp / spacing))) for s, sp in zip(im.GetSize(), im.GetSpacing())]
    return sitk.Resample(
        im,
        sz,
        sitk.Transform(),
        sitk.sitkLinear,
        im.GetOrigin(),
        [spacing] * 3,
        im.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )


def sitk_ijk_to_ras_matrix(im):
    orig = np.array(im.GetOrigin(), dtype=np.float64)
    sp = np.array(im.GetSpacing(), dtype=np.float64)
    D = np.array(im.GetDirection(), dtype=np.float64).reshape(3, 3)
    M = np.eye(4, dtype=np.float64)
    flip = np.diag([-1.0, -1.0, 1.0])
    M[:3, :3] = flip @ D @ np.diag(sp)
    M[:3, 3] = flip @ orig
    return M


def n4_correct(im_full, im_head_mask):
    """Fast N4 inhomogeneity correction: fit BSpline bias field at 2mm, apply at 1x."""
    im_ds = resample_iso(im_full, 2.0)
    mk_ds = sitk.Cast(
        sitk.Resample(
            sitk.Cast(im_head_mask, sitk.sitkFloat32),
            im_ds,
            sitk.Transform(),
            sitk.sitkLinear,
            0.0,
            sitk.sitkFloat32,
        ) > 0.5,
        sitk.sitkUInt8,
    )
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations([30, 20, 10])
    n4.Execute(sitk.Clamp(im_ds, sitk.sitkFloat32, 0.0, 1e9), mk_ds)
    bf = sitk.Exp(n4.GetLogBiasFieldAsImage(im_full))
    return sitk.Cast(im_full / sitk.Maximum(bf, 0.1), sitk.sitkFloat32)


def _ensure_mni_template(log_fn):
    os.makedirs(MNI_DIR, exist_ok=True)
    for fn, url in MNI_URLS.items():
        p = os.path.join(MNI_DIR, fn)
        if not os.path.exists(p):
            log_fn(f"Downloading MNI ICBM 2009a template: {fn}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(p, "wb") as f:
                f.write(r.read())
    return (
        os.path.join(MNI_DIR, "MNI152NLin2009aAsym_1mm_T1w.nii.gz"),
        os.path.join(MNI_DIR, "MNI152NLin2009aAsym_1mm_brainmask.nii.gz"),
    )


def rigid_register_to_t1c(role_name, moving_node, im_ref_hard, t1c_20_node, log_fn):
    """Fit 6-DOF rigid transform on 2mm proxy and return registered full-res sitk image + info."""
    im_m = pull_hardened_sitk(moving_node)
    m_20 = sitkUtils.PushVolumeToSlicer(resample_iso(im_m, 2.0), name=f"_tmp_20_{role_name}")
    xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"_tmp_xfm_{role_name}")
    m_full = sitkUtils.PushVolumeToSlicer(im_m, name=f"_tmp_full_{role_name}")
    try:
        cli = slicer.cli.runSync(
            slicer.modules.brainsfit,
            None,
            {
                "fixedVolume": t1c_20_node.GetID(),
                "movingVolume": m_20.GetID(),
                "linearTransform": xfm.GetID(),
                "initializeTransformMode": "useGeometryAlign",
                "useRigid": True,
                "samplingPercentage": 0.05,
            },
        )
        mat = vtk.vtkMatrix4x4()
        xfm.GetMatrixTransformToParent(mat)
        arr = np.array([[mat.GetElement(r, c) for c in range(4)] for r in range(4)])
        shift = [round(float(arr[r, 3]), 3) for r in range(3)]
        tr = float(np.trace(arr[:3, :3]))
        rot = round(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))), 3)
        if cli.GetStatusString() != "Completed":
            log_fn(f"WARNING rigid reg {role_name}->T1+C status={cli.GetStatusString()}, keeping identity.")
            im_reg = sitk.Resample(im_m, im_ref_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            return im_reg, None, {"shift_mm": [0.0, 0.0, 0.0], "rot_deg": 0.0}

        m_full.SetAndObserveTransformNodeID(xfm.GetID())
        m_full.HardenTransform()
        im_reg_h = sitk.Cast(sitkUtils.PullVolumeFromSlicer(m_full), sitk.sitkFloat32)
        im_reg = sitk.Resample(im_reg_h, im_ref_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        # Keep hardened matrix for paired phase image
        mat_copy = vtk.vtkMatrix4x4()
        mat_copy.DeepCopy(mat)
        log_fn(f"Rigid reg {role_name}->T1+C: shift={shift} mm, rot={rot} deg")
        return im_reg, mat_copy, {"shift_mm": shift, "rot_deg": rot}
    finally:
        slicer.mrmlScene.RemoveNode(m_full)
        slicer.mrmlScene.RemoveNode(m_20)
        slicer.mrmlScene.RemoveNode(xfm)


def _apply_rigid_matrix(moving_node, mat_vtk, im_ref_hard):
    im_m = pull_hardened_sitk(moving_node)
    if mat_vtk is None:
        return sitk.Resample(im_m, im_ref_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    m_full = sitkUtils.PushVolumeToSlicer(im_m, name="_tmp_pair_reg")
    xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "_tmp_pair_xfm")
    try:
        xfm.SetMatrixTransformToParent(mat_vtk)
        m_full.SetAndObserveTransformNodeID(xfm.GetID())
        m_full.HardenTransform()
        im_reg_h = sitk.Cast(sitkUtils.PullVolumeFromSlicer(m_full), sitk.sitkFloat32)
        return sitk.Resample(im_reg_h, im_ref_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    finally:
        slicer.mrmlScene.RemoveNode(m_full)
        slicer.mrmlScene.RemoveNode(xfm)


def _register_or_load_mni_bsp(im_t1_n4, im_t1c_n4, a_head, cache_dir, log_fn):
    bsp_p = os.path.join(cache_dir, "mni_to_patient_bsp.h5")
    aff_p = os.path.join(cache_dir, "mni_to_patient_aff.h5")
    if os.path.exists(bsp_p) and not FORCE_RECOMPUTE:
        xfm = slicer.util.loadTransform(bsp_p)
        xfm.SetName("Xfm_MNI_to_Patient_Bsp")
        log_fn(f"Loaded cached MNI->Patient BSpline: {bsp_p}")
        return xfm

    mni_t1_p, mni_mk_p = _ensure_mni_template(log_fn)
    a_t1 = sitk.GetArrayFromImage(im_t1_n4)
    a_t1c = sitk.GetArrayFromImage(im_t1c_n4)
    nz = a_t1[a_head & (a_t1 > 25)]
    p75 = float(np.percentile(nz, 75)) if nz.size else 1000.0
    brain_r = sitk.GetImageFromArray(((a_t1 > 0.30 * p75) & (a_t1c < 1.68 * p75) & a_head).astype(np.uint8))
    brain_r.CopyInformation(im_t1_n4)
    brain_r = sitk.BinaryErode(brain_r, [5, 5, 2])
    brain_r = sitk.RelabelComponent(sitk.ConnectedComponent(brain_r), sortByObjectSize=True) == 1
    brain_r = sitk.BinaryDilate(brain_r, [6, 6, 3])
    brain_r = sitk.BinaryFillhole(brain_r)

    p_t1_20 = sitkUtils.PushVolumeToSlicer(resample_iso(sitk.Mask(im_t1_n4, brain_r), 2.0), name="_tmp_seg_pt1_20")
    im_mni = sitk.Cast(sitk.ReadImage(mni_t1_p), sitk.sitkFloat32)
    im_mni_mk = sitk.ReadImage(mni_mk_p) > 0
    mni_20 = sitkUtils.PushVolumeToSlicer(resample_iso(sitk.Mask(im_mni, im_mni_mk), 2.0), name="_tmp_seg_mni_20")

    aff_xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "Xfm_MNI_to_Patient_Aff")
    bsp_xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLBSplineTransformNode", "Xfm_MNI_to_Patient_Bsp")
    try:
        c1 = slicer.cli.runSync(
            slicer.modules.brainsfit,
            None,
            {
                "fixedVolume": mni_20.GetID(),
                "movingVolume": p_t1_20.GetID(),
                "linearTransform": aff_xfm.GetID(),
                "initializeTransformMode": "useGeometryAlign",
                "useRigid": True,
                "useAffine": True,
                "samplingPercentage": 0.05,
            },
        )
        if c1.GetStatusString() != "Completed":
            raise RuntimeError(f"MNI Affine failed: {c1.GetErrorText()}")
        c2 = slicer.cli.runSync(
            slicer.modules.brainsfit,
            None,
            {
                "fixedVolume": mni_20.GetID(),
                "movingVolume": p_t1_20.GetID(),
                "initialTransform": aff_xfm.GetID(),
                "bsplineTransform": bsp_xfm.GetID(),
                "useBSpline": True,
                "splineGridSize": "8,10,8",
                "samplingPercentage": 0.05,
                "maxBSplineDisplacement": 15.0,
            },
        )
        if c2.GetStatusString() != "Completed":
            raise RuntimeError(f"MNI BSpline failed: {c2.GetErrorText()}")
        aff_xfm.Inverse()
        bsp_xfm.Inverse()
        slicer.util.saveNode(aff_xfm, aff_p)
        slicer.util.saveNode(bsp_xfm, bsp_p)
        log_fn("Computed & cached MNI ICBM 2009a -> Patient BSpline transform")
        return bsp_xfm
    finally:
        slicer.mrmlScene.RemoveNode(p_t1_20)
        slicer.mrmlScene.RemoveNode(mni_20)
        slicer.mrmlScene.RemoveNode(aff_xfm)


def _sample_mni_priors_to_patient(bsp_xfm, im_head, im_ref_hard, log_fn):
    """Evaluate analytical Patient->MNI BSpline at 2mm and upsample brainmask + MNI XYZ priors."""
    _, mni_mk_p = _ensure_mni_template(log_fn)
    im_mni_mk = sitk.Cast(sitk.ReadImage(mni_mk_p) > 0, sitk.sitkUInt8)
    a_mni_mk = sitk.GetArrayFromImage(im_mni_mk) > 0  # (189, 233, 197)

    im_hd_20 = resample_iso(sitk.Cast(im_head, sitk.sitkFloat32), 2.0)
    a_hd_20 = sitk.GetArrayFromImage(im_hd_20) > 0.5
    M20 = sitk_ijk_to_ras_matrix(im_hd_20)
    ks, js, is_ = np.where(a_hd_20)
    ijk1 = np.column_stack([is_, js, ks, np.ones(len(ks))])
    pts_ras = (ijk1 @ M20.T)[:, :3]

    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_to_vtk(pts_ras.astype(np.float64), deep=True))
    mni_pts_v = vtk.vtkPoints()
    bsp_xfm.GetTransformFromParent().TransformPoints(vpts, mni_pts_v)
    mni_ras = vtk_to_numpy(mni_pts_v.GetData()).astype(np.float32)

    mi = np.round(mni_ras[:, 0] + 98.0).astype(int)
    mj = np.round(mni_ras[:, 1] + 134.0).astype(int)
    mk = np.round(mni_ras[:, 2] + 72.0).astype(int)
    in_b = (mi >= 0) & (mi < 197) & (mj >= 0) & (mj < 233) & (mk >= 0) & (mk < 189)
    hit = np.zeros(len(ks), dtype=bool)
    hit[in_b] = a_mni_mk[mk[in_b], mj[in_b], mi[in_b]]

    a_mni_br20 = np.zeros(a_hd_20.shape, dtype=np.float32)
    a_mni_x20 = np.full(a_hd_20.shape, 999.0, dtype=np.float32)
    a_mni_y20 = np.full(a_hd_20.shape, 999.0, dtype=np.float32)
    a_mni_z20 = np.full(a_hd_20.shape, -999.0, dtype=np.float32)
    a_mni_br20[ks[hit], js[hit], is_[hit]] = 1.0
    a_mni_x20[ks, js, is_] = mni_ras[:, 0]
    a_mni_y20[ks, js, is_] = mni_ras[:, 1]
    a_mni_z20[ks, js, is_] = mni_ras[:, 2]

    im_br20 = sitk.GetImageFromArray(a_mni_br20)
    im_br20.CopyInformation(im_hd_20)
    im_br20_d = sitk.BinaryDilate(im_br20 > 0.5, [1, 1, 1])  # +2mm safety margin for mass effect

    def _up(arr_or_im, sigma=0.0, default_val=0.0):
        im = arr_or_im if isinstance(arr_or_im, sitk.Image) else sitk.GetImageFromArray(arr_or_im)
        if not isinstance(arr_or_im, sitk.Image):
            im.CopyInformation(im_hd_20)
        if sigma > 0:
            im = sitk.SmoothingRecursiveGaussian(im, sigma)
        return sitk.GetArrayFromImage(
            sitk.Resample(im, im_ref_hard, sitk.Transform(), sitk.sitkLinear, default_val, sitk.sitkFloat32)
        )

    a_mni_env_1x = _up(sitk.Cast(im_br20_d, sitk.sitkFloat32), sigma=1.4, default_val=0.0) > 0.5
    mni_x_1x = _up(a_mni_x20, 0.0, 999.0)
    mni_y_1x = _up(a_mni_y20, 0.0, 999.0)
    mni_z_1x = _up(a_mni_z20, 0.0, -999.0)
    return a_mni_env_1x, mni_x_1x, mni_y_1x, mni_z_1x


def _parenchyma_stats(arr, mask):
    vals = arr[mask]
    if vals.size == 0:
        return 0.0, 1.0, 0.0
    lo, hi = np.percentile(vals, [15, 90])
    core = vals[(vals >= lo) & (vals <= hi)]
    if core.size == 0:
        core = vals
    med = float(np.median(core))
    sig = max(1.0, float(1.4826 * np.median(np.abs(core - med))))
    return med, sig, float(np.percentile(vals, 99.5))


def _find_seed_points_ras():
    seeds = []
    for name in ("TumorSeed", "F", "CC"):
        mk = _find_node_exact(name, "vtkMRMLMarkupsFiducialNode")
        if mk is None:
            continue
        for i in range(mk.GetNumberOfControlPoints()):
            p = [0.0, 0.0, 0.0]
            mk.GetNthControlPointPositionWorld(i, p)
            seeds.append(np.array(p, dtype=np.float32))
    return seeds


def refine_closed_surfaces_high_detail(seg_node):
    """Subdivide and Windowed-Sinc smooth all Closed Surface segments and switch 2D slices to smooth Closed Surface contours."""
    if seg_node is None:
        return
    seg = seg_node.GetSegmentation()
    closed_rep = slicer.vtkSegmentationConverter.GetSegmentationClosedSurfaceRepresentationName()
    seg.SetConversionParameter("Smoothing factor", "0.52")
    seg.SetConversionParameter("Decimation factor", "0.0")
    seg.SetConversionParameter("Compute surface normals", "1")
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
        # Adaptive edge-length subdivision (works on any manifold or non-manifold mesh, zero VTK warnings)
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


def _import_segment(seg_node, name, color_rgb, mask_arr_hard, im_hard, t1c_raw, op3d, op2df, op2dl):
    """Map mask onto t1c raw grid and import smoothly into MRML SegmentationNode."""
    im_mk = sitk.GetImageFromArray(mask_arr_hard.astype(np.uint8))
    im_mk.CopyInformation(im_hard)
    im_raw_ref = sitk.Cast(sitkUtils.PullVolumeFromSlicer(t1c_raw), sitk.sitkFloat32)
    if im_mk.GetSize() != im_raw_ref.GetSize():
        im_mk = sitk.Resample(im_mk, im_raw_ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    else:
        im_mk.CopyInformation(im_raw_ref)

    tmp_vol = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
    sitkUtils.PushVolumeToSlicer(im_mk, tmp_vol)
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(tmp_vol, seg_node)
    slicer.mrmlScene.RemoveNode(tmp_vol)

    s_obj = seg_node.GetSegmentation()
    sid = s_obj.GetSegmentIdBySegmentName(name)
    disp = seg_node.GetDisplayNode()
    if sid:
        s_obj.GetSegment(sid).SetColor(*color_rgb)
    if sid and disp:
        disp.SetSegmentVisibility(sid, True)
        disp.SetSegmentVisibility3D(sid, True)
        disp.SetSegmentOpacity3D(sid, float(op3d))
        disp.SetSegmentOpacity2DFill(sid, float(op2df))
        disp.SetSegmentOpacity2DOutline(sid, float(op2dl))
        disp.SetSegmentVisibility2DFill(sid, op2df > 0.0)
        disp.SetSegmentVisibility2DOutline(sid, True)
    return sid


def _min_dist_mm(mask_a, mask_b, M_ijk_to_ras, max_pts=25000):
    if not mask_a.any() or not mask_b.any():
        return None
    def _pts(m):
        ks, js, is_ = np.where(m)
        step = max(1, len(ks) // max_pts)
        ijk1 = np.column_stack([is_[::step], js[::step], ks[::step], np.ones(len(ks[::step]))])
        return (ijk1 @ M_ijk_to_ras.T)[:, :3].astype(np.float32)
    pa = _pts(mask_a)
    pb = _pts(mask_b)
    d, _ = cKDTree(pb).query(pa, workers=-1)
    return round(float(d.min()), 1)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def run_segmentation():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    logs = []
    def log(msg):
        line = f"[{time.time() - t0:6.2f}s] {msg}"
        logs.append(line)
        print(line, flush=True)

    t1c = find_volume_by_role("t1c")
    if t1c is None:
        raise RuntimeError("No T1+C volume found in Slicer scene.")
    t1 = find_volume_by_role("t1")
    flair = find_volume_by_role("flair")
    tof = find_volume_by_role("tof")
    swan = find_volume_by_role("swan")
    swan_pha = find_volume_by_role("swan_pha")
    t2 = find_volume_by_role("t2")
    ct = find_volume_by_role("ct")

    study_cache, study_uid = get_study_cache_dir(t1c)
    log(
        f"Volumes: T1+C='{t1c.GetName()}', T1='{t1.GetName() if t1 else None}', "
        f"FLAIR='{flair.GetName() if flair else None}', TOF='{tof.GetName() if tof else None}', "
        f"SWAN='{swan.GetName() if swan else None}', CT='{ct.GetName() if ct else None}'"
    )

    im_t1c_hard = pull_hardened_sitk(t1c)
    vox_ml = float(np.prod(im_t1c_hard.GetSpacing())) / 1000.0
    t1c_20_node = sitkUtils.PushVolumeToSlicer(resample_iso(im_t1c_hard, 2.0), name="_tmp_seg_t1c_20")

    reg_report = {}
    try:
        # 1. Rigid Registration -> T1+C (fast 2mm proxy, exact full-res apply)
        im_t1_reg = None
        if t1 is not None:
            im_t1_reg, _, reg_report["t1_to_t1c"] = rigid_register_to_t1c("t1", t1, im_t1c_hard, t1c_20_node, log)
        im_fl_reg = None
        if flair is not None:
            im_fl_reg, _, reg_report["flair_to_t1c"] = rigid_register_to_t1c("flair", flair, im_t1c_hard, t1c_20_node, log)
        im_tof_reg = None
        if tof is not None:
            im_tof_reg, _, reg_report["tof_to_t1c"] = rigid_register_to_t1c("tof", tof, im_t1c_hard, t1c_20_node, log)
        im_sw_reg, im_pha_reg = None, None
        if swan is not None:
            im_sw_reg, sw_mat, reg_report["swan_to_t1c"] = rigid_register_to_t1c("swan", swan, im_t1c_hard, t1c_20_node, log)
            if swan_pha is not None:
                im_pha_reg = _apply_rigid_matrix(swan_pha, sw_mat, im_t1c_hard)
        im_ct_reg = None
        if ct is not None:
            im_ct_reg, _, reg_report["ct_to_t1c"] = rigid_register_to_t1c("ct", ct, im_t1c_hard, t1c_20_node, log)

        # 2. Head ROI & N4 Bias Field Correction
        roi_ds = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "_tmp_head_roi")
        slicer.cli.runSync(
            slicer.modules.brainsroiauto,
            None,
            {"inputVolume": t1c_20_node.GetID(), "outputROIMaskVolume": roi_ds.GetID(), "closingSize": 10.0},
        )
        im_head_ds = sitk.Cast(sitkUtils.PullVolumeFromSlicer(roi_ds), sitk.sitkUInt8)
        slicer.mrmlScene.RemoveNode(roi_ds)
    finally:
        slicer.mrmlScene.RemoveNode(t1c_20_node)

    im_head = sitk.Cast(
        sitk.Resample(sitk.Cast(im_head_ds, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32) > 0.5,
        sitk.sitkUInt8,
    )
    a_head = sitk.GetArrayFromImage(im_head) > 0
    im_hd_e20 = sitk.BinaryErode(sitk.RelabelComponent(sitk.ConnectedComponent(im_head_ds), sortByObjectSize=True) == 1, [1, 1, 1])
    a_hd_in = sitk.GetArrayFromImage(
        sitk.Resample(sitk.Cast(im_hd_e20, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.5

    im_t1c_n4 = n4_correct(im_t1c_hard, im_head)
    im_t1_n4 = n4_correct(im_t1_reg, im_head) if im_t1_reg is not None else im_t1c_n4
    im_fl_n4 = n4_correct(im_fl_reg, im_head) if im_fl_reg is not None else None
    im_sw_n4 = n4_correct(im_sw_reg, im_head) if im_sw_reg is not None else None

    a_t1c = sitk.GetArrayFromImage(im_t1c_n4)
    a_t1 = sitk.GetArrayFromImage(im_t1_n4)
    a_fl = sitk.GetArrayFromImage(im_fl_n4) if im_fl_n4 is not None else np.zeros_like(a_t1c)
    a_sw = sitk.GetArrayFromImage(im_sw_n4) if im_sw_n4 is not None else np.zeros_like(a_t1c)
    a_tof = sitk.GetArrayFromImage(im_tof_reg) if im_tof_reg is not None else np.zeros_like(a_t1c)

    # 3. MNI ICBM 2009a -> Patient Brain Envelope & Anatomical Priors (shared cache!)
    bsp_xfm = _register_or_load_mni_bsp(im_t1_n4, im_t1c_n4, a_head, study_cache, log)
    a_mni_env, mni_x, mni_y, mni_z = _sample_mni_priors_to_patient(bsp_xfm, im_head, im_t1c_hard, log)
    if bsp_xfm is not None:
        slicer.mrmlScene.RemoveNode(bsp_xfm)

    t1c_nz = a_t1c[a_mni_env & (a_t1c > 15)]
    t1c_floor = 0.10 * float(np.percentile(t1c_nz, 50)) if t1c_nz.size else 10.0
    a_be_seed = a_mni_env & (mni_z >= -58.0) & (a_t1c > t1c_floor)
    if im_fl_n4 is not None:
        fl_nz = a_fl[a_mni_env & (a_fl > 15)]
        if fl_nz.size:
            a_be_seed &= a_fl > 0.14 * float(np.percentile(fl_nz, 50))

    im_be0 = sitk.GetImageFromArray(a_be_seed.astype(np.uint8))
    im_be0.CopyInformation(im_t1c_hard)
    im_be_20 = sitk.Cast(resample_iso(sitk.Cast(im_be0, sitk.sitkFloat32), 2.0) > 0.5, sitk.sitkUInt8)
    im_be_20 = sitk.BinaryFillhole(sitk.RelabelComponent(sitk.ConnectedComponent(im_be_20), sortByObjectSize=True) == 1)

    a_brain_env = sitk.GetArrayFromImage(
        sitk.Resample(sitk.SmoothingRecursiveGaussian(sitk.Cast(im_be_20, sitk.sitkFloat32), 1.4), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.5
    im_be_in = sitk.BinaryErode(im_be_20, [1, 1, 1])
    a_brain_in = sitk.GetArrayFromImage(
        sitk.Resample(sitk.Cast(im_be_in, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.5
    im_be_deep4 = sitk.BinaryErode(im_be_20, [2, 2, 2])
    a_deep4 = sitk.GetArrayFromImage(
        sitk.Resample(sitk.Cast(im_be_deep4, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.5

    # 4. Robust Normal-Appearing Parenchyma Statistics & Subtraction
    med_t1, sig_t1, p995_t1 = _parenchyma_stats(a_t1, a_brain_in)
    med_t1c, sig_t1c, _ = _parenchyma_stats(a_t1c, a_brain_in)
    med_fl, sig_fl, _ = _parenchyma_stats(a_fl, a_brain_in) if im_fl_n4 is not None else (0.0, 1.0, 0.0)
    med_sw, sig_sw, _ = _parenchyma_stats(a_sw, a_brain_in) if im_sw_n4 is not None else (0.0, 1.0, 0.0)

    has_pre_t1 = t1 is not None and t1 != t1c
    if has_pre_t1:
        ratio_mk = a_brain_in & (a_t1 > med_t1 - 2.0 * sig_t1) & (a_t1 < med_t1 + 2.0 * sig_t1) & (a_t1c < med_t1c + 2.0 * sig_t1c)
        scale = float(np.median(a_t1c[ratio_mk]) / max(1.0, float(np.median(a_t1[ratio_mk])))) if ratio_mk.any() else 1.0
        a_diff = a_t1c - scale * a_t1
        med_diff, sig_diff, _ = _parenchyma_stats(a_diff, ratio_mk)
        diff_p996 = float(np.percentile(a_diff[ratio_mk], 99.6)) if ratio_mk.any() else med_diff + 5.0 * sig_diff
    else:
        scale = 1.0
        a_diff = a_t1c - med_t1c
        med_diff, sig_diff = 0.0, sig_t1c
        diff_p996 = 2.8 * sig_t1c

    log(
        f"Normalized brain_env={a_brain_env.sum()*vox_ml:.1f}cm3 | T1={med_t1:.0f}+/-{sig_t1:.0f}, "
        f"T1C={med_t1c:.0f}+/-{sig_t1c:.0f}, FLAIR={med_fl:.0f}+/-{sig_fl:.0f}, scale={scale:.3f}"
    )

    # 5. Ventricles (MNI central ventricular ROI + dual dark CSF on T1 & FLAIR + fine isotropic anti-aliasing)
    vent_roi = a_brain_in & (np.abs(mni_x) <= 44.0) & (mni_y >= -82.0) & (mni_y <= 46.0) & (mni_z >= -26.0) & (mni_z <= 44.0)
    vent_cand = vent_roi & (a_t1 < med_t1 - 2.0 * sig_t1)
    if im_fl_n4 is not None:
        vent_cand &= a_fl < med_fl - 1.2 * sig_fl
    im_v = sitk.GetImageFromArray(vent_cand.astype(np.uint8))
    im_v.CopyInformation(im_t1c_hard)
    im_v = sitk.BinaryMorphologicalOpening(im_v, [1, 1, 1])
    im_vcc = sitk.RelabelComponent(
        sitk.ConnectedComponent(im_v), sortByObjectSize=True, minimumObjectSize=max(50, int(round(0.35 / vox_ml)))
    )
    im_v_prob = sitk.DiscreteGaussian(sitk.Cast(im_vcc > 0, sitk.sitkFloat32), [0.32, 0.32, 0.40])
    a_vent = (sitk.GetArrayFromImage(im_v_prob) > 0.45) & vent_roi

    # 6. Dual-Phenotype Tumor + Tubular Vesselness Disambiguation
    im_diff = sitk.GetImageFromArray(np.maximum(0.0, a_diff).astype(np.float32))
    im_diff.CopyInformation(im_t1c_hard)
    im_diff_08 = resample_iso(im_diff, 0.8)
    v_diff_08 = sitk.ObjectnessMeasure(im_diff_08, alpha=0.5, beta=0.5, gamma=5.0, objectDimension=1, brightObject=True)
    a_diff_vess = sitk.GetArrayFromImage(
        sitk.Resample(v_diff_08, im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    )

    M_hard = sitk_ijk_to_ras_matrix(im_t1c_hard)
    seeds_ras = _find_seed_points_ras()

    # 6A. Non-enhancing FLAIR+/T1- solid mass candidate (fine isotropic anti-aliasing preserving gyral detail)
    a_non_enh = np.zeros_like(a_brain_env, dtype=bool)
    if im_fl_n4 is not None and has_pre_t1:
        ne_cand = a_brain_in & (~a_vent) & (mni_z >= -45.0) & (a_fl > med_fl + 3.0 * sig_fl) & (a_t1 < med_t1 - 1.1 * sig_t1)
        im_ne = sitk.GetImageFromArray(ne_cand.astype(np.uint8))
        im_ne.CopyInformation(im_t1c_hard)
        im_ne = sitk.BinaryFillhole(sitk.BinaryMorphologicalOpening(im_ne, [2, 2, 1]))
        im_ne_cc = sitk.RelabelComponent(
            sitk.ConnectedComponent(im_ne), sortByObjectSize=True, minimumObjectSize=max(80, int(round(0.5 / vox_ml)))
        )
        a_ne_cc = sitk.GetArrayFromImage(im_ne_cc)
        ne_keep = np.zeros_like(a_ne_cc, dtype=bool)
        for lbl in range(1, int(a_ne_cc.max()) + 1):
            m = a_ne_cc == lbl
            if (np.median(a_fl[m]) > med_fl + 4.2 * sig_fl) and (m.sum() * vox_ml >= 0.8):
                ne_keep |= m
        if ne_keep.any():
            im_nek = sitk.GetImageFromArray(ne_keep.astype(np.float32))
            im_nek.CopyInformation(im_t1c_hard)
            a_non_enh = (sitk.GetArrayFromImage(sitk.DiscreteGaussian(im_nek, [0.38, 0.38, 0.48])) > 0.45) & a_brain_in & (~a_vent)

    # 6B. Parenchymal Enhancing & Hemorrhagic Core (rejects falx/dura/vessels)
    enh_thr = max(med_diff + 7.5 * sig_diff, diff_p996 * 1.15)
    enh_raw = a_deep4 & (~a_vent) & (a_diff > enh_thr) & (a_t1c > med_t1c + 2.2 * sig_t1c) & (a_diff_vess < 25.0)
    im_en = sitk.GetImageFromArray(enh_raw.astype(np.uint8))
    im_en.CopyInformation(im_t1c_hard)
    im_en = sitk.BinaryMorphologicalOpening(im_en, [2, 2, 1])
    im_en_cc = sitk.RelabelComponent(
        sitk.ConnectedComponent(im_en), sortByObjectSize=True, minimumObjectSize=max(40, int(round(0.25 / vox_ml)))
    )
    a_en_cc = sitk.GetArrayFromImage(im_en_cc)

    im_ned = sitk.BinaryDilate(sitk.GetImageFromArray(a_non_enh.astype(np.uint8)), [6, 6, 3])
    near_ne = sitk.GetArrayFromImage(im_ned) > 0
    a_enh = np.zeros_like(a_brain_env, dtype=bool)
    for lbl in range(1, int(a_en_cc.max()) + 1):
        m = a_en_cc == lbl
        if (m & near_ne).any() or (m.sum() * vox_ml >= 0.8):
            a_enh |= m

    a_hem = np.zeros_like(a_brain_env, dtype=bool)
    a_nec = np.zeros_like(a_brain_env, dtype=bool)
    if has_pre_t1:
        hem_thr = max(p995_t1 * 1.04, med_t1 + 4.8 * sig_t1)
        hem_raw = a_deep4 & (~a_vent) & (~a_enh) & (a_t1 > hem_thr)
        if im_fl_n4 is not None:
            hem_raw &= a_fl < med_fl + 1.5 * sig_fl
        if im_sw_n4 is not None:
            hem_raw &= a_sw < med_sw - 0.5 * sig_sw
        im_hm = sitk.GetImageFromArray(hem_raw.astype(np.uint8))
        im_hm.CopyInformation(im_t1c_hard)
        im_hm_cc = sitk.RelabelComponent(
            sitk.ConnectedComponent(im_hm), sortByObjectSize=True, minimumObjectSize=max(30, int(round(0.10 / vox_ml)))
        )
        # Keep hemorrhage touching enhancing/non-enhancing tumor or >= 0.5 cm3
        im_near_t = sitk.BinaryDilate(sitk.GetImageFromArray((a_enh | a_non_enh).astype(np.uint8)), [5, 5, 3])
        near_t = sitk.GetArrayFromImage(im_near_t) > 0
        a_hm_cc = sitk.GetArrayFromImage(im_hm_cc)
        for lbl in range(1, int(a_hm_cc.max()) + 1):
            m = a_hm_cc == lbl
            if (m & near_t).any() or (m.sum() * vox_ml >= 0.5):
                a_hem |= m

    # Necrotic core enclosed inside enhancing+hemorrhagic hull (if bulky enhancing tumor exists)
    if (a_enh | a_hem).sum() * vox_ml >= 1.0:
        im_eh = sitk.GetImageFromArray((a_enh | a_hem).astype(np.uint8))
        im_eh.CopyInformation(im_t1c_hard)
        im_hull = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(im_eh, [7, 7, 5]))
        a_hull = (sitk.GetArrayFromImage(im_hull) > 0) & a_brain_in & (~a_vent)
        a_nec = a_hull & (~a_enh) & (~a_hem)
        if a_nec.sum() * vox_ml < 0.08:
            a_nec[:] = False

    # Seed anchor selection if TumorSeed/F/CC markups exist and multiple disjoint lesions appeared
    a_any_core = a_enh | a_hem | a_nec | a_non_enh
    if seeds_ras and a_any_core.any():
        im_all = sitk.GetImageFromArray(a_any_core.astype(np.uint8))
        im_all_cc = sitk.RelabelComponent(sitk.ConnectedComponent(im_all), sortByObjectSize=True)
        arr_all = sitk.GetArrayFromImage(im_all_cc)
        if arr_all.max() > 1:
            keep_mask = np.zeros_like(a_any_core, dtype=bool)
            for lbl in range(1, int(arr_all.max()) + 1):
                m = arr_all == lbl
                ks, js, is_ = np.where(m)
                step = max(1, len(ks) // 4000)
                ijk1 = np.column_stack([is_[::step], js[::step], ks[::step], np.ones(len(ks[::step]))])
                pts = (ijk1 @ M_hard.T)[:, :3]
                min_d = min(float(np.linalg.norm(pts - sp, axis=1).min()) for sp in seeds_ras)
                if min_d <= 12.0:
                    keep_mask |= m
            if keep_mask.any():
                a_enh &= keep_mask
                a_hem &= keep_mask
                a_nec &= keep_mask
                a_non_enh &= keep_mask

    a_non_enh = a_non_enh & (~a_enh) & (~a_hem) & (~a_nec)
    a_tumor_core = a_enh | a_hem | a_nec | a_non_enh

    # 6C. Peritumoral Edema (residual FLAIR hyperintensity within 25mm around tumor core, gated by 3D T1 parenchyma)
    a_edema = np.zeros_like(a_brain_env, dtype=bool)
    if im_fl_n4 is not None and a_tumor_core.any():
        im_tcd = sitk.BinaryDilate(sitk.GetImageFromArray(a_tumor_core.astype(np.uint8)), [20, 20, 8])
        near_core = sitk.GetArrayFromImage(im_tcd) > 0
        not_csf_cleft = a_t1 > (med_t1 - 1.95 * sig_t1)
        ed_raw = a_brain_in & (~a_vent) & (~a_tumor_core) & near_core & not_csf_cleft & (a_fl > med_fl + 2.75 * sig_fl) & (mni_z >= -45.0)
        im_ed = sitk.GetImageFromArray(ed_raw.astype(np.float32))
        im_ed.CopyInformation(im_t1c_hard)
        a_edema = (sitk.GetArrayFromImage(sitk.DiscreteGaussian(im_ed, [0.42, 0.42, 0.58])) > 0.44) & a_brain_in & (~a_vent) & (~a_tumor_core)

    # 6D. The tumour of TramUNao step 3 ('U não': AI result the doctor checked, or painted by hand)
    # replaces the threshold tumour above whenever it holds voxels. It used to be reused only when
    # the threshold core was empty, so running this script after the AI step silently swapped the
    # doctor's tumour for the threshold one (found 2026-12-13 when the steps were split).
    user_seg = _find_node_exact("U não", "vtkMRMLSegmentationNode")
    if user_seg is not None:
        useg = user_seg.GetSegmentation()
        ai_arrays = {}
        for idx_u in range(useg.GetNumberOfSegments()):
            try:
                arr_probe = slicer.util.arrayFromSegmentBinaryLabelmap(user_seg, useg.GetNthSegmentID(idx_u), t1c) > 0
            except Exception:
                continue
            if arr_probe.shape == a_enh.shape and arr_probe.any():
                ai_arrays[useg.GetNthSegmentID(idx_u)] = arr_probe
        if ai_arrays:
            a_enh = np.zeros_like(a_enh)
            a_hem = np.zeros_like(a_hem)
            a_nec = np.zeros_like(a_nec)
            a_non_enh = np.zeros_like(a_non_enh)
            a_edema = np.zeros_like(a_edema)
            imported_any = False
            for idx_u in range(useg.GetNumberOfSegments()):
                seg_u = useg.GetNthSegment(idx_u)
                sid_u = useg.GetNthSegmentID(idx_u)
                nm_u = (seg_u.GetName() or "").strip().lower()
                arr_u = ai_arrays.get(sid_u)
                if arr_u is None:
                    continue
                if "phù" in nm_u or "edema" in nm_u:
                    a_edema |= arr_u
                    imported_any = True
                elif "hoại tử" in nm_u or "necro" in nm_u:
                    a_nec |= arr_u
                    imported_any = True
                elif "xuất huyết" in nm_u or "hemorr" in nm_u:
                    a_hem |= arr_u
                    imported_any = True
                elif "không ngấm" in nm_u or "non-enh" in nm_u or "non_enh" in nm_u:
                    a_non_enh |= arr_u
                    imported_any = True
                else:
                    a_enh |= arr_u
                    imported_any = True
            if imported_any:
                a_tumor_core = a_enh | a_hem | a_nec | a_non_enh
                a_edema &= ~a_tumor_core
                udisp = user_seg.GetDisplayNode()
                if udisp is not None:
                    udisp.SetVisibility3D(False)
                log(
                    f"Reused user segmentation 'U não' -> core={a_tumor_core.sum()*vox_ml:.2f}cm3, "
                    f"edema={a_edema.sum()*vox_ml:.2f}cm3"
                )

    # 7. Two-Layer Intracranial Vessels
    # 7A. Intracranial Arteries from TOF-MRA (if available)
    a_arteries = np.zeros_like(a_brain_env, dtype=bool)
    if im_tof_reg is not None:
        tof_cov = a_tof > 20.0
        im_tcov = sitk.BinaryErode(sitk.GetImageFromArray(tof_cov.astype(np.uint8)), [4, 4, 3])
        a_tof_zone = (sitk.GetArrayFromImage(im_tcov) > 0) & a_brain_env
        tof_nz = a_tof[a_tof_zone & (a_tof > 20.0)]
        if tof_nz.size:
            med_tof = float(np.median(tof_nz))
            sig_tof = max(1.0, float(1.4826 * np.median(np.abs(tof_nz - med_tof))))
            im4_08 = resample_iso(im_tof_reg, 0.8)
            v08 = sitk.ObjectnessMeasure(im4_08, alpha=0.5, beta=0.5, gamma=5.0, objectDimension=1, brightObject=True)
            a_tof_vess = sitk.GetArrayFromImage(
                sitk.Resample(v08, im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            )
            art_raw = a_tof_zone & (
                ((a_tof_vess > 14.0) & (a_tof > med_tof + 2.8 * sig_tof))
                | (a_tof > med_tof + 5.8 * sig_tof)
            )
            im_art = sitk.GetImageFromArray(art_raw.astype(np.uint8))
            im_art.CopyInformation(im_t1c_hard)
            im_art_cc = sitk.RelabelComponent(
                sitk.ConnectedComponent(im_art), minimumObjectSize=max(20, int(round(0.02 / vox_ml)))
            )
            a_arteries = sitk.GetArrayFromImage(im_art_cc > 0) > 0

    # 7B. Cortical Veins & Dural Sinuses (cortical Frangi inside brain_env + intense dural sinus lumens + contrast-gated deep SWAN veins)
    im_be_d1 = sitk.BinaryDilate(im_be_20, [1, 1, 1])
    a_dural_env = sitk.GetArrayFromImage(
        sitk.Resample(sitk.Cast(im_be_d1, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    ) > 0.5
    vein_diff_thr = max(med_diff + 10.5 * sig_diff, diff_p996 * 1.65)
    t1_not_fat = (a_t1 < p995_t1) if has_pre_t1 else True
    base_vein_mask = (mni_z >= -45.0) & t1_not_fat & (~a_vent) & (~a_arteries) & (~a_tumor_core)
    cort_veins = (
        a_brain_env & base_vein_mask
        & (a_diff > vein_diff_thr)
        & (a_t1c > med_t1c + 3.0 * sig_t1c)
        & (a_diff_vess > 52.0)
    )
    sinus_lumens = (
        a_dural_env & base_vein_mask
        & (a_diff > max(vein_diff_thr, enh_thr * 2.85))
        & (a_t1c > med_t1c + 4.2 * sig_t1c)
        & ((a_diff_vess > 28.0) | (a_diff > enh_thr * 3.40))
    )
    vein_cand = cort_veins | sinus_lumens
    if im_sw_n4 is not None:
        # Contrast-gated deep dark veins on SWAN inside deep4 (rejects cerebellar folia & pure CSF sulci)
        im_sw_08 = resample_iso(im_sw_n4, 0.8)
        sw_v08 = sitk.ObjectnessMeasure(im_sw_08, alpha=0.5, beta=0.5, gamma=5.0, objectDimension=1, brightObject=False)
        a_sw_vess = sitk.GetArrayFromImage(
            sitk.Resample(sw_v08, im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        )
        vein_cand |= (
            a_deep4 & (mni_z >= -10.0)
            & (~a_vent) & (~a_arteries) & (~a_tumor_core)
            & (a_sw_vess > 42.0)
            & (a_sw < med_sw - 2.6 * sig_sw)
            & (a_diff > med_diff + 3.0 * sig_diff)
        )

    im_vn = sitk.GetImageFromArray(vein_cand.astype(np.uint8))
    im_vn.CopyInformation(im_t1c_hard)
    im_vn_cc = sitk.RelabelComponent(
        sitk.ConnectedComponent(im_vn), minimumObjectSize=max(65, int(round(0.08 / vox_ml)))
    )
    a_veins = sitk.GetArrayFromImage(im_vn_cc > 0) > 0

    # 8. Cortical Gyri/Sulci (solid subcortical core + conservative sulcal CSF carving across scanners) & Skull (CT or solid MRI vault)
    csf_vals = a_t1[a_vent] if a_vent.any() else a_t1[a_brain_env & (a_t1 < med_t1 - 2.0 * sig_t1)]
    t1_csf_med = float(np.median(csf_vals)) if csf_vals.size else med_t1 * 0.40
    # Conservative CSF cutoff preserves cortical gray matter on thick-slice / non-BRAVO MRI while carving real sulci
    gyri_t1_thr = max(
        t1_csf_med * 1.05,
        min(0.55 * t1_csf_med + 0.45 * med_t1, med_t1 - 1.85 * sig_t1),
    )
    # Protect inner subcortical core (~10 mm inside brain envelope at 2.0 mm iso) so sulcal carving never tunnels holes
    a_white_core = sitk.GetArrayFromImage(
        sitk.Resample(
            sitk.Cast(sitk.BinaryFillhole(sitk.BinaryErode(im_be_20, [5, 5, 3])), sitk.sitkFloat32),
            im_t1c_hard,
            sitk.Transform(),
            sitk.sitkLinear,
            0.0,
            sitk.sitkFloat32,
        )
    ) > 0.5
    sulcal_csf = (a_t1 < gyri_t1_thr) & (~a_white_core) & (~a_tumor_core)
    a_paren_raw = a_brain_env & (~a_vent) & (~sulcal_csf) & ((a_t1 >= gyri_t1_thr) | a_white_core | a_tumor_core)
    im_gy0 = sitk.GetImageFromArray(a_paren_raw.astype(np.uint8))
    im_gy0.CopyInformation(im_t1c_hard)
    im_gy_cc = sitk.RelabelComponent(sitk.ConnectedComponent(im_gy0), sortByObjectSize=True) == 1
    im_gy_cc = sitk.BinaryFillhole(sitk.BinaryMorphologicalClosing(im_gy_cc, [1, 1, 1]))
    # Variance in mm^2 (sigma about 1.1 mm). 0.35-0.45 (sigma 0.6 mm) left 2-4 mm threshold
    # lumps that read as melted blobs in the step 8 craniotomy (doctor, 2026-12-05); a mask
    # Gaussian is what removes them, mesh smoothing barely changed a lumpy test sphere.
    a_gyri = sitk.GetArrayFromImage(sitk.DiscreteGaussian(sitk.Cast(im_gy_cc, sitk.sitkFloat32), [1.2, 1.2, 1.2])) > 0.44

    skull_label = "Xương sọ (CT)" if im_ct_reg is not None else "Xương sọ (MRI)"
    if im_ct_reg is not None:
        a_ct = sitk.GetArrayFromImage(im_ct_reg)
        # CT bone threshold cleanly separates facial/cranial bone from soft tissue, so keep down to
        # MNI Z >= -105 mm (orbits, zygoma, maxilla) instead of truncating at -58 mm like MRI.
        a_skull = (a_ct >= 300.0) & (~a_brain_env) & (mni_z >= -105.0)
    else:
        im_vault_band = sitk.BinaryDilate(im_be_20, [5, 5, 3])
        a_vault_band = (
            sitk.GetArrayFromImage(
                sitk.Resample(sitk.Cast(im_vault_band, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            ) > 0.45
        ) & a_hd_in & (~a_brain_env)
        im_base_band = sitk.BinaryDilate(im_be_20, [3, 3, 2])
        a_base_band = (
            sitk.GetArrayFromImage(
                sitk.Resample(sitk.Cast(im_base_band, sitk.sitkFloat32), im_t1c_hard, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
            ) > 0.45
        )
        not_empty_air = (a_t1 > 0.04 * med_t1) | (a_t1c > 0.04 * med_t1c)
        if im_sw_n4 is not None:
            not_empty_air |= a_sw > 0.05 * med_sw
            sw_sl_max = np.array([a_sw[k].max() for k in range(a_sw.shape[0])])
            in_sw = np.broadcast_to((sw_sl_max > 0.18 * med_sw)[:, None, None], a_sw.shape)
        else:
            in_sw = np.zeros_like(a_t1c, dtype=bool)

        upper_vault = mni_z >= -10.0
        base_zone = (mni_z >= -52.0) & (mni_z < -10.0)
        fl_dark = (a_fl < 0.48 * med_fl) if im_fl_n4 is not None else True
        skull_raw = (
            upper_vault & a_vault_band & (
                (in_sw & (a_sw < 0.30 * med_sw) & (a_t1c < 0.95 * med_t1c))
                | ((~in_sw) & (a_t1 < 0.60 * med_t1) & fl_dark)
            )
        ) | (
            base_zone & a_vault_band & a_base_band & not_empty_air
            & ((in_sw & (a_sw < 0.26 * med_sw)) | (~in_sw))
            & (a_t1 < 0.55 * med_t1) & (a_t1c < 0.90 * med_t1c)
        )
        # Close diploic-marrow / noise perforations in 2mm isotropic space and keep the continuous cranial vault
        # (do NOT re-intersect with raw perforated skull_raw, which would re-open marrow pinholes)
        im_sk0 = sitk.GetImageFromArray(skull_raw.astype(np.uint8))
        im_sk0.CopyInformation(im_t1c_hard)
        im_sk_20 = sitk.Cast(resample_iso(sitk.Cast(im_sk0, sitk.sitkFloat32), 2.0) > 0.25, sitk.sitkUInt8)
        im_sk_20 = sitk.BinaryMorphologicalClosing(im_sk_20, [3, 3, 2])
        im_sk_20 = sitk.BinaryFillhole(im_sk_20)
        im_sk_cc = sitk.RelabelComponent(sitk.ConnectedComponent(im_sk_20), minimumObjectSize=300)
        im_sk_solid = sitk.BinaryMorphologicalClosing(sitk.Cast(im_sk_cc > 0, sitk.sitkUInt8), [2, 2, 1])
        a_sk_up = sitk.GetArrayFromImage(
            sitk.Resample(
                # 2.0 mm on this 2 mm grid; 0.9 mm (under half a voxel) kept the 2 mm steps,
                # the wavy skull rim seen around the step 8 craniotomy (2026-12-05).
                sitk.SmoothingRecursiveGaussian(sitk.Cast(im_sk_solid, sitk.sitkFloat32), 2.0),
                im_t1c_hard,
                sitk.Transform(),
                sitk.sitkLinear,
                0.0,
                sitk.sitkFloat32,
            )
        ) > 0.43  # edge moved out about 0.35 mm, as 0.35 did with the old 0.9 mm sigma
        a_skull = a_sk_up & a_vault_band & (~a_brain_env) & (mni_z >= -52.0)

    # 9. Build Two Clean MRML Segmentation Nodes ('U não 3D' + 'Vỏ não & Xương sọ 3D')
    for old_nm in ("U não 3D", "Vỏ não & Xương sọ 3D"):
        old_n = _find_node_exact(old_nm, "vtkMRMLSegmentationNode")
        if old_n is not None:
            slicer.mrmlScene.RemoveNode(old_n)

    # Disable auto-VolumeRendering & markups noise
    for vr in slicer.util.getNodesByClass("vtkMRMLVolumeRenderingDisplayNode"):
        vr.SetVisibility(False)
    for mnm in ("F", "CC", "Volume rendering ROI"):
        mn = _find_node_exact(mnm)
        if mn and mn.GetDisplayNode():
            mn.GetDisplayNode().SetVisibility3D(False)

    segNode1 = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "U não 3D")
    segNode1.CreateDefaultDisplayNodes()
    segNode1.SetReferenceImageGeometryParameterFromVolumeNode(t1c)
    segNode1.GetSegmentation().SetConversionParameter("Smoothing factor", "0.25")
    d1 = segNode1.GetDisplayNode()
    d1.SetVisibility(True)
    d1.SetVisibility3D(True)
    d1.SetVisibility2D(True)

    seg1_specs = [
        ("U ngấm thuốc (T1+C)", a_enh, (0.93, 0.16, 0.18), 0.90, 0.55, 1.0, 0.05),
        ("U không ngấm thuốc (T1-/FLAIR+)", a_non_enh, (0.98, 0.72, 0.14), 0.88, 0.50, 1.0, 0.10),
        ("Xuất huyết trong u", a_hem, (1.00, 0.45, 0.08), 0.96, 0.65, 1.0, 0.02),
        ("Lõi hoại tử", a_nec, (0.95, 0.90, 0.25), 0.86, 0.45, 1.0, 0.05),
        ("Phù não quanh u (FLAIR)", a_edema, (0.05, 0.78, 0.88), 0.22, 0.25, 0.7, 0.10),
        ("Hệ thống não thất", a_vent, (0.18, 0.56, 0.98), 0.74, 0.50, 1.0, 0.10),
        ("Động mạch (TOF-MRA)", a_arteries, (0.96, 0.18, 0.18), 0.92, 0.70, 1.0, 0.02),
        ("Tĩnh mạch / Mạch ngấm (T1+C)", a_veins, (0.72, 0.26, 0.96), 0.88, 0.60, 1.0, 0.02),
    ]
    seg1_vols = {}
    for nm, mask_arr, col, op3d, op2df, op2dl, min_cm3 in seg1_specs:
        vol_cm3 = round(float(mask_arr.sum()) * vox_ml, 2)
        if vol_cm3 >= min_cm3:
            _import_segment(segNode1, nm, col, mask_arr, im_t1c_hard, t1c, op3d, op2df, op2dl)
            seg1_vols[nm] = vol_cm3

    if t1c.GetParentTransformNode() is not None:
        segNode1.SetAndObserveTransformNodeID(t1c.GetParentTransformNode().GetID())
    refine_closed_surfaces_high_detail(segNode1)
    slicer.util.saveNode(segNode1, os.path.join(OUT_DIR, "seg_tumor_vessels.seg.nrrd"))

    segNode2 = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "Vỏ não & Xương sọ 3D")
    segNode2.CreateDefaultDisplayNodes()
    segNode2.SetReferenceImageGeometryParameterFromVolumeNode(t1c)
    segNode2.GetSegmentation().SetConversionParameter("Smoothing factor", "0.52")
    d2 = segNode2.GetDisplayNode()
    d2.SetVisibility(True)
    d2.SetVisibility3D(True)
    d2.SetVisibility2D(True)

    _import_segment(segNode2, "Cuộn vỏ não (Gyri/Sulci)", (0.83, 0.68, 0.59), a_gyri, im_t1c_hard, t1c, 0.22, 0.0, 0.35)
    _import_segment(segNode2, skull_label, (0.95, 0.91, 0.78), a_skull, im_t1c_hard, t1c, 0.44, 0.15, 0.85)
    if t1c.GetParentTransformNode() is not None:
        segNode2.SetAndObserveTransformNodeID(t1c.GetParentTransformNode().GetID())
    refine_closed_surfaces_high_detail(segNode2)
    slicer.util.saveNode(segNode2, os.path.join(OUT_DIR, "seg_gyri_skull.seg.nrrd"))

    # Quantitative distances Tumor -> Arteries / Veins
    centroid_ras = None
    if a_tumor_core.any():
        ks, js, is_ = np.where(a_tumor_core)
        ijk1 = np.array([float(is_.mean()), float(js.mean()), float(ks.mean()), 1.0])
        centroid_ras = [round(float(x), 2) for x in (M_hard @ ijk1)[:3]]

    dist_art = _min_dist_mm(a_tumor_core, a_arteries, M_hard)
    dist_vein = _min_dist_mm(a_tumor_core, a_veins, M_hard)

    report = {
        "engine": "Multi-Sequence Adaptive MRI Segmentation (Rigid+N4+MNI BSpline+Frangi)",
        "surface_detail_version": "v3_solid_adaptive_surfaces",
        "study_cache_tag": os.path.basename(study_cache),
        "elapsed_s": round(time.time() - t0, 2),
        "rigid_reg_to_t1c": reg_report,
        "tumor_centroid_ras": centroid_ras,
        "min_dist_tumor_artery_mm": dist_art,
        "min_dist_tumor_vein_mm": dist_vein,
        "volumes_cm3": {
            **seg1_vols,
            "Cuộn vỏ não (Gyri/Sulci)": round(float(a_gyri.sum()) * vox_ml, 2),
            skull_label: round(float(a_skull.sum()) * vox_ml, 2),
        },
    }
    rep_path = os.path.join(OUT_DIR, "segmentation_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(
        f"SEGMENTATION_DONE in {report['elapsed_s']}s | centroid={centroid_ras} "
        f"| dist_art={dist_art}mm dist_vein={dist_vein}mm -> {rep_path}"
    )
    return report


if __name__ == "__main__" or os.environ.get("SLICER_RUN_MAIN", "1") == "1":
    run_segmentation()
