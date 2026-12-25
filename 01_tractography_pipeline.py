"""
Pure 3D Slicer Tractography & HCP842 Bundle Parcellation Pipeline.

Runs 100% inside 3D Slicer 5.12.4 using native extensions and CLI modules:
  - SlicerDcm2nii (dcm2niix) + DWIConvert (FSLToNrrd) with ASCII temp staging
  - SlicerDMRI (DiffusionWeightedVolumeMasking, DWIToDTIEstimation,
    DiffusionTensorScalarMeasurements, TractographyLabelMapSeeding,
    FiberBundleLabelSelect, FiberTractMeasurements)
  - UKFTractography (2-tensor + FreeWater unscented Kalman filter tracking)
  - BRAINSFit (Rigid b0->T1+C + Affine/BSpline MNI ICBM 2009a -> Patient T1)
  - Native vtkMRMLFiberBundleNode objects with 2D slice intersections,
    SubjectHierarchy organization, and interactive vtkMRMLMarkupsROINode.

Zero dependency on external repo scripts; zero patient-identifying strings.
Run inside Slicer Python Console or via `Slicer.exe --python-script`.
"""

import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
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


def _default_hcp_dir():
    """Locate the HCP842 80-bundle atlas without hardcoding any machine-specific app folder."""
    env = os.environ.get("SLICER_HCP_DIR", "").strip()
    if env:
        return env
    candidates = [
        os.path.join(OUT_DIR, "hcp842_atlas", "Atlas_80_Bundles", "bundles"),
        os.path.join(OUT_DIR, "hcp842_atlas", "bundles"),
        os.path.join(os.path.expanduser("~"), ".dipy", "bundle_atlas_hcp842", "Atlas_80_Bundles", "bundles"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return cand
    return candidates[0]


HCP_DIR = _default_hcp_dir()
FORCE_RECOMPUTE = os.environ.get("SLICER_FORCE_RECOMPUTE", "0") == "1"
ENABLE_RK4_BASELINE = os.environ.get("SLICER_RUN_RK4", "0") == "1"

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

# Anatomical neurosurgical tract catalog in HCP842 (ICBM 2009a)
# Tuple: (bundle_id, side_tag, label_vi, mdf_mm, min_len_mm, corridor_frac, rgb, default_vis_3d)
TRACT_SPECS_LEFT = [
    ("CST_L",  "L", "Bó vỏ-tủy trái (Vận động)",          15.0, 50.0, 0.68, (1.00, 0.62, 0.00), True),
    ("CST_R",  "R", "Bó vỏ-tủy phải (Đối chứng)",         15.0, 50.0, 0.68, (0.85, 0.78, 0.45), True),
    ("AF_L",   "L", "Bó cung trái (Ngôn ngữ dorsal)",      18.0, 42.0, 0.60, (0.00, 0.90, 1.00), True),
    ("SLF_L",  "L", "Bó dọc trên trái",                    17.5, 40.0, 0.62, (0.14, 0.90, 0.45), True),
    ("IFOF_L", "L", "Bó trán-chẩm dưới trái (Ngôn ngữ)",   17.5, 50.0, 0.62, (0.78, 0.35, 1.00), True),
    ("ILF_L",  "L", "Bó dọc dưới trái",                    17.5, 42.0, 0.62, (1.00, 0.35, 0.68), True),
    ("OR_L",   "L", "Tia thị trái (Thị giác)",             18.0, 38.0, 0.60, (0.76, 1.00, 0.14), True),
    ("MdLF_L", "L", "Bó dọc giữa trái",                    18.0, 38.0, 0.60, (1.00, 0.50, 0.30), True),
    ("VOF_L",  "L", "Bó chẩm dọc trái",                    15.0, 25.0, 0.65, (0.42, 0.58, 1.00), True),
    ("UF_L",   "L", "Bó móc trái",                         15.0, 30.0, 0.65, (0.15, 0.80, 0.80), True),
    ("C_L",    "L", "Bó đai trái (Cingulum)",              16.5, 35.0, 0.65, (0.48, 0.96, 0.72), True),
    ("CC",     None,"Thể chai (Liên bán cầu)",             18.0, 40.0, 0.65, (0.94, 0.84, 0.64), False),
]


def _make_right_specs():
    specs = []
    for bid, side, lbl, mdf, mlen, frac, rgb, vis in TRACT_SPECS_LEFT:
        if bid.endswith("_L"):
            rbid = bid[:-2] + "_R"
            rlbl = lbl.replace("trái", "phải")
            specs.append((rbid, "R", rlbl, mdf, mlen, frac, rgb, vis))
        elif bid.endswith("_R"):
            lbid = bid[:-2] + "_L"
            specs.append((lbid, "L", "Bó vỏ-tủy trái (Đối chứng)", mdf, mlen, frac, rgb, vis))
        else:
            specs.append((bid, side, lbl, mdf, mlen, frac, rgb, vis))
    return specs


# ---------------------------------------------------------------------------
# Node Lookup & Spatial Helpers
# ---------------------------------------------------------------------------
def find_node_exact(name, class_name=None):
    """Exact name match avoiding Slicer regex/substring ambiguity on '+C' names."""
    nodes = (
        slicer.util.getNodesByClass(class_name)
        if class_name
        else [slicer.mrmlScene.GetNthNode(i) for i in range(slicer.mrmlScene.GetNumberOfNodes())]
    )
    for nd in nodes:
        if nd and nd.GetName() == name:
            return nd
    return None


def find_volume_by_role(role):
    """Find best matching ScalarVolume for 't1c' or 't1' in open scene."""
    vols = [
        v for v in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        if v.GetImageData() is not None
        and not v.IsA("vtkMRMLDiffusionWeightedVolumeNode")
        and not v.IsA("vtkMRMLLabelMapVolumeNode")
        and not v.GetName().startswith(("_", "DTI_", "patient_"))
        and not any(b in v.GetName().lower() for b in ("localizer", "processed", "col:", "pjn:", "key image", "screen save"))
    ]
    if not vols:
        return None
    wanted_attr = "T1C" if role == "t1c" else "T1"
    # Attribute names are case-sensitive; TramUNao writes "TramUNao.Role".
    tagged = [v for v in vols if (v.GetAttribute("TramUNao.Role") or "").strip().upper() == wanted_attr]
    if tagged:
        tagged.sort(key=lambda v: int(np.prod(v.GetImageData().GetDimensions())), reverse=True)
        return tagged[0]
    if role == "t1c":
        for pref in ["9: 3D AX T1 BRAVO +C", "9: 3D AX T1 BRAVO+C", "patient_t1c"]:
            nd = find_node_exact(pref, "vtkMRMLScalarVolumeNode")
            if nd is not None and not nd.IsA("vtkMRMLDiffusionWeightedVolumeNode"):
                return nd
        cands = [
            v for v in vols
            if ("t1" in v.GetName().lower() or "bravo" in v.GetName().lower() or "mprage" in v.GetName().lower())
            and any(k in v.GetName().lower() for k in ("+c", "c+", "post", "gd", "gad", "contrast", " ce"))
            and "fs" not in v.GetName().lower()
        ] or [
            v for v in vols
            if ("t1" in v.GetName().lower()) and any(k in v.GetName().lower() for k in ("+c", "c+", "post", "gd", "gad"))
        ] or vols
    else:
        for pref in ["4: 3D AX T1 BRAVO", "7: 3D AX T1 BRAVO", "patient_t1"]:
            nd = find_node_exact(pref, "vtkMRMLScalarVolumeNode")
            if nd is not None and not nd.IsA("vtkMRMLDiffusionWeightedVolumeNode"):
                return nd
        cands = [
            v for v in vols
            if ("t1" in v.GetName().lower() or "bravo" in v.GetName().lower() or "mprage" in v.GetName().lower())
            and not any(k in v.GetName().lower() for k in ("+c", "c+", "post", "gd", "fs", "sub", "se "))
        ]
    if cands:
        cands.sort(
            key=lambda v: (
                0 if "orig" in v.GetName().lower() else 1,
                int(np.prod(v.GetImageData().GetDimensions())),
            ),
            reverse=True,
        )
        return cands[0]
    return None


def get_study_cache_dir(t1c_node):
    """Return isolated PII-free per-study cache directory + optional StudyInstanceUID."""
    if os.environ.get("SLICER_FLAT_CACHE", "0") == "1":
        os.makedirs(CACHE_DIR, exist_ok=True)
        return CACHE_DIR, os.environ.get("SLICER_STUDY_UID", "").strip() or None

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
    elif t1c_node is not None and t1c_node.GetImageData() is not None:
        key = f"{t1c_node.GetImageData().GetDimensions()}|{t1c_node.GetSpacing()}|{t1c_node.GetOrigin()}"
        sig = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    else:
        sig = "default"
    cdir = os.path.join(CACHE_DIR, f"study_{sig}")
    os.makedirs(cdir, exist_ok=True)
    return cdir, study_uid


def pull_hardened_sitk(vol_node):
    """Pull ScalarVolume to SimpleITK with any parent transform hardened safely on clone."""
    parent = vol_node.GetParentTransformNode()
    if parent is None:
        return sitk.Cast(sitkUtils.PullVolumeFromSlicer(vol_node), sitk.sitkFloat32)
    tmp = slicer.modules.volumes.logic().CloneVolume(
        slicer.mrmlScene, vol_node, vol_node.GetName() + "__tracto_clone"
    )
    try:
        if tmp.GetParentTransformNode() is None:
            tmp.SetAndObserveTransformNodeID(parent.GetID())
        tmp.HardenTransform()
        return sitk.Cast(sitkUtils.PullVolumeFromSlicer(tmp), sitk.sitkFloat32)
    finally:
        slicer.mrmlScene.RemoveNode(tmp)


def resample_iso(im, spacing=1.5):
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


def save_fiber_bundle_vtp(fb_node, out_path):
    """Save vtkMRMLFiberBundleNode explicitly as FiberBundleFile (.vtp) and bind storage node."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ok = slicer.app.coreIOManager().saveNodes(
        "FiberBundleFile", {"nodeID": fb_node.GetID(), "fileName": out_path}
    )
    st = fb_node.GetStorageNode()
    if st is None:
        st = fb_node.AddDefaultStorageNode()
    if st is not None:
        st.SetFileName(out_path)
    return bool(ok)


def save_node_safe(node, out_path):
    """Save non-fiber MRML node (Volume, Transform, LabelMap) safely."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return bool(slicer.util.saveNode(node, out_path))


# ---------------------------------------------------------------------------
# Stage 1: DWI Discovery (Scene -> Cache -> Slicer DICOM DB w/ ASCII Temp)
# ---------------------------------------------------------------------------
def _find_dcm2niix_exe():
    slicer_home = os.path.dirname(os.path.dirname(slicer.app.slicerHome))
    for root, _dirs, files in os.walk(slicer.app.extensionsInstallPath):
        for fn in files:
            if fn.lower() == "dcm2niix.exe":
                return os.path.join(root, fn)
    for root, _dirs, files in os.walk(slicer_home):
        for fn in files:
            if fn.lower() == "dcm2niix.exe":
                return os.path.join(root, fn)
    return None


def _discover_dti_dicom_files_from_db(target_study_uid=None):
    db = slicer.dicomDatabase
    if not db or not db.isOpen:
        return []
    candidates = []
    for pat in db.patients():
        for stu in db.studiesForPatient(pat):
            if target_study_uid and stu != target_study_uid:
                continue
            for ser in db.seriesForStudy(stu):
                files = db.filesForSeries(ser)
                if len(files) < 400:
                    continue
                desc = (db.descriptionForSeries(ser) or "").upper()
                score = len(files)
                if "ORIG" in desc:
                    score -= 5000
                if "DTI" in desc:
                    score += 10000
                elif "DWI" in desc or "DIFF" in desc:
                    score += 2000
                candidates.append((score, list(files)))
    if not candidates:
        return []
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def load_or_build_dwi(cache_dir, log_fn, target_study_uid=None):
    """Return vtkMRMLDiffusionWeightedVolumeNode inside Slicer."""
    existing = list(slicer.util.getNodesByClass("vtkMRMLDiffusionWeightedVolumeNode"))
    if existing:
        log_fn(f"Using open DWI node: {existing[0].GetName()}")
        return existing[0]

    dwi_cache = os.path.join(cache_dir, "s5_dwi.nrrd")
    if os.path.exists(dwi_cache) and not FORCE_RECOMPUTE:
        dwi = slicer.util.loadVolume(dwi_cache)
        if isinstance(dwi, slicer.vtkMRMLDiffusionWeightedVolumeNode):
            log_fn(f"Loaded cached DWI: {dwi_cache}")
            return dwi
        if dwi is not None:
            slicer.mrmlScene.RemoveNode(dwi)

    dcm_files = _discover_dti_dicom_files_from_db(target_study_uid=target_study_uid)
    if not dcm_files:
        raise RuntimeError(
            "No vtkMRMLDiffusionWeightedVolumeNode, cached DWI .nrrd, or DTI DICOM series found in Slicer DB."
        )
    dcm2niix = _find_dcm2niix_exe()
    if not dcm2niix:
        raise RuntimeError("dcm2niix.exe not found in Slicer extensions (install SlicerDcm2nii).")

    # ASCII temp directory required for Windows C++ CLI tools when archive paths contain diacritics
    tmp_root = tempfile.mkdtemp(prefix="slicer_dti_")
    try:
        dcm_ascii = os.path.join(tmp_root, "dcm")
        nii_dir = os.path.join(tmp_root, "nii")
        os.makedirs(dcm_ascii, exist_ok=True)
        os.makedirs(nii_dir, exist_ok=True)
        for idx, src in enumerate(dcm_files):
            dst = os.path.join(dcm_ascii, f"im_{idx:05d}.dcm")
            try:
                os.link(src, dst)
            except Exception:
                shutil.copy2(src, dst)

        import subprocess
        cmd = [dcm2niix, "-z", "n", "-b", "y", "-f", "dti_series", "-o", nii_dir, dcm_ascii]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        log_fn(f"dcm2niix completed ({len(dcm_files)} files)")

        nii_p = os.path.join(nii_dir, "dti_series.nii")
        bval_p = os.path.join(nii_dir, "dti_series.bval")
        bvec_p = os.path.join(nii_dir, "dti_series.bvec")
        if not (os.path.exists(nii_p) and os.path.exists(bval_p) and os.path.exists(bvec_p)):
            raise RuntimeError(f"dcm2niix failed to produce NIfTI/bval/bvec: {res.stderr[:300]}")

        dwi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLDiffusionWeightedVolumeNode", "DTI_DWI")
        cli = slicer.cli.runSync(
            slicer.modules.dwiconvert,
            None,
            {
                "conversionMode": "FSLToNrrd",
                "fslNIFTIFile": nii_p,
                "inputBValues": bval_p,
                "inputBVectors": bvec_p,
                "outputDirectory": cache_dir,
                "outputVolume": dwi.GetID(),
                "transpose": True,
                "allowLossyConversion": True,
            },
        )
        if cli.GetStatusString() != "Completed":
            raise RuntimeError(f"DWIConvert failed: {cli.GetErrorText()}")
        save_node_safe(dwi, dwi_cache)
        log_fn("Converted DTI DICOMs via dcm2niix + DWIConvert FSLToNrrd (transpose=True)")
        return dwi
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 2: Mask, DTI Tensor (WLS), FA/MD Scalars & Rigid b0 -> T1+C
# ---------------------------------------------------------------------------
def run_dti_estimation_and_scalars(dwi, cache_dir, log_fn):
    b0_p = os.path.join(cache_dir, "dti_b0.nrrd")
    mk_p = os.path.join(cache_dir, "dti_mask.nrrd")
    dt_p = os.path.join(cache_dir, "dti_tensor.nrrd")
    fa_p = os.path.join(cache_dir, "dti_fa.nrrd")
    md_p = os.path.join(cache_dir, "dti_md.nrrd")

    if (
        not FORCE_RECOMPUTE
        and all(os.path.exists(p) for p in [b0_p, mk_p, dt_p, fa_p, md_p])
    ):
        b0 = slicer.util.loadVolume(b0_p)
        mask = slicer.util.loadLabelVolume(mk_p)
        dti = slicer.util.loadVolume(dt_p)
        fa = slicer.util.loadVolume(fa_p)
        md = slicer.util.loadVolume(md_p)
        log_fn("Loaded cached b0, mask, DTI tensor, FA, MD")
        return b0, mask, dti, fa, md

    b0 = find_node_exact("DTI_b0", "vtkMRMLScalarVolumeNode") or slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLScalarVolumeNode", "DTI_b0"
    )
    mask = find_node_exact("DTI_BrainMask", "vtkMRMLLabelMapVolumeNode") or slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLLabelMapVolumeNode", "DTI_BrainMask"
    )
    slicer.cli.runSync(
        slicer.modules.diffusionweightedvolumemasking,
        None,
        {
            "inputVolume": dwi.GetID(),
            "outputBaseline": b0.GetID(),
            "thresholdMask": mask.GetID(),
            "removeIslands": True,
        },
    )

    dti = find_node_exact("DTI_Tensor", "vtkMRMLDiffusionTensorVolumeNode") or slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLDiffusionTensorVolumeNode", "DTI_Tensor"
    )
    slicer.cli.runSync(
        slicer.modules.dwitodtiestimation,
        None,
        {
            "inputVolume": dwi.GetID(),
            "inputMaskVolume": mask.GetID(),
            "outputTensor": dti.GetID(),
            "outputBaseline": b0.GetID(),
            "estimationMethod": "WLS",
            "ShiftNegativeEigenvalues": True,
        },
    )

    fa = find_node_exact("DTI_FA", "vtkMRMLScalarVolumeNode") or slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLScalarVolumeNode", "DTI_FA"
    )
    slicer.cli.runSync(
        slicer.modules.diffusiontensorscalarmeasurements,
        None,
        {
            "inputVolume": dti.GetID(),
            "outputScalar": fa.GetID(),
            "enumeration": "FractionalAnisotropy",
        },
    )

    md = find_node_exact("DTI_MD", "vtkMRMLScalarVolumeNode") or slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLScalarVolumeNode", "DTI_MD"
    )
    slicer.cli.runSync(
        slicer.modules.diffusiontensorscalarmeasurements,
        None,
        {
            "inputVolume": dti.GetID(),
            "outputScalar": md.GetID(),
            "enumeration": "MeanDiffusivity",
        },
    )

    save_node_safe(b0, b0_p)
    save_node_safe(mask, mk_p)
    save_node_safe(dti, dt_p)
    save_node_safe(fa, fa_p)
    save_node_safe(md, md_p)
    log_fn("Computed SlicerDMRI Mask + WLS DTI Tensor + FA + MD")
    return b0, mask, dti, fa, md


def register_b0_to_t1c(b0, t1c, cache_dir, log_fn):
    xfm_p = os.path.join(cache_dir, "b0_to_t1c.h5")
    if os.path.exists(xfm_p) and not FORCE_RECOMPUTE:
        xfm = slicer.util.loadTransform(xfm_p)
        xfm.SetName("Xfm_b0_to_T1C")
    else:
        im_t1c = pull_hardened_sitk(t1c)
        t1c_15 = sitkUtils.PushVolumeToSlicer(resample_iso(im_t1c, 1.5), name="_tmp_t1c_15")
        xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "Xfm_b0_to_T1C")
        cli = slicer.cli.runSync(
            slicer.modules.brainsfit,
            None,
            {
                "fixedVolume": t1c_15.GetID(),
                "movingVolume": b0.GetID(),
                "linearTransform": xfm.GetID(),
                "initializeTransformMode": "useGeometryAlign",
                "useRigid": True,
                "samplingPercentage": 0.05,
            },
        )
        slicer.mrmlScene.RemoveNode(t1c_15)
        if cli.GetStatusString() != "Completed":
            raise RuntimeError(f"BRAINSFit b0->T1C failed: {cli.GetErrorText()}")
        save_node_safe(xfm, xfm_p)

    mat = vtk.vtkMatrix4x4()
    xfm.GetMatrixTransformToParent(mat)
    arr = np.array([[mat.GetElement(r, c) for c in range(4)] for r in range(4)])
    shift_mm = [round(float(arr[r, 3]), 3) for r in range(3)]
    # Rotation angle in degrees from trace of upper 3x3
    tr = float(np.trace(arr[:3, :3]))
    rot_deg = round(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0)))), 3)
    log_fn(f"b0->T1C Rigid transform: translation_ras_mm={shift_mm}, total_rot_deg={rot_deg}")
    return xfm, {"translation_ras_mm": shift_mm, "total_rot_deg": rot_deg}


# ---------------------------------------------------------------------------
# Stage 3: Dual-Pass UKFTractography (2-Tensor + FreeWater) & Baseline RK4
# ---------------------------------------------------------------------------
def _build_balanced_seed_masks(fa_node, mask_node, im_seg_tumor=None):
    im_fa = sitkUtils.PullVolumeFromSlicer(fa_node)
    im_mk = sitkUtils.PullVolumeFromSlicer(mask_node)
    a_fa = sitk.GetArrayFromImage(im_fa)
    a_mk = sitk.GetArrayFromImage(im_mk) > 0

    # Pass 1: Whole-brain WM (FA >= 0.18, 2x2x1 strided)
    a_seed_wm = np.zeros_like(a_mk, dtype=np.int16)
    wm = a_mk & (a_fa >= 0.18)
    a_seed_wm[:, ::2, ::2] = np.where(wm[:, ::2, ::2], 1, 0)

    # Pass 2: Targeted low-FA peritumoral edema shell (0.10 <= FA < 0.18)
    a_seed_ed = np.zeros_like(a_mk, dtype=np.int16)
    if im_seg_tumor is not None:
        im_tu = sitk.Resample(
            sitk.Cast((im_seg_tumor >= 1) & (im_seg_tumor <= 4), sitk.sitkUInt8),
            im_fa,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        im_tu_d = sitk.BinaryDilate(im_tu, [10, 10, 4])
        a_tu = sitk.GetArrayFromImage(im_tu_d) > 0
        low_fa = a_mk & a_tu & (a_fa >= 0.10) & (a_fa < 0.18)
        a_seed_ed[:, ::2, ::2] = np.where(low_fa[:, ::2, ::2], 1, 0)
    return a_seed_wm, a_seed_ed


def run_or_load_ukf_2tensor(dwi, mask, fa, dti, im_seg_tumor, b0_to_t1c, cache_dir, log_fn):
    merged_cache = os.path.join(cache_dir, "ukf_merged.vtp")
    if os.path.exists(merged_cache) and not FORCE_RECOMPUTE:
        fb = slicer.util.loadFiberBundle(merged_cache)
        fb.SetName("Toàn não (UKF 2-Tensor + FreeWater)")
        fb.SetAndObserveTransformNodeID(b0_to_t1c.GetID())
        fb.HardenTransform()
        n = fb.GetPolyData().GetNumberOfCells()
        log_fn(f"Loaded & aligned cached UKF merged bundle: {n} fibers")
        return fb

    a_seed_wm, a_seed_ed = _build_balanced_seed_masks(fa, mask, im_seg_tumor)
    seed_wm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "_tmp_ukf_wm")
    seed_wm.CopyOrientation(mask)
    slicer.util.updateVolumeFromArray(seed_wm, a_seed_wm)

    wm_cache = os.path.join(cache_dir, "ukf_bench.vtp")
    if os.path.exists(wm_cache) and not FORCE_RECOMPUTE:
        fb_wm = slicer.util.loadFiberBundle(wm_cache)
        log_fn(f"Loaded cached WM UKF: {fb_wm.GetPolyData().GetNumberOfCells()} fibers")
    else:
        fb_wm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", "_tmp_ukf_wm_fb")
        log_fn(f"Running UKF Pass 1 (WM seeds={int((a_seed_wm > 0).sum())})...")
        cli = slicer.cli.runSync(
            slicer.modules.ukftractography,
            None,
            {
                "dwiFile": dwi.GetID(),
                "maskFile": mask.GetID(),
                "seedsFile": seed_wm.GetID(),
                "seedLabels": [1],
                "tracts": fb_wm.GetID(),
                "numTensor": "2",
                "freeWater": True,
                "seedsPerVoxel": 1,
                "seedingThreshold": 0.16,
                "stoppingFA": 0.10,
                "stoppingThreshold": 0.06,
                "stepLength": 0.5,
                "recordLength": 0.9,
                "recordFA": True,
                "recordTensors": False,
                "recordFreeWater": True,
            },
        )
        if cli.GetStatusString() != "Completed":
            raise RuntimeError(f"UKF Pass 1 failed: {cli.GetErrorText()}")
        save_fiber_bundle_vtp(fb_wm, wm_cache)
    slicer.mrmlScene.RemoveNode(seed_wm)

    ed_cache = os.path.join(cache_dir, "ukf_edema.vtp")
    fb_ed = None
    if int((a_seed_ed > 0).sum()) > 0:
        if os.path.exists(ed_cache) and not FORCE_RECOMPUTE:
            fb_ed = slicer.util.loadFiberBundle(ed_cache)
            log_fn(f"Loaded cached Edema UKF: {fb_ed.GetPolyData().GetNumberOfCells()} fibers")
        else:
            seed_ed = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "_tmp_ukf_ed")
            seed_ed.CopyOrientation(mask)
            slicer.util.updateVolumeFromArray(seed_ed, a_seed_ed)
            fb_ed = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", "_tmp_ukf_ed_fb")
            log_fn(f"Running UKF Pass 2 (Low-FA edema seeds={int((a_seed_ed > 0).sum())})...")
            cli = slicer.cli.runSync(
                slicer.modules.ukftractography,
                None,
                {
                    "dwiFile": dwi.GetID(),
                    "maskFile": mask.GetID(),
                    "seedsFile": seed_ed.GetID(),
                    "seedLabels": [1],
                    "tracts": fb_ed.GetID(),
                    "numTensor": "2",
                    "freeWater": True,
                    "seedsPerVoxel": 1,
                    "seedingThreshold": 0.10,
                    "stoppingFA": 0.08,
                    "stoppingThreshold": 0.05,
                    "stepLength": 0.5,
                    "recordLength": 1.0,
                    "recordFA": True,
                    "recordTensors": False,
                    "recordFreeWater": True,
                },
            )
            slicer.mrmlScene.RemoveNode(seed_ed)
            if cli.GetStatusString() == "Completed" and fb_ed.GetPolyData().GetNumberOfCells() > 0:
                save_fiber_bundle_vtp(fb_ed, ed_cache)
            else:
                slicer.mrmlScene.RemoveNode(fb_ed)
                fb_ed = None

    app = vtk.vtkAppendPolyData()
    app.AddInputData(fb_wm.GetPolyData())
    if fb_ed is not None:
        app.AddInputData(fb_ed.GetPolyData())
    app.Update()

    fb_merged = slicer.mrmlScene.AddNewNodeByClass(
        "vtkMRMLFiberBundleNode", "Toàn não (UKF 2-Tensor + FreeWater)"
    )
    fb_merged.SetAndObservePolyData(app.GetOutput())
    save_fiber_bundle_vtp(fb_merged, merged_cache)
    slicer.mrmlScene.RemoveNode(fb_wm)
    if fb_ed is not None:
        slicer.mrmlScene.RemoveNode(fb_ed)

    fb_merged.SetAndObserveTransformNodeID(b0_to_t1c.GetID())
    fb_merged.HardenTransform()
    log_fn(f"Merged UKF 2-Tensor bundle ready in T1+C space: {fb_merged.GetPolyData().GetNumberOfCells()} fibers")

    if ENABLE_RK4_BASELINE:
        rk4_cache = os.path.join(cache_dir, "dti_rk4_t1c.vtp")
        fb_rk4 = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", "Toàn não (DTI RK4 Baseline)")
        slicer.cli.runSync(
            slicer.modules.tractographylabelmapseeding,
            None,
            {
                "InputVolume": dti.GetID(),
                "InputROI": mask.GetID(),
                "OutputFibers": fb_rk4.GetID(),
                "UseIndexSpace": False,
                "SeedSpacing": 1.6,
                "ClTh": 0.18,
                "ThresholdMode": "FractionalAnisotropy",
                "StoppingValue": 0.13,
                "StoppingCurvature": 0.7,
                "IntegrationStepLength": 0.5,
                "MinimumLength": 35.0,
            },
        )
        fb_rk4.SetAndObserveTransformNodeID(b0_to_t1c.GetID())
        fb_rk4.HardenTransform()
        save_fiber_bundle_vtp(fb_rk4, rk4_cache)
        fb_rk4.CreateDefaultDisplayNodes()
        if fb_rk4.GetLineDisplayNode():
            fb_rk4.GetLineDisplayNode().SetVisibility(False)
        if fb_rk4.GetTubeDisplayNode():
            fb_rk4.GetTubeDisplayNode().SetVisibility(False)
        log_fn(f"Saved RK4 baseline: {fb_rk4.GetPolyData().GetNumberOfCells()} fibers")

    return fb_merged


# ---------------------------------------------------------------------------
# Stage 4: MNI ICBM 2009a -> Patient T1 Registration & HCP842 Extraction
# ---------------------------------------------------------------------------
def _ensure_mni_template(log_fn):
    os.makedirs(MNI_DIR, exist_ok=True)
    for fn, url in MNI_URLS.items():
        p = os.path.join(MNI_DIR, fn)
        if not os.path.exists(p):
            log_fn(f"Downloading official MNI ICBM2009a template: {fn}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(p, "wb") as f:
                f.write(r.read())
    return (
        os.path.join(MNI_DIR, "MNI152NLin2009aAsym_1mm_T1w.nii.gz"),
        os.path.join(MNI_DIR, "MNI152NLin2009aAsym_1mm_brainmask.nii.gz"),
    )


def register_mni_to_patient_t1(t1_node, t1c_node, cache_dir, log_fn):
    bsp_p = os.path.join(cache_dir, "mni_to_patient_bsp.h5")
    aff_p = os.path.join(cache_dir, "mni_to_patient_aff.h5")
    if os.path.exists(bsp_p) and not FORCE_RECOMPUTE:
        bsp_xfm = slicer.util.loadTransform(bsp_p)
        bsp_xfm.SetName("Xfm_MNI_to_Patient_Bsp")
        log_fn(f"Loaded cached MNI->Patient BSpline transform: {bsp_p}")
        return bsp_xfm

    mni_t1_p, mni_mask_p = _ensure_mni_template(log_fn)
    im_pt1 = pull_hardened_sitk(t1_node)
    im_pt1c = pull_hardened_sitk(t1c_node)
    a_pt1 = sitk.GetArrayFromImage(im_pt1)
    a_pt1c = sitk.GetArrayFromImage(im_pt1c)

    # Skull-strip intracranial brain envelope using WM/GM quantile window (0.30*p75 .. 1.68*p75)
    nz = a_pt1[a_pt1 > 100]
    p75 = float(np.percentile(nz, 75)) if nz.size else 1300.0
    thr_lo = 0.30 * p75
    thr_hi = 1.68 * p75
    brain_rough = sitk.GetImageFromArray(((a_pt1 > thr_lo) & (a_pt1c < thr_hi)).astype(np.uint8))
    brain_rough.CopyInformation(im_pt1)
    brain_rough = sitk.BinaryErode(brain_rough, [5, 5, 2])
    brain_rough = sitk.RelabelComponent(sitk.ConnectedComponent(brain_rough), sortByObjectSize=True) == 1
    brain_rough = sitk.BinaryDilate(brain_rough, [6, 6, 3])
    brain_rough = sitk.BinaryFillhole(brain_rough)

    im_pt1_20 = resample_iso(sitk.Mask(im_pt1, brain_rough), 2.0)
    p_t1_20 = sitkUtils.PushVolumeToSlicer(im_pt1_20, name="_tmp_pt1_20")

    im_mni = sitk.Cast(sitk.ReadImage(mni_t1_p), sitk.sitkFloat32)
    im_mni_mask = sitk.ReadImage(mni_mask_p) > 0
    im_mni_20 = resample_iso(sitk.Mask(im_mni, im_mni_mask), 2.0)
    mni_20 = sitkUtils.PushVolumeToSlicer(im_mni_20, name="_tmp_mni_20")

    # Register fixed=MNI, moving=Patient then invert MRML node so ToParent evaluates
    # ITK's analytical forward MNI->Patient BSpline without iterative numeric inversion.
    aff_xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", "Xfm_MNI_to_Patient_Aff")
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
        raise RuntimeError(f"MNI->Patient Affine BRAINSFit failed: {c1.GetErrorText()}")

    bsp_xfm = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLBSplineTransformNode", "Xfm_MNI_to_Patient_Bsp")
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
    slicer.mrmlScene.RemoveNode(p_t1_20)
    slicer.mrmlScene.RemoveNode(mni_20)
    if c2.GetStatusString() != "Completed":
        raise RuntimeError(f"MNI->Patient BSpline BRAINSFit failed: {c2.GetErrorText()}")

    aff_xfm.Inverse()
    bsp_xfm.Inverse()
    save_node_safe(aff_xfm, aff_p)
    save_node_safe(bsp_xfm, bsp_p)
    log_fn("MNI ICBM 2009a -> Patient T1 analytical Affine + BSpline registration completed")
    return bsp_xfm


def _load_trk_points(trk_path, max_streamlines=1500):
    with open(trk_path, "rb") as f:
        hdr = f.read(1000)
        n_scal = struct.unpack("h", hdr[36:38])[0]
        n_prop = struct.unpack("h", hdr[238:240])[0]
        n_cnt = struct.unpack("i", hdr[988:992])[0]
        raw = f.read()
    off = 0
    stride_pt = 3 + n_scal
    sls = []
    for _ in range(n_cnt):
        m = struct.unpack_from("i", raw, off)[0]
        off += 4
        arr = np.frombuffer(raw, dtype=np.float32, count=m * stride_pt, offset=off).reshape(m, stride_pt)
        off += m * stride_pt * 4 + n_prop * 4
        if m >= 4:
            sls.append(arr[:, :3].copy())
    if len(sls) > max_streamlines:
        sls = sls[:: max(1, len(sls) // max_streamlines)]
    return sls


def _resample_polydata_16(pd, n_pts=16):
    pts = vtk_to_numpy(pd.GetPoints().GetData()).astype(np.float32, copy=False)
    lines = pd.GetLines()
    offs = vtk_to_numpy(lines.GetOffsetsArray())
    conn = vtk_to_numpy(lines.GetConnectivityArray())
    n_cells = len(offs) - 1
    lengths = np.zeros(n_cells, dtype=np.float32)
    resamp = np.empty((n_cells, n_pts, 3), dtype=np.float32)
    u_target = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)

    p0 = pts[conn[:-1]]
    p1 = pts[conn[1:]]
    seg_len = np.linalg.norm(p1 - p0, axis=1)

    for ci in range(n_cells):
        s0, s1 = int(offs[ci]), int(offs[ci + 1])
        m = s1 - s0
        if m < 2:
            resamp[ci] = pts[conn[s0]]
            continue
        p = pts[conn[s0:s1]]
        diffs = seg_len[s0 : s1 - 1]
        tot = float(diffs.sum())
        lengths[ci] = tot
        if tot < 1e-4:
            resamp[ci] = p[0]
        else:
            cum = np.empty(m, dtype=np.float32)
            cum[0] = 0.0
            np.cumsum(diffs, out=cum[1:])
            u = cum / tot
            idx = np.clip(np.searchsorted(u, u_target, side="right") - 1, 0, m - 2)
            du = np.maximum(u[idx + 1] - u[idx], 1e-7)
            w = ((u_target - u[idx]) / du)[:, None]
            resamp[ci] = p[idx] * (1.0 - w) + p[idx + 1] * w
    return pts, offs, conn, lengths, resamp


def _resample_list_n(sls, n_pts=16):
    u_target = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    out = np.empty((len(sls), n_pts, 3), dtype=np.float32)
    lens = np.empty(len(sls), dtype=np.float32)
    for ci, p in enumerate(sls):
        m = len(p)
        diffs = np.linalg.norm(np.diff(p, axis=0), axis=1)
        tot = float(diffs.sum())
        lens[ci] = tot
        if tot < 1e-4:
            out[ci] = p[0]
        else:
            cum = np.empty(m, dtype=np.float32)
            cum[0] = 0.0
            np.cumsum(diffs, out=cum[1:])
            u = cum / tot
            idx = np.clip(np.searchsorted(u, u_target, side="right") - 1, 0, m - 2)
            du = np.maximum(u[idx + 1] - u[idx], 1e-7)
            w = ((u_target - u[idx]) / du)[:, None]
            out[ci] = p[idx] * (1.0 - w) + p[idx + 1] * w
    return out, lens


def _min_mdf_gemm(flat_fwd, flat_rev, atl_flat, n_pts=16, batch=8192):
    atl_sq = np.sum(atl_flat * atl_flat, axis=1)[None, :]
    atl_T = atl_flat.T
    N = len(flat_fwd)
    best_d2 = np.empty(N, dtype=np.float32)
    for start in range(0, N, batch):
        end = min(N, start + batch)
        bf = flat_fwd[start:end]
        br = flat_rev[start:end]
        f_sq = np.sum(bf * bf, axis=1, keepdims=True)
        d2_f = np.maximum(0.0, f_sq + atl_sq - 2.0 * (bf @ atl_T)).min(axis=1)
        d2_r = np.maximum(0.0, f_sq + atl_sq - 2.0 * (br @ atl_T)).min(axis=1)
        best_d2[start:end] = np.minimum(d2_f, d2_r)
    return np.sqrt(best_d2 / float(n_pts))


def _subset_polydata_by_cells(src_pd, offs, conn, selected_cells):
    src_pts = vtk_to_numpy(src_pd.GetPoints().GetData())
    if len(selected_cells) == 0:
        return vtk.vtkPolyData()
    cell_slices = [conn[int(offs[c]) : int(offs[c + 1])] for c in selected_cells]
    kept_oids, inverse_ids = np.unique(np.concatenate(cell_slices), return_inverse=True)

    new_pts = vtk.vtkPoints()
    new_pts.SetData(numpy_to_vtk(src_pts[kept_oids].astype(np.float32, copy=True), deep=True))

    cell_lens = np.array([len(s) for s in cell_slices], dtype=np.int64)
    new_offs = np.concatenate([[0], np.cumsum(cell_lens)]).astype(np.int64)
    new_lines = vtk.vtkCellArray()
    new_lines.SetData(
        numpy_to_vtk(new_offs, deep=True),
        numpy_to_vtk(inverse_ids.astype(np.int64), deep=True),
    )

    out_pd = vtk.vtkPolyData()
    out_pd.SetPoints(new_pts)
    out_pd.SetLines(new_lines)
    pdata = src_pd.GetPointData()
    for a in range(pdata.GetNumberOfArrays()):
        arr = pdata.GetArray(a)
        if arr is None:
            continue
        np_arr = vtk_to_numpy(arr)[kept_oids].copy()
        v_arr = numpy_to_vtk(np_arr, deep=True)
        v_arr.SetName(arr.GetName())
        out_pd.GetPointData().AddArray(v_arr)
    return out_pd


def _warp_trk_streamlines(sls, xfm_node):
    pts_all = np.vstack(sls).astype(np.float64, copy=False)
    vpts = vtk.vtkPoints()
    vpts.SetData(numpy_to_vtk(pts_all, deep=True))
    pd = vtk.vtkPolyData()
    pd.SetPoints(vpts)
    fb = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", "_tmp_warp")
    fb.SetAndObservePolyData(pd)
    fb.SetAndObserveTransformNodeID(xfm_node.GetID())
    fb.HardenTransform()
    wpts = vtk_to_numpy(fb.GetPolyData().GetPoints().GetData()).astype(np.float32, copy=True)
    slicer.mrmlScene.RemoveNode(fb)
    out = []
    off = 0
    for s in sls:
        m = len(s)
        out.append(wpts[off : off + m])
        off += m
    return out


def _configure_fiber_display(fb_node, rgb, vis_3d=True, vis_2d=True, tube_radius=0.2):
    fb_node.CreateDefaultDisplayNodes()
    td = fb_node.GetTubeDisplayNode()
    ld = fb_node.GetLineDisplayNode()
    gd = fb_node.GetGlyphDisplayNode()
    if gd:
        gd.SetVisibility(False)
    if td:
        td.SetColor(*rgb)
        td.SetColorModeToSolid()
        td.SetTubeRadius(tube_radius)
        td.SetTubeNumberOfSides(8)
        td.SetScalarRangeFlag(td.UseManualScalarRange)
        td.SetScalarRange(0.15, 0.75)
        td.SetVisibility(bool(vis_3d))
        td.SetVisibility2D(False)
    if ld:
        ld.SetColor(*rgb)
        ld.SetColorModeToSolid()
        ld.SetScalarRangeFlag(ld.UseManualScalarRange)
        ld.SetScalarRange(0.15, 0.75)
        ld.SetSliceIntersectionThickness(2)
        ld.SetVisibility(bool(vis_3d))
        ld.SetVisibility2D(bool(vis_2d and vis_3d))


def _tumor_ras_trees(seg_node, t1c_node):
    """Extract KD-trees & centroid/bounds in RAS from 'U não 3D' if present."""
    if seg_node is None:
        return None
    seg = seg_node.GetSegmentation()
    name_map = {
        "enh": ["U ngấm thuốc (T1+C)", "U ngấm thuốc"],
        "non_enh": ["U không ngấm thuốc (T1-/FLAIR+)", "U không ngấm thuốc"],
        "hem": ["Xuất huyết trong u"],
        "nec": ["Lõi hoại tử"],
        "ed": ["Phù não quanh u (FLAIR)", "Phù não quanh u"],
    }
    arrs = {}
    for key, cand_names in name_map.items():
        for nm in cand_names:
            sid = seg.GetSegmentIdBySegmentName(nm)
            if sid:
                arr_v = slicer.util.arrayFromSegmentBinaryLabelmap(seg_node, sid, t1c_node) > 0
                if arr_v.any():
                    arrs[key] = arr_v
                break
        if key not in arrs:
            arrs[key] = None

    if arrs["enh"] is None and arrs["non_enh"] is None and arrs["ed"] is None and arrs["hem"] is None and arrs["nec"] is None:
        return None

    # Grid mapping (k, j, i) -> RAS via T1C IJKToRAS matrix (exact!)
    mat = vtk.vtkMatrix4x4()
    t1c_node.GetIJKToRASMatrix(mat)
    m4 = np.array([[mat.GetElement(r, c) for c in range(4)] for r in range(4)])

    def mask_to_ras_pts(mask_kji, max_pts=25000):
        if mask_kji is None or not mask_kji.any():
            return np.zeros((0, 3), dtype=np.float32)
        ks, js, is_ = np.where(mask_kji)
        step = max(1, len(ks) // max_pts)
        ijk1 = np.column_stack([is_[::step], js[::step], ks[::step], np.ones(len(ks[::step]))])
        return (ijk1 @ m4.T)[:, :3].astype(np.float32)

    pts_enh = mask_to_ras_pts(arrs["enh"])
    whole_mask = None
    for k in ("enh", "non_enh", "hem", "nec"):
        if arrs[k] is not None:
            whole_mask = arrs[k] if whole_mask is None else (whole_mask | arrs[k])
    pts_whole = mask_to_ras_pts(whole_mask)
    pts_ed = mask_to_ras_pts(arrs["ed"])

    ref_pts = pts_whole if len(pts_whole) else (pts_enh if len(pts_enh) else pts_ed)
    centroid_ras = ref_pts.mean(axis=0)
    bounds_ras = np.column_stack([ref_pts.min(axis=0), ref_pts.max(axis=0)])

    return {
        "centroid_ras": centroid_ras,
        "bounds_ras": bounds_ras,
        "enh_mask_kji": arrs["enh"],
        "whole_mask_kji": whole_mask if whole_mask is not None else arrs["ed"],
        "tree_enh": cKDTree(pts_enh) if len(pts_enh) else None,
        "tree_whole": cKDTree(pts_whole) if len(pts_whole) else None,
        "tree_ed": cKDTree(pts_ed) if len(pts_ed) else None,
    }


def run_pipeline():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)

    logs = []
    def log(msg):
        line = f"[{time.time() - t0:6.2f}s] {msg}"
        logs.append(line)
        print(line, flush=True)

    t1c = find_volume_by_role("t1c")
    t1 = find_volume_by_role("t1") or t1c
    if t1c is None:
        raise RuntimeError("No T1+C volume found in open Slicer scene.")
    study_cache, study_uid = get_study_cache_dir(t1c)
    seg_tumor = find_node_exact("U não 3D", "vtkMRMLSegmentationNode")
    log(f"Reference T1+C={t1c.GetName()}, Pre-T1={t1.GetName()}, TumorSeg={seg_tumor.GetName() if seg_tumor else 'None'}, Cache={study_cache}")

    hcp_dir = _default_hcp_dir()
    if not os.path.isdir(hcp_dir):
        try:
            from dipy.data import fetch_bundle_atlas_hcp842
            log("HCP842 atlas not found locally; downloading via dipy.data.fetch_bundle_atlas_hcp842()...")
            fetch_bundle_atlas_hcp842()
            hcp_dir = _default_hcp_dir()
        except Exception:
            pass
    if not os.path.isdir(hcp_dir):
        raise RuntimeError(
            f"HCP842 bundle atlas folder not found: {hcp_dir}. "
            "Download it via DIPY (fetch_bundle_atlas_hcp842) or set SLICER_HCP_DIR to the Atlas_80_Bundles/bundles folder."
        )

    # Remove old tractography nodes if re-running inside open GUI scene
    shNode = slicer.vtkMRMLSubjectHierarchyNode.GetSubjectHierarchyNode(slicer.mrmlScene)
    for old_fb in list(slicer.util.getNodesByClass("vtkMRMLFiberBundleNode")):
        if old_fb.GetName().startswith(("_tmp", "Toàn não")) or any(
            old_fb.GetName().startswith(s[0]) for s in TRACT_SPECS_LEFT + _make_right_specs()
        ):
            slicer.mrmlScene.RemoveNode(old_fb)
    old_roi = find_node_exact("ROI lọc bó sợi quanh u", "vtkMRMLMarkupsROINode")
    if old_roi is not None:
        slicer.mrmlScene.RemoveNode(old_roi)

    # 1. DWI + DTI + Scalar maps + Rigid b0->T1C (study-isolated cache & DICOM StudyUID!)
    dwi = load_or_build_dwi(study_cache, log, target_study_uid=study_uid)
    b0, mask, dti, fa, md = run_dti_estimation_and_scalars(dwi, study_cache, log)
    b0_to_t1c, b0_reg_info = register_b0_to_t1c(b0, t1c, study_cache, log)

    # Apply rigid b0->T1C cleanly to DTI scalars so slice overlays stay registered
    for vnd in [b0, mask, dti, fa, md]:
        vnd.SetAndObserveTransformNodeID(b0_to_t1c.GetID())

    # 2. Tumor context & seed masks (align with t1c local IJK used by arrayFromSegmentBinaryLabelmap)
    im_t1c_raw_ref = sitk.Cast(sitkUtils.PullVolumeFromSlicer(t1c), sitk.sitkFloat32)
    tumor_info = _tumor_ras_trees(seg_tumor, t1c)
    im_seg_for_seed = None
    if tumor_info is not None:
        u_mask = np.zeros_like(
            tumor_info["whole_mask_kji"] if tumor_info["whole_mask_kji"] is not None else slicer.util.arrayFromVolume(t1c),
            dtype=np.uint8,
        )
        seg = seg_tumor.GetSegmentation()
        for nm, val in [
            ("U ngấm thuốc (T1+C)", 1),
            ("U không ngấm thuốc (T1-/FLAIR+)", 1),
            ("Xuất huyết trong u", 2),
            ("Lõi hoại tử", 3),
            ("Phù não quanh u (FLAIR)", 4),
        ]:
            sid = seg.GetSegmentIdBySegmentName(nm)
            if sid:
                arr_s = slicer.util.arrayFromSegmentBinaryLabelmap(seg_tumor, sid, t1c) > 0
                u_mask[arr_s] = val
        im_seg_for_seed = sitk.GetImageFromArray(u_mask)
        im_seg_for_seed.CopyInformation(im_t1c_raw_ref)

    # 3. UKF 2-Tensor + FreeWater whole-brain + targeted peritumoral tracking
    fb_ukf = run_or_load_ukf_2tensor(dwi, mask, fa, dti, im_seg_for_seed, b0_to_t1c, study_cache, log)
    _configure_fiber_display(fb_ukf, (0.85, 0.85, 0.90), vis_3d=False, vis_2d=False, tube_radius=0.15)

    # 4. MNI ICBM 2009a -> Patient T1 non-linear registration (reuses cached 00_ BSpline when present)
    mni_bsp_xfm = register_mni_to_patient_t1(t1, t1c, study_cache, log)

    # 5. Extract HCP842 anatomical bundles via vectorized GEMM MDF + hemisphere guard
    pd_ukf = fb_ukf.GetPolyData()
    _, offs, conn, lengths, resamp_16 = _resample_polydata_16(pd_ukf, 16)
    flat_fwd = resamp_16.reshape(len(resamp_16), -1)
    flat_rev = resamp_16[:, ::-1, :].reshape(len(resamp_16), -1)
    mean_r = resamp_16[:, :, 0].mean(axis=1)
    # Hemisphere guards: strict +-5mm above pons/tentorium (Z > -12mm), +-10mm overall (blocks pontine cross-loops)
    sup_mask = resamp_16[:, :, 2] > -12.0
    x_mat = resamp_16[:, :, 0]
    has_sup = sup_mask.any(axis=1)
    max_x_sup = np.where(sup_mask, x_mat, -999.0).max(axis=1)
    min_x_sup = np.where(sup_mask, x_mat, 999.0).min(axis=1)
    max_x_all = x_mat.max(axis=1)
    min_x_all = x_mat.min(axis=1)

    tumor_right_sided = tumor_info is not None and float(tumor_info["centroid_ras"][0]) > 8.0
    specs = _make_right_specs() if tumor_right_sided else TRACT_SPECS_LEFT
    sqrt_n = math.sqrt(16.0)

    folder_id = shNode.CreateFolderItem(shNode.GetSceneItemID(), "Bó sợi chất trắng (HCP842)")
    shNode.SetItemParent(shNode.GetItemByDataNode(fb_ukf), folder_id)

    bundles_dir = os.path.join(OUT_DIR, "tractography_bundles")
    if os.path.exists(bundles_dir):
        shutil.rmtree(bundles_dir, ignore_errors=True)
    os.makedirs(bundles_dir, exist_ok=True)

    # Build 5mm whole-tumor core shell LabelMap ONCE for fast SlicerDMRI FiberBundleLabelSelect peritumoral count
    lbl_enh_shell = None
    shell_src = tumor_info["whole_mask_kji"] if tumor_info is not None else None
    if shell_src is not None and shell_src.any():
        im_enh = sitk.GetImageFromArray(shell_src.astype(np.int16))
        im_enh.CopyInformation(im_t1c_raw_ref)
        im_enh_5 = sitk.BinaryDilate(im_enh, [11, 11, 5])
        lbl_enh_shell = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "_tmp_Tumor_Shell_5mm")
        sitkUtils.PushVolumeToSlicer(im_enh_5, lbl_enh_shell)
        if t1c.GetParentTransformNode() is not None:
            lbl_enh_shell.SetAndObserveTransformNodeID(t1c.GetParentTransformNode().GetID())
            lbl_enh_shell.HardenTransform()

    bundle_reports = []
    for bid, side, lbl_vi, mdf_thr, min_len, frac_min, rgb, vis_def in specs:
        trk_p = os.path.join(hcp_dir, f"{bid}.trk")
        if not os.path.exists(trk_p):
            log(f"Skip missing HCP842 atlas file: {bid}.trk")
            continue
        sls_mni = _load_trk_points(trk_p, max_streamlines=1500)
        sl_w = _warp_trk_streamlines(sls_mni, mni_bsp_xfm)
        atl_16, atl_lens = _resample_list_n(sl_w, 16)
        atl_flat = atl_16.reshape(len(atl_16), -1)

        mdf = _min_mdf_gemm(flat_fwd, flat_rev, atl_flat, 16)
        atl_pts = np.vstack(sl_w)
        if len(atl_pts) > 15000:
            atl_pts = atl_pts[:: max(1, len(atl_pts) // 15000)]
        tree_3d = cKDTree(atl_pts)
        d3, _ = tree_3d.query(resamp_16.reshape(-1, 3), workers=-1)
        frac_in = (d3.reshape(len(resamp_16), 16) <= 15.0).mean(axis=1)

        max_allowed = float(np.percentile(atl_lens, 98)) * 1.45
        valid = (lengths >= min_len) & (lengths <= max_allowed) & (frac_in >= frac_min)
        if side == "L":
            valid &= (mean_r < -4.0) & (~has_sup | (max_x_sup <= 5.0)) & (max_x_all <= 10.0)
        elif side == "R":
            valid &= (mean_r > 4.0) & (~has_sup | (min_x_sup >= -5.0)) & (min_x_all >= -10.0)

        sel_cells = np.where(valid & (mdf <= mdf_thr))[0]
        rec = {
            "id": bid,
            "label_vi": lbl_vi,
            "side": side,
            "fibers": int(len(sel_cells)),
            "mean_len_mm": round(float(lengths[sel_cells].mean()), 1) if len(sel_cells) else 0.0,
            "fa1_mean": None,
            "fa2_mean": None,
            "freewater_mean": None,
            "min_dist_tumor_mm": None,
            "p5_dist_tumor_mm": None,
            "min_dist_enh_mm": None,
            "p5_dist_enh_mm": None,
            "min_dist_whole_mm": None,
            "min_dist_edema_mm": None,
            "fibers_within_5mm_tumor": 0,
            "fibers_within_5mm_enh": 0,
            "color_rgb": [round(x, 3) for x in rgb],
        }

        if len(sel_cells) > 0:
            pd_b = _subset_polydata_by_cells(pd_ukf, offs, conn, sel_cells)
            pts_b = vtk_to_numpy(pd_b.GetPoints().GetData())
            for key_arr, col_out in [("FA1", "fa1_mean"), ("FA2", "fa2_mean"), ("FreeWater", "freewater_mean")]:
                va = pd_b.GetPointData().GetArray(key_arr)
                if va is not None:
                    np_v = vtk_to_numpy(va)
                    fin = np_v[np.isfinite(np_v)]
                    if len(fin):
                        rec[col_out] = round(float(fin.mean()), 3)

            if tumor_info is not None:
                if tumor_info["tree_enh"] is not None:
                    de = tumor_info["tree_enh"].query(pts_b, workers=-1)[0]
                    rec["min_dist_enh_mm"] = round(float(de.min()), 1)
                    rec["p5_dist_enh_mm"] = round(float(np.percentile(de, 5)), 1)
                if tumor_info["tree_whole"] is not None:
                    dw = tumor_info["tree_whole"].query(pts_b, workers=-1)[0]
                    rec["min_dist_whole_mm"] = round(float(dw.min()), 1)
                    rec["min_dist_tumor_mm"] = round(float(dw.min()), 1)
                    rec["p5_dist_tumor_mm"] = round(float(np.percentile(dw, 5)), 1)
                if tumor_info["tree_ed"] is not None:
                    ded = tumor_info["tree_ed"].query(pts_b, workers=-1)[0]
                    rec["min_dist_edema_mm"] = round(float(ded.min()), 1)

            fb_b = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", bid)
            fb_b.SetAndObservePolyData(pd_b)
            # 0.2 mm: 0.42 mm tubes read about twice as thick as the Dcom viewer's streamlines.
            _configure_fiber_display(fb_b, rgb, vis_3d=vis_def, vis_2d=vis_def, tube_radius=0.2)
            shNode.SetItemParent(shNode.GetItemByDataNode(fb_b), folder_id)
            save_fiber_bundle_vtp(fb_b, os.path.join(bundles_dir, f"{bid}.vtp"))

            # SlicerDMRI FiberBundleLabelSelect peritumoral intersection check (fast C++ CLI)
            if lbl_enh_shell is not None:
                fb_tmp = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLFiberBundleNode", "_tmp_fls")
                slicer.cli.runSync(
                    slicer.modules.fiberbundlelabelselect,
                    None,
                    {
                        "InputLabel_A": lbl_enh_shell.GetID(),
                        "InputFibers": fb_b.GetID(),
                        "OutputFibers": fb_tmp.GetID(),
                        "PassLabel": "1",
                        "PassOperation": "OR",
                        "SamplingDistance": 0.5,
                    },
                )
                n_near = int(fb_tmp.GetPolyData().GetNumberOfCells()) if fb_tmp.GetPolyData() else 0
                rec["fibers_within_5mm_tumor"] = n_near
                if tumor_info is not None and tumor_info["tree_enh"] is not None:
                    rec["fibers_within_5mm_enh"] = n_near
                slicer.mrmlScene.RemoveNode(fb_tmp)

        bundle_reports.append(rec)
        log(
            f"Bundle {bid:6s}: n={rec['fibers']:4d} len={rec['mean_len_mm']:5.1f}mm "
            f"FA1={str(rec['fa1_mean']):>5s} FW={str(rec['freewater_mean']):>5s} "
            f"tumor(min={str(rec['min_dist_tumor_mm'])},p5={str(rec['p5_dist_tumor_mm'])}) near5mm={rec['fibers_within_5mm_tumor']}"
        )

    if lbl_enh_shell is not None:
        slicer.mrmlScene.RemoveNode(lbl_enh_shell)

    # 6. Run SlicerDMRI FiberTractMeasurements on all saved bundle VTPs
    ftm_tsv = os.path.join(OUT_DIR, "ftm_bundles.tsv")
    ftm_cli = slicer.cli.runSync(
        slicer.modules.fibertractmeasurements,
        None,
        {
            "inputType": "Fibers_File_Folder",
            "InputDirectory": bundles_dir,
            "outputFile": ftm_tsv,
            "outputFormat": "Row_Hierarchy",
            "printAllStatistics": False,
        },
    )
    log(f"FiberTractMeasurements status={ftm_cli.GetStatusString()} -> {ftm_tsv}")

    # 7. Create Interactive Surgical ROI (vtkMRMLMarkupsROINode) centered on tumor (ready in Slicer)
    roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", "ROI lọc bó sợi quanh u")
    if tumor_info is not None:
        b = tumor_info["bounds_ras"]
        ctr = ((b[:, 0] + b[:, 1]) * 0.5).tolist()
        rad = ((b[:, 1] - b[:, 0]) * 0.5 + 15.0).tolist()
        roi.SetCenter(*ctr)
        roi.SetRadiusXYZ(*rad)
    else:
        roi.SetCenter(0.0, -10.0, 15.0)
        roi.SetRadiusXYZ(35.0, 35.0, 35.0)
    roi_disp = roi.GetDisplayNode()
    if roi_disp:
        roi_disp.SetVisibility(False)
        roi_disp.SetColor(0.20, 0.90, 1.00)
        roi_disp.SetSelectedColor(0.20, 0.90, 1.00)
    shNode.SetItemParent(shNode.GetItemByDataNode(roi), folder_id)
    save_node_safe(roi, os.path.join(OUT_DIR, "roi_peritumoral.mrk.json"))

    for fb in slicer.util.getNodesByClass("vtkMRMLFiberBundleNode"):
        fb.SetAndObserveMarkupsNodeID(roi.GetID())
        fb.SetMarkupsSelectionMode(fb.PositiveSelection)
        fb.SetSelectWithMarkups(False)

    # Compute CST FA asymmetry if bilateral CST extracted
    by_id = {r["id"]: r for r in bundle_reports}
    cst_asym_pct = None
    if by_id.get("CST_L", {}).get("fa1_mean") and by_id.get("CST_R", {}).get("fa1_mean"):
        fa_l = by_id["CST_L"]["fa1_mean"]
        fa_r = by_id["CST_R"]["fa1_mean"]
        fa_ipsi = fa_r if tumor_right_sided else fa_l
        fa_con = fa_l if tumor_right_sided else fa_r
        if fa_con > 0:
            cst_asym_pct = round(100.0 * (fa_con - fa_ipsi) / fa_con, 2)

    report = {
        "engine": "SlicerDMRI + UKFTractography (2-Tensor + FreeWater) + HCP842 RecoBundles",
        "elapsed_s": round(time.time() - t0, 2),
        "b0_to_t1c_rigid": b0_reg_info,
        "ukf_total_fibers": int(fb_ukf.GetPolyData().GetNumberOfCells()),
        "tumor_centroid_ras": [round(float(x), 2) for x in tumor_info["centroid_ras"]] if tumor_info else None,
        "cst_fa_asymmetry_pct": cst_asym_pct,
        "bundles": bundle_reports,
    }
    rep_path = os.path.join(OUT_DIR, "tractography_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"TRACTOGRAPHY_PIPELINE_DONE in {report['elapsed_s']}s -> {rep_path}")
    return report


if __name__ == "__main__" or os.environ.get("SLICER_RUN_MAIN", "1") == "1":
    run_pipeline()
