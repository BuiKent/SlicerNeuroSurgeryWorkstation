r"""
Install extensions the brain-tumor workstation uses, then PyTorch.

Run headless, twice (the .bat / .sh wrapper does this):

    Slicer --no-splash --no-main-window --python-script install_extensions.py [--core | --full]

Profiles (override with --core, --full, or SLICER_INSTALL_PROFILE=core|full):
- core (default): 12 extensions required by the 9-step Brain Tumor Station and 3D Viewer.
- full: all ~45 neurosurgical/research extensions (extra AI models, atlases, radiomics, SEEG).

Pass 1 installs the extensions. Slicer only loads a freshly installed extension
after a restart, so PyTorch is installed in pass 2, once PyTorchUtils is importable.
Every step is idempotent: installed extensions and an existing torch are skipped.

Set SLICER_TORCH_BACKEND=cpu to force CPU-only PyTorch; omit it to let PyTorchUtils
pick CUDA when an NVIDIA GPU is present and CPU otherwise.

Progress goes to a log file and a JSON summary under
%USERPROFILE%\SlicerBrainTumor3D_out\logs (override with NEURO_INSTALL_LOG_DIR).
"""

import datetime
import json
import os
import sys
import traceback

try:
    import slicer
except ImportError:  # allows pure-Python unit tests outside Slicer
    slicer = None


# Core extensions needed for the main 9-step workflow, AI tumor segmentation, DTI tracts,
# vascular enhancement, surgical planning and optional Vietnamese language pack.
CORE_EXTENSIONS = [
    "LanguagePacks",
    "SegmentEditorExtraEffects",
    "PyTorch",
    "MONAIAuto3DSeg",
    "HDBrainExtraction",
    "SurfaceWrapSolidify",
    "SlicerDMRI",
    "UKFTractography",
    "SlicerVMTK",
    "SlicerIGT",
    "MarkupsToModel",
    "ModelToModelDistance",
]


# Grouped by the workflow step that uses them. Names were checked against the
# extension index for Slicer 5.12.4 (revision 34645, win amd64) on 2026-11-27.
EXTENSION_GROUPS = [
    ("Nền tảng & giao diện", [
        "LanguagePacks", "SegmentEditorExtraEffects", "Sandbox", "SlicerLayoutButtons",
        "ExtraMarkups", "DebuggingTools",
    ]),
    ("Nạp ca & ẩn danh", [
        "SlicerDcm2nii", "DICOMwebBrowser", "SlicerBatchAnonymize", "SlicerHeadCTDeid",
    ]),
    ("Tiền xử lý & đăng ký ảnh", [
        "HDBrainExtraction", "SwissSkullStripper", "SkullStripper", "BrainVolumeRefinement",
        "SlicerElastix", "SlicerANTs", "SlicerANTsPy", "SegmentationAidedRegistration",
    ]),
    ("Phân đoạn AI", [
        "PyTorch", "MONAIAuto3DSeg", "TotalSegmentator", "NNUNet", "NNInteractive",
        "SegmentWithSAM", "VoxTell",
    ]),
    ("Phân đoạn tay & bề mặt", [
        # AdaptiveBrush removed: missing SegmentEditorAdaptiveBrushReviewerLib on Slicer 5.12.4
        "SurfaceWrapSolidify", "IntensitySegmenter", "SegmentationReview",
        "CrossSegmentationExplorer",
    ]),
    ("Giải phẫu não & bản đồ", [
        "SlicerNeuro", "SlicerFreeSurfer", "SlicerNeuroSegmentation", "AAL3BrainLabeling",
        "OpenMAPT1Auto",
    ]),
    ("Khuếch tán DTI & bó sợi", [
        "SlicerDMRI", "UKFTractography", "DiffusionQC", "DTI-ALPS",
        "SlicerDiffusionComplexityMap",
    ]),
    ("Mạch máu", [
        "SlicerVMTK",
    ]),
    ("Kế hoạch mổ & định vị", [
        "SlicerIGT", "SlicerOpenIGTLink", "MarkupsToModel", "ModelToModelDistance",
        "VolumeClip", "ModelClip", "AnatomyCarve", "Stereotaxia", "SEEGContactDetector",
        "PercutaneousApproachAnalysis", "GeodesicSlicer",
    ]),
    # SlicerPRISMRendering removed: imports stdlib `imp` (dropped in Python 3.12 / Slicer 5.12.4)
    ("Định lượng, theo dõi & xuất", [
        "SlicerRadiomics", "SlicerRT", "QuantitativeReporting", "ChangeTracker",
    ]),
]


DOWNLOAD_ATTEMPTS = 3


def resolve_profile(argv=None, env=None):
    """Return 'core' or 'full' from CLI flags (--full/--core) or SLICER_INSTALL_PROFILE."""
    args = list(sys.argv[1:] if argv is None else argv)
    for arg in args:
        low = str(arg).strip().lower()
        if low in ("--full", "full"):
            return "full"
        if low in ("--core", "core"):
            return "core"
    mapping = os.environ if env is None else env
    raw = str(mapping.get("SLICER_INSTALL_PROFILE", "core") or "core").strip().lower()
    return "full" if raw == "full" else "core"


def all_extension_names(profile="core"):
    """Flat, de-duplicated list in group order for the requested profile ('core' or 'full')."""
    if profile == "core":
        return list(CORE_EXTENSIONS)
    seen = []
    for _group, names in EXTENSION_GROUPS:
        for name in names:
            if name not in seen:
                seen.append(name)
    return seen


def _log_dir():
    base = os.environ.get("NEURO_INSTALL_LOG_DIR") or os.path.join(
        os.path.expanduser("~"), "SlicerBrainTumor3D_out", "logs"
    )
    os.makedirs(base, exist_ok=True)
    return base


class _Log:
    def __init__(self):
        stamp = datetime.datetime.now().strftime("%Y%m%d")
        self.path = os.path.join(_log_dir(), f"cai_extension_{stamp}.log")

    def write(self, text):
        line = f"{datetime.datetime.now():%H:%M:%S} {text}"
        print(line)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def install_extensions(log, profile="core"):
    em = slicer.app.extensionsManagerModel()
    em.interactive = False
    log.write(f"Profile: {profile}. Cập nhật danh mục extension từ máy chủ...")
    if not em.updateExtensionsMetadataFromServer(True, True):
        log.write("⚠ Không cập nhật được danh mục; vẫn thử cài từng gói.")

    result = {"profile": profile, "installed": [], "already": [], "failed": []}
    names = all_extension_names(profile)
    for index, name in enumerate(names, 1):
        prefix = f"[{index}/{len(names)}] {name}"
        if em.isExtensionInstalled(name):
            log.write(f"{prefix}: đã có, bỏ qua")
            result["already"].append(name)
            continue
        # The package server drops large downloads now and then ("Failed downloading"
        # in the Slicer log) while the call still returns True, so retry and trust
        # only the installed state.
        installed = False
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            log.write(f"{prefix}: đang tải và cài (lần {attempt}/{DOWNLOAD_ATTEMPTS})...")
            try:
                ok = em.downloadAndInstallExtensionByName(name, True, True)
            except Exception as exc:  # the C++ call can raise through PythonQt
                ok = False
                log.write(f"{prefix}: ❌ lỗi {exc!r}")
            em.waitForAllTasksCompletion(5 * 60 * 1000)
            if em.isExtensionInstalled(name):
                installed = True
                break
            log.write(f"{prefix}: chưa cài được ở lần {attempt} (ok={ok})")
        if installed:
            log.write(f"{prefix}: ✓ đã cài")
            result["installed"].append(name)
        else:
            log.write(f"{prefix}: ❌ chưa cài được sau {DOWNLOAD_ATTEMPTS} lần")
            result["failed"].append(name)
    em.waitForAllTasksCompletion(10 * 60 * 1000)
    return result


def install_torch(log):
    """Pass 2: needs PyTorchUtils, which only loads after a restart."""
    try:
        import PyTorchUtils
    except ImportError:
        log.write("PyTorchUtils chưa nạp (cần khởi động lại Slicer); bỏ qua bước PyTorch ở lượt này.")
        return "pending-restart"
    logic = PyTorchUtils.PyTorchUtilsLogic()

    def version():
        # torchVersionInformation is a property (str) in this PyTorchUtils build,
        # a method in others; calling the str raised TypeError on 2026-11-27.
        info = logic.torchVersionInformation
        return info() if callable(info) else info

    if logic.torchInstalled():
        log.write(f"PyTorch đã có: {version()}")
        return "already"
    backend = os.environ.get("SLICER_TORCH_BACKEND", "").strip().lower() or None
    if backend:
        log.write(f"Đang cài PyTorch (backend={backend})...")
        torch = logic.installTorch(askConfirmation=False, forceComputationBackend=backend)
    else:
        log.write("Đang cài PyTorch (tự chọn GPU CUDA nếu có, ngược lại dùng CPU)...")
        torch = logic.installTorch(askConfirmation=False)
    if torch is None:
        log.write("❌ Cài PyTorch không thành công")
        return "failed"
    log.write(f"✓ PyTorch: {version()}")
    return "installed"


def main():
    profile = resolve_profile()
    log = _Log()
    log.write(f"=== Slicer {slicer.app.applicationVersion} (rev {slicer.app.repositoryRevision}) | profile={profile} ===")
    summary = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "profile": profile}
    status = 0
    try:
        summary["extensions"] = install_extensions(log, profile=profile)
        summary["torch"] = install_torch(log)
        if summary["extensions"]["failed"] or summary["torch"] == "failed":
            status = 1
    except Exception:
        log.write("❌ Lỗi không lường trước:\n" + traceback.format_exc())
        status = 2
    summary_path = os.path.join(_log_dir(), "cai_extension_ketqua.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    ext = summary.get("extensions", {})
    log.write(
        f"Kết thúc: mới cài {len(ext.get('installed', []))}, có sẵn {len(ext.get('already', []))}, "
        f"lỗi {len(ext.get('failed', []))} {ext.get('failed', [])}; PyTorch: {summary.get('torch')}"
    )
    slicer.util.exit(status)


if __name__ == "__main__":
    main()
